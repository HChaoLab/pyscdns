"""Step 4: Single-cell perturbation contribution scores (`scDNS_4_scContribution` / `scContribution_v5`).

Accelerated with a Numba parallel accumulation kernel that maps each cell's discretized
2D expression bin onto signed edge divergence matrices without allocating giant
(n_edges x n_cells) intermediate dense matrices.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse

from .density_cpu import (
    compute_conditional_density,
    jsd_batch_raw_matrix,
    jsd_batch_robust_matrix,
)
from .zscore import _bh_adjust


@njit(cache=True)
def _accumulate_sc_contribution(
    exp_bin: np.ndarray,       # (n_sub_genes, n_cells) int32 in [0, nx-1]
    src_g: np.ndarray,         # (n_sub_edges,) int32 into sub_genes
    tgt_g: np.ndarray,         # (n_sub_edges,) int32 into sub_genes
    div_signed: np.ndarray,    # (n_sub_edges, nx*nx) float64
    cdiv1_signed: np.ndarray,  # (n_sub_edges, nx*nx) float64
    cdiv2_signed: np.ndarray,  # (n_sub_edges, nx*nx) float64
    w_div_src: np.ndarray,     # (n_sub_edges,) float64
    w_div_tgt: np.ndarray,     # (n_sub_edges,) float64
    w_cdiv1: np.ndarray,       # (n_sub_edges,) float64
    w_cdiv2: np.ndarray,       # (n_sub_edges,) float64
    nx: int,
    rs_out: np.ndarray,        # (n_sub_genes, n_cells) float64
    crs_out: np.ndarray,       # (n_sub_genes, n_cells) float64
) -> None:
    """Fused cell-level bin lookup and weighted gene accumulation (zero dense edge x cell alloc)."""
    n_edges = src_g.shape[0]
    n_cells = exp_bin.shape[1]

    for e in range(n_edges):
        gs = src_g[e]
        gt = tgt_g[e]
        ws = w_div_src[e]
        wt = w_div_tgt[e]
        wc1 = w_cdiv1[e]
        wc2 = w_cdiv2[e]
        for c in range(n_cells):
            # Column-major flat index matching R sub2ind(SourceID, TargetID, nx, nx):
            # (TargetID - 1) * nx + SourceID  (0-based: gt_bin * nx + gs_bin)
            bin_idx = exp_bin[gt, c] * nx + exp_bin[gs, c]
            dv = div_signed[e, bin_idx]
            rs_out[gs, c] += dv * ws
            rs_out[gt, c] += dv * wt
            crs_out[gs, c] += cdiv1_signed[e, bin_idx] * wc1
            crs_out[gt, c] += cdiv2_signed[e, bin_idx] * wc2


def _signed_norm_jsd(
    p_a: np.ndarray,
    p_b: np.ndarray,
    div_weight: np.ndarray,
    rb: bool,
    nx: int,
) -> np.ndarray:
    if rb:
        mat = jsd_batch_robust_matrix(p_a, p_b, nx=nx) * div_weight[None, :]
    else:
        mat = jsd_batch_raw_matrix(p_a, p_b) * div_weight[None, :]
    mat = np.abs(mat)
    rs = mat.sum(axis=1, keepdims=True)
    mat = np.divide(mat, rs, out=np.zeros_like(mat), where=rs > 0.0)
    mat = np.where(p_a < p_b, -mat, mat)
    return mat


def sc_contribution_v5(
    scdns_obj,
    nx: Optional[int] = None,
    top_gene: Optional[int] = 100,
    sig_gene: Optional[Sequence[str]] = None,
    rb: bool = False,
    model: str = "Plus",
    batch_size: int = 5000,
) -> pd.DataFrame:
    """Compute single-cell perturbation contributions (matches R `scContribution_v5`)."""
    zscores = scdns_obj.zscore
    if zscores is None or len(zscores) == 0:
        raise RuntimeError("`zscore` is empty. Run `scdns_3_gene_zscore` before Step 4.")

    if sig_gene is None:
        n_top = 100 if top_gene is None else int(top_gene)
        order = np.argsort(-zscores["Zscores.ZsPlus"].to_numpy(dtype=np.float64))
        sig_genes = zscores["Gene"].to_numpy(dtype=str)[order[: min(n_top, len(order))]].tolist()
    else:
        sig_genes = [str(g) for g in sig_gene]

    net = scdns_obj.network.copy().reset_index(drop=True)
    net["id"] = np.arange(len(net), dtype=np.int64)
    n_cells = len(scdns_obj.cell_names)

    if nx is None:
        nx = int(round(np.sqrt(scdns_obj.jdensity_a.shape[1])))

    # Map edge weights from gene Z-scores
    zs_indexed = zscores.set_index("Gene")
    raw_div_map = zs_indexed["RawScore.Div"]
    raw_cdiv_map = zs_indexed["RawScore.cDiv"]
    p_div_map = -np.log10(np.maximum(zs_indexed["Pvalues.Div"].to_numpy(dtype=np.float64), 1e-300))
    p_cdiv_map = -np.log10(np.maximum(zs_indexed["Pvalues.cDiv"].to_numpy(dtype=np.float64), 1e-300))
    p_div_s = pd.Series(p_div_map, index=zs_indexed.index)
    p_cdiv_s = pd.Series(p_cdiv_map, index=zs_indexed.index)

    src_col = net.iloc[:, 0].astype(str)
    tgt_col = net.iloc[:, 1].astype(str)

    div_sum_src = np.maximum(raw_div_map.reindex(src_col).to_numpy(dtype=np.float64), 1e-300)
    div_sum_tgt = np.maximum(raw_div_map.reindex(tgt_col).to_numpy(dtype=np.float64), 1e-300)
    div_chi_lr = net["Div.chiSquare.LR"].to_numpy(dtype=np.float64)
    w_div_src = p_div_s.reindex(src_col).to_numpy(dtype=np.float64) * (div_chi_lr / div_sum_src)
    w_div_tgt = p_div_s.reindex(tgt_col).to_numpy(dtype=np.float64) * (div_chi_lr / div_sum_tgt)

    cdiv_sum_src = np.maximum(raw_cdiv_map.reindex(src_col).to_numpy(dtype=np.float64), 1e-300)
    cdiv_sum_tgt = np.maximum(raw_cdiv_map.reindex(tgt_col).to_numpy(dtype=np.float64), 1e-300)
    w_cdiv1 = p_cdiv_s.reindex(src_col).to_numpy(dtype=np.float64) * (
        net["cDiv_D1.chiSquare.LR"].to_numpy(dtype=np.float64) / cdiv_sum_src
    )
    w_cdiv2 = p_cdiv_s.reindex(tgt_col).to_numpy(dtype=np.float64) * (
        net["cDiv_D2.chiSquare.LR"].to_numpy(dtype=np.float64) / cdiv_sum_tgt
    )

    sig_set = set(sig_genes)
    sub_mask = src_col.isin(sig_set) | tgt_col.isin(sig_set)
    sub_idx = np.where(sub_mask.to_numpy())[0]
    if len(sub_idx) == 0:
        return pd.DataFrame(0.0, index=sig_genes, columns=scdns_obj.cell_names)

    sub_src = src_col.iloc[sub_idx].to_numpy()
    sub_tgt = tgt_col.iloc[sub_idx].to_numpy()
    sub_genes = np.sort(np.unique(np.concatenate([sub_src, sub_tgt])))
    sub_g2i = {g: i for i, g in enumerate(sub_genes)}

    # Discretize expression of sub_genes to 0..(nx-1) (matching R round((x-min)/(max-min)*(nx-1)+1) - 1)
    all_g2i = {str(g): i for i, g in enumerate(scdns_obj.gene_names)}
    orig_rows = np.array([all_g2i[g] for g in sub_genes], dtype=np.int64)
    exp_sub = scdns_obj.data[orig_rows]
    if sparse.issparse(exp_sub):
        exp_sub = exp_sub.toarray().astype(np.float64)
    else:
        exp_sub = np.asarray(exp_sub, dtype=np.float64)

    rmin = exp_sub.min(axis=1, keepdims=True)
    rmax = exp_sub.max(axis=1, keepdims=True)
    denom = np.where((rmax - rmin) > 0.0, rmax - rmin, 1.0)
    exp_bin = np.rint((exp_sub - rmin) / denom * (nx - 1)).astype(np.int32)
    exp_bin = np.clip(exp_bin, 0, nx - 1)

    rs_mat = np.zeros((len(sub_genes), n_cells), dtype=np.float64)
    crs_mat = np.zeros((len(sub_genes), n_cells), dtype=np.float64)
    div_weight = np.asarray(scdns_obj.div_parameters["div_weight"], dtype=np.float64).ravel()

    n_sub_edges = len(sub_idx)
    for start in range(0, n_sub_edges, batch_size):
        end = min(start + batch_size, n_sub_edges)
        b_orig = sub_idx[start:end]
        ds_a, cds1_a, cds2_a = compute_conditional_density(scdns_obj.jdensity_a[b_orig], nx=nx)
        ds_b, cds1_b, cds2_b = compute_conditional_density(scdns_obj.jdensity_b[b_orig], nx=nx)

        div_s = _signed_norm_jsd(ds_a, ds_b, div_weight, rb=rb, nx=nx)
        cdiv1_s = _signed_norm_jsd(cds1_a, cds1_b, div_weight, rb=rb, nx=nx)
        cdiv2_s = _signed_norm_jsd(cds2_a, cds2_b, div_weight, rb=rb, nx=nx)

        b_src_g = np.array([sub_g2i[g] for g in sub_src[start:end]], dtype=np.int32)
        b_tgt_g = np.array([sub_g2i[g] for g in sub_tgt[start:end]], dtype=np.int32)

        _accumulate_sc_contribution(
            exp_bin,
            b_src_g,
            b_tgt_g,
            div_s,
            cdiv1_s,
            cdiv2_s,
            w_div_src[b_orig],
            w_div_tgt[b_orig],
            w_cdiv1[b_orig],
            w_cdiv2[b_orig],
            nx,
            rs_mat,
            crs_mat,
        )

    if model == "cDiv":
        res_mat = crs_mat
    elif model == "Div":
        res_mat = rs_mat
    else:
        res_mat = rs_mat + crs_mat

    df_all = pd.DataFrame(res_mat, index=sub_genes, columns=scdns_obj.cell_names)
    valid_sig = [g for g in sig_genes if g in df_all.index]
    return df_all.loc[valid_sig]


def scdns_4_sc_contribution(
    scdns_obj,
    top_gene: Optional[int] = None,
    pval_col: str = "p_comb",
    sig_gene: Optional[Sequence[str]] = None,
    q_th: float = 0.01,
    model: str = "Plus",
    batch_size: int = 5000,
):
    """Step 4: Compute single-cell perturbation contribution matrix (`sc_zscore`).

    Equivalent to R `scDNS_4_scContribution`.
    """
    if top_gene is None and sig_gene is None:
        zscores = scdns_obj.zscore
        p_adj = _bh_adjust(zscores[pval_col].to_numpy(dtype=np.float64))
        sig_list = zscores["Gene"].to_numpy(dtype=str)[p_adj < q_th].tolist()
        if len(sig_list) == 0:
            if scdns_obj.div_parameters.get("verbose", True):
                print("[pyscdns] No significant genes at q_th; falling back to top 100 genes.")
            sig_gene = None
            top_gene = 100
        else:
            if scdns_obj.div_parameters.get("verbose", True):
                print(f"[pyscdns] Computing single-cell contribution for {len(sig_list)} significant genes.")
            sig_gene = sig_list

    nx = int(round(np.sqrt(scdns_obj.jdensity_a.shape[1])))
    sc_res = sc_contribution_v5(
        scdns_obj,
        nx=nx,
        top_gene=top_gene,
        sig_gene=sig_gene,
        rb=bool(scdns_obj.div_parameters.get("rb_jsd", False)),
        model=model,
        batch_size=batch_size,
    )
    scdns_obj.sc_zscore = sc_res
    return scdns_obj
