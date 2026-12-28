"""Step 3: Gene perturbation Z-score calculation and Stouffer combination.

Implements Python equivalents of:
- `getZscore_v2`
- `combine_stouffer`
- `scDNS_3_GeneZscore_v2`
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .nea import add_net_rscore3


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment matching R `p.adjust(..., method='BH')`."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked_p = p[order]
    adj = ranked_p * n / np.arange(1, n + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = adj
    return out


def _rank_random_ties(x: np.ndarray, rng: np.random.Generator, descending: bool = False) -> np.ndarray:
    """1-based ranking with random tie-breaking (matching R `rank(x, ties.method='random')`)."""
    arr = -np.asarray(x, dtype=np.float64) if descending else np.asarray(x, dtype=np.float64)
    order = np.lexsort((rng.random(len(arr)), arr))
    ranks = np.empty(len(arr), dtype=np.float64)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=np.float64)
    return ranks


def get_zscore_v2(
    edge_score: pd.DataFrame,
    nea_model: Dict,
    gene_likelihood: pd.Series,
    seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-gene Div, cDiv, and ZsPlus Z-scores for one NEA null model."""
    rng = np.random.default_rng(seed)
    net = add_net_rscore3(
        edge_score,
        nea_model["ad.dropModel"]["AdModelList_1"],
        nea_model["ad.dropModel"]["AdModelList_2"],
    )

    src = net.iloc[:, 0].astype(str).to_numpy()
    tgt = net.iloc[:, 1].astype(str).to_numpy()
    lr = np.minimum(
        gene_likelihood.reindex(src).to_numpy(dtype=np.float64),
        gene_likelihood.reindex(tgt).to_numpy(dtype=np.float64),
    )

    net["Div.chiSquare.LR"] = net["Div.chiSquare"].to_numpy(dtype=np.float64) * lr
    net["cDiv_D1.chiSquare.LR"] = net["cDiv_D1.chiSquare"].to_numpy(dtype=np.float64) * lr
    net["cDiv_D2.chiSquare.LR"] = net["cDiv_D2.chiSquare"].to_numpy(dtype=np.float64) * lr

    all_nodes = np.concatenate([src, tgt])
    all_lr = np.concatenate([lr, lr])
    all_div = np.concatenate([net["Div.chiSquare.LR"].to_numpy(), net["Div.chiSquare.LR"].to_numpy()])
    all_cdiv = np.concatenate([net["cDiv_D1.chiSquare.LR"].to_numpy(), net["cDiv_D2.chiSquare.LR"].to_numpy()])

    genes_sorted, inv = np.unique(all_nodes, return_inverse=True)
    n_genes = len(genes_sorted)
    degree = np.bincount(inv, minlength=n_genes).astype(np.float64)
    raw_div = np.bincount(inv, weights=all_div, minlength=n_genes)
    raw_cdiv = np.bincount(inv, weights=all_cdiv, minlength=n_genes)

    # GeneDegree = sum(lr / max(lr)) per gene
    max_lr = np.full(n_genes, -np.inf, dtype=np.float64)
    np.maximum.at(max_lr, inv, all_lr)
    safe_max_lr = np.where(max_lr > 0.0, max_lr, 1.0)
    degree_lr = np.bincount(inv, weights=all_lr / safe_max_lr[inv], minlength=n_genes)

    z_div, p_div = nea_model["ZscoreFit.Div"].cal_zscore_pvalue(raw_div, degree_lr)
    z_cdiv, p_cdiv = nea_model["ZscoreFit.cDiv"].cal_zscore_pvalue(raw_cdiv, degree_lr)
    z_plus = z_div + z_cdiv
    p_plus = nea_model["ZscoreFit.ZsPlus"].cal_pvalue(z_plus)

    rank_div = _rank_random_ties(z_div, rng, descending=True)
    rank_cdiv = _rank_random_ties(z_cdiv, rng, descending=True)
    rank_plus = _rank_random_ties(z_plus, rng, descending=True)

    acc_div = np.round((1.0 - (rank_div - 1.0) / n_genes) * 100.0, 2)
    acc_cdiv = np.round((1.0 - (rank_cdiv - 1.0) / n_genes) * 100.0, 2)
    acc_plus = np.round((1.0 - (rank_plus - 1.0) / n_genes) * 100.0, 2)

    zscores = pd.DataFrame(
        {
            "Gene": genes_sorted,
            "degree": degree,
            "RawScore.Div": raw_div,
            "RawScore.cDiv": raw_cdiv,
            "degree.LR": degree_lr,
            "Zscores.Div": z_div,
            "Pvalues.Div": p_div,
            "Zscores.cDiv": z_cdiv,
            "Pvalues.cDiv": p_cdiv,
            "Zscores.ZsPlus": z_plus,
            "Pvalues.ZsPlus": p_plus,
            "Rank.Div": rank_div,
            "Rank.cDiv": rank_cdiv,
            "Rank.ZsPlus": rank_plus,
            "Acc.Div": acc_div,
            "Acc.cDiv": acc_cdiv,
            "Acc.ZsPlus": acc_plus,
        },
        index=genes_sorted,
    )
    return zscores, net


def combine_stouffer(
    df: pd.DataFrame,
    center_cut: Tuple[float, float] = (0.3, 0.7),
    corr_adjust: bool = False,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Combine Z-scores across the three null models via Stouffer's method (matches R `combine_stouffer`)."""
    rng = np.random.default_rng(seed)
    mat = df.to_numpy(dtype=np.float64)
    z_norm = np.empty_like(mat)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        q_lo, q_hi = np.quantile(col, center_cut)
        center = col[(col > q_lo) & (col < q_hi)]
        if len(center) < 2:
            center = col
        mx = float(np.mean(center))
        sdx = float(np.std(center, ddof=1))
        if sdx <= 1e-12:
            sdx = 1.0
        z_norm[:, j] = (col - mx) / sdx

    if corr_adjust and mat.shape[0] > 2:
        z_std = (z_norm - z_norm.mean(axis=0)) / np.maximum(z_norm.std(axis=0, ddof=1), 1e-12)
        sigma = np.cov(z_std, rowvar=False)
    else:
        sigma = np.eye(mat.shape[1], dtype=np.float64)

    w = np.ones(mat.shape[1], dtype=np.float64)
    den = float(np.sqrt(w @ sigma @ w))
    combined_z = (z_norm @ w) / den
    p_comb = norm.sf(combined_z)
    zero_mask = p_comb == 0.0
    if np.any(zero_mask):
        p_comb[zero_mask] = norm.pdf(combined_z[zero_mask])
    p_adj = _bh_adjust(p_comb)
    acc = _rank_random_ties(combined_z, rng, descending=False) / len(combined_z)

    out = df.copy()
    out["combined_z"] = combined_z
    out["p_comb"] = p_comb
    out["p_adj"] = p_adj
    out["acc"] = acc * 100.0
    out["Acc"] = acc
    return out


def scdns_3_gene_zscore(
    scdns_obj,
    corr_adjust: bool = False,
    seed: Optional[int] = None,
):
    """Step 3: Compute per-gene perturbation Z-scores across all 3 NEA null models and combine.

    Equivalent to R `scDNS_3_GeneZscore_v2`.
    """
    if seed is None:
        seed = scdns_obj.nea_parameters.get("seed", 42)
    ss = np.random.SeedSequence(seed)
    c_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(4)]

    nea = scdns_obj.nea_model
    zs_rand, net_rand = get_zscore_v2(scdns_obj.network, nea["randNet"], scdns_obj.gene_variability, seed=c_seeds[0])
    zs_shuf, net_shuf = get_zscore_v2(scdns_obj.network, nea["shuffleLabel"], scdns_obj.gene_variability, seed=c_seeds[1])
    zs_dist, net_dist = get_zscore_v2(scdns_obj.network, nea["RandDistrubution"], scdns_obj.gene_variability, seed=c_seeds[2])

    zs_data = pd.DataFrame(
        {
            "randNet": zs_rand["Zscores.ZsPlus"].to_numpy(),
            "shuffleLabel": zs_shuf["Zscores.ZsPlus"].to_numpy(),
            "RandDistrubution": zs_dist["Zscores.ZsPlus"].to_numpy(),
        },
        index=zs_rand["Gene"].to_numpy(),
    )
    p_combine = combine_stouffer(zs_data, corr_adjust=corr_adjust, seed=c_seeds[3])

    zscore_res = zs_dist.copy()
    for col in p_combine.columns:
        zscore_res[col] = p_combine[col].to_numpy()

    scdns_obj.nea_model["ZscoreList"] = {
        "randNet": {"Zscores": zs_rand, "Network": net_rand},
        "shuffleLabel": {"Zscores": zs_shuf, "Network": net_shuf},
        "RandDistrubution": {"Zscores": zs_dist, "Network": net_dist},
        "p_combine": p_combine,
    }
    scdns_obj.zscore = zscore_res
    scdns_obj.network = net_dist
    return scdns_obj
