"""Preprocessing, reference network loading, double-dropout, and gene variability."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_scdns_bionet(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load the built-in scDNSBioNet reference PPI network (Symbol.1, Symbol.2, combined_score)."""
    target = Path(path) if path is not None else DATA_DIR / "scDNSBioNet.tsv.gz"
    if not target.exists():
        raise FileNotFoundError(
            f"Built-in scDNSBioNet file not found at {target}. "
            "Please pass an explicit `network` DataFrame or install package data."
        )
    return pd.read_csv(target, sep="\t", low_memory=False)


def normalize_data(counts: Union[np.ndarray, sparse.spmatrix], scale_factor: float = 1e4) -> np.ndarray:
    """Seurat-equivalent LogNormalize on a (n_genes, n_cells) count matrix."""
    if sparse.issparse(counts):
        counts_csc = counts.tocsc().astype(np.float64)
        col_sums = np.asarray(counts_csc.sum(axis=0)).ravel()
        inv_sums = np.where(col_sums > 0, scale_factor / col_sums, 0.0)
        normed = counts_csc @ sparse.diags(inv_sums)
        normed.data = np.log1p(normed.data)
        return normed.toarray()
    arr = np.asarray(counts, dtype=np.float64)
    col_sums = arr.sum(axis=0, keepdims=True)
    safe_sums = np.where(col_sums > 0, col_sums, 1.0)
    return np.log1p(arr / safe_sums * scale_factor)


def rm_not_expressed_genes(
    counts: Union[np.ndarray, sparse.spmatrix],
    gene_names: Sequence[str],
    min_cells: int = 3,
) -> Tuple[Union[np.ndarray, sparse.spmatrix], np.ndarray, np.ndarray]:
    """Filter out genes expressed in fewer than `min_cells` cells.

    Returns (filtered_counts, filtered_gene_names, keep_mask).
    """
    if sparse.issparse(counts):
        nnz_per_gene = np.asarray((counts != 0).sum(axis=1)).ravel()
    else:
        nnz_per_gene = np.count_nonzero(counts, axis=1)
    keep = nnz_per_gene >= min_cells
    genes_arr = np.asarray(gene_names, dtype=object)
    return counts[keep], genes_arr[keep], keep


def detect_duplicate_edges(network: pd.DataFrame, ignore_direction: bool = True) -> pd.DataFrame:
    """Remove duplicate edges from a network DataFrame (preserving first occurrence)."""
    src = network.iloc[:, 0].astype(str).to_numpy()
    tgt = network.iloc[:, 1].astype(str).to_numpy()
    if ignore_direction:
        e1 = np.minimum(src, tgt)
        e2 = np.maximum(src, tgt)
        keys = pd.MultiIndex.from_arrays([e1, e2])
    else:
        keys = pd.MultiIndex.from_arrays([src, tgt])
    keep = ~keys.duplicated(keep="first")
    return network.loc[keep].reset_index(drop=True)


def pre_filter_net(
    network: pd.DataFrame,
    gene_names: Sequence[str],
    verbose: bool = False,
) -> pd.DataFrame:
    """Filter network to genes present in `gene_names`, drop undirected duplicates and self-loops."""
    gene_set = set(map(str, gene_names))
    n0 = len(network)
    src = network.iloc[:, 0].astype(str)
    tgt = network.iloc[:, 1].astype(str)
    mask = src.isin(gene_set) & tgt.isin(gene_set)
    net = network.loc[mask].copy()
    if verbose and n0 > 0:
        print(f"Step1 remain edges fraction: {len(net) / n0:.4f}")
    net = detect_duplicate_edges(net, ignore_direction=True)
    if verbose and n0 > 0:
        print(f"Step2 remain non-duplicated edges fraction: {len(net) / n0:.4f}")
    net = net.loc[net.iloc[:, 0].astype(str) != net.iloc[:, 1].astype(str)].reset_index(drop=True)
    if verbose and n0 > 0:
        print(f"Step3 remain non-self edges fraction: {len(net) / n0:.4f}")
    return net


def get_double_dropout(
    network: pd.DataFrame,
    counts: Union[np.ndarray, sparse.spmatrix],
    gene_names: Sequence[str],
    verbose: bool = False,
) -> pd.DataFrame:
    """Filter network and compute co-expression cell counts (`npoint`, `npoint_log`, `npoint_ds`).

    Equivalent to R `getDoubleDropout`, optimized with direct edge-wise dot products
    so we never materialize an O(G^2) dense dropout matrix.
    """
    net = pre_filter_net(network, gene_names, verbose=verbose)
    if len(net) == 0:
        net["npoint"] = np.array([], dtype=np.int64)
        net["npoint_log"] = np.array([], dtype=np.float64)
        net["npoint_ds"] = np.array([], dtype=np.float64)
        return net

    gene_to_idx = {str(g): i for i, g in enumerate(gene_names)}
    src_idx = np.array([gene_to_idx[str(g)] for g in net.iloc[:, 0]], dtype=np.int64)
    tgt_idx = np.array([gene_to_idx[str(g)] for g in net.iloc[:, 1]], dtype=np.int64)

    # Unique genes involved in network
    uniq_idx, inv = np.unique(np.concatenate([src_idx, tgt_idx]), return_inverse=True)
    n_edges = len(src_idx)
    u_src = inv[:n_edges]
    u_tgt = inv[n_edges:]

    sub_counts = counts[uniq_idx]
    if sparse.issparse(sub_counts):
        bin_csr = (sub_counts != 0).astype(np.float32).tocsr()
        # Compute only needed edge inner products in chunks to keep memory bounded
        npoint = np.empty(n_edges, dtype=np.int64)
        chunk = 50000
        for start in range(0, n_edges, chunk):
            end = min(start + chunk, n_edges)
            a = bin_csr[u_src[start:end]]
            b = bin_csr[u_tgt[start:end]]
            npoint[start:end] = np.asarray(a.multiply(b).sum(axis=1)).ravel().astype(np.int64)
    else:
        bin_mat = (np.asarray(sub_counts) != 0).astype(np.int32)
        npoint = np.empty(n_edges, dtype=np.int64)
        chunk = 50000
        for start in range(0, n_edges, chunk):
            end = min(start + chunk, n_edges)
            npoint[start:end] = np.einsum("ij,ij->i", bin_mat[u_src[start:end]], bin_mat[u_tgt[start:end]])

    net["npoint"] = npoint
    net["npoint_log"] = np.log10(npoint + 1.0)
    net["npoint_ds"] = np.round(net["npoint_log"], 1)
    return net


def _normalmix_em_2d(x: np.ndarray, max_iter: int = 1000, tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 2-component 1D Gaussian Mixture EM matching mixtools::normalmixEM initialization."""
    x = np.asarray(x, dtype=np.float64)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    step = (x_max - x_min) / 3.0
    mu = np.array([x_min + step, x_min + 2.0 * step], dtype=np.float64)
    sd_init = float(np.std(x, ddof=1)) / 3.0
    if sd_init <= 1e-12:
        sd_init = 1e-3
    sigma = np.array([sd_init, sd_init], dtype=np.float64)
    lam = np.array([0.5, 0.5], dtype=np.float64)

    prev_ll = -np.inf
    for _ in range(max_iter):
        # E-step
        p0 = lam[0] * norm.pdf(x, loc=mu[0], scale=sigma[0])
        p1 = lam[1] * norm.pdf(x, loc=mu[1], scale=sigma[1])
        denom = np.maximum(p0 + p1, 1e-300)
        ll = float(np.sum(np.log(denom)))
        r0 = p0 / denom
        r1 = p1 / denom

        # M-step
        n0 = max(float(np.sum(r0)), 1e-12)
        n1 = max(float(np.sum(r1)), 1e-12)
        lam[0] = n0 / len(x)
        lam[1] = n1 / len(x)
        mu[0] = float(np.sum(r0 * x) / n0)
        mu[1] = float(np.sum(r1 * x) / n1)
        sigma[0] = max(float(np.sqrt(np.sum(r0 * (x - mu[0]) ** 2) / n0)), 1e-6)
        sigma[1] = max(float(np.sqrt(np.sum(r1 * (x - mu[1]) ** 2) / n1)), 1e-6)

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Ensure component 0 has the smaller mean (matches mixtools ordering)
    if mu[0] > mu[1]:
        mu = mu[::-1]
        sigma = sigma[::-1]
        lam = lam[::-1]
    return lam, mu, sigma


def cal_gene_inf_amount(
    exp_mat: Union[np.ndarray, sparse.spmatrix],
    gene_names: Sequence[str],
    probs: float = 0.99,
    rescale: bool = False,
) -> pd.Series:
    """Compute per-gene expression variability likelihood (equivalent to R `CalGeneInfAmount`)."""
    if sparse.issparse(exp_mat):
        mat = exp_mat.toarray().astype(np.float64, copy=True)
    else:
        mat = np.asarray(exp_mat, dtype=np.float64).copy()

    if rescale:
        nz = np.where(mat != 0, mat, np.nan)
        maxr = np.nanquantile(nz, probs, axis=1)
        maxr = np.where((maxr == 0) | np.isnan(maxr), np.inf, maxr)
        mat = np.clip(mat / maxr[:, None], 0.0, 1.0)
        mat = np.nan_to_num(mat, nan=0.0)

    exp_pt = np.count_nonzero(mat, axis=1) / float(mat.shape[1])
    if np.mean(exp_pt < 0.05) < 0.1:
        likelihood = 1.0 / (1.0 + np.exp(-50.0 * (exp_pt - 0.05)))
    else:
        sdx = np.std(mat, axis=1, ddof=1)
        safe_sdx = np.where(sdx > 0, sdx, np.min(sdx[sdx > 0]) * 0.1 if np.any(sdx > 0) else 1e-8)
        log_sd = np.log10(safe_sdx)
        _, mu, sigma = _normalmix_em_2d(log_sd)
        d1 = norm.sf(log_sd, loc=mu[0], scale=sigma[0])
        d2 = norm.cdf(log_sd, loc=mu[1], scale=sigma[1])
        denom = np.maximum(d1 + d2, 1e-300)
        likelihood = d2 / denom

    return pd.Series(likelihood, index=list(map(str, gene_names)), name="GeneVariability")
