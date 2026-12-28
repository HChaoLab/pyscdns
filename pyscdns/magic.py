"""Built-in and optional `magic-impute` per-group MAGIC diffusion imputation.

Equivalent to R `Magic4MultipleData(sob, split.by = group_col)`: imputes each
biological condition independently to prevent cross-condition information leakage.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.spatial import cKDTree


def _pca_embed(x_cg: np.ndarray, n_pca: int, seed: Optional[int] = 42) -> np.ndarray:
    """Fast centered PCA embedding of (n_cells, n_genes) -> (n_cells, k_eff)."""
    n_cells, n_genes = x_cg.shape
    k_eff = min(int(n_pca), n_cells - 1, n_genes - 1)
    if k_eff <= 0:
        return x_cg.copy()

    x_centered = x_cg - x_cg.mean(axis=0, keepdims=True)
    # For small matrices, full SVD is faster and exact; for large matrices, use deterministic svds
    if min(n_cells, n_genes) <= 250 or k_eff >= min(n_cells, n_genes) - 2:
        u, s, _ = np.linalg.svd(x_centered, full_matrices=False)
        return u[:, :k_eff] * s[:k_eff]

    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(n_cells, n_genes))
    u, s, _ = svds(x_centered, k=k_eff, v0=v0)
    # Sort singular values descending
    order = np.argsort(s)[::-1]
    return u[:, order] * s[order]


def _builtin_magic_single_group(
    x_cg: np.ndarray,
    knn: int = 5,
    knn_max: Optional[int] = None,
    decay: float = 1.0,
    t: int = 3,
    n_pca: int = 100,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Standard MAGIC Markov Affinity Diffusion (van Dijk et al., Cell 2018) in pure NumPy/SciPy.

    Parameters
    ----------
    x_cg : (n_cells, n_genes) float64 normalized expression matrix (e.g., LogNormalized).
    knn : adaptive local kernel bandwidth neighbor index (default 5).
    knn_max : maximum neighbors retained per cell (default `3 * knn`).
    decay : Gaussian kernel decay exponent (default 1.0).
    t : number of Markov diffusion steps (default 3).
    n_pca : number of principal components used to build the cell-cell graph (default 100).
    """
    n_cells, _ = x_cg.shape
    if n_cells <= 3:
        return x_cg.copy()

    k_bw = min(int(knn), n_cells - 1)
    k_max = min(int(knn_max) if knn_max is not None else 3 * k_bw, n_cells - 1)
    k_max = max(k_max, k_bw)

    emb = _pca_embed(x_cg, n_pca=n_pca, seed=seed)
    tree = cKDTree(emb)
    # Query k_max + 1 neighbors (first is self with distance 0)
    dists, indices = tree.query(emb, k=k_max + 1, workers=-1)

    # Adaptive local bandwidth sigma_i = distance to k_bw-th neighbor (excluding self)
    sigma = dists[:, k_bw]
    pos_sig = sigma[sigma > 0.0]
    fallback_sig = float(np.median(pos_sig)) if len(pos_sig) > 0 else 1.0
    sigma = np.where(sigma > 1e-12, sigma, fallback_sig)

    scaled = dists / sigma[:, None]
    weights = np.exp(-np.power(scaled, float(decay)))

    rows = np.repeat(np.arange(n_cells, dtype=np.int32), k_max + 1)
    cols = indices.ravel().astype(np.int32)
    w_mat = sparse.csr_matrix((weights.ravel(), (rows, cols)), shape=(n_cells, n_cells), dtype=np.float64)

    # Symmetrize affinity matrix and row-normalize to Markov transition matrix P
    aff = 0.5 * (w_mat + w_mat.T)
    row_sums = np.asarray(aff.sum(axis=1)).ravel()
    inv_sums = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0)
    p_mat = sparse.diags(inv_sums) @ aff

    # Diffuse X^(t) = P^t X
    out = x_cg.copy()
    for _ in range(int(t)):
        out = p_mat @ out

    np.maximum(out, 0.0, out=out)
    return out


def magic_impute(
    expr_gc: Union[np.ndarray, sparse.spmatrix],
    knn: int = 5,
    knn_max: Optional[int] = None,
    decay: float = 1.0,
    t: int = 3,
    n_pca: int = 100,
    backend: str = "builtin",
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Run MAGIC diffusion imputation on a single (n_genes, n_cells) expression matrix.

    Parameters
    ----------
    expr_gc : (n_genes, n_cells) normalized expression matrix.
    backend : 'builtin' (zero extra deps, NumPy/SciPy Markov diffusion) or
              'magic-impute' (uses external `magic` package if installed).
    """
    if sparse.issparse(expr_gc):
        x_cg = expr_gc.T.toarray().astype(np.float64)
    else:
        x_cg = np.asarray(expr_gc, dtype=np.float64).T

    b = backend.lower().strip()
    if b == "builtin":
        imp_cg = _builtin_magic_single_group(
            x_cg, knn=knn, knn_max=knn_max, decay=decay, t=t, n_pca=n_pca, seed=seed
        )
        return np.ascontiguousarray(imp_cg.T, dtype=np.float64)

    if b == "magic-impute":
        try:
            import magic as magic_pkg
        except ImportError as exc:
            raise ImportError(
                "backend='magic-impute' requires the `magic-impute` package "
                "(`pip install magic-impute`), or use the default `backend='builtin'`."
            ) from exc
        op = magic_pkg.MAGIC(
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            t=t,
            n_pca=min(n_pca, x_cg.shape[0] - 1, x_cg.shape[1] - 1),
            random_state=seed,
            verbose=False,
        )
        imp_cg = np.asarray(op.fit_transform(x_cg), dtype=np.float64)
        return np.ascontiguousarray(imp_cg.T, dtype=np.float64)

    raise ValueError(f"Unsupported MAGIC backend '{backend}'. Use 'builtin' or 'magic-impute'.")


def magic_impute_by_group(
    expr_gc: Union[np.ndarray, sparse.spmatrix],
    group_label: Sequence[str],
    knn: int = 5,
    knn_max: Optional[int] = None,
    decay: float = 1.0,
    t: int = 3,
    n_pca: int = 100,
    backend: str = "builtin",
    seed: Optional[int] = 42,
    verbose: bool = False,
) -> np.ndarray:
    """Impute each condition group independently with MAGIC (equivalent to R `Magic4MultipleData`).

    Parameters
    ----------
    expr_gc : (n_genes, n_cells) normalized expression matrix.
    group_label : length `n_cells` sequence of group/condition labels.
    """
    grp = np.asarray(group_label, dtype=str)
    n_genes, n_cells = expr_gc.shape
    if len(grp) != n_cells:
        raise ValueError(f"Length of group_label ({len(grp)}) != n_cells ({n_cells}).")

    uni_groups = np.sort(np.unique(grp))
    ss = np.random.SeedSequence(seed)
    child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(uni_groups))]

    out = np.empty((n_genes, n_cells), dtype=np.float64)
    for g_name, g_seed in zip(uni_groups, child_seeds):
        mask = grp == g_name
        if verbose:
            print(f"[pyscdns] Running MAGIC ({backend}) on group '{g_name}' ({int(mask.sum())} cells)...")
        sub = expr_gc[:, mask]
        out[:, mask] = magic_impute(
            sub,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            t=t,
            n_pca=n_pca,
            backend=backend,
            seed=g_seed,
        )
    return out
