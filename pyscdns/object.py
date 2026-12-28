"""Core ScDNSObject container and constructors (matrix / AnnData)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import sparse

from .density_cpu import default_div_weight
from .magic import magic_impute_by_group
from .preprocess import (
    cal_gene_inf_amount,
    get_double_dropout,
    load_scdns_bionet,
    normalize_data,
)


@dataclass
class ScDNSObject:
    """Python equivalent of R `scDNS` S4 object."""

    counts: Union[np.ndarray, sparse.spmatrix]
    data: Union[np.ndarray, sparse.spmatrix]
    gene_names: np.ndarray
    cell_names: np.ndarray
    network: pd.DataFrame
    group_label: np.ndarray
    gene_variability: pd.Series
    div_parameters: Dict[str, Any] = field(default_factory=dict)
    nea_parameters: Dict[str, Any] = field(default_factory=dict)
    nea_model: Dict[str, Any] = field(default_factory=dict)
    jdensity_a: Optional[np.ndarray] = None
    jdensity_b: Optional[np.ndarray] = None
    uni_case: List[str] = field(default_factory=list)
    zscore: Optional[pd.DataFrame] = None
    sc_zscore: Optional[pd.DataFrame] = None
    other: Dict[str, Any] = field(default_factory=dict)


def create_scdns_object(
    counts: Union[np.ndarray, sparse.spmatrix, pd.DataFrame],
    data: Optional[Union[np.ndarray, sparse.spmatrix, pd.DataFrame]] = None,
    gene_names: Optional[Sequence[str]] = None,
    cell_names: Optional[Sequence[str]] = None,
    network: Optional[pd.DataFrame] = None,
    group_label: Optional[Sequence[str]] = None,
    k: int = 10,
    n_grid: int = 60,
    noise_remove: bool = True,
    coarse_grain: bool = True,
    n_coarse: int = 20,
    ds_method: str = "knn",
    divergence: str = "jsd",
    noise_sd: float = 0.01,
    h: float = 1.0,
    rb_jsd: bool = False,
    div_weight: Optional[np.ndarray] = None,
    exclude_zero: bool = False,
    n_drop_gene: int = 3000,
    n_rand_net: int = 20000,
    sd_bias: float = 1.1,
    device: str = "cpu",
    gpu_dtype: str = "float32",
    seed: Optional[int] = 42,
    do_magic: bool = False,
    magic_kwargs: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> ScDNSObject:
    """Create a `ScDNSObject` (equivalent to R `CreatScDNSobject`).

    Parameters
    ----------
    counts : (n_genes, n_cells) raw count matrix or DataFrame (rows=genes, cols=cells).
    data : optional (n_genes, n_cells) normalized/imputed expression matrix (e.g., MAGIC).
           If None, computed via Seurat-equivalent LogNormalize (and optionally per-group MAGIC
           when `do_magic=True`).
    gene_names : sequence of gene symbols (inferred from DataFrame index if omitted).
    cell_names : sequence of cell barcodes (inferred from DataFrame columns if omitted).
    network : DataFrame with first two columns as source/target gene symbols.
              If None, loads built-in `scDNSBioNet`.
    group_label : length `n_cells` sequence of two condition labels.
    device : 'cpu' (Numba parallel), 'cuda' (PyTorch GPU), or 'auto'.
    seed : unified random seed for full reproducibility across all steps.
    do_magic : if True and `data` is None, run per-group MAGIC diffusion imputation
               (`magic_impute_by_group`) on LogNormalized counts.
    magic_kwargs : optional keyword arguments forwarded to `magic_impute_by_group`.
    """
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = counts.index.astype(str).tolist()
        if cell_names is None:
            cell_names = counts.columns.astype(str).tolist()
        counts_mat = counts.to_numpy(dtype=np.float64)
    else:
        counts_mat = counts
        if gene_names is None:
            gene_names = [f"G{i}" for i in range(counts_mat.shape[0])]
        if cell_names is None:
            cell_names = [f"C{i}" for i in range(counts_mat.shape[1])]

    gene_arr = np.asarray(list(map(str, gene_names)), dtype=object)
    cell_arr = np.asarray(list(map(str, cell_names)), dtype=object)

    if group_label is None:
        raise ValueError("`group_label` must be provided.")
    group_arr = np.asarray(group_label, dtype=str)
    if len(group_arr) != counts_mat.shape[1]:
        raise ValueError(
            f"Length of group_label ({len(group_arr)}) != n_cells ({counts_mat.shape[1]})."
        )

    norm_for_var = normalize_data(counts_mat)
    if data is None:
        if do_magic:
            mkw = dict(magic_kwargs or {})
            mkw.setdefault("seed", seed)
            mkw.setdefault("verbose", verbose)
            data_mat = magic_impute_by_group(norm_for_var, group_arr, **mkw)
        else:
            data_mat = norm_for_var
    elif isinstance(data, pd.DataFrame):
        data_mat = data.to_numpy(dtype=np.float64)
    else:
        data_mat = data

    if network is None:
        if verbose:
            print("[pyscdns] No network provided; loading built-in scDNSBioNet.")
        network = load_scdns_bionet()

    nx = n_coarse if coarse_grain else n_grid
    if div_weight is None:
        div_weight = default_div_weight(nx)

    net_dd = get_double_dropout(network, counts_mat, gene_arr, verbose=False)
    gene_var = cal_gene_inf_amount(norm_for_var, gene_arr, probs=0.99, rescale=False)

    div_params = {
        "k": k,
        "n_grid": n_grid,
        "noise_remove": noise_remove,
        "coarse_grain": coarse_grain,
        "n_coarse": n_coarse,
        "ds_method": ds_method,
        "divergence": divergence,
        "h": h,
        "noise_sd": noise_sd,
        "div_weight": div_weight,
        "rb_jsd": rb_jsd,
        "exclude_zero": exclude_zero,
        "device": device,
        "gpu_dtype": gpu_dtype,
        "seed": seed,
        "verbose": verbose,
    }
    nea_params = {
        "do_impute": False,
        "n_drop_gene": n_drop_gene,
        "n_rand_net": n_rand_net,
        "sd_bias": sd_bias,
        "seed": seed,
    }

    return ScDNSObject(
        counts=counts_mat,
        data=data_mat,
        gene_names=gene_arr,
        cell_names=cell_arr,
        network=net_dd,
        group_label=group_arr,
        gene_variability=gene_var,
        div_parameters=div_params,
        nea_parameters=nea_params,
        uni_case=np.sort(np.unique(group_arr)).tolist(),
    )


def anndata_to_scdns(
    adata: Any,
    group_by: str,
    counts_layer: Optional[str] = None,
    imputed_layer: Optional[str] = None,
    **kwargs: Any,
) -> ScDNSObject:
    """Construct a `ScDNSObject` directly from a Scanpy `AnnData` object (cells x genes)."""
    if group_by not in adata.obs.columns:
        raise KeyError(f"Column '{group_by}' not found in adata.obs.")
    gene_names = adata.var_names.astype(str).tolist()
    cell_names = adata.obs_names.astype(str).tolist()
    group_label = adata.obs[group_by].astype(str).to_numpy()

    counts_src = adata.layers[counts_layer] if counts_layer is not None else adata.X
    counts_gc = counts_src.T.tocsc() if sparse.issparse(counts_src) else np.asarray(counts_src).T

    if imputed_layer is not None:
        data_src = adata.layers[imputed_layer]
        data_gc = data_src.T.toarray() if sparse.issparse(data_src) else np.asarray(data_src).T
    else:
        data_gc = None

    return create_scdns_object(
        counts=counts_gc,
        data=data_gc,
        gene_names=gene_names,
        cell_names=cell_names,
        group_label=group_label,
        **kwargs,
    )
