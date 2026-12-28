"""Step 1: Network divergence calculation (scDNS_1_CalDivs / getKLD_cKLDnetwork)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse

from .density_cpu import (
    compute_conditional_density,
    compute_group_kde_density_cpu,
    compute_group_knn_density_cpu,
    default_div_weight,
    jsd_batch_raw_matrix,
    jsd_batch_robust_matrix,
    kld_batch_matrix,
    mi_from_density_2d,
    remove_noise_in_cds_two_ds,
)
from .density_gpu import (
    compute_group_kde_density_gpu,
    compute_group_knn_density_gpu,
    cuda_is_available,
)
from .preprocess import pre_filter_net


def resolve_device(device: str, n_cells: int = 0, n_edges: int = 0) -> str:
    """Resolve 'auto' | 'cpu' | 'cuda' into concrete backend ('cpu' or 'cuda')."""
    dev = device.lower().strip()
    if dev == "cpu":
        return "cpu"
    if dev.startswith("cuda"):
        if not cuda_is_available():
            raise RuntimeError("CUDA requested (`device='cuda'`) but PyTorch CUDA is unavailable.")
        return dev
    if dev == "auto":
        # GPU shines when cell count or total edge-cell work is large
        if cuda_is_available() and (n_cells >= 2000 or n_edges * n_cells >= 2_000_000):
            return "cuda"
        return "cpu"
    raise ValueError(f"Unsupported device '{device}'. Use 'cpu', 'cuda', or 'auto'.")


def get_kld_ckld_network(
    exp_data: Union[np.ndarray, sparse.spmatrix],
    gene_names: Sequence[str],
    network: pd.DataFrame,
    group_label: Sequence[str],
    k: int = 10,
    n_grid: int = 60,
    noise_remove: bool = True,
    coarse_grain: bool = True,
    n_coarse: int = 20,
    ds_method: str = "knn",
    divergence: str = "jsd",
    h: float = 1.0,
    noise_sd: float = 0.01,
    exclude_zero: bool = False,
    div_weight: Optional[np.ndarray] = None,
    return_cds: bool = False,
    rb_jsd: bool = False,
    device: str = "cpu",
    gpu_dtype: str = "float32",
    seed: Optional[int] = 42,
    verbose: bool = False,
) -> Dict[str, object]:
    """Compute 2D joint/conditional densities, MI/DREMI, and divergence across two conditions.

    Mathematically aligned with R `getKLD_cKLDnetwork` (v0.2.1 with N-normalized kNN density
    and reproducible seed control).
    """
    if group_label is None:
        raise ValueError("Parameter `group_label` is required.")
    group_arr = np.asarray(group_label, dtype=str)
    uni_case = np.sort(np.unique(group_arr))
    if len(uni_case) < 2:
        raise ValueError(f"Expected at least 2 groups in `group_label`, got {uni_case}.")
    ga_id = group_arr == uni_case[0]
    gb_id = group_arr == uni_case[1]
    n_a = int(np.sum(ga_id))
    n_b = int(np.sum(gb_id))

    if sparse.issparse(exp_data):
        mat = exp_data.toarray().astype(np.float64, copy=False)
    else:
        mat = np.asarray(exp_data, dtype=np.float64)
    genes = np.asarray(list(map(str, gene_names)), dtype=object)

    # Remove zero-variance genes
    gene_sds = np.std(mat, axis=1, ddof=1)
    valid_genes = (gene_sds > 0.0) & (~np.isnan(gene_sds))
    mat = mat[valid_genes]
    genes = genes[valid_genes]

    # Filter network to valid genes
    net = pre_filter_net(network, genes, verbose=False)
    if len(net) == 0:
        raise ValueError("No valid edges remain after filtering network against expression genes.")

    # Keep only genes present in network
    net_genes = set(net.iloc[:, 0].astype(str)).union(set(net.iloc[:, 1].astype(str)))
    keep_net_mask = np.array([g in net_genes for g in genes], dtype=bool)
    mat = mat[keep_net_mask]
    genes = genes[keep_net_mask]

    # Add reproducible Gaussian jitter and map to [1, n_grid] -> sign * sqrt(|x|)
    rng = np.random.default_rng(seed)
    if noise_sd > 0.0:
        raw_noise = mat + rng.normal(0.0, noise_sd, size=mat.shape)
    else:
        raw_noise = mat.copy()

    row_mins = np.min(mat, axis=1, keepdims=True)
    row_maxs = np.max(mat, axis=1, keepdims=True)
    denom = np.where((row_maxs - row_mins) > 0.0, row_maxs - row_mins, 1.0)
    mapped = (raw_noise - row_mins) / denom * (n_grid - 1) + 1.0
    mapped = np.sign(mapped) * np.sqrt(np.abs(mapped))

    # Filter zero-variance post-transform genes
    post_sds = np.std(mapped, axis=1, ddof=1)
    valid_post = (post_sds > 0.0) & (~np.isnan(post_sds))
    if not np.all(valid_post):
        mapped = mapped[valid_post]
        genes = genes[valid_post]
        net = pre_filter_net(net, genes, verbose=False)

    if exclude_zero:
        mapped = np.where(mapped == 0.0, 1e5, mapped)

    # Transpose to (n_cells, n_genes) for fast column slicing per edge
    expr_t = np.ascontiguousarray(mapped.T, dtype=np.float64)
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    edge_idx = np.empty((len(net), 2), dtype=np.int64)
    edge_idx[:, 0] = [gene_to_idx[str(g)] for g in net.iloc[:, 0]]
    edge_idx[:, 1] = [gene_to_idx[str(g)] for g in net.iloc[:, 1]]

    nx = n_coarse if coarse_grain else n_grid
    if div_weight is None:
        div_weight = default_div_weight(nx)
    else:
        div_weight = np.asarray(div_weight, dtype=np.float64).ravel()

    backend = resolve_device(device, n_cells=max(n_a, n_b), n_edges=len(net))
    if verbose:
        print(f"[pyscdns] Step 1 backend={backend}, edges={len(net)}, cells=({n_a}, {n_b})")

    expr_a = np.ascontiguousarray(expr_t[ga_id])
    expr_b = np.ascontiguousarray(expr_t[gb_id])

    method = ds_method.lower()
    if method == "knn":
        grid_axis = np.sqrt(np.arange(1, n_grid + 1, dtype=np.float64))
        if backend == "cpu":
            ds_a_raw = compute_group_knn_density_cpu(expr_a, edge_idx, grid_axis, k, n_coarse, coarse_grain)
            ds_b_raw = compute_group_knn_density_cpu(expr_b, edge_idx, grid_axis, k, n_coarse, coarse_grain)
        else:
            ds_a_raw = compute_group_knn_density_gpu(
                expr_a, edge_idx, grid_axis, k, n_coarse, coarse_grain, device=backend, dtype=gpu_dtype
            )
            ds_b_raw = compute_group_knn_density_gpu(
                expr_b, edge_idx, grid_axis, k, n_coarse, coarse_grain, device=backend, dtype=gpu_dtype
            )
    elif method == "kde":
        grid_axis = np.arange(1, n_grid + 1, dtype=np.float64)
        if backend == "cpu":
            ds_a_raw = compute_group_kde_density_cpu(expr_a, edge_idx, grid_axis, h, n_coarse, coarse_grain)
            ds_b_raw = compute_group_kde_density_cpu(expr_b, edge_idx, grid_axis, h, n_coarse, coarse_grain)
        else:
            ds_a_raw = compute_group_kde_density_gpu(
                expr_a, edge_idx, grid_axis, h, n_coarse, coarse_grain, device=backend, dtype=gpu_dtype
            )
            ds_b_raw = compute_group_kde_density_gpu(
                expr_b, edge_idx, grid_axis, h, n_coarse, coarse_grain, device=backend, dtype=gpu_dtype
            )
    else:
        raise ValueError(f"Unsupported ds_method '{ds_method}'. Use 'knn' or 'kde'.")

    ds_a, cds1_a, cds2_a = compute_conditional_density(ds_a_raw, nx=nx)
    ds_b, cds1_b, cds2_b = compute_conditional_density(ds_b_raw, nx=nx)

    lbl_a, lbl_b = str(uni_case[0]), str(uni_case[1])
    net = net.copy()
    net[f"MI_{lbl_a}"] = mi_from_density_2d(ds_a, nx=nx, logbase=2.0)
    net[f"MI_{lbl_b}"] = mi_from_density_2d(ds_b, nx=nx, logbase=2.0)
    net[f"DREMI_1_{lbl_a}"] = mi_from_density_2d(cds1_a, nx=nx, logbase=2.0)
    net[f"DREMI_1_{lbl_b}"] = mi_from_density_2d(cds1_b, nx=nx, logbase=2.0)
    net[f"DREMI_2_{lbl_a}"] = mi_from_density_2d(cds2_a, nx=nx, logbase=2.0)
    net[f"DREMI_2_{lbl_b}"] = mi_from_density_2d(cds2_b, nx=nx, logbase=2.0)

    if noise_remove and method == "knn":
        cg_factor = (float(n_grid * n_grid) / float(n_coarse * n_coarse)) if coarse_grain else 1.0
        min_d1 = float(k) / (max(1, n_a) * float(k * k) * math.pi) * cg_factor
        min_d2 = float(k) / (max(1, n_b) * float(k * k) * math.pi) * cg_factor
        cds1_a, cds2_a, cds1_b, cds2_b = remove_noise_in_cds_two_ds(
            ds_a_raw, ds_b_raw, cds1_a, cds2_a, cds1_b, cds2_b, nx=nx,
            min_pt=0.5, min_density1=min_d1, min_density2=min_d2,
        )
        net[f"DREMI_1_{lbl_a}"] = mi_from_density_2d(cds1_a, nx=nx, logbase=2.0)
        net[f"DREMI_2_{lbl_a}"] = mi_from_density_2d(cds2_a, nx=nx, logbase=2.0)
        net[f"DREMI_1_{lbl_b}"] = mi_from_density_2d(cds1_b, nx=nx, logbase=2.0)
        net[f"DREMI_2_{lbl_b}"] = mi_from_density_2d(cds2_b, nx=nx, logbase=2.0)

    div_mode = divergence.lower()
    if div_mode == "kld":
        net["Div"] = kld_batch_matrix(ds_a, ds_b, symmetrical=True)
        net["cDiv_D1"] = kld_batch_matrix(cds1_a, cds1_b, symmetrical=True)
        net["cDiv_D2"] = kld_batch_matrix(cds2_a, cds2_b, symmetrical=True)
    elif div_mode == "jsd":
        if rb_jsd:
            net["Div"] = jsd_batch_robust_matrix(ds_a, ds_b, nx=nx).sum(axis=1)
            net["cDiv_D1"] = jsd_batch_robust_matrix(cds1_a, cds1_b, nx=nx).sum(axis=1)
            net["cDiv_D2"] = jsd_batch_robust_matrix(cds2_a, cds2_b, nx=nx).sum(axis=1)
        else:
            net["Div"] = jsd_batch_raw_matrix(ds_a, ds_b) @ div_weight
            net["cDiv_D1"] = jsd_batch_raw_matrix(cds1_a, cds1_b) @ div_weight
            net["cDiv_D2"] = jsd_batch_raw_matrix(cds2_a, cds2_b) @ div_weight
    else:
        raise ValueError(f"Unsupported divergence '{divergence}'. Use 'jsd' or 'kld'.")

    res: Dict[str, object] = {
        "Network": net,
        "ContextA_DS": ds_a_raw,
        "ContextB_DS": ds_b_raw,
        "uniCase": uni_case.tolist(),
    }
    if return_cds:
        res["ContextA_cDS"] = {"DS": ds_a, "cDS_1": cds1_a, "cDS_2": cds2_a}
        res["ContextB_cDS"] = {"DS": ds_b, "cDS_1": cds1_b, "cDS_2": cds2_b}
    return res


def scdns_1_cal_divs(
    scdns_obj,
    k: Optional[int] = None,
    n_grid: Optional[int] = None,
    noise_remove: Optional[bool] = None,
    coarse_grain: Optional[bool] = None,
    n_coarse: Optional[int] = None,
    ds_method: Optional[str] = None,
    divergence: Optional[str] = None,
    h: Optional[float] = None,
    noise_sd: Optional[float] = None,
    exclude_zero: Optional[bool] = None,
    rb_jsd: Optional[bool] = None,
    device: Optional[str] = None,
    gpu_dtype: Optional[str] = None,
    seed: Optional[int] = None,
    verbose: Optional[bool] = None,
):
    """Step 1: Calculate network divergences (`Div`, `cDiv_D1`, `cDiv_D2`, `MI`, `DREMI`)."""
    p = scdns_obj.div_parameters
    if k is not None: p["k"] = k
    if n_grid is not None: p["n_grid"] = n_grid
    if noise_remove is not None: p["noise_remove"] = noise_remove
    if coarse_grain is not None: p["coarse_grain"] = coarse_grain
    if n_coarse is not None:
        p["n_coarse"] = n_coarse
        p["div_weight"] = default_div_weight(n_coarse)
    if ds_method is not None: p["ds_method"] = ds_method
    if divergence is not None: p["divergence"] = divergence
    if h is not None: p["h"] = h
    if noise_sd is not None: p["noise_sd"] = noise_sd
    if exclude_zero is not None: p["exclude_zero"] = exclude_zero
    if rb_jsd is not None: p["rb_jsd"] = rb_jsd
    if device is not None: p["device"] = device
    if gpu_dtype is not None: p["gpu_dtype"] = gpu_dtype
    if seed is not None: p["seed"] = seed
    if verbose is not None: p["verbose"] = verbose

    res = get_kld_ckld_network(
        exp_data=scdns_obj.data,
        gene_names=scdns_obj.gene_names,
        network=scdns_obj.network,
        group_label=scdns_obj.group_label,
        k=p["k"],
        n_grid=p["n_grid"],
        noise_remove=p["noise_remove"],
        coarse_grain=p["coarse_grain"],
        n_coarse=p["n_coarse"],
        ds_method=p["ds_method"],
        divergence=p["divergence"],
        h=p["h"],
        noise_sd=p["noise_sd"],
        exclude_zero=p["exclude_zero"],
        div_weight=p["div_weight"],
        return_cds=False,
        rb_jsd=p["rb_jsd"],
        device=p["device"],
        gpu_dtype=p.get("gpu_dtype", "float32"),
        seed=p["seed"],
        verbose=p["verbose"],
    )
    scdns_obj.network = res["Network"]
    scdns_obj.jdensity_a = res["ContextA_DS"]
    scdns_obj.jdensity_b = res["ContextB_DS"]
    scdns_obj.uni_case = list(res["uniCase"])
    return scdns_obj
