"""Optional GPU backend (PyTorch CUDA) for scDNS Step 1 2D kNN / KDE density estimation.

Uses chunked batched distance computation on CUDA so memory usage stays bounded even
for tens of thousands of cells and tens of thousands of edges.
Mathematically matches `density_cpu.py` and R scDNS v0.2.1 (N-normalized 2D kNN density).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def cuda_is_available() -> bool:
    """Return True if PyTorch is installed and a CUDA GPU is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "GPU backend requires PyTorch (`pip install pyscdns[gpu]` or `pip install torch`)."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested, but no CUDA GPU is available.")
    return torch


def compute_group_knn_density_gpu(
    expr_group: np.ndarray,
    edge_idx: np.ndarray,
    grid_axis: np.ndarray,
    k: int,
    n_coarse: int,
    coarse_grain: bool,
    device: str = "cuda",
    dtype: str = "float32",
    edge_batch_size: Optional[int] = None,
) -> np.ndarray:
    """Compute N-normalized 2D kNN densities on GPU using batched squared distances + topk.

    Parameters
    ----------
    expr_group : float64/float32 array of shape (n_cells, n_genes)
    edge_idx : int64 array of shape (n_edges, 2)
    grid_axis : float64 array of shape (n_grid,)
    dtype : "float32" (fast, default) or "float64" (exact double precision)
    """
    torch = _require_torch()
    dev = torch.device(device)
    t_dtype = torch.float64 if dtype == "float64" else torch.float32

    n_cells = int(expr_group.shape[0])
    n_edges = int(edge_idx.shape[0])
    ng = int(grid_axis.shape[0])
    n_pts = ng * ng
    k_eff = min(int(k), n_cells)
    nx = n_coarse if coarse_grain else ng

    # Column-major grid matching R expand.grid(1:ng, 1:ng): flat index = gy * ng + gx
    gy_grid, gx_grid = np.meshgrid(grid_axis, grid_axis, indexing="ij")
    grid_xy = np.stack([gx_grid.ravel(), gy_grid.ravel()], axis=1)  # (ng*ng, 2)
    grid_t = torch.as_tensor(grid_xy, dtype=t_dtype, device=dev)  # (P, 2)
    grid_norm2 = (grid_t * grid_t).sum(dim=1)  # (P,)

    expr_t = torch.as_tensor(expr_group, dtype=t_dtype, device=dev)  # (N, G)
    edge_t = torch.as_tensor(edge_idx, dtype=torch.long, device=dev)  # (E, 2)

    # Precompute coarse-grain mapping if needed
    if coarse_grain:
        if ng % n_coarse == 0:
            step = ng // n_coarse
            bin_1d = np.arange(ng, dtype=np.int64) // step
        else:
            span = float(ng - 1) if ng > 1 else 1.0
            bin_1d = np.minimum(np.floor(np.arange(ng, dtype=np.float64) / span * n_coarse).astype(np.int64), n_coarse - 1)
        by, bx = np.meshgrid(bin_1d, bin_1d, indexing="ij")
        cg_idx = torch.as_tensor((by * n_coarse + bx).ravel(), dtype=torch.long, device=dev)  # (P,)

    # Dynamic batch size targeting ~256 MB per distance tensor
    bytes_per_elem = 8 if t_dtype == torch.float64 else 4
    if edge_batch_size is None:
        target_bytes = 256 * 1024 * 1024
        edge_batch_size = max(1, min(n_edges, target_bytes // max(1, n_pts * n_cells * bytes_per_elem)))

    out = np.empty((n_edges, nx * nx), dtype=np.float64)
    inv_const = float(k_eff) / (float(n_cells) * math.pi)

    with torch.no_grad():
        for start in range(0, n_edges, edge_batch_size):
            end = min(start + edge_batch_size, n_edges)
            b_edges = edge_t[start:end]  # (B, 2)
            # Gather (B, N, 2)
            x_b = expr_t[:, b_edges[:, 0]].transpose(0, 1)  # (B, N)
            y_b = expr_t[:, b_edges[:, 1]].transpose(0, 1)  # (B, N)
            pts_b = torch.stack([x_b, y_b], dim=-1)  # (B, N, 2)

            # Squared Euclidean distance (B, P, N) via ||g||^2 + ||p||^2 - 2 g p^T
            pts_norm2 = (pts_b * pts_b).sum(dim=-1)  # (B, N)
            # matmul: (1, P, 2) @ (B, 2, N) -> (B, P, N)
            d2 = grid_norm2.view(1, n_pts, 1) + pts_norm2.unsqueeze(1) - 2.0 * torch.matmul(
                grid_t.unsqueeze(0), pts_b.transpose(1, 2)
            )
            d2.clamp_(min=0.0)

            # k-th smallest squared distance per (edge, grid_point)
            kth_d2, _ = torch.topk(d2, k=k_eff, dim=-1, largest=False, sorted=True)
            r = torch.sqrt(kth_d2[:, :, -1])  # (B, P)

            # Clamp zero radii to row minimum positive radius (matching R pmax(..., rowMins(r>0)))
            pos_r = torch.where(r > 0.0, r, torch.full_like(r, float("inf")))
            min_pos = pos_r.min(dim=1, keepdim=True).values
            min_pos = torch.where(torch.isfinite(min_pos), min_pos, torch.zeros_like(min_pos))
            r = torch.maximum(r, min_pos)

            # N-normalized raw density in float64 for exact downstream match
            r64 = r.to(torch.float64) + 1e-64
            raw_ds = inv_const / (r64 * r64)  # (B, P)

            if coarse_grain:
                cg = torch.zeros((end - start, n_coarse * n_coarse), dtype=torch.float64, device=dev)
                cg.scatter_add_(1, cg_idx.unsqueeze(0).expand(end - start, -1), raw_ds)
                out[start:end] = cg.cpu().numpy()
            else:
                out[start:end] = raw_ds.cpu().numpy()

    return out


def compute_group_kde_density_gpu(
    expr_group: np.ndarray,
    edge_idx: np.ndarray,
    grid_axis: np.ndarray,
    h: float,
    n_coarse: int,
    coarse_grain: bool,
    device: str = "cuda",
    dtype: str = "float32",
    edge_batch_size: Optional[int] = None,
) -> np.ndarray:
    """Compute 2D Gaussian KDE densities on GPU using separable 1D Gaussian kernels."""
    torch = _require_torch()
    dev = torch.device(device)
    t_dtype = torch.float64 if dtype == "float64" else torch.float32

    n_cells = int(expr_group.shape[0])
    n_edges = int(edge_idx.shape[0])
    ng = int(grid_axis.shape[0])
    nx = n_coarse if coarse_grain else ng

    axis_t = torch.as_tensor(grid_axis, dtype=t_dtype, device=dev)  # (ng,)
    expr_t = torch.as_tensor(expr_group, dtype=t_dtype, device=dev)  # (N, G)
    edge_t = torch.as_tensor(edge_idx, dtype=torch.long, device=dev)  # (E, 2)

    if coarse_grain:
        if ng % n_coarse == 0:
            step = ng // n_coarse
            bin_1d = np.arange(ng, dtype=np.int64) // step
        else:
            span = float(ng - 1) if ng > 1 else 1.0
            bin_1d = np.minimum(np.floor(np.arange(ng, dtype=np.float64) / span * n_coarse).astype(np.int64), n_coarse - 1)
        by, bx = np.meshgrid(bin_1d, bin_1d, indexing="ij")
        cg_idx = torch.as_tensor((by * n_coarse + bx).ravel(), dtype=torch.long, device=dev)

    if edge_batch_size is None:
        edge_batch_size = max(1, min(n_edges, 256))

    inv_h = 1.0 / float(h)
    norm_const = 1.0 / (float(n_cells) * 2.0 * math.pi * float(h) * float(h))
    out = np.empty((n_edges, nx * nx), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_edges, edge_batch_size):
            end = min(start + edge_batch_size, n_edges)
            b_edges = edge_t[start:end]
            x_b = expr_t[:, b_edges[:, 0]].transpose(0, 1)  # (B, N)
            y_b = expr_t[:, b_edges[:, 1]].transpose(0, 1)  # (B, N)

            # kx: (B, ng, N), ky: (B, ng, N)
            kx = torch.exp(-0.5 * ((axis_t.view(1, ng, 1) - x_b.unsqueeze(1)) * inv_h) ** 2)
            ky = torch.exp(-0.5 * ((axis_t.view(1, ng, 1) - y_b.unsqueeze(1)) * inv_h) ** 2)

            # Column-major (gy, gx): matmul ky @ kx^T -> (B, gy, gx)
            raw_ds = torch.matmul(ky, kx.transpose(1, 2)).to(torch.float64) * norm_const
            raw_flat = raw_ds.reshape(end - start, ng * ng)

            if coarse_grain:
                cg = torch.zeros((end - start, n_coarse * n_coarse), dtype=torch.float64, device=dev)
                cg.scatter_add_(1, cg_idx.unsqueeze(0).expand(end - start, -1), raw_flat)
                out[start:end] = cg.cpu().numpy()
            else:
                out[start:end] = raw_flat.cpu().numpy()

    return out
