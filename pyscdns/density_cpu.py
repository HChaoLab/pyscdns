"""High-performance CPU backend (Numba JIT + parallel 2D KD-Tree) for scDNS Step 1.

Mathematically faithful to R scDNS v0.2.1 (N-normalized 2D kNN density,
coarse-graining, DREVI conditional density, dual-group technical noise removal,
MI/DREMI, weighted JSD / robust JSD / KLD).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _build_kdtree_2d(xs: np.ndarray, ys: np.ndarray):
    """Build a balanced flat-array 2D KD-Tree in O(N log N)."""
    n = xs.shape[0]
    idx = np.arange(n, dtype=np.int32)
    px = xs.copy()
    py = ys.copy()

    max_nodes = 2 * n + 4
    split_dim = np.empty(max_nodes, dtype=np.int8)
    split_val = np.empty(max_nodes, dtype=np.float64)
    left_child = np.empty(max_nodes, dtype=np.int32)
    right_child = np.empty(max_nodes, dtype=np.int32)
    start_arr = np.empty(max_nodes, dtype=np.int32)
    end_arr = np.empty(max_nodes, dtype=np.int32)

    LEAF_SIZE = 16

    stack_node = np.empty(128, dtype=np.int32)
    stack_l = np.empty(128, dtype=np.int32)
    stack_r = np.empty(128, dtype=np.int32)
    sp = 0
    node_count = 1
    stack_node[0] = 0
    stack_l[0] = 0
    stack_r[0] = n
    sp = 1

    while sp > 0:
        sp -= 1
        nd = stack_node[sp]
        lo = stack_l[sp]
        hi = stack_r[sp]
        count = hi - lo

        if count <= LEAF_SIZE:
            split_dim[nd] = -1
            start_arr[nd] = lo
            end_arr[nd] = hi
            left_child[nd] = -1
            right_child[nd] = -1
            continue

        min_x = px[lo]
        max_x = min_x
        min_y = py[lo]
        max_y = min_y
        for i in range(lo + 1, hi):
            xv = px[i]
            yv = py[i]
            if xv < min_x:
                min_x = xv
            elif xv > max_x:
                max_x = xv
            if yv < min_y:
                min_y = yv
            elif yv > max_y:
                max_y = yv

        dim = 0 if (max_x - min_x) >= (max_y - min_y) else 1
        mid = (lo + hi) >> 1

        # Quickselect around `mid`
        ql = lo
        qr = hi - 1
        while ql < qr:
            piv_i = (ql + qr) >> 1
            piv_v = px[piv_i] if dim == 0 else py[piv_i]
            # swap piv_i to qr
            tx = px[piv_i]; px[piv_i] = px[qr]; px[qr] = tx
            ty = py[piv_i]; py[piv_i] = py[qr]; py[qr] = ty
            ti = idx[piv_i]; idx[piv_i] = idx[qr]; idx[qr] = ti

            store = ql
            for j in range(ql, qr):
                v = px[j] if dim == 0 else py[j]
                if v < piv_v:
                    tx = px[store]; px[store] = px[j]; px[j] = tx
                    ty = py[store]; py[store] = py[j]; py[j] = ty
                    ti = idx[store]; idx[store] = idx[j]; idx[j] = ti
                    store += 1
            tx = px[store]; px[store] = px[qr]; px[qr] = tx
            ty = py[store]; py[store] = py[qr]; py[qr] = ty
            ti = idx[store]; idx[store] = idx[qr]; idx[qr] = ti

            if store == mid:
                break
            elif store < mid:
                ql = store + 1
            else:
                qr = store - 1

        split_dim[nd] = dim
        split_val[nd] = px[mid] if dim == 0 else py[mid]
        lc = node_count
        rc = node_count + 1
        node_count += 2
        left_child[nd] = lc
        right_child[nd] = rc
        start_arr[nd] = lo
        end_arr[nd] = hi

        stack_node[sp] = rc; stack_l[sp] = mid; stack_r[sp] = hi; sp += 1
        stack_node[sp] = lc; stack_l[sp] = lo; stack_r[sp] = mid; sp += 1

    return px, py, split_dim, split_val, left_child, right_child, start_arr, end_arr


@njit(cache=True)
def _query_kth_r2(
    qx: float,
    qy: float,
    k: int,
    px: np.ndarray,
    py: np.ndarray,
    split_dim: np.ndarray,
    split_val: np.ndarray,
    left_child: np.ndarray,
    right_child: np.ndarray,
    start_arr: np.ndarray,
    end_arr: np.ndarray,
    heap: np.ndarray,
    stack: np.ndarray,
) -> float:
    """Exact k-th nearest squared distance using a max-heap of size k."""
    for i in range(k):
        heap[i] = 1e300

    sp = 0
    stack[0] = 0
    sp = 1

    while sp > 0:
        sp -= 1
        nd = stack[sp]
        dim = split_dim[nd]
        if dim == -1:
            lo = start_arr[nd]
            hi = end_arr[nd]
            for i in range(lo, hi):
                dx = qx - px[i]
                dy = qy - py[i]
                d2 = dx * dx + dy * dy
                if d2 < heap[0]:
                    heap[0] = d2
                    # Sift down max-heap
                    pos = 0
                    while True:
                        l = (pos << 1) + 1
                        if l >= k:
                            break
                        r = l + 1
                        big = l
                        if r < k and heap[r] > heap[l]:
                            big = r
                        if heap[big] > heap[pos]:
                            tmp = heap[pos]
                            heap[pos] = heap[big]
                            heap[big] = tmp
                            pos = big
                        else:
                            break
        else:
            diff = (qx - split_val[nd]) if dim == 0 else (qy - split_val[nd])
            near_c = left_child[nd] if diff <= 0.0 else right_child[nd]
            far_c = right_child[nd] if diff <= 0.0 else left_child[nd]
            if diff * diff < heap[0]:
                stack[sp] = far_c
                sp += 1
            stack[sp] = near_c
            sp += 1

    return heap[0]


@njit(cache=True)
def _single_edge_knn_density_cg(
    xs: np.ndarray,
    ys: np.ndarray,
    grid_axis: np.ndarray,
    k: int,
    n_coarse: int,
    coarse_grain: bool,
    out_ds: np.ndarray,
) -> None:
    """Compute N-normalized 2D kNN density (and optional coarse-graining) for one edge.

    Matches R column-major expand.grid(1:nx, 1:nx) ordering: flat index = gy * nx + gx.
    """
    n = xs.shape[0]
    ng = grid_axis.shape[0]
    k_eff = k if k <= n else n

    px, py, sdim, sval, lc, rc, st, en = _build_kdtree_2d(xs, ys)
    heap = np.empty(k_eff, dtype=np.float64)
    stack = np.empty(128, dtype=np.int32)

    # Compute raw squared radii on ng x ng grid (column-major: gy outer, gx inner)
    r_mat = np.empty(ng * ng, dtype=np.float64)
    min_pos_r = 1e300
    for gy in range(ng):
        qy = grid_axis[gy]
        base = gy * ng
        for gx in range(ng):
            r2 = _query_kth_r2(grid_axis[gx], qy, k_eff, px, py, sdim, sval, lc, rc, st, en, heap, stack)
            rv = math.sqrt(r2) if r2 > 0.0 else 0.0
            r_mat[base + gx] = rv
            if rv > 0.0 and rv < min_pos_r:
                min_pos_r = rv

    if min_pos_r == 1e300:
        min_pos_r = 0.0

    # N-normalized raw density: k / (N * (r + 1e-64)^2 * pi)
    inv_denom_const = float(k_eff) / (float(n) * math.pi)
    if not coarse_grain:
        for idx in range(ng * ng):
            rv = r_mat[idx]
            if rv < min_pos_r:
                rv = min_pos_r
            denom = rv + 1e-64
            out_ds[idx] = inv_denom_const / (denom * denom)
    else:
        # Equal-width coarse-graining matching infotheo::discretize(1:n.grid, "equalwidth", n.coarse)
        # For n.grid = 60, n.coarse = 20: exact 3x3 blocks; handle general n_grid / n_coarse too.
        for idx in range(n_coarse * n_coarse):
            out_ds[idx] = 0.0
        # Precompute bin mapping matching equalwidth discretization of 1..ng into n_coarse bins
        bin_map = np.empty(ng, dtype=np.int32)
        if ng % n_coarse == 0:
            step = ng // n_coarse
            for i in range(ng):
                bin_map[i] = i // step
        else:
            # infotheo equalwidth: bin = floor((x - min) / (max - min) * nbins), clamped to [0, nbins-1]
            span = float(ng - 1) if ng > 1 else 1.0
            for i in range(ng):
                b = int(math.floor((float(i) / span) * n_coarse))
                if b >= n_coarse:
                    b = n_coarse - 1
                bin_map[i] = b

        for gy in range(ng):
            cy = bin_map[gy]
            base = gy * ng
            cbase = cy * n_coarse
            for gx in range(ng):
                rv = r_mat[base + gx]
                if rv < min_pos_r:
                    rv = min_pos_r
                denom = rv + 1e-64
                out_ds[cbase + bin_map[gx]] += inv_denom_const / (denom * denom)


@njit(parallel=True, cache=True)
def compute_group_knn_density_cpu(
    expr_group: np.ndarray,
    edge_idx: np.ndarray,
    grid_axis: np.ndarray,
    k: int,
    n_coarse: int,
    coarse_grain: bool,
) -> np.ndarray:
    """Compute N-normalized (optionally coarse-grained) 2D kNN densities for all edges in parallel.

    Parameters
    ----------
    expr_group : float64 array of shape (n_cells, n_genes)
    edge_idx : int64 array of shape (n_edges, 2)
    grid_axis : float64 array of shape (n_grid,)
    """
    n_edges = edge_idx.shape[0]
    nx = n_coarse if coarse_grain else grid_axis.shape[0]
    out = np.empty((n_edges, nx * nx), dtype=np.float64)

    for e in prange(n_edges):
        g1 = edge_idx[e, 0]
        g2 = edge_idx[e, 1]
        _single_edge_knn_density_cg(
            expr_group[:, g1],
            expr_group[:, g2],
            grid_axis,
            k,
            n_coarse,
            coarse_grain,
            out[e],
        )
    return out


@njit(parallel=True, cache=True)
def compute_group_kde_density_cpu(
    expr_group: np.ndarray,
    edge_idx: np.ndarray,
    grid_axis: np.ndarray,
    h: float,
    n_coarse: int,
    coarse_grain: bool,
) -> np.ndarray:
    """Compute 2D Gaussian KDE densities (MASS::kde2d equivalent) for all edges in parallel."""
    n_cells = expr_group.shape[0]
    n_edges = edge_idx.shape[0]
    ng = grid_axis.shape[0]
    nx = n_coarse if coarse_grain else ng
    out = np.empty((n_edges, nx * nx), dtype=np.float64)

    bin_map = np.empty(ng, dtype=np.int32)
    if coarse_grain:
        if ng % n_coarse == 0:
            step = ng // n_coarse
            for i in range(ng):
                bin_map[i] = i // step
        else:
            span = float(ng - 1) if ng > 1 else 1.0
            for i in range(ng):
                b = int(math.floor((float(i) / span) * n_coarse))
                if b >= n_coarse:
                    b = n_coarse - 1
                bin_map[i] = b

    inv_h = 1.0 / h
    norm_const = 1.0 / (float(n_cells) * 2.0 * math.pi * h * h)

    for e in prange(n_edges):
        g1 = edge_idx[e, 0]
        g2 = edge_idx[e, 1]
        xs = expr_group[:, g1]
        ys = expr_group[:, g2]

        # Precompute 1D Gaussian kernel matrices: kx (ng, n_cells), ky (ng, n_cells)
        kx = np.empty((ng, n_cells), dtype=np.float64)
        ky = np.empty((ng, n_cells), dtype=np.float64)
        for g in range(ng):
            gx_v = grid_axis[g]
            for c in range(n_cells):
                dx = (gx_v - xs[c]) * inv_h
                dy = (gx_v - ys[c]) * inv_h
                kx[g, c] = math.exp(-0.5 * dx * dx)
                ky[g, c] = math.exp(-0.5 * dy * dy)

        if not coarse_grain:
            for gy in range(ng):
                base = gy * ng
                for gx in range(ng):
                    s = 0.0
                    for c in range(n_cells):
                        s += kx[gx, c] * ky[gy, c]
                    out[e, base + gx] = s * norm_const
        else:
            for i in range(n_coarse * n_coarse):
                out[e, i] = 0.0
            for gy in range(ng):
                cbase = bin_map[gy] * n_coarse
                for gx in range(ng):
                    s = 0.0
                    for c in range(n_cells):
                        s += kx[gx, c] * ky[gy, c]
                    out[e, cbase + bin_map[gx]] += s * norm_const

    return out


def compute_conditional_density(ds_raw: np.ndarray, nx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (DS, cDS_1, cDS_2) matching R `getConditionalDenstiy`.

    Input `ds_raw` has shape (n_edges, nx * nx) in column-major order (idx = gy * nx + gx).
    Reshaping to (n_edges, nx, nx) with order='C' gives axis 1 = gy (G2), axis 2 = gx (G1).
    """
    n_edges = ds_raw.shape[0]
    row_sums = ds_raw.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    ds = ds_raw / row_sums

    # Reshape to (n_edges, ny=nx, nx=nx) where axis 1 is G2 (gy) and axis 2 is G1 (gx)
    ds_3d = ds.reshape(n_edges, nx, nx)

    # cDS_1: normalize each G1 slice (fixed gx, across gy) by its max
    max_g1 = ds_3d.max(axis=1, keepdims=True)
    cds1_3d = np.divide(ds_3d, max_g1, out=np.zeros_like(ds_3d), where=max_g1 > 0.0)
    cds1 = cds1_3d.reshape(n_edges, nx * nx)
    s1 = cds1.sum(axis=1, keepdims=True)
    cds1 = np.divide(cds1, s1, out=np.zeros_like(cds1), where=s1 > 0.0)

    # cDS_2: normalize each G2 slice (fixed gy, across gx) by its max
    max_g2 = ds_3d.max(axis=2, keepdims=True)
    cds2_3d = np.divide(ds_3d, max_g2, out=np.zeros_like(ds_3d), where=max_g2 > 0.0)
    cds2 = cds2_3d.reshape(n_edges, nx * nx)
    s2 = cds2.sum(axis=1, keepdims=True)
    cds2 = np.divide(cds2, s2, out=np.zeros_like(cds2), where=s2 > 0.0)

    return ds, cds1, cds2


def remove_noise_in_cds_two_ds(
    ds1_raw: np.ndarray,
    ds2_raw: np.ndarray,
    cds1_a: np.ndarray,
    cds2_a: np.ndarray,
    cds1_b: np.ndarray,
    cds2_b: np.ndarray,
    nx: int,
    min_pt: float = 0.5,
    min_density1: float = 0.2864789,
    min_density2: float = 0.2864789,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dual-group technical noise removal matching R `removeNoiseInCDS_towDS`."""
    n_edges = ds1_raw.shape[0]
    th1 = np.minimum(np.quantile(ds1_raw, min_pt, axis=1), min_density1)[:, None]
    th2 = np.minimum(np.quantile(ds2_raw, min_pt, axis=1), min_density2)[:, None]
    noise = (ds1_raw < th1) & (ds2_raw < th2)  # (n_edges, nx*nx)
    noise_3d = noise.reshape(n_edges, nx, nx)  # (n_edges, gy, gx)

    # A G1 slice (fixed gx) is all-noise if all ny entries are True
    noise_g1 = noise_3d.all(axis=1, keepdims=True)  # (n_edges, 1, gx)
    # A G2 slice (fixed gy) is all-noise if all nx entries are True
    noise_g2 = noise_3d.all(axis=2, keepdims=True)  # (n_edges, gy, 1)

    c1a = np.where(noise_g1, 0.0, cds1_a.reshape(n_edges, nx, nx)).reshape(n_edges, nx * nx)
    c1b = np.where(noise_g1, 0.0, cds1_b.reshape(n_edges, nx, nx)).reshape(n_edges, nx * nx)
    c2a = np.where(noise_g2, 0.0, cds2_a.reshape(n_edges, nx, nx)).reshape(n_edges, nx * nx)
    c2b = np.where(noise_g2, 0.0, cds2_b.reshape(n_edges, nx, nx)).reshape(n_edges, nx * nx)
    return c1a, c2a, c1b, c2b


def mi_from_density_2d(x: np.ndarray, nx: int, logbase: float = 2.0) -> np.ndarray:
    """Compute MI / DREMI from 2D density matrices (shape `(n_edges, nx*nx)`), matching R `MI_from_ked2d_v`."""
    n_edges = x.shape[0]
    xc = np.maximum(x, 1e-68)
    p_xy = xc / xc.sum(axis=1, keepdims=True)
    p_3d = p_xy.reshape(n_edges, nx, nx)  # (n_edges, gy, gx)
    p_x = p_3d.sum(axis=1, keepdims=True)  # (n_edges, 1, gx)
    p_y = p_3d.sum(axis=2, keepdims=True)  # (n_edges, gy, 1)
    denom = p_x * p_y
    mi = np.sum(p_3d * (np.log(p_3d / denom) / math.log(logbase)), axis=(1, 2))
    return mi


def jsd_batch_raw_matrix(ctl: np.ndarray, pert: np.ndarray, base: float = math.e) -> np.ndarray:
    """Element-wise JSD contribution matrix matching R `JSD_batch_matrix_rawMt`."""
    p = ctl + 1e-200
    q = pert + 1e-200
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p + q)
    inv_log = 1.0 / math.log(base) if base != math.e else 1.0
    return 0.5 * (p * np.log(p / m) + q * np.log(q / m)) * inv_log


def jsd_batch_robust_matrix(raw_density1: np.ndarray, raw_density2: np.ndarray, nx: int = 20) -> np.ndarray:
    """Shift-tolerant robust JSD matrix matching R `JSD_batch_matrix_rawMt_robust`."""
    n_edges = raw_density1.shape[0]
    d1 = raw_density1.reshape(n_edges, nx, nx)
    pad = np.zeros((n_edges, nx + 2, nx + 2), dtype=np.float64)
    pad[:, 1 : nx + 1, 1 : nx + 1] = d1

    jsd_min = jsd_batch_raw_matrix(raw_density1, raw_density2)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = pad[:, 1 + dy : nx + 1 + dy, 1 + dx : nx + 1 + dx].reshape(n_edges, nx * nx)
            jsd_s = jsd_batch_raw_matrix(shifted, raw_density2)
            np.minimum(jsd_min, jsd_s, out=jsd_min)
    return jsd_min


def kld_batch_matrix(ctl: np.ndarray, pert: np.ndarray, symmetrical: bool = True, base: float = math.e) -> np.ndarray:
    """Batch KLD matching R `KLD_batch_matrix`."""
    p = ctl + 1e-200
    q = pert + 1e-200
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    inv_log = 1.0 / math.log(base) if base != math.e else 1.0
    if symmetrical:
        return 0.5 * (np.sum(p * np.log(p / q), axis=1) + np.sum(q * np.log(q / p), axis=1)) * inv_log
    return np.sum(p * np.log(p / q), axis=1) * inv_log


def default_div_weight(n_coarse: int = 20) -> np.ndarray:
    """Default JSD grid weight sqrt(outer(1:n, 1:n)) flattened (column-major == row-major since symmetric)."""
    idx = np.arange(1, n_coarse + 1, dtype=np.float64)
    return np.sqrt(np.outer(idx, idx)).ravel()
