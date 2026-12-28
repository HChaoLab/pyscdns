"""Publication-ready static (matplotlib) and interactive (HTML) visualizations for pyscdns.

Includes:
1. `plot_diff_fc_zscore`       : log2FC vs combined_z quadrant scatter (highlights silent non-DEG rewiring)
2. `plot_density_compare`      : 2D joint (DS) & conditional (cDS_1, cDS_2 / DREVI) density heatmaps across conditions
3. `plot_sc_zscore_embedding`  : Single-gene scZscore projected onto UMAP / 2D embedding
4. `plot_geneset_sc_score`     : Gene-set single-cell network perturbation score (embedding + group violin/box)
5. `plot_interactive_network`  : Draggable force-directed HTML network (width=fused div, color=ΔDREMI, size=gene Z)
6. `plot_rewiring_quadrant`    : Edge-level DREMI(A) vs DREMI(B) gain/loss/rewired quadrant plot
7. `plot_gene_ego_rewiring`    : Single-gene partner decomposition (fused divergence + DREMI_A -> DREMI_B dumbbell)
8. `plot_sc_zscore_heatmap`    : Top perturbed genes x cells/subtypes single-cell scZscore heatmap
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.stats import mannwhitneyu

from .density_cpu import compute_conditional_density


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors
    except ImportError as exc:
        raise ImportError(
            "Plotting functions require matplotlib (`pip install matplotlib` or `pip install pyscdns[all]`)."
        ) from exc
    return plt, mcolors


def _compute_log2fc(scdns_obj, ident_up: Optional[str] = None, pseudocount: float = 1e-4) -> pd.Series:
    """Compute gene-level log2FC (ident_up / other) from counts."""
    groups = np.asarray(scdns_obj.group_label, dtype=str)
    uni = np.sort(np.unique(groups))
    up = str(ident_up) if ident_up is not None else str(uni[1])
    dn = str(uni[0]) if up == str(uni[1]) else str(uni[1])
    m_up = groups == up
    m_dn = groups == dn

    cnt = scdns_obj.counts
    if sparse.issparse(cnt):
        mean_up = np.asarray(cnt[:, m_up].mean(axis=1)).ravel()
        mean_dn = np.asarray(cnt[:, m_dn].mean(axis=1)).ravel()
    else:
        arr = np.asarray(cnt, dtype=np.float64)
        mean_up = arr[:, m_up].mean(axis=1)
        mean_dn = arr[:, m_dn].mean(axis=1)
    lfc = np.log2((mean_up + pseudocount) / (mean_dn + pseudocount))
    return pd.Series(lfc, index=list(map(str, scdns_obj.gene_names)), name="avg_log2FC")


def _extract_embedding(embedding: Union[np.ndarray, Any], obsm_key: str = "X_umap") -> np.ndarray:
    """Extract (n_cells, 2) coordinates from an ndarray or AnnData object."""
    if hasattr(embedding, "obsm"):
        if obsm_key not in embedding.obsm:
            raise KeyError(f"Key '{obsm_key}' not found in adata.obsm (available: {list(embedding.obsm.keys())}).")
        coords = np.asarray(embedding.obsm[obsm_key], dtype=np.float64)
    else:
        coords = np.asarray(embedding, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"Expected 2D embedding of shape (n_cells, >=2), got {coords.shape}.")
    return coords[:, :2]


def _get_fused_edge_divergence(net: pd.DataFrame) -> np.ndarray:
    """Compute fused edge divergence combining joint Div and conditional cDiv."""
    if "Div.chiSquare.LR" in net.columns and "cDiv_D1.chiSquare.LR" in net.columns:
        return (
            net["Div.chiSquare.LR"].to_numpy(dtype=np.float64)
            + 0.5 * (net["cDiv_D1.chiSquare.LR"].to_numpy(dtype=np.float64) + net["cDiv_D2.chiSquare.LR"].to_numpy(dtype=np.float64))
        )
    return (
        net["Div"].to_numpy(dtype=np.float64)
        + 0.5 * (net["cDiv_D1"].to_numpy(dtype=np.float64) + net["cDiv_D2"].to_numpy(dtype=np.float64))
    )


def _get_edge_dremi_pair(net: pd.DataFrame, uni_case: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Return (max_dremi_A, max_dremi_B, label_A, label_B) for each edge."""
    lbl_a, lbl_b = str(uni_case[0]), str(uni_case[1])
    d1a = net[f"DREMI_1_{lbl_a}"].to_numpy(dtype=np.float64)
    d2a = net[f"DREMI_2_{lbl_a}"].to_numpy(dtype=np.float64)
    d1b = net[f"DREMI_1_{lbl_b}"].to_numpy(dtype=np.float64)
    d2b = net[f"DREMI_2_{lbl_b}"].to_numpy(dtype=np.float64)
    return np.maximum(d1a, d2a), np.maximum(d1b, d2b), lbl_a, lbl_b


# =============================================================================
# 1. log2FC vs Z-score Quadrant Scatter (plot_diffFC_scDNS_Zscore equivalent)
# =============================================================================
def plot_diff_fc_zscore(
    scdns_obj,
    col_zs: str = "combined_z",
    ident_up: Optional[str] = None,
    fc_th: float = 0.25,
    zs_th: float = 3.0,
    top_n: int = 12,
    interesting_genes: Optional[Sequence[str]] = None,
    highlight_genes: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (8.0, 6.2),
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot log2FC vs scDNS perturbation Z-score, highlighting DEG vs silent non-DEG rewiring."""
    plt, _ = _require_matplotlib()
    zs = scdns_obj.zscore.copy()
    if "avg_log2FC" not in zs.columns:
        lfc = _compute_log2fc(scdns_obj, ident_up=ident_up)
        zs["avg_log2FC"] = lfc.reindex(zs["Gene"]).to_numpy(dtype=np.float64)

    x = zs["avg_log2FC"].to_numpy(dtype=np.float64)
    y = zs[col_zs].to_numpy(dtype=np.float64)
    genes = zs["Gene"].astype(str).to_numpy()

    cat = np.full(len(zs), "NS", dtype=object)
    cat[(y > zs_th) & (x > fc_th)] = "Up + Rewired"
    cat[(y > zs_th) & (x < -fc_th)] = "Down + Rewired"
    cat[(y > zs_th) & (np.abs(x) <= fc_th)] = "Silent Rewired (Non-DEG)"

    palette = {
        "NS": "#CBD5E1",
        "Up + Rewired": "#E23E3E",
        "Down + Rewired": "#2E91E5",
        "Silent Rewired (Non-DEG)": "#F59E0B",
    }

    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    for label in ["NS", "Down + Rewired", "Up + Rewired", "Silent Rewired (Non-DEG)"]:
        m = cat == label
        if np.any(m):
            ax.scatter(
                x[m], y[m],
                s=18 if label == "NS" else 34,
                alpha=0.55 if label == "NS" else 0.85,
                color=palette[label],
                edgecolors="white" if label != "NS" else "none",
                linewidths=0.4,
                label=f"{label} ({int(m.sum())})",
            )

    if highlight_genes is not None:
        h_set = set(map(str, highlight_genes))
        hm = np.array([g in h_set for g in genes])
        if np.any(hm):
            ax.scatter(x[hm], y[hm], s=58, facecolors="none", edgecolors="#0F172A", linewidths=1.2, label="Highlighted")

    # Determine genes to annotate
    label_genes = set()
    if interesting_genes is not None:
        label_genes.update(map(str, interesting_genes))
    if top_n and top_n > 0:
        top_idx = np.argsort(-y)[: min(int(top_n), len(y))]
        label_genes.update(genes[top_idx].tolist())

    for idx, g in enumerate(genes):
        if g in label_genes:
            ax.annotate(
                g, (x[idx], y[idx]),
                xytext=(4, 3), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color="#0F172A",
            )

    ax.axhline(zs_th, linestyle="--", color="#64748B", lw=1.0)
    ax.axvline(fc_th, linestyle="--", color="#64748B", lw=1.0)
    ax.axvline(-fc_th, linestyle="--", color="#64748B", lw=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("avg_log2FC")
    ax.set_ylabel(f"scDNS Perturbation Score ({col_zs})")
    ax.set_title("Expression Change (log2FC) vs Network Perturbation (scDNS)")
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)
    ax.grid(alpha=0.22, linestyle=":")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


# =============================================================================
# 2. 2D Joint & Conditional Density Comparison (densityCompare + DREMI curves)
# =============================================================================
def _loess_1d(x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, span: float = 0.45) -> np.ndarray:
    """Zero-dependency tricube-weighted local linear regression (LOESS)."""
    n = len(x)
    k = max(3, int(np.ceil(span * n)))
    y_out = np.empty_like(x_eval, dtype=np.float64)
    for i, x0 in enumerate(x_eval):
        dists = np.abs(x - x0)
        h = np.partition(dists, min(k - 1, n - 1))[min(k - 1, n - 1)]
        h = max(h, 1e-8)
        u = np.clip(dists / (h * 1.001), 0.0, 1.0)
        w = (1.0 - u ** 3) ** 3
        sw = np.sum(w)
        if sw <= 1e-12:
            y_out[i] = float(np.mean(y))
            continue
        xm = np.sum(w * x) / sw
        ym = np.sum(w * y) / sw
        var_x = np.sum(w * (x - xm) ** 2)
        if var_x > 1e-12:
            slope = np.sum(w * (x - xm) * (y - ym)) / var_x
            y_out[i] = ym + slope * (x0 - xm)
        else:
            y_out[i] = ym
    return y_out


def _fit_conditional_curves(x: np.ndarray, y: np.ndarray, r2_threshold: float = 0.92) -> Dict[str, Any]:
    """Fit DREMI/DREVI response curves and select the simplest model reaching `r2_threshold`.

    Complexity order (parsimony-first): Linear -> Sigmoid -> Double Sigmoid -> LOESS.
    If no model reaches `r2_threshold`, falls back to the model with the highest R^2.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 4:
        return {"models": {}, "best_model": None}

    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    x_dense = np.linspace(x_min, x_max, 120)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    def _r2(y_pred: np.ndarray) -> float:
        if ss_tot <= 1e-12:
            return 0.0
        return float(1.0 - np.sum((y - y_pred) ** 2) / ss_tot)

    models: Dict[str, Dict[str, Any]] = {}

    # 1. Linear fit (2 params)
    try:
        coef = np.polyfit(x, y, 1)
        y_hat = np.polyval(coef, x)
        models["Linear"] = {
            "x_dense": x_dense,
            "y_dense": np.polyval(coef, x_dense),
            "r2": _r2(y_hat),
        }
    except Exception:
        pass

    # 2. Sigmoid fit (4 params, bounded slope to prevent step-function overfitting)
    y_span = y_max - y_min
    x_mid = float(np.median(x))
    corr_xy = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 1.0
    slope_sign = 1.0 if corr_xy >= 0 else -1.0
    if y_span > 1e-8:
        def _sig(xx, A, k, x0, B):
            z = np.clip(-k * (xx - x0), -60.0, 60.0)
            return A / (1.0 + np.exp(z)) + B

        try:
            p0 = [y_span, slope_sign * 0.5, x_mid, y_min]
            bounds = (
                [-2.0 * y_span, -2.5, x_min, y_min - y_span],
                [2.0 * y_span, 2.5, x_max, y_max + y_span],
            )
            popt, _ = curve_fit(_sig, x, y, p0=p0, bounds=bounds, maxfev=5000)
            y_hat = _sig(x, *popt)
            models["Sigmoid"] = {
                "x_dense": x_dense,
                "y_dense": _sig(x_dense, *popt),
                "r2": _r2(y_hat),
            }
        except Exception:
            pass

        # 3. Double Sigmoid fit (7 params, bounded to prevent edge spikes)
        def _dsig(xx, A1, k1, x01, A2, k2, x02, B):
            z1 = np.clip(-k1 * (xx - x01), -60.0, 60.0)
            z2 = np.clip(-k2 * (xx - x02), -60.0, 60.0)
            return A1 / (1.0 + np.exp(z1)) + A2 / (1.0 + np.exp(z2)) + B

        if len(x) >= 8:
            try:
                p0_d = [
                    y_span * 0.5, slope_sign * 0.6, float(np.quantile(x, 0.3)),
                    y_span * 0.5, slope_sign * 0.6, float(np.quantile(x, 0.7)),
                    y_min,
                ]
                bounds_d = (
                    [-1.5 * y_span, -2.5, x_min, -1.5 * y_span, -2.5, x_min, y_min - y_span],
                    [1.5 * y_span, 2.5, x_max, 1.5 * y_span, 2.5, x_max, y_max + y_span],
                )
                popt_d, _ = curve_fit(_dsig, x, y, p0=p0_d, bounds=bounds_d, maxfev=8000)
                y_hat_d = _dsig(x, *popt_d)
                models["Double Sigmoid"] = {
                    "x_dense": x_dense,
                    "y_dense": _dsig(x_dense, *popt_d),
                    "r2": _r2(y_hat_d),
                }
            except Exception:
                pass

    # 4. LOESS fit (non-parametric fallback)
    try:
        y_hat_l = _loess_1d(x, y, x, span=0.45)
        y_dense_l = _loess_1d(x, y, x_dense, span=0.45)
        models["LOESS"] = {
            "x_dense": x_dense,
            "y_dense": y_dense_l,
            "r2": _r2(y_hat_l),
        }
    except Exception:
        pass

    # Parsimony-first model selection: pick simplest model achieving r2 >= r2_threshold
    selected = None
    for m_name in ("Linear", "Sigmoid", "Double Sigmoid", "LOESS"):
        if m_name in models and models[m_name]["r2"] >= r2_threshold:
            selected = m_name
            break
    if selected is None and models:
        selected = max(models.keys(), key=lambda m: models[m]["r2"])
    return {"models": models, "best_model": selected}


def _extract_drevi_peaks(mat: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extract conditional-density ridge peaks along axis=0 (y|x) or axis=1 (x|y) in [0, nx] coords."""
    nx = mat.shape[0]
    xs, ys = [], []
    if axis == 0:
        # For each G1 column gx, find G2 row gy maximizing density
        for gx in range(nx):
            col = mat[:, gx]
            if float(np.max(col)) > 1e-12:
                gy = int(np.argmax(col))
                xs.append(gx + 0.5)
                ys.append(gy + 0.5)
    else:
        # For each G2 row gy, find G1 col gx maximizing density
        for gy in range(nx):
            row = mat[gy, :]
            if float(np.max(row)) > 1e-12:
                gx = int(np.argmax(row))
                xs.append(gy + 0.5)
                ys.append(gx + 0.5)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def plot_density_compare(
    scdns_obj,
    gene1: str,
    gene2: Optional[str] = None,
    edge_idx: Optional[int] = None,
    cmap: str = "magma",
    fit_curve: bool = True,
    curve_models: str = "all",
    r2_threshold: float = 0.92,
    show_delta: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot 2D joint density (DS) and DREVI conditional densities (cDS_1, cDS_2) comparing two conditions.

    When `show_delta=True` (default), renders a 3x3 layout:
    - Row 1: Condition A (shared color scale per column + DREMI curve fits)
    - Row 2: Condition B (shared color scale per column + DREMI curve fits)
    - Row 3: Δ (Condition B − Condition A) diverging heatmap with both conditions' best
             DREVI response curves overlaid to directly highlight the interaction shift.

    Parameters
    ----------
    fit_curve : bool, default True
        Overlay DREMI/DREVI conditional response curve fits (Linear, Sigmoid, Double Sigmoid, LOESS).
    curve_models : {'all', 'best'}, default 'all'
        'all' overlays all converged DREMI models with their R^2 values;
        'best' overlays only the highest-R^2 model.
    show_delta : bool, default True
        Add a 3rd comparison row showing (Condition B − Condition A) and overlaid response curves.
    """
    plt, _ = _require_matplotlib()
    net = scdns_obj.network.reset_index(drop=True)
    src = net.iloc[:, 0].astype(str)
    tgt = net.iloc[:, 1].astype(str)

    if edge_idx is None:
        if gene2 is not None:
            m = ((src == gene1) & (tgt == gene2)) | ((src == gene2) & (tgt == gene1))
            hits = np.where(m.to_numpy())[0]
            if len(hits) == 0:
                raise ValueError(f"Edge ({gene1}, {gene2}) not found in scdns_obj.network.")
            edge_idx = int(hits[0])
        else:
            m = (src == gene1) | (tgt == gene1)
            hits = np.where(m.to_numpy())[0]
            if len(hits) == 0:
                raise ValueError(f"Gene '{gene1}' not found in scdns_obj.network.")
            fused = _get_fused_edge_divergence(net)[hits]
            edge_idx = int(hits[np.argmax(fused)])

    g1 = str(net.iloc[edge_idx, 0])
    g2 = str(net.iloc[edge_idx, 1])
    nx = int(round(np.sqrt(scdns_obj.jdensity_a.shape[1])))

    ds_a, c1_a, c2_a = compute_conditional_density(scdns_obj.jdensity_a[edge_idx : edge_idx + 1], nx=nx)
    ds_b, c1_b, c2_b = compute_conditional_density(scdns_obj.jdensity_b[edge_idx : edge_idx + 1], nx=nx)

    m_ds_a, m_c1_a, m_c2_a = ds_a[0].reshape(nx, nx), c1_a[0].reshape(nx, nx), c2_a[0].reshape(nx, nx)
    m_ds_b, m_c1_b, m_c2_b = ds_b[0].reshape(nx, nx), c1_b[0].reshape(nx, nx), c2_b[0].reshape(nx, nx)

    # Shared vmax per column between Condition A and Condition B for direct visual comparability
    vmax_cols = [
        max(float(m_ds_a.max()), float(m_ds_b.max()), 1e-9),
        max(float(m_c1_a.max()), float(m_c1_b.max()), 1e-9),
        max(float(m_c2_a.max()), float(m_c2_b.max()), 1e-9),
    ]

    lbl_a, lbl_b = scdns_obj.uni_case[0], scdns_obj.uni_case[1]
    n_rows = 3 if show_delta else 2
    if figsize is None:
        figsize = (13.4, 10.6) if show_delta else (13.0, 7.6)

    curve_styles = {
        "Linear": {"color": "#38BDF8", "ls": "--", "lw": 1.5},
        "Sigmoid": {"color": "#22C55E", "ls": "-", "lw": 2.0},
        "Double Sigmoid": {"color": "#FACC15", "ls": "-.", "lw": 1.8},
        "LOESS": {"color": "#FFFFFF", "ls": ":", "lw": 2.0},
    }

    ticks = [0, 5, 10, 15, 20] if nx == 20 else np.linspace(0, nx, 5)
    fig, axes = plt.subplots(n_rows, 3, figsize=figsize, dpi=150)
    dremi_a, dremi_b, _, _ = _get_edge_dremi_pair(net, scdns_obj.uni_case)
    div_val = float(net.loc[edge_idx, "Div"])
    delta_dremi = dremi_b[edge_idx] - dremi_a[edge_idx]
    fig.suptitle(
        f"Condition Comparison ({lbl_a} vs {lbl_b}): {g1} — {g2}\n"
        f"Weighted JSD (Div) = {div_val:.3f}   |   "
        f"DREMI: {dremi_a[edge_idx]:.3f} ({lbl_a}) → {dremi_b[edge_idx]:.3f} ({lbl_b})   "
        f"[Δ = {delta_dremi:+.3f}]",
        fontsize=12.8, fontweight="bold", y=0.985,
    )

    col_titles = ["Joint Density (DS)", f"DREVI ({g2} | {g1})", f"DREVI ({g1} | {g2})"]
    row_mats = [
        [m_ds_a, m_c1_a, m_c2_a],
        [m_ds_b, m_c1_b, m_c2_b],
    ]
    row_labels = [lbl_a, lbl_b]
    row_colors = ["#0284C7", "#EA580C"]

    # Store selected curves and peak points per (row, col) for Row 3 overlay
    best_curves: Dict[Tuple[int, int], Dict[str, Any]] = {}
    peak_points: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    for r_idx in range(2):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            mat = row_mats[r_idx][c_idx]
            drevi_axis = None if c_idx == 0 else (c_idx - 1)

            im = ax.imshow(
                mat, origin="lower", aspect="equal", cmap=cmap,
                interpolation="bilinear", extent=[0, nx, 0, nx],
                vmin=0.0, vmax=vmax_cols[c_idx],
            )
            ax.set_xlim(0, nx)
            ax.set_ylim(0, nx)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11.0, fontweight="bold", pad=8)
            ax.set_xlabel(f"{g1} bin", fontsize=9.5)
            ax.set_ylabel(f"{g2} bin", fontsize=9.5)

            # Colored border accent to visually separate Condition A vs Condition B
            for sp in ax.spines.values():
                sp.set_edgecolor(row_colors[r_idx])
                sp.set_linewidth(2.0)

            # Left condition badge on column 0
            if c_idx == 0:
                ax.text(
                    -0.30, 0.5, row_labels[r_idx],
                    transform=ax.transAxes, rotation=90, va="center", ha="center",
                    fontsize=11.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=row_colors[r_idx], edgecolor="none"),
                )

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            if fit_curve and drevi_axis is not None:
                px, py = _extract_drevi_peaks(mat, axis=drevi_axis)
                if len(px) >= 4:
                    peak_points[(r_idx, c_idx)] = (px, py)
                    fit_res = _fit_conditional_curves(px, py, r2_threshold=r2_threshold)
                    models = fit_res["models"]
                    best = fit_res["best_model"]
                    if best is not None:
                        best_curves[(r_idx, c_idx)] = {"name": best, **models[best]}

                    if drevi_axis == 0:
                        ax.scatter(px, py, s=14, color="#FFFFFF", edgecolors="#0F172A", lw=0.5, alpha=0.85, zorder=4)
                    else:
                        ax.scatter(py, px, s=14, color="#FFFFFF", edgecolors="#0F172A", lw=0.5, alpha=0.85, zorder=4)

                    to_draw = list(models.keys()) if curve_models == "all" else ([best] if best else [])
                    for m_name in to_draw:
                        m_info = models[m_name]
                        st = curve_styles.get(m_name, {"color": "white", "ls": "-", "lw": 1.6})
                        xd = np.clip(m_info["x_dense"], 0.0, float(nx))
                        yd = np.clip(m_info["y_dense"], 0.0, float(nx))
                        lbl_txt = f"{m_name} ($R^2$={m_info['r2']:.2f})"
                        if m_name == best and curve_models == "all":
                            lbl_txt += "*"
                        if drevi_axis == 0:
                            ax.plot(xd, yd, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=lbl_txt, zorder=5)
                        else:
                            ax.plot(yd, xd, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=lbl_txt, zorder=5)
                    if to_draw:
                        ax.legend(
                            loc="upper left", fontsize=6.8, frameon=True,
                            facecolor=(0.06, 0.09, 0.16, 0.72), edgecolor="none", labelcolor="white",
                        )

    # Row 3: Direct Delta Comparison (Condition B - Condition A) + Overlaid Best Curves
    if show_delta:
        delta_mats = [m_ds_b - m_ds_a, m_c1_b - m_c1_a, m_c2_b - m_c2_a]
        for c_idx in range(3):
            ax = axes[2, c_idx]
            dmat = delta_mats[c_idx]
            lim = max(float(np.max(np.abs(dmat))), 1e-9)
            im = ax.imshow(
                dmat, origin="lower", aspect="equal", cmap="RdBu_r",
                interpolation="bilinear", extent=[0, nx, 0, nx],
                vmin=-lim, vmax=lim,
            )
            ax.set_xlim(0, nx)
            ax.set_ylim(0, nx)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xlabel(f"{g1} bin", fontsize=9.5)
            ax.set_ylabel(f"{g2} bin", fontsize=9.5)
            for sp in ax.spines.values():
                sp.set_edgecolor("#475569")
                sp.set_linewidth(1.8)

            if c_idx == 0:
                ax.text(
                    -0.30, 0.5, f"Δ ({lbl_b} − {lbl_a})",
                    transform=ax.transAxes, rotation=90, va="center", ha="center",
                    fontsize=10.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#334155", edgecolor="none"),
                )
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8.2)

            # Overlay both conditions' peak points and selected DREVI curves directly on Δ heatmap
            if fit_curve and c_idx in (1, 2):
                drevi_axis = c_idx - 1
                pts_a = peak_points.get((0, c_idx))
                pts_b = peak_points.get((1, c_idx))
                if pts_a is not None:
                    pxa, pya = pts_a
                    if drevi_axis == 0:
                        ax.scatter(pxa, pya, s=18, color="#0284C7", edgecolors="white", lw=0.6, alpha=0.92, zorder=6)
                    else:
                        ax.scatter(pya, pxa, s=18, color="#0284C7", edgecolors="white", lw=0.6, alpha=0.92, zorder=6)
                if pts_b is not None:
                    pxb, pyb = pts_b
                    if drevi_axis == 0:
                        ax.scatter(pxb, pyb, s=18, color="#EA580C", edgecolors="white", lw=0.6, alpha=0.92, zorder=6)
                    else:
                        ax.scatter(pyb, pxb, s=18, color="#EA580C", edgecolors="white", lw=0.6, alpha=0.92, zorder=6)

                ca = best_curves.get((0, c_idx))
                cb_curve = best_curves.get((1, c_idx))
                if ca is not None:
                    xa = np.clip(ca["x_dense"], 0.0, float(nx))
                    ya = np.clip(ca["y_dense"], 0.0, float(nx))
                    if drevi_axis == 0:
                        ax.plot(xa, ya, color="#0284C7", lw=2.4, label=f"{lbl_a} ({ca['name']})", zorder=5)
                    else:
                        ax.plot(ya, xa, color="#0284C7", lw=2.4, label=f"{lbl_a} ({ca['name']})", zorder=5)
                if cb_curve is not None:
                    xb = np.clip(cb_curve["x_dense"], 0.0, float(nx))
                    yb = np.clip(cb_curve["y_dense"], 0.0, float(nx))
                    if drevi_axis == 0:
                        ax.plot(xb, yb, color="#EA580C", lw=2.4, label=f"{lbl_b} ({cb_curve['name']})", zorder=5)
                    else:
                        ax.plot(yb, xb, color="#EA580C", lw=2.4, label=f"{lbl_b} ({cb_curve['name']})", zorder=5)
                if ca is not None and cb_curve is not None:
                    # Shade shift area between the two response curves over overlapping domain
                    x_lo = max(float(ca["x_dense"].min()), float(cb_curve["x_dense"].min()))
                    x_hi = min(float(ca["x_dense"].max()), float(cb_curve["x_dense"].max()))
                    if x_hi > x_lo:
                        xg = np.linspace(x_lo, x_hi, 80)
                        ya_i = np.clip(np.interp(xg, ca["x_dense"], ca["y_dense"]), 0.0, float(nx))
                        yb_i = np.clip(np.interp(xg, cb_curve["x_dense"], cb_curve["y_dense"]), 0.0, float(nx))
                        if drevi_axis == 0:
                            ax.fill_between(xg, ya_i, yb_i, color="#F59E0B", alpha=0.22, zorder=4)
                        else:
                            ax.fill_betweenx(xg, ya_i, yb_i, color="#F59E0B", alpha=0.22, zorder=4)
                if ca is not None or cb_curve is not None:
                    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88)

    plt.tight_layout(rect=[0.04, 0, 1, 0.93])
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes


# =============================================================================
# 2b. Multi-Edge DREVI Comparison for One Target Gene (Top-K Rewired Partners)
# =============================================================================
def plot_density_compare_multi(
    scdns_obj,
    gene: str,
    top_k: int = 5,
    partners: Optional[Sequence[str]] = None,
    sort_by: str = "fused_div",
    cmap: str = "magma",
    fit_curve: bool = True,
    curve_models: str = "best",
    r2_threshold: float = 0.92,
    show_delta: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Compare DREVI conditional densities & DREMI curve shifts across Top-K rewired edges of one gene.

    Always places the target `gene` on the x-axis (0–20) and each interacting partner on the y-axis (0–20)
    so conditional response shifts (`Partner | gene`) can be compared directly across columns.

    Parameters
    ----------
    gene : str
        Target gene symbol.
    top_k : int, default 5
        Number of top rewired partner edges to display (ignored if `partners` is explicitly provided).
    partners : sequence of str, optional
        Explicit partner gene symbols to plot with `gene`.
    sort_by : {'fused_div', 'div', 'delta_dremi'}, default 'fused_div'
        Ranking metric used to pick the top-K most changed edges.
    curve_models : {'best', 'all'}, default 'best'
        'best' overlays the highest-R^2 DREMI model (cleanest for multi-column grids);
        'all' overlays Linear, Sigmoid, Double Sigmoid, and LOESS curves.
    show_delta : bool, default True
        Add a 3rd row showing ΔDREVI (Condition B − Condition A) with both conditions' best curves overlaid.
    """
    plt, _ = _require_matplotlib()
    net = scdns_obj.network.reset_index(drop=True)
    src = net.iloc[:, 0].astype(str)
    tgt = net.iloc[:, 1].astype(str)
    mask = (src == gene) | (tgt == gene)
    hits = np.where(mask.to_numpy())[0]
    if len(hits) == 0:
        raise ValueError(f"Gene '{gene}' not found in scdns_obj.network.")

    lbl_a, lbl_b = scdns_obj.uni_case[0], scdns_obj.uni_case[1]
    fused_all = _get_fused_edge_divergence(net)
    d1a = net[f"DREMI_1_{lbl_a}"].to_numpy(dtype=np.float64)
    d2a = net[f"DREMI_2_{lbl_a}"].to_numpy(dtype=np.float64)
    d1b = net[f"DREMI_1_{lbl_b}"].to_numpy(dtype=np.float64)
    d2b = net[f"DREMI_2_{lbl_b}"].to_numpy(dtype=np.float64)

    records = []
    for idx in hits:
        gene_is_src = src.iloc[idx] == gene
        partner = tgt.iloc[idx] if gene_is_src else src.iloc[idx]
        # Conditional DREMI(Partner | gene): DREMI_1 if gene is src, DREMI_2 if gene is tgt
        dr_a = float(d1a[idx] if gene_is_src else d2a[idx])
        dr_b = float(d1b[idx] if gene_is_src else d2b[idx])
        records.append({
            "edge_idx": int(idx),
            "partner": str(partner),
            "gene_is_src": bool(gene_is_src),
            "fused_div": float(fused_all[idx]),
            "div": float(net.loc[idx, "Div"]),
            "dremi_a": dr_a,
            "dremi_b": dr_b,
            "delta_dremi": dr_b - dr_a,
            "abs_delta_dremi": abs(dr_b - dr_a),
        })
    rec_df = pd.DataFrame(records)

    if partners is not None:
        p_order = [str(p) for p in partners]
        rec_df = rec_df[rec_df["partner"].isin(p_order)].copy()
        rec_df["_ord"] = rec_df["partner"].map({p: i for i, p in enumerate(p_order)})
        rec_df = rec_df.sort_values("_ord").reset_index(drop=True)
    else:
        key_col = "abs_delta_dremi" if sort_by == "delta_dremi" else ("div" if sort_by == "div" else "fused_div")
        rec_df = rec_df.sort_values(key_col, ascending=False).head(int(top_k)).reset_index(drop=True)

    n_cols = len(rec_df)
    if n_cols == 0:
        raise ValueError(f"No matching partner edges found for gene '{gene}'.")

    nx = int(round(np.sqrt(scdns_obj.jdensity_a.shape[1])))
    ticks = [0, 5, 10, 15, 20] if nx == 20 else np.linspace(0, nx, 5)
    n_rows = 3 if show_delta else 2
    if figsize is None:
        figsize = (3.45 * n_cols + 1.1, 9.6 if show_delta else 6.6)

    curve_styles = {
        "Linear": {"color": "#38BDF8", "ls": "--", "lw": 1.4},
        "Sigmoid": {"color": "#22C55E", "ls": "-", "lw": 1.9},
        "Double Sigmoid": {"color": "#FACC15", "ls": "-.", "lw": 1.7},
        "LOESS": {"color": "#FFFFFF", "ls": ":", "lw": 1.8},
    }
    row_labels = [lbl_a, lbl_b]
    row_colors = ["#0284C7", "#EA580C"]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=150, squeeze=False)
    fig.suptitle(
        f"Multi-Edge DREVI Rewiring for {gene} (Top-{n_cols} Changed Interactions: {lbl_a} vs {lbl_b})",
        fontsize=13.2, fontweight="bold", y=0.985,
    )

    for c_idx, row in rec_df.iterrows():
        e_idx = int(row["edge_idx"])
        partner = str(row["partner"])
        gene_is_src = bool(row["gene_is_src"])

        _, c1_a, c2_a = compute_conditional_density(scdns_obj.jdensity_a[e_idx : e_idx + 1], nx=nx)
        _, c1_b, c2_b = compute_conditional_density(scdns_obj.jdensity_b[e_idx : e_idx + 1], nx=nx)

        # Orient matrix so x-axis = target `gene` and y-axis = `partner` (DREVI: Partner | gene)
        if gene_is_src:
            mat_a = c1_a[0].reshape(nx, nx)
            mat_b = c1_b[0].reshape(nx, nx)
        else:
            mat_a = c2_a[0].reshape(nx, nx).T
            mat_b = c2_b[0].reshape(nx, nx).T

        vmax = max(float(mat_a.max()), float(mat_b.max()), 1e-9)
        col_best: Dict[int, Dict[str, Any]] = {}
        col_peaks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        for r_idx, (mat, dr_val) in enumerate([(mat_a, row["dremi_a"]), (mat_b, row["dremi_b"])]):
            ax = axes[r_idx, c_idx]
            im = ax.imshow(
                mat, origin="lower", aspect="equal", cmap=cmap,
                interpolation="bilinear", extent=[0, nx, 0, nx], vmin=0.0, vmax=vmax,
            )
            ax.set_xlim(0, nx)
            ax.set_ylim(0, nx)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xlabel(f"{gene} bin", fontsize=8.8)
            ax.set_ylabel(f"{partner} bin", fontsize=8.8)

            if r_idx == 0:
                ax.set_title(
                    f"{gene} → {partner}\nDiv={row['div']:.2f} | ΔDREMI={row['delta_dremi']:+.2f}",
                    fontsize=9.8, fontweight="bold", pad=6,
                )

            for sp in ax.spines.values():
                sp.set_edgecolor(row_colors[r_idx])
                sp.set_linewidth(1.9)

            if c_idx == 0:
                ax.text(
                    -0.38, 0.5, row_labels[r_idx],
                    transform=ax.transAxes, rotation=90, va="center", ha="center",
                    fontsize=10.8, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor=row_colors[r_idx], edgecolor="none"),
                )

            # DREMI badge on bottom-right
            ax.text(
                0.96, 0.05, f"DREMI={dr_val:.3f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=(0.06, 0.09, 0.16, 0.72), edgecolor="none"),
            )

            if fit_curve:
                px, py = _extract_drevi_peaks(mat, axis=0)
                if len(px) >= 4:
                    col_peaks[r_idx] = (px, py)
                    fit_res = _fit_conditional_curves(px, py, r2_threshold=r2_threshold)
                    models = fit_res["models"]
                    best = fit_res["best_model"]
                    if best is not None:
                        col_best[r_idx] = {"name": best, **models[best]}
                    ax.scatter(px, py, s=11, color="#FFFFFF", edgecolors="#0F172A", lw=0.45, alpha=0.85, zorder=4)
                    to_draw = list(models.keys()) if curve_models == "all" else ([best] if best else [])
                    for m_name in to_draw:
                        m_info = models[m_name]
                        st = curve_styles.get(m_name, {"color": "#22C55E", "ls": "-", "lw": 1.8})
                        xd = np.clip(m_info["x_dense"], 0.0, float(nx))
                        yd = np.clip(m_info["y_dense"], 0.0, float(nx))
                        lbl_txt = f"{m_name} ($R^2$={m_info['r2']:.2f})"
                        ax.plot(xd, yd, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=lbl_txt, zorder=5)
                    if to_draw:
                        ax.legend(
                            loc="upper left", fontsize=6.4, frameon=True,
                            facecolor=(0.06, 0.09, 0.16, 0.72), edgecolor="none", labelcolor="white",
                        )

        # Row 3: ΔDREVI + Both Conditions' Best Curves Overlaid
        if show_delta:
            ax = axes[2, c_idx]
            dmat = mat_b - mat_a
            lim = max(float(np.max(np.abs(dmat))), 1e-9)
            ax.imshow(
                dmat, origin="lower", aspect="equal", cmap="RdBu_r",
                interpolation="bilinear", extent=[0, nx, 0, nx], vmin=-lim, vmax=lim,
            )
            ax.set_xlim(0, nx)
            ax.set_ylim(0, nx)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xlabel(f"{gene} bin", fontsize=8.8)
            ax.set_ylabel(f"{partner} bin", fontsize=8.8)
            for sp in ax.spines.values():
                sp.set_edgecolor("#475569")
                sp.set_linewidth(1.7)

            if c_idx == 0:
                ax.text(
                    -0.38, 0.5, f"Δ ({lbl_b} − {lbl_a})",
                    transform=ax.transAxes, rotation=90, va="center", ha="center",
                    fontsize=10.0, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor="#334155", edgecolor="none"),
                )

            ca = col_best.get(0)
            cb_curve = col_best.get(1)
            pts_a = col_peaks.get(0)
            pts_b = col_peaks.get(1)
            if fit_curve:
                if pts_a is not None:
                    ax.scatter(pts_a[0], pts_a[1], s=16, color="#0284C7", edgecolors="white", lw=0.55, alpha=0.92, zorder=6)
                if pts_b is not None:
                    ax.scatter(pts_b[0], pts_b[1], s=16, color="#EA580C", edgecolors="white", lw=0.55, alpha=0.92, zorder=6)
                if ca is not None:
                    ax.plot(
                        np.clip(ca["x_dense"], 0.0, float(nx)), np.clip(ca["y_dense"], 0.0, float(nx)),
                        color="#0284C7", lw=2.2, label=f"{lbl_a} ({ca['name']})", zorder=5,
                    )
                if cb_curve is not None:
                    ax.plot(
                        np.clip(cb_curve["x_dense"], 0.0, float(nx)), np.clip(cb_curve["y_dense"], 0.0, float(nx)),
                        color="#EA580C", lw=2.2, label=f"{lbl_b} ({cb_curve['name']})", zorder=5,
                    )
                if ca is not None and cb_curve is not None:
                    x_lo = max(float(ca["x_dense"].min()), float(cb_curve["x_dense"].min()))
                    x_hi = min(float(ca["x_dense"].max()), float(cb_curve["x_dense"].max()))
                    if x_hi > x_lo:
                        xg = np.linspace(x_lo, x_hi, 80)
                        ya_i = np.clip(np.interp(xg, ca["x_dense"], ca["y_dense"]), 0.0, float(nx))
                        yb_i = np.clip(np.interp(xg, cb_curve["x_dense"], cb_curve["y_dense"]), 0.0, float(nx))
                        ax.fill_between(xg, ya_i, yb_i, color="#F59E0B", alpha=0.24, zorder=4)
                if ca is not None or cb_curve is not None:
                    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88)

            ax.text(
                0.96, 0.05, f"Δ={row['delta_dremi']:+.3f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.8, fontweight="bold",
                color="#B91C1C" if row["delta_dremi"] >= 0 else "#1D4ED8",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
            )

    plt.tight_layout(rect=[0.04, 0, 1, 0.94])
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes


# =============================================================================
# 3. Single-Gene Single-Cell scZscore Embedding Plot
# =============================================================================
def plot_sc_zscore_embedding(
    scdns_obj,
    gene: str,
    embedding: Union[np.ndarray, Any],
    obsm_key: str = "X_umap",
    use_abs: bool = True,
    percentile_clip: float = 99.0,
    point_size: float = 12.0,
    cmap: Optional[str] = None,
    figsize: Tuple[float, float] = (11.2, 4.8),
    save_path: Optional[Union[str, Path]] = None,
):
    """Project a single gene's scZscore onto 2D embedding (UMAP) alongside condition violin plot."""
    plt, _ = _require_matplotlib()
    if scdns_obj.sc_zscore is None or gene not in scdns_obj.sc_zscore.index:
        raise KeyError(f"Gene '{gene}' not found in scdns_obj.sc_zscore (run Step 4 first or include gene in sig_gene).")

    coords = _extract_embedding(embedding, obsm_key=obsm_key)
    vals = scdns_obj.sc_zscore.loc[gene].to_numpy(dtype=np.float64)
    plot_vals = np.abs(vals) if use_abs else vals

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: 2D embedding scatter
    ax = axes[0]
    order = np.argsort(np.abs(plot_vals))
    if use_abs:
        vmax = float(np.percentile(plot_vals, percentile_clip)) if len(plot_vals) else 1.0
        sc = ax.scatter(
            coords[order, 0], coords[order, 1],
            c=plot_vals[order], s=point_size, cmap=cmap or "YlOrRd",
            vmin=0.0, vmax=max(vmax, 1e-6), alpha=0.88, edgecolors="none",
        )
    else:
        lim = float(np.percentile(np.abs(plot_vals), percentile_clip)) if len(plot_vals) else 1.0
        sc = ax.scatter(
            coords[order, 0], coords[order, 1],
            c=plot_vals[order], s=point_size, cmap=cmap or "RdBu_r",
            vmin=-max(lim, 1e-6), vmax=max(lim, 1e-6), alpha=0.88, edgecolors="none",
        )
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=f"|scZscore({gene})|" if use_abs else f"scZscore({gene})")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title(f"Single-Cell Network Perturbation: {gene}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Condition distribution violin + box
    ax2 = axes[1]
    groups = np.asarray(scdns_obj.group_label, dtype=str)
    uni = scdns_obj.uni_case[:2]
    g_vals = [plot_vals[groups == u] for u in uni]
    parts = ax2.violinplot(g_vals, showmeans=False, showmedians=True, widths=0.7)
    for pc, col in zip(parts["bodies"], ["#38BDF8", "#FB7185"]):
        pc.set_facecolor(col)
        pc.set_alpha(0.65)
    ax2.boxplot(g_vals, widths=0.18, showfliers=False, patch_artist=False)
    stat, pval = mannwhitneyu(g_vals[0], g_vals[1], alternative="two-sided")
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels([f"{uni[0]}\n(n={len(g_vals[0])})", f"{uni[1]}\n(n={len(g_vals[1])})"])
    ax2.set_ylabel(f"|scZscore({gene})|" if use_abs else f"scZscore({gene})")
    ax2.set_title(f"Condition Distribution (MWU p={pval:.2e})")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes


# =============================================================================
# 4. Gene-Set Single-Cell Perturbation Score Plot
# =============================================================================
def compute_geneset_sc_score(
    scdns_obj,
    genes: Sequence[str],
    agg: str = "mean_abs",
) -> pd.Series:
    """Aggregate single-cell scZscore across a gene set into one perturbation score per cell.

    Parameters
    ----------
    agg : 'mean_abs' (default), 'mean_signed', 'rms', or 'zscore_weighted'.
    """
    if scdns_obj.sc_zscore is None:
        raise RuntimeError("sc_zscore is None. Run `scdns_4_sc_contribution` first.")
    valid = [str(g) for g in genes if str(g) in scdns_obj.sc_zscore.index]
    if len(valid) == 0:
        raise ValueError("None of the requested genes are present in scdns_obj.sc_zscore.")
    mat = scdns_obj.sc_zscore.loc[valid].to_numpy(dtype=np.float64)

    if agg == "mean_abs":
        score = np.mean(np.abs(mat), axis=0)
    elif agg == "mean_signed":
        score = np.mean(mat, axis=0)
    elif agg == "rms":
        score = np.sqrt(np.mean(mat * mat, axis=0))
    elif agg == "zscore_weighted":
        zs_map = scdns_obj.zscore.set_index("Gene")["combined_z"]
        w = np.maximum(zs_map.reindex(valid).to_numpy(dtype=np.float64), 0.0)
        w = w / max(w.sum(), 1e-12)
        score = np.abs(mat).T @ w
    else:
        raise ValueError(f"Unsupported agg='{agg}'. Use 'mean_abs', 'mean_signed', 'rms', or 'zscore_weighted'.")
    return pd.Series(score, index=scdns_obj.cell_names, name="GeneSet_scDNS_Score")


def plot_geneset_sc_score(
    scdns_obj,
    genes: Sequence[str],
    embedding: Union[np.ndarray, Any],
    set_name: str = "Gene Set",
    obsm_key: str = "X_umap",
    agg: str = "mean_abs",
    group_labels: Optional[Sequence[str]] = None,
    percentile_clip: float = 99.0,
    point_size: float = 12.0,
    figsize: Tuple[float, float] = (11.5, 4.8),
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot gene-set single-cell perturbation score on 2D embedding + group violin comparison."""
    plt, _ = _require_matplotlib()
    score_s = compute_geneset_sc_score(scdns_obj, genes, agg=agg)
    vals = score_s.to_numpy(dtype=np.float64)
    valid_n = sum(1 for g in genes if str(g) in scdns_obj.sc_zscore.index)
    coords = _extract_embedding(embedding, obsm_key=obsm_key)

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    order = np.argsort(np.abs(vals))
    if agg == "mean_signed":
        lim = float(np.percentile(np.abs(vals), percentile_clip))
        sc = ax.scatter(
            coords[order, 0], coords[order, 1], c=vals[order], s=point_size,
            cmap="RdBu_r", vmin=-max(lim, 1e-6), vmax=max(lim, 1e-6), alpha=0.88, edgecolors="none",
        )
    else:
        vmax = float(np.percentile(vals, percentile_clip))
        sc = ax.scatter(
            coords[order, 0], coords[order, 1], c=vals[order], s=point_size,
            cmap="inferno", vmin=0.0, vmax=max(vmax, 1e-6), alpha=0.88, edgecolors="none",
        )
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=f"{set_name} ({agg})")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title(f"{set_name} Single-Cell Score ({valid_n} genes)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    grp = np.asarray(group_labels if group_labels is not None else scdns_obj.group_label, dtype=str)
    uni = np.sort(np.unique(grp))
    g_vals = [vals[grp == u] for u in uni]
    parts = ax2.violinplot(g_vals, showmeans=False, showmedians=True, widths=0.7)
    cmap_g = plt.get_cmap("tab10")
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(cmap_g(i % 10))
        pc.set_alpha(0.65)
    ax2.boxplot(g_vals, widths=0.18, showfliers=False)
    title_right = f"{set_name} by Group"
    if len(uni) == 2:
        _, pval = mannwhitneyu(g_vals[0], g_vals[1], alternative="two-sided")
        title_right += f" (MWU p={pval:.2e})"
    ax2.set_xticks(range(1, len(uni) + 1))
    ax2.set_xticklabels([f"{u}\n(n={len(v)})" for u, v in zip(uni, g_vals)], rotation=15 if len(uni) > 3 else 0)
    ax2.set_ylabel(f"{set_name} ({agg})")
    ax2.set_title(title_right)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes, score_s


# =============================================================================
# 5. Draggable Interactive Force-Directed HTML Network
# =============================================================================
def plot_interactive_network(
    scdns_obj,
    output_html: Union[str, Path] = "scdns_interactive_network.html",
    top_genes: Optional[int] = 40,
    genes: Optional[Sequence[str]] = None,
    include_neighbors: bool = False,
    top_edges: int = 250,
    col_zs: str = "combined_z",
    ident_up: Optional[str] = None,
    title: str = "pyscdns Interactive Perturbation Network",
) -> Path:
    """Export a self-contained draggable force-directed interactive HTML network.

    Parameters
    ----------
    genes : sequence of str, optional
        Custom user-selected gene set to visualize. When provided, overrides `top_genes`.
    include_neighbors : bool, default False
        When `genes` is provided:
        - `False`: show only interactions *within* the selected gene set (`src in genes AND tgt in genes`).
        - `True`: also include 1-hop interacting partner genes (`src in genes OR tgt in genes`), visually
          distinguishing selected core genes (highlighted ring) from 1-hop neighbors (toggleable in UI).

    Visual encoding:
    - **Edge thickness**: Fused divergence (`Div.chiSquare.LR + 0.5*(cDiv_D1 + cDiv_D2)`)
    - **Edge color**: ΔDREMI = `max_DREMI(Group B) - max_DREMI(Group A)` (Red = gain, Blue = loss)
    - **Node size**: Gene perturbation strength (`combined_z` / `col_zs`)
    - **Node color**: `avg_log2FC` (or toggleable to perturbation Z-score in the UI)
    """
    zs = scdns_obj.zscore.copy()
    if "avg_log2FC" not in zs.columns:
        lfc = _compute_log2fc(scdns_obj, ident_up=ident_up)
        zs["avg_log2FC"] = lfc.reindex(zs["Gene"]).to_numpy(dtype=np.float64)
    zs_idx = zs.set_index("Gene")

    net = scdns_obj.network.copy().reset_index(drop=True)
    fused_div = _get_fused_edge_divergence(net)
    dremi_a, dremi_b, lbl_a, lbl_b = _get_edge_dremi_pair(net, scdns_obj.uni_case)
    delta_dremi = dremi_b - dremi_a

    net["_fused_div"] = fused_div
    net["_dremi_a"] = dremi_a
    net["_dremi_b"] = dremi_b
    net["_delta_dremi"] = delta_dremi

    # Select node subset
    custom_mode = genes is not None
    if custom_mode:
        keep_genes = set(map(str, genes))
    elif top_genes is not None:
        keep_genes = set(zs.sort_values(col_zs, ascending=False).head(int(top_genes))["Gene"].astype(str))
    else:
        keep_genes = set(zs["Gene"].astype(str))

    src_s = net.iloc[:, 0].astype(str)
    tgt_s = net.iloc[:, 1].astype(str)
    if include_neighbors:
        sub_net = net[src_s.isin(keep_genes) | tgt_s.isin(keep_genes)].copy()
    else:
        sub_net = net[src_s.isin(keep_genes) & tgt_s.isin(keep_genes)].copy()
        if len(sub_net) == 0 and not custom_mode:
            sub_net = net[src_s.isin(keep_genes) | tgt_s.isin(keep_genes)].copy()

    sub_net = sub_net.sort_values("_fused_div", ascending=False).head(int(top_edges)).reset_index(drop=True)

    active_genes = sorted(set(sub_net.iloc[:, 0].astype(str)).union(set(sub_net.iloc[:, 1].astype(str))))
    if custom_mode and not include_neighbors:
        for g in sorted(keep_genes):
            if g in zs_idx.index and g not in active_genes:
                active_genes.append(g)
        active_genes = sorted(active_genes)

    g2i = {g: i for i, g in enumerate(active_genes)}

    nodes_payload = []
    for g in active_genes:
        if g in zs_idx.index:
            z_val = float(zs_idx.loc[g, col_zs])
            deg_val = int(zs_idx.loc[g, "degree"])
            lfc_val = float(zs_idx.loc[g, "avg_log2FC"])
            padj_val = float(zs_idx.loc[g, "p_adj"]) if "p_adj" in zs_idx.columns else np.nan
        else:
            z_val, deg_val, lfc_val, padj_val = 0.0, 1, 0.0, 1.0
        nodes_payload.append({
            "id": g,
            "z": round(z_val, 4),
            "degree": deg_val,
            "log2fc": round(lfc_val, 4),
            "padj": float(f"{padj_val:.3e}") if np.isfinite(padj_val) else 1.0,
            "is_selected": bool(g in keep_genes),
        })

    edges_payload = []
    for _, row in sub_net.iterrows():
        s = str(row.iloc[0])
        t = str(row.iloc[1])
        edges_payload.append({
            "source": g2i[s],
            "target": g2i[t],
            "source_name": s,
            "target_name": t,
            "fused_div": round(float(row["_fused_div"]), 4),
            "div": round(float(row["Div"]), 4),
            "dremi_a": round(float(row["_dremi_a"]), 4),
            "dremi_b": round(float(row["_dremi_b"]), 4),
            "delta_dremi": round(float(row["_delta_dremi"]), 4),
        })

    has_neighbors = any(not nd["is_selected"] for nd in nodes_payload)
    payload = {
        "title": title,
        "label_a": lbl_a,
        "label_b": lbl_b,
        "col_zs": col_zs,
        "has_neighbors": has_neighbors,
        "nodes": nodes_payload,
        "edges": edges_payload,
    }

    html = _INTERACTIVE_NETWORK_HTML.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


# =============================================================================
# 5b. Static Publication-Grade Perturbation Network (PNG / PDF / SVG)
# =============================================================================
def _fruchterman_reingold_layout(
    n_nodes: int,
    edges_idx: Sequence[Tuple[int, int, float]],
    seed: Optional[int] = 42,
    n_iter: int = 120,
) -> np.ndarray:
    """Deterministic pure-NumPy Fruchterman-Reingold force-directed layout fallback."""
    rng = np.random.default_rng(seed)
    if n_nodes == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if n_nodes == 1:
        return np.zeros((1, 2), dtype=np.float64)

    pos = rng.uniform(-1.0, 1.0, size=(n_nodes, 2))
    k_opt = 1.0 / np.sqrt(float(n_nodes))
    temp = 0.25
    for _ in range(n_iter):
        disp = np.zeros_like(pos)
        # Repulsive forces
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-6)
        rep = (k_opt * k_opt) / dist
        np.fill_diagonal(rep, 0.0)
        disp += np.sum(diff * (rep / dist)[:, :, None], axis=1)

        # Attractive forces along weighted edges
        for u, v, w in edges_idx:
            delta = pos[u] - pos[v]
            d = float(np.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + 1e-6))
            att = (d * d / k_opt) * (0.5 + 0.5 * w)
            step = (delta / d) * att
            disp[u] -= step
            disp[v] += step

        disp_len = np.sqrt(np.sum(disp * disp, axis=1, keepdims=True) + 1e-9)
        pos += (disp / disp_len) * np.minimum(disp_len, temp)
        pos -= pos.mean(axis=0, keepdims=True)
        temp *= 0.96

    scale = np.max(np.abs(pos))
    if scale > 1e-9:
        pos = pos / scale
    return pos


def plot_network(
    scdns_obj,
    top_genes: Optional[int] = 30,
    genes: Optional[Sequence[str]] = None,
    include_neighbors: bool = False,
    top_edges: int = 150,
    col_zs: str = "combined_z",
    node_color: str = "log2fc",
    layout: str = "spring",
    ident_up: Optional[str] = None,
    seed: Optional[int] = 42,
    figsize: Tuple[float, float] = (11.2, 8.6),
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot a static publication-grade perturbation network (PNG/PDF/SVG).

    Visual encoding matches `plot_interactive_network`:
    - **Edge width**: Fused divergence (`Div.chiSquare.LR + 0.5*(cDiv_D1 + cDiv_D2)`)
    - **Edge color**: ΔDREMI (`max_DREMI(B) - max_DREMI(A)`, Red = gain, Blue = loss)
    - **Node size**: Gene perturbation strength (`combined_z` / `col_zs`)
    - **Node color**: `avg_log2FC` (default) or `combined_z` (`node_color="z"`)
    - Supports custom gene sets (`genes=[...]`) and `include_neighbors=True/False`.
    """
    plt, mcolors = _require_matplotlib()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe

    zs = scdns_obj.zscore.copy()
    if "avg_log2FC" not in zs.columns:
        lfc = _compute_log2fc(scdns_obj, ident_up=ident_up)
        zs["avg_log2FC"] = lfc.reindex(zs["Gene"]).to_numpy(dtype=np.float64)
    zs_idx = zs.set_index("Gene")

    net = scdns_obj.network.copy().reset_index(drop=True)
    fused_div = _get_fused_edge_divergence(net)
    dremi_a, dremi_b, lbl_a, lbl_b = _get_edge_dremi_pair(net, scdns_obj.uni_case)
    net["_fused_div"] = fused_div
    net["_delta_dremi"] = dremi_b - dremi_a

    custom_mode = genes is not None
    if custom_mode:
        keep_genes = set(map(str, genes))
    elif top_genes is not None:
        keep_genes = set(zs.sort_values(col_zs, ascending=False).head(int(top_genes))["Gene"].astype(str))
    else:
        keep_genes = set(zs["Gene"].astype(str))

    src_s = net.iloc[:, 0].astype(str)
    tgt_s = net.iloc[:, 1].astype(str)
    if include_neighbors:
        sub_net = net[src_s.isin(keep_genes) | tgt_s.isin(keep_genes)].copy()
    else:
        sub_net = net[src_s.isin(keep_genes) & tgt_s.isin(keep_genes)].copy()
        if len(sub_net) == 0 and not custom_mode:
            sub_net = net[src_s.isin(keep_genes) | tgt_s.isin(keep_genes)].copy()
    sub_net = sub_net.sort_values("_fused_div", ascending=False).head(int(top_edges)).reset_index(drop=True)

    active_genes = sorted(set(sub_net.iloc[:, 0].astype(str)).union(set(sub_net.iloc[:, 1].astype(str))))
    if custom_mode and not include_neighbors:
        for g in sorted(keep_genes):
            if g in zs_idx.index and g not in active_genes:
                active_genes.append(g)
        active_genes = sorted(active_genes)

    g2i = {g: i for i, g in enumerate(active_genes)}
    n_nodes = len(active_genes)

    # Compute node positions
    max_div = float(sub_net["_fused_div"].max()) if len(sub_net) else 1.0
    edges_w = [
        (g2i[str(r.iloc[0])], g2i[str(r.iloc[1])], float(r["_fused_div"]) / max(max_div, 1e-9))
        for _, r in sub_net.iterrows()
    ]

    pos: Optional[np.ndarray] = None
    if layout == "circular":
        ang = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
        pos = np.column_stack([np.cos(ang), np.sin(ang)])
    else:
        try:
            import networkx as nx

            g_nx = nx.Graph()
            for i in range(n_nodes):
                g_nx.add_node(i)
            for u, v, w in edges_w:
                g_nx.add_edge(u, v, weight=0.3 + w)
            if layout == "kamada_kawai" and n_nodes > 1:
                pos_dict = nx.kamada_kawai_layout(g_nx)
            else:
                k_sp = 2.8 / np.sqrt(max(n_nodes, 1))
                pos_dict = nx.spring_layout(g_nx, weight="weight", k=k_sp, seed=seed, iterations=180)
            pos = np.array([pos_dict[i] for i in range(n_nodes)], dtype=np.float64)
            # If multiple disconnected components exist, gently pull distant tiny components closer
            comps = list(nx.connected_components(g_nx))
            if len(comps) > 1:
                main_comp = max(comps, key=len)
                main_pts = pos[list(main_comp)]
                main_r = max(float(np.max(np.linalg.norm(main_pts - main_pts.mean(axis=0), axis=1))), 0.3)
                main_c = main_pts.mean(axis=0)
                for c_idx, comp in enumerate([c for c in comps if c is not main_comp]):
                    c_list = list(comp)
                    c_pts = pos[c_list]
                    ang_c = 2.0 * np.pi * (c_idx + 0.35) / max(1, len(comps) - 1)
                    target_c = main_c + np.array([np.cos(ang_c), np.sin(ang_c)]) * (main_r * 1.28)
                    pos[c_list] = (c_pts - c_pts.mean(axis=0)) + target_c
        except Exception:
            pos = _fruchterman_reingold_layout(n_nodes, edges_w, seed=seed)

    # Node attributes
    node_z = np.array([float(zs_idx.loc[g, col_zs]) if g in zs_idx.index else 0.0 for g in active_genes])
    node_lfc = np.array([float(zs_idx.loc[g, "avg_log2FC"]) if g in zs_idx.index else 0.0 for g in active_genes])
    is_sel = np.array([g in keep_genes for g in active_genes], dtype=bool)
    has_neighbors = bool(np.any(~is_sel))

    z_pos = np.maximum(node_z, 0.0)
    z_max = max(float(z_pos.max()), 1.0)
    node_sizes = 110.0 + 720.0 * (z_pos / z_max)

    fig = plt.figure(figsize=figsize, dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.04, 0.08, 0.72, 0.82])
    ax.set_facecolor("white")

    # Draw edges with LineCollection (width = fused div, color = ΔDREMI)
    if len(sub_net) > 0:
        segs = np.array([[pos[g2i[str(r.iloc[0])]], pos[g2i[str(r.iloc[1])]]] for _, r in sub_net.iterrows()])
        ed_div = sub_net["_fused_div"].to_numpy(dtype=np.float64)
        ed_delta = sub_net["_delta_dremi"].to_numpy(dtype=np.float64)
        lim_d = max(float(np.percentile(np.abs(ed_delta), 98)), 0.1)
        ed_widths = 0.7 + 3.8 * (ed_div / max(max_div, 1e-9))
        norm_ed = mcolors.TwoSlopeNorm(vmin=-lim_d, vcenter=0.0, vmax=lim_d)
        lc = LineCollection(segs, cmap="RdBu_r", norm=norm_ed, linewidths=ed_widths, alpha=0.68, zorder=1)
        lc.set_array(ed_delta)
        ax.add_collection(lc)
        cax_e = fig.add_axes([0.79, 0.54, 0.022, 0.30])
        cbar_e = fig.colorbar(lc, cax=cax_e)
        cbar_e.set_label(f"Edge ΔDREMI ({lbl_b} − {lbl_a})", fontsize=9.2)
        cbar_e.ax.tick_params(labelsize=8.2)

    # Draw nodes
    if node_color == "z":
        norm_nd = mcolors.Normalize(vmin=float(node_z.min()), vmax=max(float(node_z.max()), float(node_z.min()) + 1e-6))
        cmap_nd = "YlOrRd"
        c_vals = node_z
        c_lbl = f"Node {col_zs}"
    else:
        lim_lfc = max(float(np.max(np.abs(node_lfc))), 0.5)
        norm_nd = mcolors.TwoSlopeNorm(vmin=-lim_lfc, vcenter=0.0, vmax=lim_lfc)
        cmap_nd = "coolwarm"
        c_vals = node_lfc
        c_lbl = "Node avg_log2FC"

    edge_cols = ["#F59E0B" if (has_neighbors and s) else "#1E293B" for s in is_sel]
    edge_lws = [2.6 if (has_neighbors and s) else 0.9 for s in is_sel]
    sc = ax.scatter(
        pos[:, 0], pos[:, 1], s=node_sizes, c=c_vals, cmap=cmap_nd, norm=norm_nd,
        edgecolors=edge_cols, linewidths=edge_lws, alpha=0.94, zorder=3,
    )
    cax_n = fig.add_axes([0.79, 0.14, 0.022, 0.30])
    cbar_n = fig.colorbar(sc, cax=cax_n)
    cbar_n.set_label(c_lbl, fontsize=9.2)
    cbar_n.ax.tick_params(labelsize=8.2)

    # Node labels with crisp white halo; when dense with neighbors, label all selected + top 15 neighbors
    halo = [pe.withStroke(linewidth=2.8, foreground="white")]
    label_mask = np.ones(n_nodes, dtype=bool)
    if has_neighbors and n_nodes > 28:
        nbr_idx = np.where(~is_sel)[0]
        top_nbr = nbr_idx[np.argsort(-node_z[nbr_idx])[:15]]
        label_mask = is_sel.copy()
        label_mask[top_nbr] = True

    span_y = max(float(pos[:, 1].max() - pos[:, 1].min()), 0.5)
    for i, g in enumerate(active_genes):
        if not label_mask[i]:
            continue
        fw = "bold" if (not has_neighbors or is_sel[i]) else "normal"
        fs = 9.5 if (not has_neighbors or is_sel[i]) else 8.0
        col_txt = "#0F172A" if (not has_neighbors or is_sel[i]) else "#475569"
        ax.text(
            pos[i, 0], pos[i, 1] + 0.028 * span_y, g,
            ha="center", va="bottom", fontsize=fs, fontweight=fw, color=col_txt,
            path_effects=halo, zorder=5 if is_sel[i] else 4,
        )

    # Legend for node size & selected vs neighbor
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markeredgecolor="#1E293B",
               markersize=6, label=f"Low {col_zs}"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markeredgecolor="#1E293B",
               markersize=12, label=f"High {col_zs} ({z_max:.1f})"),
        Line2D([0], [0], color="#64748B", lw=1.0, label="Thin edge: low Div"),
        Line2D([0], [0], color="#64748B", lw=3.8, label="Thick edge: high Div"),
    ]
    if has_neighbors:
        handles.insert(0, Line2D([0], [0], marker="o", color="w", markerfacecolor="#E2E8F0",
                                 markeredgecolor="#F59E0B", markeredgewidth=2.2, markersize=9, label="Selected Gene Set"))
        handles.insert(1, Line2D([0], [0], marker="o", color="w", markerfacecolor="#E2E8F0",
                                 markeredgecolor="#1E293B", markeredgewidth=1.0, markersize=8, label="1-hop Neighbor"))
    ax.legend(handles=handles, loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    pad_x = max(float(pos[:, 0].max() - pos[:, 0].min()) * 0.14, 0.18)
    pad_y = max(float(pos[:, 1].max() - pos[:, 1].min()) * 0.14, 0.18)
    ax.set_xlim(float(pos[:, 0].min()) - pad_x, float(pos[:, 0].max()) + pad_x)
    ax.set_ylim(float(pos[:, 1].min()) - pad_y, float(pos[:, 1].max()) + pad_y)
    ax.axis("off")
    ax.set_title(
        title or f"scDNS Perturbation Network ({lbl_a} vs {lbl_b} | {n_nodes} genes, {len(sub_net)} edges)",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


# =============================================================================
# 6. Edge-Level DREMI Rewiring Quadrant (Gain vs Loss vs Rewired)
# =============================================================================
def plot_rewiring_quadrant(
    scdns_obj,
    top_label: int = 10,
    figsize: Tuple[float, float] = (8.0, 6.6),
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot edge-level max_DREMI(A) vs max_DREMI(B) colored by ΔDREMI and sized by fused divergence."""
    plt, _ = _require_matplotlib()
    net = scdns_obj.network.reset_index(drop=True)
    dremi_a, dremi_b, lbl_a, lbl_b = _get_edge_dremi_pair(net, scdns_obj.uni_case)
    delta = dremi_b - dremi_a
    fused = _get_fused_edge_divergence(net)

    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    lim_c = float(np.percentile(np.abs(delta), 98)) if len(delta) else 0.5
    lim_c = max(lim_c, 0.1)
    sizes = 10.0 + 60.0 * (fused - fused.min()) / max(fused.max() - fused.min(), 1e-9)

    sc = ax.scatter(
        dremi_a, dremi_b, c=delta, s=sizes, cmap="RdBu_r",
        vmin=-lim_c, vmax=lim_c, alpha=0.72, edgecolors="none",
    )
    max_v = max(float(dremi_a.max()), float(dremi_b.max())) * 1.05
    ax.plot([0, max_v], [0, max_v], "--", color="#334155", lw=1.1)

    # Annotate top rewired edges
    score_rank = fused * (1.0 + np.abs(delta))
    top_idx = np.argsort(-score_rank)[: min(int(top_label), len(net))]
    for i in top_idx:
        lbl = f"{net.iloc[i, 0]}–{net.iloc[i, 1]}"
        ax.annotate(lbl, (dremi_a[i], dremi_b[i]), xytext=(4, 3), textcoords="offset points", fontsize=8.0, color="#0F172A")

    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=f"ΔDREMI ({lbl_b} − {lbl_a})")
    ax.set_xlabel(f"max DREMI in {lbl_a}")
    ax.set_ylabel(f"max DREMI in {lbl_b}")
    ax.set_title(f"Edge Rewiring Quadrant (n={len(net)} edges; size = fused divergence)")
    ax.text(0.03, 0.95, f"Gain in {lbl_b} (ΔDREMI > 0)", transform=ax.transAxes, va="top", color="#B91C1C", fontsize=9.2, fontweight="bold")
    ax.text(0.97, 0.04, f"Loss in {lbl_b} (ΔDREMI < 0)", transform=ax.transAxes, ha="right", color="#1D4ED8", fontsize=9.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linestyle=":")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


# =============================================================================
# 7. Single-Gene Partner Rewiring Decomposition (Lollipop + DREMI Dumbbell)
# =============================================================================
def plot_gene_ego_rewiring(
    scdns_obj,
    gene: str,
    top_k: int = 15,
    figsize: Tuple[float, float] = (11.5, 5.8),
    save_path: Optional[Union[str, Path]] = None,
):
    """Decompose a gene's perturbation score into its top rewired interaction partners."""
    plt, _ = _require_matplotlib()
    net = scdns_obj.network.reset_index(drop=True)
    src = net.iloc[:, 0].astype(str)
    tgt = net.iloc[:, 1].astype(str)
    mask = (src == gene) | (tgt == gene)
    if not np.any(mask):
        raise ValueError(f"Gene '{gene}' has no edges in scdns_obj.network.")

    sub = net.loc[mask].copy()
    sub["partner"] = np.where(sub.iloc[:, 0].astype(str) == gene, sub.iloc[:, 1].astype(str), sub.iloc[:, 0].astype(str))
    sub["fused_div"] = _get_fused_edge_divergence(sub)
    da, db, lbl_a, lbl_b = _get_edge_dremi_pair(sub, scdns_obj.uni_case)
    sub["dremi_a"] = da
    sub["dremi_b"] = db
    sub["delta"] = db - da

    sub = sub.sort_values("fused_div", ascending=False).head(int(top_k)).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(sub))

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=150, sharey=True)
    fig.suptitle(f"Ego-Network Rewiring Decomposition: {gene} (Top-{len(sub)} Partners)", fontsize=12.5, fontweight="bold")

    # Left: Fused divergence lollipop
    ax = axes[0]
    cols = np.where(sub["delta"] >= 0, "#DC2626", "#2563EB")
    ax.hlines(y, 0, sub["fused_div"], color=cols, lw=2.0, alpha=0.8)
    ax.scatter(sub["fused_div"], y, color=cols, s=55, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["partner"], fontsize=9.5)
    ax.set_xlabel("Fused Edge Divergence")
    ax.set_title("A. Edge Divergence Contribution")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle=":")

    # Right: DREMI_A -> DREMI_B dumbbell
    ax2 = axes[1]
    for i in range(len(sub)):
        c = "#DC2626" if sub.loc[i, "delta"] >= 0 else "#2563EB"
        ax2.plot([sub.loc[i, "dremi_a"], sub.loc[i, "dremi_b"]], [y[i], y[i]], color=c, lw=2.0, alpha=0.8)
    ax2.scatter(sub["dremi_a"], y, color="#0284C7", s=48, zorder=3, label=lbl_a)
    ax2.scatter(sub["dremi_b"], y, color="#EA580C", s=48, zorder=3, label=lbl_b)
    ax2.set_xlabel("max DREMI")
    ax2.set_title(f"B. Interaction Strength Shift ({lbl_a} → {lbl_b})")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", alpha=0.25, linestyle=":")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes


# =============================================================================
# 8. Single-Cell scZscore Heatmap (Top Genes x Cells Grouped by Condition/Subtype)
# =============================================================================
def plot_sc_zscore_heatmap(
    scdns_obj,
    top_genes: int = 20,
    genes: Optional[Sequence[str]] = None,
    cell_groups: Optional[Sequence[str]] = None,
    use_abs: bool = False,
    figsize: Tuple[float, float] = (10.5, 6.2),
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot Top perturbed genes x cells scZscore heatmap ordered by condition or cell subtype."""
    plt, _ = _require_matplotlib()
    if scdns_obj.sc_zscore is None:
        raise RuntimeError("sc_zscore is None. Run `scdns_4_sc_contribution` first.")

    if genes is not None:
        sel_genes = [str(g) for g in genes if str(g) in scdns_obj.sc_zscore.index]
    else:
        zs_order = scdns_obj.zscore.sort_values("combined_z", ascending=False)["Gene"].astype(str)
        sel_genes = [g for g in zs_order if g in scdns_obj.sc_zscore.index][: int(top_genes)]

    grp = np.asarray(cell_groups if cell_groups is not None else scdns_obj.group_label, dtype=str)
    uni_grp = np.sort(np.unique(grp))
    cell_order = np.concatenate([np.where(grp == u)[0] for u in uni_grp])
    mat = scdns_obj.sc_zscore.loc[sel_genes].to_numpy(dtype=np.float64)[:, cell_order]
    if use_abs:
        mat = np.abs(mat)

    # Row-wise z-scaling for crisp visualization
    row_std = np.std(mat, axis=1, keepdims=True)
    mat_scaled = (mat - mat.mean(axis=1, keepdims=True)) / np.where(row_std > 1e-12, row_std, 1.0)

    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    im = ax.imshow(mat_scaled, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, interpolation="nearest")

    # Group boundary lines & top labels
    cum = 0
    for idx, u in enumerate(uni_grp):
        n_u = int(np.sum(grp == u))
        if idx > 0:
            ax.axvline(cum - 0.5, color="#0F172A", lw=1.5)
        ax.text(cum + n_u / 2.0, -0.8, f"{u} (n={n_u})", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
        cum += n_u

    ax.set_yticks(np.arange(len(sel_genes)))
    ax.set_yticklabels(sel_genes, fontsize=9.0)
    ax.set_xticks([])
    ax.set_xlabel("Cells (ordered by group)")
    ax.set_title("Single-Cell Perturbation Profile (Row-Scaled scZscore)", pad=22, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Row-scaled scZscore")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


# =============================================================================
# Self-Contained Interactive Force-Directed Network HTML Template (Zero CDN)
# =============================================================================
_INTERACTIVE_NETWORK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>pyscdns Interactive Network</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; overflow: hidden; }
  #toolbar {
    position: fixed; top: 12px; left: 12px; z-index: 20;
    background: rgba(15, 23, 42, 0.92); border: 1px solid #334155; border-radius: 10px;
    padding: 12px 14px; width: 310px; backdrop-filter: blur(8px);
    box-shadow: 0 10px 30px rgba(0,0,0,0.45);
  }
  #toolbar h1 { font-size: 14px; font-weight: 700; color: #f8fafc; margin-bottom: 6px; }
  .sub { font-size: 11px; color: #94a3b8; margin-bottom: 10px; line-height: 1.4; }
  .ctrl { margin-bottom: 9px; font-size: 12px; }
  .ctrl label { display: flex; justify-content: space-between; margin-bottom: 3px; color: #cbd5e1; }
  .ctrl input[type="range"] { width: 100%; accent-color: #38bdf8; }
  .ctrl input[type="text"], .ctrl select {
    width: 100%; padding: 5px 8px; border-radius: 6px; border: 1px solid #475569;
    background: #1e293b; color: #f8fafc; font-size: 12px;
  }
  .btn-row { display: flex; gap: 6px; margin-top: 8px; }
  button {
    flex: 1; padding: 6px 8px; border-radius: 6px; border: 1px solid #475569;
    background: #1e293b; color: #f1f5f9; font-size: 11.5px; cursor: pointer;
  }
  button:hover { background: #334155; }
  #legend {
    position: fixed; bottom: 12px; left: 12px; z-index: 20;
    background: rgba(15, 23, 42, 0.92); border: 1px solid #334155; border-radius: 10px;
    padding: 10px 14px; font-size: 11.5px; color: #cbd5e1;
  }
  .grad { height: 10px; width: 180px; border-radius: 4px; margin: 4px 0;
          background: linear-gradient(90deg, #2563eb, #e2e8f0, #dc2626); }
  .grad-lbl { display: flex; justify-content: space-between; font-size: 10.5px; color: #94a3b8; }
  #tooltip {
    position: fixed; pointer-events: none; z-index: 30; display: none;
    background: rgba(15, 23, 42, 0.96); border: 1px solid #475569; border-radius: 8px;
    padding: 8px 10px; font-size: 12px; color: #f8fafc; max-width: 260px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }
  canvas { display: block; width: 100vw; height: 100vh; cursor: grab; }
  canvas:active { cursor: grabbing; }
</style>
</head>
<body>
<div id="toolbar">
  <h1 id="title">pyscdns Interactive Network</h1>
  <div class="sub" id="subtitle">Drag nodes to rearrange (double-click to unpin). Scroll to zoom, drag background to pan.</div>
  <div class="ctrl">
    <label><span>Search Gene</span></label>
    <input id="searchBox" type="text" placeholder="Type gene symbol (e.g. RPL22)..." />
  </div>
  <div class="ctrl">
    <label><span>Min Fused Divergence</span><span id="divVal">0.00</span></label>
    <input id="divSlider" type="range" min="0" max="10" step="0.05" value="0" />
  </div>
  <div class="ctrl">
    <label><span>Min |ΔDREMI|</span><span id="dremiVal">0.00</span></label>
    <input id="dremiSlider" type="range" min="0" max="1" step="0.01" value="0" />
  </div>
  <div class="ctrl">
    <label><span>Node Color</span></label>
    <select id="nodeColorMode">
      <option value="log2fc">avg_log2FC (Blue Down ↔ Red Up)</option>
      <option value="z">Perturbation Strength (combined_z)</option>
    </select>
  </div>
  <div class="ctrl" id="neighborCtrl" style="display:none;">
    <label style="justify-content:flex-start; gap:7px; cursor:pointer;">
      <input id="chkNeighbors" type="checkbox" checked />
      <span>Show 1-hop Interacting Neighbors</span>
    </label>
  </div>
  <div class="btn-row">
    <button id="btnReset">Reset View</button>
    <button id="btnUnpin">Unpin All</button>
    <button id="btnPng">Export PNG</button>
  </div>
</div>

<div id="legend">
  <div><b>Edge Width</b>: Fused Divergence &nbsp;|&nbsp; <b>Node Size</b>: Gene Perturbation (Z)</div>
  <div style="margin-top:6px;"><b>Edge Color</b>: ΔDREMI (<span id="lblB">B</span> − <span id="lblA">A</span>)</div>
  <div class="grad"></div>
  <div class="grad-lbl"><span>Loss (−)</span><span>0</span><span>Gain (+)</span></div>
</div>

<div id="tooltip"></div>
<canvas id="netCanvas"></canvas>

<script>
const DATA = __DATA_JSON__;
document.getElementById("title").textContent = DATA.title;
document.getElementById("lblA").textContent = DATA.label_a;
document.getElementById("lblB").textContent = DATA.label_b;

const canvas = document.getElementById("netCanvas");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");

let W = window.innerWidth, H = window.innerHeight;
function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resize);
resize();

// Initialize node positions in a circle
const nodes = DATA.nodes.map((n, i) => {
  const ang = (2 * Math.PI * i) / Math.max(1, DATA.nodes.length);
  const rad = Math.min(W, H) * 0.28;
  return { ...n, x: W / 2 + rad * Math.cos(ang), y: H / 2 + rad * Math.sin(ang), vx: 0, vy: 0, fx: null, fy: null };
});
const edges = DATA.edges;

const maxZ = Math.max(...nodes.map(n => Math.max(0, n.z)), 1);
const minZ = Math.min(...nodes.map(n => n.z), 0);
const maxLfc = Math.max(...nodes.map(n => Math.abs(n.log2fc)), 0.5);
const maxDiv = Math.max(...edges.map(e => e.fused_div), 1);
const maxDremi = Math.max(...edges.map(e => Math.abs(e.delta_dremi)), 0.1);

const divSlider = document.getElementById("divSlider");
divSlider.max = maxDiv.toFixed(2);
const dremiSlider = document.getElementById("dremiSlider");
dremiSlider.max = maxDremi.toFixed(2);

let minDivTh = 0, minDremiTh = 0, searchQuery = "", nodeColorMode = "log2fc", showNeighbors = true;
if (DATA.has_neighbors) {
  document.getElementById("neighborCtrl").style.display = "block";
  document.getElementById("chkNeighbors").onchange = e => { showNeighbors = e.target.checked; };
}
function isNodeVisible(nd) { return showNeighbors || nd.is_selected; }
function isEdgeVisible(ed) {
  if (ed.fused_div < minDivTh || Math.abs(ed.delta_dremi) < minDremiTh) return false;
  return isNodeVisible(nodes[ed.source]) && isNodeVisible(nodes[ed.target]);
}
divSlider.oninput = () => { minDivTh = parseFloat(divSlider.value); document.getElementById("divVal").textContent = minDivTh.toFixed(2); };
dremiSlider.oninput = () => { minDremiTh = parseFloat(dremiSlider.value); document.getElementById("dremiVal").textContent = minDremiTh.toFixed(2); };
document.getElementById("searchBox").oninput = e => { searchQuery = e.target.value.trim().toLowerCase(); };
document.getElementById("nodeColorMode").onchange = e => { nodeColorMode = e.target.value; };

function lerp(a, b, t) { return a + (b - a) * t; }
function divergingColor(val, lim) {
  const t = Math.max(-1, Math.min(1, val / lim));
  let r, g, b;
  if (t >= 0) {
    r = Math.round(lerp(226, 220, t)); g = Math.round(lerp(232, 38, t)); b = Math.round(lerp(240, 38, t));
  } else {
    const u = -t;
    r = Math.round(lerp(226, 37, u)); g = Math.round(lerp(232, 99, u)); b = Math.round(lerp(240, 235, u));
  }
  return `rgb(${r},${g},${b})`;
}
function nodeRadius(n) {
  const norm = Math.max(0, n.z) / maxZ;
  return 7 + 16 * Math.sqrt(norm);
}
function nodeFill(n) {
  if (nodeColorMode === "z") {
    const t = Math.max(0, Math.min(1, (n.z - minZ) / Math.max(maxZ - minZ, 1e-6)));
    return `rgb(${Math.round(lerp(56, 249, t))},${Math.round(lerp(189, 115, t))},${Math.round(lerp(248, 22, t))})`;
  }
  return divergingColor(n.log2fc, maxLfc);
}

// Camera transform
let cam = { x: 0, y: 0, k: 1 };
function toWorld(sx, sy) { return { x: (sx - cam.x) / cam.k, y: (sy - cam.y) / cam.k }; }

document.getElementById("btnReset").onclick = () => { cam = { x: 0, y: 0, k: 1 }; };
document.getElementById("btnUnpin").onclick = () => { nodes.forEach(n => { n.fx = null; n.fy = null; }); };
document.getElementById("btnPng").onclick = () => {
  const a = document.createElement("a");
  a.download = "pyscdns_network.png";
  a.href = canvas.toDataURL("image/png");
  a.click();
};

// Mouse interaction
let dragNode = null, isPanning = false, panStart = { x: 0, y: 0 }, hoverNode = null, hoverEdge = null;

function findNode(wx, wy) {
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    if (!isNodeVisible(n)) continue;
    const r = nodeRadius(n) + 3;
    if ((wx - n.x) ** 2 + (wy - n.y) ** 2 <= r * r) return n;
  }
  return null;
}
function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const l2 = dx * dx + dy * dy;
  if (l2 === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / l2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

canvas.addEventListener("mousedown", e => {
  const w = toWorld(e.clientX, e.clientY);
  const hit = findNode(w.x, w.y);
  if (hit) {
    dragNode = hit;
    hit.fx = hit.x; hit.fy = hit.y;
  } else {
    isPanning = true;
    panStart = { x: e.clientX - cam.x, y: e.clientY - cam.y };
  }
});
window.addEventListener("mousemove", e => {
  const w = toWorld(e.clientX, e.clientY);
  if (dragNode) {
    dragNode.fx = w.x; dragNode.fy = w.y;
    dragNode.x = w.x; dragNode.y = w.y;
    return;
  }
  if (isPanning) {
    cam.x = e.clientX - panStart.x;
    cam.y = e.clientY - panStart.y;
    return;
  }
  hoverNode = findNode(w.x, w.y);
  hoverEdge = null;
  if (!hoverNode) {
    let bestD = 7 / cam.k;
    for (const ed of edges) {
      if (!isEdgeVisible(ed)) continue;
      const a = nodes[ed.source], b = nodes[ed.target];
      const d = distToSegment(w.x, w.y, a.x, a.y, b.x, b.y);
      if (d < bestD) { bestD = d; hoverEdge = ed; }
    }
  }
  if (hoverNode) {
    tooltip.style.display = "block";
    tooltip.style.left = (e.clientX + 14) + "px";
    tooltip.style.top = (e.clientY + 14) + "px";
    const roleTag = DATA.has_neighbors
      ? (hoverNode.is_selected ? '<span style="color:#facc15;"> [Selected Gene Set]</span>' : '<span style="color:#94a3b8;"> [1-hop Neighbor]</span>')
      : "";
    tooltip.innerHTML = `<b>${hoverNode.id}</b>${roleTag}<br/>${DATA.col_zs}: <b>${hoverNode.z}</b><br/>log2FC: ${hoverNode.log2fc}<br/>Degree: ${hoverNode.degree}<br/>p_adj: ${hoverNode.padj}`;
  } else if (hoverEdge) {
    tooltip.style.display = "block";
    tooltip.style.left = (e.clientX + 14) + "px";
    tooltip.style.top = (e.clientY + 14) + "px";
    tooltip.innerHTML = `<b>${hoverEdge.source_name} — ${hoverEdge.target_name}</b><br/>Fused Div: <b>${hoverEdge.fused_div}</b> (Div: ${hoverEdge.div})<br/>ΔDREMI: <b>${hoverEdge.delta_dremi >= 0 ? "+" : ""}${hoverEdge.delta_dremi}</b><br/>${DATA.label_a}: ${hoverEdge.dremi_a} → ${DATA.label_b}: ${hoverEdge.dremi_b}`;
  } else {
    tooltip.style.display = "none";
  }
});
window.addEventListener("mouseup", () => { dragNode = null; isPanning = false; });
canvas.addEventListener("dblclick", e => {
  const w = toWorld(e.clientX, e.clientY);
  const hit = findNode(w.x, w.y);
  if (hit) { hit.fx = null; hit.fy = null; }
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  const mx = e.clientX, my = e.clientY;
  cam.x = mx - (mx - cam.x) * factor;
  cam.y = my - (my - cam.y) * factor;
  cam.k = Math.max(0.2, Math.min(5.0, cam.k * factor));
}, { passive: false });

// Force-directed physics step
function stepPhysics() {
  const n = nodes.length;
  const repulsion = 3600;
  for (let i = 0; i < n; i++) {
    const a = nodes[i];
    // Weak center gravity
    a.vx += (W / 2 - a.x) * 0.0015;
    a.vy += (H / 2 - a.y) * 0.0015;
    for (let j = i + 1; j < n; j++) {
      const b = nodes[j];
      let dx = a.x - b.x, dy = a.y - b.y;
      let d2 = dx * dx + dy * dy + 25;
      let f = repulsion / d2;
      let d = Math.sqrt(d2);
      let fx = (dx / d) * f, fy = (dy / d) * f;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }
  }
  for (const ed of edges) {
    if (!isEdgeVisible(ed)) continue;
    const a = nodes[ed.source], b = nodes[ed.target];
    let dx = b.x - a.x, dy = b.y - a.y;
    let d = Math.hypot(dx, dy) || 1;
    let targetLen = 115 - 35 * (ed.fused_div / maxDiv);
    let f = (d - targetLen) * 0.012;
    let fx = (dx / d) * f, fy = (dy / d) * f;
    a.vx += fx; a.vy += fy;
    b.vx -= fx; b.vy -= fy;
  }
  for (const nd of nodes) {
    if (nd.fx !== null) { nd.x = nd.fx; nd.y = nd.fy; nd.vx = 0; nd.vy = 0; continue; }
    nd.vx *= 0.86; nd.vy *= 0.86;
    nd.x += Math.max(-18, Math.min(18, nd.vx));
    nd.y += Math.max(-18, Math.min(18, nd.vy));
  }
}

function draw() {
  stepPhysics();
  ctx.save();
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, W, H);
  ctx.translate(cam.x, cam.y);
  ctx.scale(cam.k, cam.k);

  // Draw edges
  for (const ed of edges) {
    if (!isEdgeVisible(ed)) continue;
    const a = nodes[ed.source], b = nodes[ed.target];
    const isHi = hoverEdge === ed || (hoverNode && (a === hoverNode || b === hoverNode));
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = divergingColor(ed.delta_dremi, maxDremi);
    ctx.globalAlpha = hoverNode ? (isHi ? 0.95 : 0.14) : (isHi ? 0.95 : 0.58);
    ctx.lineWidth = (0.8 + 5.5 * (ed.fused_div / maxDiv)) * (isHi ? 1.35 : 1.0);
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;

  // Draw nodes
  for (const nd of nodes) {
    if (!isNodeVisible(nd)) continue;
    const r = nodeRadius(nd);
    const matchSearch = searchQuery && nd.id.toLowerCase().includes(searchQuery);
    const isHi = nd === hoverNode || matchSearch;
    const isNeighbor = DATA.has_neighbors && !nd.is_selected;
    ctx.globalAlpha = isNeighbor && !isHi ? 0.72 : 1.0;
    ctx.beginPath();
    ctx.arc(nd.x, nd.y, r, 0, Math.PI * 2);
    ctx.fillStyle = nodeFill(nd);
    ctx.fill();
    ctx.lineWidth = isHi ? 3.0 : (DATA.has_neighbors && nd.is_selected ? 2.6 : (nd.fx !== null ? 2.2 : 1.2));
    ctx.strokeStyle = matchSearch ? "#facc15" : (DATA.has_neighbors && nd.is_selected ? "#facc15" : (nd.fx !== null ? "#38bdf8" : "#f8fafc"));
    ctx.stroke();

    ctx.fillStyle = isNeighbor ? "#cbd5e1" : "#f8fafc";
    ctx.font = ((isHi || (DATA.has_neighbors && nd.is_selected)) ? "bold 11.5px " : "10px ") + "-apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(nd.id, nd.x, nd.y - r - 4);
  }
  ctx.globalAlpha = 1.0;
  ctx.restore();
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
