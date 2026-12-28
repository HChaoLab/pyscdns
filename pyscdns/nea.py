"""Step 2: Network Ensemble Analysis (NEA) null models and DREMI filtering.

Implements Python equivalents of:
- `fit_selm_distrubution` (Skew-Normal MLE)
- `MeanSD_By_slidingWindows`, `sea_fit_Mean_sd_coef`, `make_model`
- `creatNEAModel_robustness`
- `scDNS_2_creatNEAModel_v2` (randNet, shuffleLabel, RandDistrubution)
- `filterNetowrkFromDREMI`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.stats import norm, skewnorm, t as student_t

from .divergence import get_kld_ckld_network


@dataclass
class SkewNormalFit:
    """Skew-Normal distribution fit matching R `sn::selm(..., family='SN')`."""

    alpha: float
    loc: float
    scale: float

    @classmethod
    def fit(cls, x: np.ndarray) -> "SkewNormalFit":
        arr = np.asarray(x, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 5 or np.std(arr) < 1e-12:
            return cls(alpha=0.0, loc=float(np.mean(arr)) if len(arr) else 0.0, scale=max(float(np.std(arr)), 1e-6))
        try:
            a, loc, scale = skewnorm.fit(arr)
            if not (np.isfinite(a) and np.isfinite(loc) and np.isfinite(scale) and scale > 0):
                raise ValueError("Non-finite skewnorm fit")
            return cls(alpha=float(a), loc=float(loc), scale=float(scale))
        except Exception:
            return cls(alpha=0.0, loc=float(np.mean(arr)), scale=max(float(np.std(arr, ddof=1)), 1e-6))

    def sf(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        p = skewnorm.sf(arr, self.alpha, loc=self.loc, scale=self.scale)
        zero_mask = p == 0.0
        if np.any(zero_mask):
            p[zero_mask] = skewnorm.pdf(arr[zero_mask], self.alpha, loc=self.loc, scale=self.scale)
        return p


@dataclass
class TailDistFit:
    """Heavy-tailed / skewed null Z-score distribution (fast Student-t / Skew-Normal fallback)."""

    kind: str
    params: Tuple[float, ...]

    @classmethod
    def fit(cls, x: np.ndarray) -> "TailDistFit":
        arr = np.asarray(x, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 10 or np.std(arr) < 1e-12:
            return cls(kind="norm", params=(float(np.mean(arr)) if len(arr) else 0.0, max(float(np.std(arr)), 1e-6)))
        # Fit both Skew-Normal and Student-t; select higher log-likelihood
        best_ll = -np.inf
        best = cls(kind="norm", params=(float(np.mean(arr)), max(float(np.std(arr, ddof=1)), 1e-6)))
        try:
            a, loc, scale = skewnorm.fit(arr)
            if scale > 0 and np.isfinite(a):
                ll = float(np.sum(skewnorm.logpdf(arr, a, loc=loc, scale=scale)))
                if np.isfinite(ll) and ll > best_ll:
                    best_ll = ll
                    best = cls(kind="skewnorm", params=(float(a), float(loc), float(scale)))
        except Exception:
            pass
        try:
            df, loc, scale = student_t.fit(arr)
            if df > 1.5 and scale > 0 and np.isfinite(df):
                ll = float(np.sum(student_t.logpdf(arr, df, loc=loc, scale=scale)))
                if np.isfinite(ll) and ll > best_ll:
                    best_ll = ll
                    best = cls(kind="t", params=(float(df), float(loc), float(scale)))
        except Exception:
            pass
        return best

    def sf(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.kind == "skewnorm":
            a, loc, scale = self.params
            p = skewnorm.sf(arr, a, loc=loc, scale=scale)
            z = p == 0.0
            if np.any(z):
                p[z] = skewnorm.pdf(arr[z], a, loc=loc, scale=scale)
            return p
        if self.kind == "t":
            df, loc, scale = self.params
            p = student_t.sf(arr, df, loc=loc, scale=scale)
            z = p == 0.0
            if np.any(z):
                p[z] = student_t.pdf(arr[z], df, loc=loc, scale=scale)
            return p
        loc, scale = self.params
        p = norm.sf(arr, loc=loc, scale=scale)
        z = p == 0.0
        if np.any(z):
            p[z] = norm.pdf(arr[z], loc=loc, scale=scale)
        return p


@dataclass
class PowerLawModel:
    """Power-law mean/sd curve: f(x) = a * x^b + c (matches R `make_model`)."""

    a: float
    b: float
    c: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
        return self.a * np.power(arr, self.b) + self.c


@dataclass
class ZscoreFitModel:
    """Container for degree-dependent mean/sd models + null Z-score distribution."""

    mean_model: Optional[PowerLawModel]
    sd_model: Optional[PowerLawModel]
    dist_fit: TailDistFit

    def cal_zscore_pvalue(self, raw_score: np.ndarray, dsize: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = self.mean_model.predict(dsize)
        sd = np.maximum(self.sd_model.predict(dsize), 1e-12)
        z = (np.asarray(raw_score, dtype=np.float64) - mu) / sd
        p = self.dist_fit.sf(z)
        return z, p

    def cal_pvalue(self, z: np.ndarray) -> np.ndarray:
        return self.dist_fit.sf(np.asarray(z, dtype=np.float64))


def _detect_outliers_iqr(x: np.ndarray, coef: float = 1.5) -> np.ndarray:
    q1, q3 = np.quantile(x, [0.25, 0.75])
    iqr = q3 - q1
    return (x < q1 - coef * iqr) | (x > q3 + coef * iqr)


def mean_sd_by_sliding_windows(
    ranks: np.ndarray,
    scores: np.ndarray,
    win_length: int = 10,
    gap: float = 0.5,
    coarse: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding-window mean and SD matching R `MeanSD_By_slidingWindows`."""
    r = np.asarray(ranks, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if coarse:
        df_tmp = pd.DataFrame({"r": r, "s": s}).groupby("r", as_index=False)["s"].mean()
        r = df_tmp["r"].to_numpy()
        s = df_tmp["s"].to_numpy()

    if rng is None:
        rng = np.random.default_rng(42)
    # Random tie-breaking sort matching rank(ranks, ties.method='random')
    order = np.lexsort((rng.random(len(r)), r))
    r_sorted = r[order]
    s_sorted = s[order]

    gap_num = int(np.ceil(win_length * gap))
    gap_num = max(gap_num, 1)
    n = len(r_sorted)
    slid_times = n // gap_num

    sizes, means, stds = [], [], []
    for i in range(slid_times):
        start = gap_num * i
        end = start + win_length
        if end > n:
            break
        s_win = s_sorted[start:end]
        r_win = r_sorted[start:end]
        keep = ~_detect_outliers_iqr(s_win)
        if np.sum(keep) < 2:
            keep = np.ones_like(s_win, dtype=bool)
        sizes.append(float(np.mean(r_win[keep])))
        means.append(float(np.mean(s_win[keep])))
        stds.append(float(np.std(s_win[keep], ddof=1)))

    return np.array(sizes, dtype=np.float64), np.array(means, dtype=np.float64), np.array(stds, dtype=np.float64)


def _fit_power_law_fixed_c(x: np.ndarray, y: np.ndarray, c_fixed: float) -> Tuple[float, float, float]:
    """Fit y ~ a * x^b + c_fixed using Levenberg-Marquardt (matching R `minpack.lm::nlsLM`)."""
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0)
    xv = x[valid]
    yv = y[valid]
    if len(xv) < 2:
        return 0.0, 1.0, c_fixed

    # Initial linear slope estimate
    if np.std(xv) > 1e-12:
        slope = float(np.cov(xv, yv, ddof=1)[0, 1] / np.var(xv, ddof=1))
    else:
        slope = 1.0
    if not np.isfinite(slope) or abs(slope) < 1e-8:
        slope = 0.5

    def model_fn(xx, a, b):
        return a * np.power(np.maximum(xx, 1e-12), b) + c_fixed

    try:
        popt, _ = curve_fit(
            model_fn,
            xv,
            yv,
            p0=[slope, 1.0],
            method="lm",
            maxfev=10000,
        )
        return float(popt[0]), float(popt[1]), float(c_fixed)
    except Exception:
        try:
            popt, _ = curve_fit(
                model_fn,
                xv,
                yv,
                p0=[max(slope, 1e-3), 0.7],
                bounds=([-np.inf, 0.01], [np.inf, 5.0]),
                maxfev=10000,
            )
            return float(popt[0]), float(popt[1]), float(c_fixed)
        except Exception:
            return float(slope), 1.0, float(c_fixed)


def sea_fit_mean_sd_coef(
    dsize: np.ndarray,
    raw_scores: np.ndarray,
    win_length: int = 10,
    gap: float = 0.6,
    coarse: bool = False,
    sd_1: Optional[float] = None,
    mean_1: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit degree-dependent mean and SD power-law coefficients (matches R `sea_fit_Mean_sd_coef`)."""
    ds = np.asarray(dsize, dtype=np.float64)
    rs = np.asarray(raw_scores, dtype=np.float64)
    if sd_1 is None:
        sd_1 = float(np.std(rs / np.maximum(ds, 1.0), ddof=1))
    if mean_1 is None:
        mean_1 = float(np.mean(rs / np.maximum(ds, 1.0)))

    ds_shift = ds - 1.0
    _, counts = np.unique(ds_shift, return_counts=True)
    if len(counts) > 0 and int(np.min(counts)) > 20:
        win_length = int(np.min(counts))
        gap = 1.0
        coarse = False

    mea_s, mea_m, std_m = mean_sd_by_sliding_windows(
        ds_shift, rs, win_length=win_length, gap=gap, coarse=coarse, rng=rng
    )
    a_sd, b_sd, c_sd = _fit_power_law_fixed_c(mea_s, std_m, sd_1)
    a_me, b_me, c_me = _fit_power_law_fixed_c(mea_s, mea_m, mean_1)
    return np.array([a_me, b_me, c_me], dtype=np.float64), np.array([a_sd, b_sd, c_sd], dtype=np.float64)


def to_chi_square_x(
    rs: np.ndarray,
    bias: np.ndarray,
    dist_dict: Dict[float, SkewNormalFit],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map raw edge divergence scores to null p-values and sqrt(-log10(p)) matching R `toChiSquareX`."""
    rs_arr = np.asarray(rs, dtype=np.float64)
    bias_arr = np.asarray(bias, dtype=np.float64)
    keys = np.array(sorted(dist_dict.keys()), dtype=np.float64)
    pvals = np.empty_like(rs_arr)

    for b_val in np.unique(bias_arr):
        mask = bias_arr == b_val
        nearest_key = float(keys[np.argmin(np.abs(keys - b_val))])
        pvals[mask] = dist_dict[nearest_key].sf(rs_arr[mask])

    pvals = np.where(pvals <= 0.0, 1e-312, pvals)
    chi_sq = np.sqrt(-np.log10(pvals))
    return pvals, chi_sq


def add_net_rscore3(
    net_score: pd.DataFrame,
    div_fit: Dict[float, SkewNormalFit],
    cdiv_fit: Dict[float, SkewNormalFit],
) -> pd.DataFrame:
    """Attach Div/cDiv_D1/cDiv_D2 Pvalues and chiSquare columns (matches R `ad.NetRScore3`)."""
    out = net_score.copy()
    p_div, c_div = to_chi_square_x(out["Div"].to_numpy(), out["npoint_ds"].to_numpy(), div_fit)
    p_c1, c_c1 = to_chi_square_x(out["cDiv_D1"].to_numpy(), out["npoint_ds"].to_numpy(), cdiv_fit)
    p_c2, c_c2 = to_chi_square_x(out["cDiv_D2"].to_numpy(), out["npoint_ds"].to_numpy(), cdiv_fit)
    out["Div.Pvalues"] = p_div
    out["Div.chiSquare"] = c_div
    out["cDiv_D1.Pvalues"] = p_c1
    out["cDiv_D1.chiSquare"] = c_c1
    out["cDiv_D2.Pvalues"] = p_c2
    out["cDiv_D2.chiSquare"] = c_c2
    return out


def create_nea_model_robustness(
    network: pd.DataFrame,
    rep_time: int = 5,
    sd_bias: float = 1.1,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Fit dropout-stratified Skew-Normal models and degree-dependent Z-score null curves.

    Fast vectorized Python equivalent of R `creatNEAModel_robustness`.
    """
    rng = np.random.default_rng(seed)
    cand = network.copy()

    # Keep npoint_ds bins with > 30 edges (fallback to > 5 for tiny test sets)
    vc = cand["npoint_ds"].value_counts()
    valid_bins = vc[vc > 30].index.to_numpy()
    if len(valid_bins) == 0:
        valid_bins = vc[vc > 5].index.to_numpy()
    if len(valid_bins) == 0:
        valid_bins = vc.index.to_numpy()
    cand_fit = cand[cand["npoint_ds"].isin(valid_bins)]

    div_fits: Dict[float, SkewNormalFit] = {}
    cdiv_fits: Dict[float, SkewNormalFit] = {}
    for b_val in np.sort(cand_fit["npoint_ds"].unique()):
        sub = cand_fit[cand_fit["npoint_ds"] == b_val]
        div_fits[float(b_val)] = SkewNormalFit.fit(sub["Div"].to_numpy())
        cdiv_vals = np.concatenate([sub["cDiv_D1"].to_numpy(), sub["cDiv_D2"].to_numpy()])
        cdiv_fits[float(b_val)] = SkewNormalFit.fit(cdiv_vals)

    cand = add_net_rscore3(cand, div_fits, cdiv_fits)
    ad_drop_model = {"AdModelList_1": div_fits, "AdModelList_2": cdiv_fits}

    # Filter high-variability edges (LR > 0.99); fallback if too few
    cand_hi = cand[cand["LR"] > 0.99].reset_index(drop=True)
    if len(cand_hi) < 100:
        cand_hi = cand.reset_index(drop=True)

    # Pre-build adjacency list: gene -> (edge_indices, is_target_flag)
    src_arr = cand_hi.iloc[:, 0].astype(str).to_numpy()
    tgt_arr = cand_hi.iloc[:, 1].astype(str).to_numpy()
    div_lr = (cand_hi["Div.chiSquare"].to_numpy() * cand_hi["LR"].to_numpy()).astype(np.float64)
    cdiv1_lr = (cand_hi["cDiv_D1.chiSquare"].to_numpy() * cand_hi["LR"].to_numpy()).astype(np.float64)
    cdiv2_lr = (cand_hi["cDiv_D2.chiSquare"].to_numpy() * cand_hi["LR"].to_numpy()).astype(np.float64)

    gene_edges: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    tmp_e: Dict[str, List[int]] = {}
    tmp_side: Dict[str, List[int]] = {}
    for e_i in range(len(cand_hi)):
        g1 = src_arr[e_i]
        g2 = tgt_arr[e_i]
        tmp_e.setdefault(g1, []).append(e_i)
        tmp_side.setdefault(g1, []).append(0)
        tmp_e.setdefault(g2, []).append(e_i)
        tmp_side.setdefault(g2, []).append(1)
    for g, elist in tmp_e.items():
        gene_edges[g] = (np.array(elist, dtype=np.int64), np.array(tmp_side[g], dtype=np.int8))

    max_deg = max(len(v[0]) for v in gene_edges.values())
    deg_range = np.unique(np.floor(10.0 ** np.arange(0.0, np.log10(max(max_deg, 2)) + 1e-9, 0.05)).astype(int))
    deg_range = deg_range[deg_range >= 1]
    all_genes = list(gene_edges.keys())

    mean_coefs_div, sd_coefs_div = [], []
    mean_coefs_cdiv, sd_coefs_cdiv = [], []
    all_deg_list, all_rdiv_list, all_rcdiv_list = [], [], []

    for _rep in range(rep_time):
        rep_deg, rep_rdiv, rep_rcdiv = [], [], []
        for deg in deg_range:
            elig = [g for g in all_genes if len(gene_edges[g][0]) >= deg]
            min_cand = 50 if len(all_genes) >= 50 else max(10, len(all_genes) // 2)
            if len(elig) < min_cand:
                continue
            n_pick = 50 if deg < 20 else min(len(elig), 200)
            n_pick = min(n_pick, len(elig))
            chosen = rng.choice(elig, size=n_pick, replace=False)

            for g in chosen:
                e_ids, sides = gene_edges[g]
                sel = rng.choice(len(e_ids), size=deg, replace=False)
                sel_e = e_ids[sel]
                sel_s = sides[sel]
                r_div = float(np.sum(div_lr[sel_e]))
                r_cdiv = float(np.sum(np.where(sel_s == 0, cdiv1_lr[sel_e], cdiv2_lr[sel_e])))
                rep_deg.append(deg)
                rep_rdiv.append(r_div)
                rep_rcdiv.append(r_cdiv)

        if len(rep_deg) == 0:
            continue

        deg_arr = np.ceil(np.array(rep_deg, dtype=np.float64) * 0.99)
        rdiv_arr = np.array(rep_rdiv, dtype=np.float64)
        rcdiv_arr = np.array(rep_rcdiv, dtype=np.float64)

        d1_mask = deg_arr == 1.0
        if np.sum(d1_mask) >= 2:
            m1_div = float(np.mean(rdiv_arr[d1_mask]))
            s1_div = float(np.std(rdiv_arr[d1_mask], ddof=1)) * sd_bias
            m1_cdiv = float(np.mean(rcdiv_arr[d1_mask]))
            s1_cdiv = float(np.std(rcdiv_arr[d1_mask], ddof=1)) * sd_bias
        else:
            m1_div = float(np.mean(rdiv_arr / deg_arr))
            s1_div = float(np.std(rdiv_arr / deg_arr, ddof=1)) * sd_bias
            m1_cdiv = float(np.mean(rcdiv_arr / deg_arr))
            s1_cdiv = float(np.std(rcdiv_arr / deg_arr, ddof=1)) * sd_bias

        mc_d, sc_d = sea_fit_mean_sd_coef(deg_arr, rdiv_arr, coarse=False, mean_1=m1_div, sd_1=s1_div, rng=rng)
        mc_c, sc_c = sea_fit_mean_sd_coef(deg_arr, rcdiv_arr, coarse=False, mean_1=m1_cdiv, sd_1=s1_cdiv, rng=rng)

        mean_coefs_div.append(mc_d)
        sd_coefs_div.append(sc_d)
        mean_coefs_cdiv.append(mc_c)
        sd_coefs_cdiv.append(sc_c)
        all_deg_list.append(deg_arr)
        all_rdiv_list.append(rdiv_arr)
        all_rcdiv_list.append(rcdiv_arr)

    mc_div_avg = np.mean(mean_coefs_div, axis=0)
    sc_div_avg = np.mean(sd_coefs_div, axis=0)
    mc_cdiv_avg = np.mean(mean_coefs_cdiv, axis=0)
    sc_cdiv_avg = np.mean(sd_coefs_cdiv, axis=0)

    model_avg_div = PowerLawModel(*mc_div_avg)
    model_sd_div = PowerLawModel(*sc_div_avg)
    model_avg_cdiv = PowerLawModel(*mc_cdiv_avg)
    model_sd_cdiv = PowerLawModel(*sc_cdiv_avg)

    deg_all = np.concatenate(all_deg_list)
    rdiv_all = np.concatenate(all_rdiv_list)
    rcdiv_all = np.concatenate(all_rcdiv_list)

    z_div = (rdiv_all - model_avg_div.predict(deg_all)) / np.maximum(model_sd_div.predict(deg_all), 1e-12)
    z_cdiv = (rcdiv_all - model_avg_cdiv.predict(deg_all)) / np.maximum(model_sd_cdiv.predict(deg_all), 1e-12)
    z_plus = z_div + z_cdiv

    fit_div = ZscoreFitModel(model_avg_div, model_sd_div, TailDistFit.fit(z_div))
    fit_cdiv = ZscoreFitModel(model_avg_cdiv, model_sd_cdiv, TailDistFit.fit(z_cdiv))
    fit_zsplus = ZscoreFitModel(None, None, TailDistFit.fit(z_plus))

    return {
        "DegreeData": network,
        "ad.dropModel": ad_drop_model,
        "ZscoreFit.Div": fit_div,
        "ZscoreFit.cDiv": fit_cdiv,
        "ZscoreFit.ZsPlus": fit_zsplus,
    }


def _shuffle_rows_by_group(
    counts: np.ndarray,
    data: np.ndarray,
    group_label: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Within each condition group, independently permute cells per gene (same permutation for counts & data)."""
    groups = np.unique(group_label)
    c_shuf = counts.copy()
    d_shuf = data.copy()
    for grp in groups[:2]:
        cols = np.where(group_label == grp)[0]
        n_c = len(cols)
        for row in range(counts.shape[0]):
            perm = cols[rng.permutation(n_c)]
            c_shuf[row, cols] = counts[row, perm]
            d_shuf[row, cols] = data[row, perm]
    return c_shuf, d_shuf


def _compute_npoint_log(counts_sub: np.ndarray, gene_names_sub: np.ndarray, cand_net: pd.DataFrame) -> np.ndarray:
    g2i = {str(g): i for i, g in enumerate(gene_names_sub)}
    s_idx = np.array([g2i[str(g)] for g in cand_net.iloc[:, 0]], dtype=np.int64)
    t_idx = np.array([g2i[str(g)] for g in cand_net.iloc[:, 1]], dtype=np.int64)
    bin_mat = (counts_sub != 0).astype(np.int32)
    npoint = np.einsum("ij,ij->i", bin_mat[s_idx], bin_mat[t_idx])
    return np.round(np.log10(npoint + 1.0), 1)


def scdns_2_create_nea_model(
    scdns_obj,
    n_drop_gene: Optional[int] = None,
    n_rand_net: Optional[int] = None,
    rep_time: int = 5,
    sd_bias: Optional[float] = None,
    group_label: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
):
    """Step 2: Build three NEA null models (`randNet`, `shuffleLabel`, `RandDistrubution`).

    Equivalent to R `scDNS_2_creatNEAModel_v2`, accelerated with Numba/GPU and controlled by `seed`.
    """
    if n_drop_gene is not None:
        scdns_obj.nea_parameters["n_drop_gene"] = n_drop_gene
    else:
        n_drop_gene = scdns_obj.nea_parameters["n_drop_gene"]

    if n_rand_net is not None:
        scdns_obj.nea_parameters["n_rand_net"] = n_rand_net
    if sd_bias is not None:
        scdns_obj.nea_parameters["sd_bias"] = sd_bias
    else:
        sd_bias = scdns_obj.nea_parameters["sd_bias"]

    if seed is not None:
        scdns_obj.nea_parameters["seed"] = seed
    else:
        seed = scdns_obj.nea_parameters.get("seed", 42)

    grp = np.asarray(group_label if group_label is not None else scdns_obj.group_label, dtype=str)
    dp = scdns_obj.div_parameters

    # Spawn independent reproducible sub-streams from seed
    ss = np.random.SeedSequence(seed)
    child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(8)]
    rng_main = np.random.default_rng(child_seeds[0])

    all_genes = scdns_obj.gene_names
    n_pick_genes = min(int(n_drop_gene), len(all_genes))
    rand_gene_idx = rng_main.choice(len(all_genes), size=n_pick_genes, replace=False)
    rand_genes = all_genes[rand_gene_idx]

    exp_sub = scdns_obj.data[rand_gene_idx]
    if sparse.issparse(exp_sub):
        exp_sub = exp_sub.toarray().astype(np.float64)
    else:
        exp_sub = np.asarray(exp_sub, dtype=np.float64)

    cnt_sub = scdns_obj.counts[rand_gene_idx]
    if sparse.issparse(cnt_sub):
        cnt_sub = cnt_sub.toarray().astype(np.float64)
    else:
        cnt_sub = np.asarray(cnt_sub, dtype=np.float64)

    likelihood = scdns_obj.gene_variability
    lr_sub = likelihood.reindex(rand_genes).to_numpy(dtype=np.float64)

    hi_genes = rand_genes[lr_sub > 0.95]
    if len(hi_genes) >= 100:
        sn = rng_main.choice(hi_genes, size=100, replace=False)
    else:
        probs = np.maximum(lr_sub, 1e-12)
        probs = probs / probs.sum()
        sn = rng_main.choice(rand_genes, size=min(100, len(rand_genes)), replace=False, p=probs)

    n_targets = min(300, len(rand_genes))
    src_list, tgt_list = [], []
    for g in sn:
        targets = rng_main.choice(rand_genes, size=n_targets, replace=False)
        src_list.append(np.full(n_targets, g, dtype=object))
        tgt_list.append(targets)
    cand_net = pd.DataFrame({"source": np.concatenate(src_list), "target": np.concatenate(tgt_list)})
    cand_net["npoint_log"] = _compute_npoint_log(cnt_sub, rand_genes, cand_net)
    cand_net["npoint_ds"] = cand_net["npoint_log"]
    cand_net["LR"] = np.minimum(
        likelihood.reindex(cand_net["source"]).to_numpy(dtype=np.float64),
        likelihood.reindex(cand_net["target"]).to_numpy(dtype=np.float64),
    )

    def _run_null(exp_m: np.ndarray, net_df: pd.DataFrame, g_lbl: np.ndarray, div_seed: int, nea_seed: int):
        res_div = get_kld_ckld_network(
            exp_data=exp_m,
            gene_names=rand_genes,
            network=net_df,
            group_label=g_lbl,
            k=dp["k"],
            n_grid=dp["n_grid"],
            noise_remove=dp["noise_remove"],
            coarse_grain=dp["coarse_grain"],
            n_coarse=dp["n_coarse"],
            ds_method=dp["ds_method"],
            divergence=dp["divergence"],
            h=dp["h"],
            noise_sd=dp["noise_sd"],
            exclude_zero=dp["exclude_zero"],
            div_weight=dp["div_weight"],
            return_cds=False,
            rb_jsd=dp["rb_jsd"],
            device=dp["device"],
            gpu_dtype=dp.get("gpu_dtype", "float32"),
            seed=div_seed,
            verbose=False,
        )
        return create_nea_model_robustness(
            res_div["Network"], rep_time=rep_time, sd_bias=sd_bias, seed=nea_seed
        )

    if dp.get("verbose", True):
        print("[pyscdns] Step 2.1: Building randNet null model...")
    nea_rand_net = _run_null(exp_sub, cand_net, grp, child_seeds[1], child_seeds[2])

    if dp.get("verbose", True):
        print("[pyscdns] Step 2.2: Building shuffleLabel null model...")
    rng_shuf_lbl = np.random.default_rng(child_seeds[3])
    grp_shuf = rng_shuf_lbl.permutation(grp)
    nea_shuffle_label = _run_null(exp_sub, cand_net, grp_shuf, child_seeds[4], child_seeds[5])

    if dp.get("verbose", True):
        print("[pyscdns] Step 2.3: Building RandDistrubution null model...")
    rng_shuf_row = np.random.default_rng(child_seeds[6])
    cnt_shuf, exp_shuf = _shuffle_rows_by_group(cnt_sub, exp_sub, grp, rng_shuf_row)
    cand_shuf = cand_net.copy()
    cand_shuf["npoint_log"] = _compute_npoint_log(cnt_shuf, rand_genes, cand_shuf)
    cand_shuf["npoint_ds"] = cand_shuf["npoint_log"]
    nea_rand_dist = _run_null(exp_shuf, cand_shuf, grp, child_seeds[7], child_seeds[7] ^ 0x5A5A)

    scdns_obj.nea_model = {
        "randNet": nea_rand_net,
        "shuffleLabel": nea_shuffle_label,
        "RandDistrubution": nea_rand_dist,
    }
    return scdns_obj


def filter_network_from_dremi(scdns_obj, rm_p: float = 0.01):
    """Filter non-condition-specific edges using the null DREMI quantile threshold.

    Equivalent to R `filterNetowrkFromDREMI`.
    """
    scdns_obj.other["Network"] = scdns_obj.network.copy()
    null_df = scdns_obj.nea_model["RandDistrubution"]["DegreeData"]
    null_dremi_cols = [c for c in null_df.columns if "DREMI" in c]
    dremi_th = float(np.quantile(null_df[null_dremi_cols].to_numpy(dtype=np.float64), 1.0 - rm_p))

    net_dremi_cols = [c for c in scdns_obj.network.columns if "DREMI" in c]
    max_dremi = scdns_obj.network[net_dremi_cols].to_numpy(dtype=np.float64).max(axis=1)
    keep = max_dremi >= dremi_th
    if scdns_obj.div_parameters.get("verbose", True):
        print(f"[pyscdns] DREMI filter (th={dremi_th:.4f}): removed {int(np.sum(~keep))} / {len(keep)} edges.")
    scdns_obj.network = scdns_obj.network.loc[keep].reset_index(drop=True)
    if scdns_obj.jdensity_a is not None:
        scdns_obj.jdensity_a = scdns_obj.jdensity_a[keep]
    if scdns_obj.jdensity_b is not None:
        scdns_obj.jdensity_b = scdns_obj.jdensity_b[keep]
    return scdns_obj
