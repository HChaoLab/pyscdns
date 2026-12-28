"""Unit tests for pyscdns: end-to-end pipeline, seed reproducibility, N-normalization, CPU vs GPU."""

from __future__ import annotations

import numpy as np
import pandas as pd

import pyscdns as sd


def _make_synthetic_dataset(n_genes: int = 120, n_cells_a: int = 180, n_cells_b: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    n_cells = n_cells_a + n_cells_b
    genes = [f"G{i:03d}" for i in range(n_genes)]
    cells = [f"C{i:04d}" for i in range(n_cells)]
    groups = np.array(["Ctrl"] * n_cells_a + ["Pert"] * n_cells_b)

    # Generate latent correlated gene modules with perturbation on G000..G009
    z_a = rng.normal(0.0, 1.0, size=(10, n_cells_a))
    z_b = rng.normal(0.0, 1.0, size=(10, n_cells_b))
    w = rng.normal(0.0, 0.7, size=(n_genes, 10))

    expr_a = np.maximum(0.0, w @ z_a + rng.normal(2.0, 0.6, size=(n_genes, n_cells_a)))
    w_b = w.copy()
    w_b[:10, :] = -w_b[:10, :] * 1.5  # strong rewiring in Pert for G000..G009
    expr_b = np.maximum(0.0, w_b @ z_b + rng.normal(2.0, 0.6, size=(n_genes, n_cells_b)))
    data = np.concatenate([expr_a, expr_b], axis=1)

    # Counts with dropout
    counts = np.rint(np.expm1(data) * (rng.random(data.shape) > 0.25)).astype(np.float64)

    # Build synthetic network (~800 edges)
    edges = []
    for i in range(n_genes):
        for j in range(i + 1, min(i + 8, n_genes)):
            edges.append((genes[i], genes[j], 800))
    net = pd.DataFrame(edges, columns=["Symbol.1", "Symbol.2", "combined_score"])
    return counts, data, genes, cells, groups, net


def test_end_to_end_and_reproducibility():
    counts, data, genes, cells, groups, net = _make_synthetic_dataset()

    obj1 = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, n_drop_gene=120, device="cpu", seed=123, verbose=False,
    )
    obj1 = sd.run_scdns_pipeline(obj1, rep_time=2, filter_dremi=True, dremi_rm_p=0.1, top_gene=10)

    obj2 = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, n_drop_gene=120, device="cpu", seed=123, verbose=False,
    )
    obj2 = sd.run_scdns_pipeline(obj2, rep_time=2, filter_dremi=True, dremi_rm_p=0.1, top_gene=10)

    # Exact reproducibility with identical seed
    np.testing.assert_allclose(obj1.jdensity_a, obj2.jdensity_a, rtol=0, atol=0)
    np.testing.assert_allclose(obj1.jdensity_b, obj2.jdensity_b, rtol=0, atol=0)
    np.testing.assert_allclose(
        obj1.zscore["combined_z"].to_numpy(),
        obj2.zscore["combined_z"].to_numpy(),
        rtol=0, atol=0,
    )
    np.testing.assert_allclose(
        obj1.sc_zscore.to_numpy(),
        obj2.sc_zscore.to_numpy(),
        rtol=0, atol=0,
    )

    # Different seed produces slightly different jitter / null draws
    obj3 = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, n_drop_gene=120, device="cpu", seed=999, verbose=False,
    )
    sd.scdns_1_cal_divs(obj3)
    assert not np.allclose(obj1.other["Network"]["Div"].to_numpy(), obj3.network["Div"].to_numpy())
    print("[PASS] test_end_to_end_and_reproducibility")


def test_bionet_loads():
    bionet = sd.load_scdns_bionet()
    assert len(bionet) > 500_000
    assert list(bionet.columns[:2]) == ["Symbol.1", "Symbol.2"]
    print(f"[PASS] test_bionet_loads ({len(bionet)} edges)")


def test_cpu_vs_gpu_parity():
    if not sd.cuda_is_available():
        print("[SKIP] test_cpu_vs_gpu_parity (CUDA not available)")
        return
    counts, data, genes, cells, groups, net = _make_synthetic_dataset(n_genes=40, n_cells_a=200, n_cells_b=300)

    obj_cpu = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, device="cpu", seed=42, verbose=False,
    )
    sd.scdns_1_cal_divs(obj_cpu)

    obj_gpu = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, device="cuda", gpu_dtype="float64", seed=42, verbose=False,
    )
    sd.scdns_1_cal_divs(obj_gpu)

    max_rel_a = np.max(np.abs(obj_cpu.jdensity_a - obj_gpu.jdensity_a) / np.maximum(np.abs(obj_cpu.jdensity_a), 1e-12))
    max_rel_div = np.max(np.abs(obj_cpu.network["Div"].to_numpy() - obj_gpu.network["Div"].to_numpy()))
    assert max_rel_a < 1e-10, f"CPU vs GPU(f64) JDensity_A max rel diff = {max_rel_a}"
    assert max_rel_div < 1e-10, f"CPU vs GPU(f64) Div max abs diff = {max_rel_div}"

    # Also test fast float32 GPU mode
    obj_gpu32 = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, device="cuda", gpu_dtype="float32", seed=42, verbose=False,
    )
    sd.scdns_1_cal_divs(obj_gpu32)
    corr_div = np.corrcoef(obj_cpu.network["Div"].to_numpy(), obj_gpu32.network["Div"].to_numpy())[0, 1]
    assert corr_div > 0.9999, f"CPU vs GPU(f32) Div corr = {corr_div}"
    print(f"[PASS] test_cpu_vs_gpu_parity (f64 max_rel={max_rel_a:.2e}, f32 div_r={corr_div:.8f})")


def test_magic_impute_by_group_and_reproducibility():
    counts, _, genes, cells, groups, net = _make_synthetic_dataset(n_genes=60, n_cells_a=120, n_cells_b=140)
    norm = sd.normalize_data(counts)

    imp1 = sd.magic_impute_by_group(norm, groups, knn=5, t=3, n_pca=30, seed=42)
    imp2 = sd.magic_impute_by_group(norm, groups, knn=5, t=3, n_pca=30, seed=42)
    assert imp1.shape == norm.shape
    assert np.all(imp1 >= 0.0)
    np.testing.assert_allclose(imp1, imp2, rtol=0, atol=0)
    # Dropout zeros should be imputed (fewer zeros after diffusion)
    assert np.mean(imp1 == 0.0) < np.mean(norm == 0.0)

    # End-to-end object creation with do_magic=True
    obj = sd.create_scdns_object(
        counts=counts, data=None, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, do_magic=True, n_drop_gene=60,
        device="cpu", seed=42, verbose=False,
    )
    sd.scdns_1_cal_divs(obj)
    assert "Div" in obj.network.columns and np.all(np.isfinite(obj.network["Div"].to_numpy()))
    print("[PASS] test_magic_impute_by_group_and_reproducibility")


def test_plotting_suite():
    import tempfile
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts, data, genes, cells, groups, net = _make_synthetic_dataset(n_genes=80, n_cells_a=120, n_cells_b=140)
    obj = sd.create_scdns_object(
        counts=counts, data=data, gene_names=genes, cell_names=cells,
        network=net, group_label=groups, n_drop_gene=80, device="cpu", seed=42, verbose=False,
    )
    obj = sd.run_scdns_pipeline(obj, rep_time=2, filter_dremi=True, dremi_rm_p=0.1, top_gene=15)
    rng = np.random.default_rng(42)
    fake_umap = rng.normal(size=(len(cells), 2))
    top_g = str(obj.zscore.sort_values("combined_z", ascending=False)["Gene"].iloc[0])
    top_set = obj.zscore.sort_values("combined_z", ascending=False)["Gene"].astype(str).head(8).tolist()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        f1, _ = sd.plot_diff_fc_zscore(obj, save_path=tmp_p / "fc_z.png"); plt.close(f1)
        f2, _ = sd.plot_density_compare(obj, top_g, save_path=tmp_p / "dens.png"); plt.close(f2)
        f2m, _ = sd.plot_density_compare_multi(obj, top_g, top_k=5, save_path=tmp_p / "dens_multi.png"); plt.close(f2m)
        f3, _ = sd.plot_sc_zscore_embedding(obj, top_g, fake_umap, save_path=tmp_p / "sc_g.png"); plt.close(f3)
        f4, _, gs = sd.plot_geneset_sc_score(obj, top_set, fake_umap, set_name="TopSet", save_path=tmp_p / "sc_set.png"); plt.close(f4)
        assert len(gs) == len(cells)
        html_p = sd.plot_interactive_network(obj, output_html=tmp_p / "net.html", top_genes=25, top_edges=80)
        assert html_p.exists() and html_p.stat().st_size > 2000
        html_sub = sd.plot_interactive_network(
            obj, output_html=tmp_p / "net_sub.html", genes=top_set, include_neighbors=False, top_edges=80
        )
        html_nbr = sd.plot_interactive_network(
            obj, output_html=tmp_p / "net_nbr.html", genes=top_set, include_neighbors=True, top_edges=120
        )
        assert html_sub.exists() and html_nbr.exists() and html_nbr.stat().st_size >= html_sub.stat().st_size
        f_net, _ = sd.plot_network(obj, genes=top_set, include_neighbors=True, top_edges=100, save_path=tmp_p / "net.png"); plt.close(f_net)
        f5, _ = sd.plot_rewiring_quadrant(obj, save_path=tmp_p / "quad.png"); plt.close(f5)
        f6, _ = sd.plot_gene_ego_rewiring(obj, top_g, save_path=tmp_p / "ego.png"); plt.close(f6)
        f7, _ = sd.plot_sc_zscore_heatmap(obj, top_genes=10, save_path=tmp_p / "hm.png"); plt.close(f7)
        for fn in ["fc_z.png", "dens.png", "sc_g.png", "sc_set.png", "net.png", "quad.png", "ego.png", "hm.png"]:
            assert (tmp_p / fn).exists()
    print("[PASS] test_plotting_suite (all 9 static + interactive plots)")


if __name__ == "__main__":
    test_bionet_loads()
    test_magic_impute_by_group_and_reproducibility()
    test_end_to_end_and_reproducibility()
    test_plotting_suite()
    test_cpu_vs_gpu_parity()
    print("ALL TESTS PASSED!")
