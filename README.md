# pyscdns

**English** | **[中文文档 (Chinese)](README_CN.md)**

**pyscdns** is a high-performance Python implementation of **[xiaolab-xjtu/scDNS](https://github.com/xiaolab-xjtu/scDNS)** (*Characterizing Gene Perturbations in Single Cells via Network Divergence Analysis*, *Nature Communications* 2026), providing **1:1 functional parity** with R `scDNS` v0.2.1 while accelerating the full 4-step workflow by **7×+ over 8-core R** (~40×+ over single-core R).

![pyscdns Graphical Abstract](docs/figures/pyscdns_graphical_abstract.png)

### What Problem Does `scDNS` Solve — and How?

- **The Problem (Beyond Standard DEG)**: Conventional single-cell differential expression (DEG) analysis only detects genes whose average expression shifts (`log2FC ≠ 0`). However, key regulators—such as mutated transcription factors, drug-response hubs, or post-transcriptionally regulated genes—often change their **functional partnerships** while maintaining nearly unchanged expression levels (`log2FC ≈ 0`), making them invisible to standard DEG pipelines.
- **The Principle (Information-Theoretic Network Divergence)**: `scDNS` compares condition-specific 2D joint (`DS`) and conditional (`DREVI`) gene–gene interaction densities via weighted **Jensen–Shannon divergence (JSD)** and **ΔDREMI**, calibrates gene-level scores against **three Network Ensemble Null models (NEA)** to control dropout and network degree, and **back-projects** edge divergence onto individual cells (`scZscore`) to pinpoint heterogeneous responder subpopulations.
- **Why `pyscdns`?**: Brings the complete `scDNS` workflow natively to the Python / Scanpy ecosystem with **7×–40× speedup** (Numba multi-core CPU + optional PyTorch CUDA GPU), **exact numerical parity vs R** ($r = 0.9999999998$), **built-in per-group MAGIC imputation**, **unified random seed reproducibility**, and **9 publication-ready static & draggable interactive visualizations**.

> **Note**: `pyscdns` is the direct Python acceleration of the two-condition `scDNS` algorithm, distinct from `scDNSpy` (the multi-sample CBAM-CNN / GATv2 deep-learning extension).

---

## Key Features

- **Dual Compute Backends (`device="cpu" | "cuda" | "auto"`)**:
  - **CPU (default)**: Parallel Numba JIT flat-array 2D KD-Tree + fused coarse-graining and Numba single-cell contribution accumulation.
  - **GPU (optional)**: Chunked PyTorch CUDA batched distance + top-k kernel (`pip install pyscdns[gpu]`).
- **Built-in Per-Group MAGIC Imputation**: `magic_impute_by_group()` (equivalent to R `Magic4MultipleData`) imputes each condition independently to avoid cross-condition leakage, powered by a fast zero-conflict NumPy/SciPy Markov diffusion engine (with optional `backend="magic-impute"` support).
- **Unified Random Seed Control (`seed`)**: Deterministic `SeedSequence`-based RNG streams across MAGIC PCA, Step 1 jitter, Step 2 NEA null models (`randNet`, `shuffleLabel`, `RandDistrubution`), and Step 3 Stouffer combination.
- **Built-in Reference Network**: Ships with `scDNSBioNet` (634,057 PPI edges).

---

## Installation

```bash
git clone https://github.com/HChaoLab/pyscdns.git
cd pyscdns

# Default CPU package (NumPy + SciPy + Numba + Pandas)
pip install -e .

# Optional: PyTorch CUDA GPU backend
pip install -e ".[gpu]"

# Optional: Scanpy / AnnData integration
pip install -e ".[anndata]"

# Or install all optional extras
pip install -e ".[all]"
```

Verify installation:
```bash
python tests/test_pyscdns.py
```

---

## Usage Guide

### 1. From Scanpy / `AnnData` (`.h5ad`) — Recommended One-Line Workflow

If you only have raw counts in `adata.X` (or `adata.layers["counts"]`), set `do_magic=True` to automatically run LogNormalize + per-group MAGIC imputation before Step 1:

```python
import scanpy as sc
import pyscdns as sd

adata = sc.read_h5ad("your_data.h5ad")

# Build ScDNSObject directly from AnnData (with automatic per-group MAGIC)
obj = sd.anndata_to_scdns(
    adata,
    group_by="Type",          # column in adata.obs with 2 conditions (e.g., CTRL vs GEM24H)
    counts_layer=None,        # uses adata.X as raw counts (or specify layer name, e.g. "counts")
    imputed_layer=None,       # if you already have MAGIC in adata.layers["MAGIC_RNA"], pass it here
    do_magic=True,            # automatically runs per-group MAGIC when imputed_layer is None
    device="cpu",             # "cpu" (recommended for <2k cells/group), "cuda", or "auto"
    seed=42,
)

# Run full 4-step pipeline
obj = sd.run_scdns_pipeline(
    obj,
    rep_time=5,               # robustness repeats in NEA null model fitting
    filter_dremi=True,        # remove non-condition-specific edges via null DREMI threshold
    dremi_rm_p=0.01,
    compute_sc_contribution=True,
    q_th=0.1,                 # BH-adjusted p-value cutoff for Step 4 scZscore
)

# Inspect top perturbed genes
top_genes = obj.zscore.sort_values("combined_z", ascending=False)
print(top_genes[["Gene", "degree", "combined_z", "p_comb", "p_adj"]].head(20))

# Single-cell perturbation contribution matrix: DataFrame (n_sig_genes x n_cells)
print(obj.sc_zscore.shape)
```

### 2. Step-by-Step Workflow (NumPy / SciPy / Pandas Matrices)

Input matrices follow the `scDNS` convention: **`(n_genes, n_cells)`** (rows = genes, columns = cells).

```python
import pyscdns as sd

# Optional Step 0: Filter lowly expressed genes and run per-group MAGIC manually
counts_f, genes_f, _ = sd.rm_not_expressed_genes(counts_mat, gene_names, min_cells=3)
norm_mat = sd.normalize_data(counts_f)
magic_mat = sd.magic_impute_by_group(
    norm_mat,
    group_label=group_labels,
    knn=5,
    t=3,
    n_pca=100,
    backend="builtin",        # or "magic-impute" if official magic-impute is installed
    seed=42,
)

# Initialize ScDNSObject (loads built-in scDNSBioNet automatically if network=None)
obj = sd.create_scdns_object(
    counts=counts_f,
    data=magic_mat,
    gene_names=genes_f,
    cell_names=cell_names,
    group_label=group_labels,
    network=None,             # or pass a custom DataFrame with columns [Symbol.1, Symbol.2, ...]
    k=10,
    n_grid=60,
    n_coarse=20,
    device="cpu",             # "cpu", "cuda", or "auto"
    seed=42,
)

# Step 1: 2D joint/conditional density & edge divergence (Div, cDiv_D1, cDiv_D2, MI, DREMI)
obj = sd.scdns_1_cal_divs(obj)

# Step 2: Build 3 NEA null models (randNet, shuffleLabel, RandDistrubution)
obj = sd.scdns_2_create_nea_model(obj, rep_time=5)

# Step 2.5: Filter non-condition-specific edges based on null DREMI
obj = sd.filter_network_from_dremi(obj, rm_p=0.01)

# Step 3: Compute gene-level perturbation Z-scores & Stouffer combined_z
obj = sd.scdns_3_gene_zscore(obj)

# Step 4: Compute single-cell perturbation contributions (scZscore)
obj = sd.scdns_4_sc_contribution(obj, q_th=0.1)
```

---

## R `scDNS` ↔ `pyscdns` Function Mapping

| Workflow Stage | R `scDNS` v0.2.1 | `pyscdns` v0.2.1 |
|---|---|---|
| Filter unexpressed genes | `rmNotExpressedGene(sob)` | `sd.rm_not_expressed_genes(counts, gene_names)` |
| Per-group MAGIC imputation | `Magic4MultipleData(sob, split.by=...)` | `sd.magic_impute_by_group(norm_mat, group_label)` or `do_magic=True` |
| Construct object | `CreatScDNSobject(...)` / `seurat2scDNSObj(...)` | `sd.create_scdns_object(...)` / `sd.anndata_to_scdns(...)` |
| Step 1: Network divergence | `scDNS_1_CalDivs(obj)` | `sd.scdns_1_cal_divs(obj)` |
| Step 2: NEA null models | `scDNS_2_creatNEAModel_v2(obj)` | `sd.scdns_2_create_nea_model(obj)` |
| Filter edges by DREMI | `filterNetowrkFromDREMI(obj, rmP=0.01)` | `sd.filter_network_from_dremi(obj, rm_p=0.01)` |
| Step 3: Gene Z-score | `scDNS_3_GeneZscore_v2(obj)` | `sd.scdns_3_gene_zscore(obj)` |
| Step 4: Single-cell score | `scDNS_4_scContribution(obj, q.th=0.1)` | `sd.scdns_4_sc_contribution(obj, q_th=0.1)` |
| One-click full pipeline | — | `sd.run_scdns_pipeline(obj)` |

---

## Key Outputs

After running the pipeline, results are stored directly on `obj`:

- **`obj.network`** (`pd.DataFrame`): Filtered interaction edges with `MI_*`, `DREMI_1_*`, `DREMI_2_*`, `Div`, `cDiv_D1`, `cDiv_D2`, `Div.chiSquare.LR`, `cDiv_D1.chiSquare.LR`, `cDiv_D2.chiSquare.LR`.
- **`obj.zscore`** (`pd.DataFrame`): Per-gene perturbation results containing:
  - `Gene`, `degree`, `degree.LR`
  - `Zscores.Div`, `Pvalues.Div`, `Zscores.cDiv`, `Pvalues.cDiv`, `Zscores.ZsPlus`
  - `randNet`, `shuffleLabel`, `RandDistrubution` (individual null model Z-scores)
  - **`combined_z`**, **`p_comb`**, **`p_adj`** (Stouffer combined perturbation score & BH-FDR)
- **`obj.sc_zscore`** (`pd.DataFrame`, shape `n_sig_genes × n_cells`): Signed single-cell perturbation contribution score for each significant gene in every cell.

---

## Visualization Suite (`pyscdns.plotting`)

`pyscdns` includes both publication-ready static figures (`matplotlib`) and a **zero-dependency draggable interactive HTML network**:

```python
# 1. Expression change (log2FC) vs network perturbation (combined_z)
sd.plot_diff_fc_zscore(obj, fc_th=0.25, zs_th=3.0, top_n=12, save_path="fc_vs_zscore.png")

# 2. 2D joint (DS) & DREVI conditional density comparison across conditions
#    3x3 layout: Condition A, Condition B (shared color scale + DREMI curve fits), and Δ(B - A) with overlaid curves
sd.plot_density_compare(obj, gene1="RPL22", fit_curve=True, curve_models="all", show_delta=True, save_path="density_RPL22.png")

# 2b. Multi-edge DREVI comparison for one target gene (default Top-5 most changed edges)
sd.plot_density_compare_multi(obj, gene="RPL22", top_k=5, curve_models="best", show_delta=True, save_path="density_multi_RPL22.png")

# 3. Single-gene scZscore projected onto UMAP + condition violin plot
sd.plot_sc_zscore_embedding(obj, gene="RPL22", embedding=adata, obsm_key="X_umap", save_path="sc_RPL22.png")

# 4. Gene-set single-cell network perturbation score (embedding + group violin)
sd.plot_geneset_sc_score(
    obj, genes=["RPL22", "RPS27", "RPS25", "RPL41"], embedding=adata,
    set_name="Ribosome Module", agg="mean_abs", save_path="geneset_score.png"
)

# 5. Draggable interactive force-directed HTML network (offline, open in any browser)
#    Edge width = fused divergence | Edge color = ΔDREMI (Red=gain, Blue=loss) | Node size = gene Z-score
#    Supports custom gene sets (`genes=[...]`) with `include_neighbors=False` (internal edges only)
#    or `include_neighbors=True` (include 1-hop interacting partners, toggleable in the HTML UI)
sd.plot_interactive_network(
    obj, output_html="scdns_network.html",
    genes=["RPL22", "RPS27", "RPS25", "RPL41", "RPL30"],
    include_neighbors=True, top_edges=200,
)

# 5b. Static publication-grade network figure (PNG / PDF / SVG, same visual encoding & `include_neighbors`)
sd.plot_network(
    obj, genes=["RPL22", "RPS27", "RPS25", "RPL41", "RPL30"],
    include_neighbors=True, top_edges=120, save_path="scdns_network.png",
)

# 6. Edge-level DREMI(A) vs DREMI(B) gain/loss/rewired quadrant plot
sd.plot_rewiring_quadrant(obj, top_label=10, save_path="rewiring_quadrant.png")

# 7. Single-gene partner decomposition (fused divergence lollipop + DREMI shift dumbbell)
sd.plot_gene_ego_rewiring(obj, gene="RPL22", top_k=15, save_path="ego_RPL22.png")

# 8. Top perturbed genes x cells scZscore heatmap grouped by condition or subtype
sd.plot_sc_zscore_heatmap(obj, top_genes=20, save_path="sczscore_heatmap.png")
```

### Visualization Showcase (Real `PANC1GEM24H` Dataset: `CTRL` vs `GEM24H`)

- **Interactive Draggable Network**: Download and open [docs/scdns_interactive_network.html](docs/scdns_interactive_network.html) in any browser to drag/pin nodes, zoom/pan, search genes, filter edges live by fused divergence & `|ΔDREMI|`, and export PNG.

**Static Perturbation Network (`plot_network`, Selected Core Genes + 1-hop Neighbors)**:
![Static Perturbation Network](docs/figures/demo_static_network.png)

| Expression vs Network Perturbation (`plot_diff_fc_zscore`) | Edge Rewiring Quadrant (`plot_rewiring_quadrant`) |
|---|---|
| ![FC vs Zscore](docs/figures/demo_fc_vs_zscore.png) | ![Rewiring Quadrant](docs/figures/demo_rewiring_quadrant.png) |

**2D Joint & Conditional Density Comparison (`plot_density_compare`)**:
![Density Compare](docs/figures/demo_density_compare.png)

**Multi-Edge DREVI Rewiring for One Gene (`plot_density_compare_multi`, Top-5 Partners)**:
![Multi-Edge DREVI Compare](docs/figures/demo_density_compare_multi.png)

**Single-Gene Partner Rewiring Decomposition (`plot_gene_ego_rewiring`)**:
![Gene Ego Rewiring](docs/figures/demo_gene_ego_rewiring.png)

**Single-Gene (`plot_sc_zscore_embedding`) & Gene-Set (`plot_geneset_sc_score`) Single-Cell Scores**:
![Single-Gene scZscore](docs/figures/demo_sc_single_gene.png)
![Gene-Set scZscore](docs/figures/demo_sc_geneset.png)

**Single-Cell Perturbation Heatmap (`plot_sc_zscore_heatmap`)**:
![scZscore Heatmap](docs/figures/demo_sczscore_heatmap.png)

---

## Choosing `device="cpu"` vs `device="cuda"`

- **`device="cpu"` (default)**: Uses a multi-core Numba 2D KD-Tree ($O(N \log N)$). For typical single-cell conditions (hundreds to a few thousand cells per group) on multi-core CPUs, CPU is fast and often beats GPU due to KD-Tree pruning and zero host–device transfer overhead.
- **`device="cuda"`**: Uses chunked PyTorch CUDA batched distance kernels. Recommended when each condition has many thousands of cells or when running on a low-CPU-core machine equipped with an NVIDIA GPU.
- **`device="auto"`**: Automatically selects `"cuda"` when a CUDA GPU is available and the workload is large (`n_cells >= 2000` or `n_edges * n_cells >= 2e6`), otherwise uses `"cpu"`.

---

## Benchmark & Parity vs R `scDNS` v0.2.1

Evaluated on a real scRNA-seq subset (`PANC1GEM24H`: 350 genes × 600 cells [250 CTRL vs 350 GEM24H], 5,788 `scDNSBioNet` edges, `repTime = 3`):

- **Step 1 exact parity (`noiseSd=0`)**: Edge `Div` Pearson $r = 0.9999999998$, `cDiv` $r = 0.999997$, `DREMI` $r > 0.99997$.
- **End-to-end parity**: Gene `combined_z` Pearson $r = 0.9982$ (Spearman $\rho = 0.9978$), Top-30 gene overlap `29 / 30`, cell-level `scZscore` median Pearson $r = 0.9961$.
- **Runtime**: Full 4-step pipeline drops from **426.2 s** (8-core R `scDNS` v0.2.1) to **59.9 s** (`pyscdns` CPU, **7.1×** faster than 8-core R) and **78.5 s** (`pyscdns` GPU RTX A6000, **5.4×** faster).

![Accuracy Parity](docs/figures/pyscdns_vs_R_accuracy_comparison.png)

![Speed Comparison](docs/figures/pyscdns_vs_R_speed_comparison.png)

---

## Citation

If you use **pyscdns** or **scDNS** in your research, please cite our paper:

> Huang, C., Li, Y., Fa, B., Zhu, J., Liu, Z., Ma, Y., Zhang, Z., Xu, Y., Xu, Q. & Xiao, Z. Characterizing gene perturbations in single cells via network divergence analysis. *Nature Communications* (2026). [https://doi.org/10.1038/s41467-026-71507-8](https://doi.org/10.1038/s41467-026-71507-8)

```bibtex
@article{huang2026scdns,
  title   = {Characterizing gene perturbations in single cells via network divergence analysis},
  author  = {Huang, Chao and Li, Yuhan and Fa, Botao and Zhu, Jinglin and Liu, Zhenni and Ma, Yixin and Zhang, Zhitao and Xu, Yungang and Xu, Qiuran and Xiao, Zhengtao},
  journal = {Nature Communications},
  year    = {2026},
  doi     = {10.1038/s41467-026-71507-8}
}
```

Original R framework: [https://github.com/xiaolab-xjtu/scDNS](https://github.com/xiaolab-xjtu/scDNS)

### Related Method References
- **DREMI / DREVI**: Krishnaswamy, S. *et al.* Conditional density-based analysis of T cell signaling in single-cell data. *Science* **346**, 1250689 (2014).
- **MAGIC**: van Dijk, D. *et al.* Recovering Gene Interactions from Single-Cell Data Using Data Diffusion. *Cell* **174**, 716–729 (2018).

## License

Permission is granted for academic and research use only. Commercial use is strictly prohibited without prior written permission.
