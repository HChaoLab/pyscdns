# pyscdns

**pyscdns** is a high-performance Python implementation of **scDNS v0.2.1** (*Characterizing Gene Perturbations in Single Cells via Network Divergence Analysis*), designed for **1:1 functional parity** with the original R `scDNS` package while delivering major speedups via **Numba multi-core CPU** and optional **PyTorch CUDA GPU** backends.

> Note: `pyscdns` is distinct from `scDNSpy` (the multi-sample CBAM-CNN / GATv2 deep-learning extension). `pyscdns` focuses on accelerating the core two-condition `scDNS` workflow.

## Key Enhancements (Aligned with R `scDNS` v0.2.1)
- **N-Normalized 2D kNN Density**: Uses exact probability density $p(x) = \frac{k}{N \pi r_k(x)^2}$ (dividing by per-condition cell count $N$) with matching $N$-scaled noise-removal thresholds, removing cell-count imbalance bias between conditions.
- **Unified Random Seed Control (`seed`)**: Deterministic `SeedSequence`-based RNG streams across Step 1 jitter, Step 2 NEA null models (`randNet`, `shuffleLabel`, `RandDistrubution`), and Step 3 ranking/Stouffer combination.
- **Dual Compute Backends (`device="cpu" | "cuda" | "auto"`)**:
  - **CPU (default)**: Parallel Numba JIT flat-array 2D KD-Tree + fused coarse-graining and Numba single-cell contribution accumulation.
  - **GPU (optional)**: Chunked PyTorch CUDA batched distance + top-k kernel (`pip install pyscdns[gpu]`).
- **Built-in Reference Network**: Ships with `scDNSBioNet` (634,057 edges).

## Installation

```bash
# Default CPU package (NumPy + SciPy + Numba + Pandas)
pip install -e .

# With optional PyTorch GPU backend
pip install -e ".[gpu]"
```

## Quick Start

```python
import pyscdns as sd

obj = sd.create_scdns_object(
    counts=counts_mat,          # (n_genes, n_cells)
    data=imputed_mat,           # optional (n_genes, n_cells), e.g. MAGIC
    gene_names=gene_names,
    cell_names=cell_names,
    group_label=group_labels,   # two conditions
    device="auto",              # "cpu", "cuda", or "auto"
    seed=42,
)

obj = sd.run_scdns_pipeline(obj, rep_time=5, filter_dremi=True, q_th=0.1)
print(obj.zscore.sort_values("combined_z", ascending=False).head(10))
print(obj.sc_zscore.shape)
```

## Benchmark & Parity vs R `scDNS` v0.2.1

Evaluated on a real scRNA-seq subset (`PANC1GEM24H`: 350 genes × 600 cells [250 CTRL vs 350 GEM24H], 5,788 `scDNSBioNet` edges, `repTime = 3`):

- **Step 1 exact parity (`noiseSd=0`)**: Edge `Div` Pearson $r = 0.9999999998$, `cDiv` $r = 0.999997$, `DREMI` $r > 0.99997$.
- **End-to-end parity**: Gene `combined_z` Pearson $r = 0.9982$ (Spearman $\rho = 0.9978$), Top-30 gene overlap `29 / 30`, cell-level `scZscore` median Pearson $r = 0.9961$.
- **Runtime**: Full 4-step pipeline drops from **426.2 s** (8-core R `scDNS` v0.2.1) to **59.9 s** (`pyscdns` CPU, **7.1×** faster than 8-core R) and **78.5 s** (`pyscdns` GPU RTX A6000, **5.4×** faster).

![Accuracy Parity](docs/figures/pyscdns_vs_R_accuracy_comparison.png)

![Speed Comparison](docs/figures/pyscdns_vs_R_speed_comparison.png)
