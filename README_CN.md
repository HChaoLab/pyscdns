# pyscdns

**[English](README.md)** | **中文文档**

**pyscdns** 是 **[xiaolab-xjtu/scDNS](https://github.com/xiaolab-xjtu/scDNS)**（*Characterizing Gene Perturbations in Single Cells via Network Divergence Analysis*，*Nature Communications* 2026）的高性能 Python 实现版本，与 R 版 `scDNS` v0.2.1 保持 **1:1 功能与数值等价**，同时将完整 4 步分析流程较 8 核 R 提速 **7× 以上**（相对单核 R 提速 **~40×+**）。

![pyscdns Graphical Abstract](docs/figures/pyscdns_graphical_abstract.png)

### `scDNS` 解决什么问题？核心原理是什么？

- **解决的核心痛点（突破传统 DEG 盲区）**：常规单细胞差异表达分析（DEG）只关注基因表达均值是否升降（`log2FC ≠ 0`）。然而在突变、药物处理、免疫激活等生物过程中，许多关键调控基因的表达量几乎不变（`log2FC ≈ 0`），却已经发生了剧烈的**基因互作网络重塑**——传统 DEG 会直接漏掉这些“静默重塑（Silent Rewired）”驱动基因。
- **核心算法原理（信息论网络散度 4 步引擎）**：
  1. **2D 联合与条件密度（DREVI）**：在两个生物学条件下估计每条互作基因对的 2D kNN 联合密度（`DS`）与条件密度（`cDS_1`, `cDS_2` / DREVI），刻画非线性互作响应曲线；
  2. **信息论散度度量**：通过加权 **Jensen–Shannon 散度（`Div` + `cDiv`）** 与 **ΔDREMI** 量化每条边在条件间的互作结构偏移；
  3. **网络系综零模型（NEA）去偏**：构建三套零模型（随机网络 `randNet`、标签置换 `shuffleLabel`、表达置换 `RandDistrubution`），控制 dropout 与节点度效应，经 Stouffer 合并得到基因扰动评分 **`combined_z`**；
  4. **单细胞反投影（`scZscore`）**：将基因级网络重塑反投影回每一个单细胞，精准识别驱动表型变化的异质性响应细胞亚群。
- **为什么推荐使用 `pyscdns`？**：原生融入 Python / Scanpy 生态，提供 **Numba 多核 CPU + 可选 PyTorch CUDA GPU** 双后端、**内置按条件分组 MAGIC 插补**、**全流程统一随机种子复现**，以及 **9 套出版级静态与可拖拽交互式网络可视化**。

> **说明**：`pyscdns` 是两条件标准 `scDNS` 算法的高速 Python 复刻版，与多样本深度学习拓展项目 `scDNSpy`（CBAM-CNN + GATv2）相互独立。

---

## 核心特性

- **CPU / GPU 双计算后端（`device="cpu" | "cuda" | "auto"`）**：
  - **CPU（默认）**：并行 Numba JIT 扁平 2D KD-Tree + 算子融合粗粒化 + Numba 单细胞贡献累加；
  - **GPU（可选）**：分块 PyTorch CUDA 批量距离与 top-k 内核（`pip install pyscdns[gpu]`）。
- **内置按条件分组 MAGIC 插补**：`magic_impute_by_group()`（等价 R `Magic4MultipleData`）对各条件独立扩散插补，避免跨条件信息泄露，默认纯 NumPy/SciPy 零冲突实现，也支持 `backend="magic-impute"`。
- **统一随机种子控制（`seed`）**：基于 `SeedSequence` 派生独立子流，覆盖 MAGIC PCA、Step 1 噪声抖动、Step 2 三套 NEA 零模型与 Step 3 合并排序，保证同 `seed` 下 100% 严格复现。
- **内置参考互作网络**：自带 `scDNSBioNet`（634,057 条 PPI 互作边）。

---

## 安装指南

```bash
git clone https://github.com/HChaoLab/pyscdns.git
cd pyscdns

# 默认 CPU 版本（仅依赖 NumPy + SciPy + Numba + Pandas）
pip install -e .

# 可选：PyTorch CUDA GPU 加速后端
pip install -e ".[gpu]"

# 可选：Scanpy / AnnData 支持
pip install -e ".[anndata]"

# 一键安装全部可选依赖（含 matplotlib 绘图）
pip install -e ".[all]"
```

运行单元测试验证安装：
```bash
python tests/test_pyscdns.py
```

---

## 快速上手

### 1. 从 Scanpy / `AnnData`（`.h5ad`）一键运行（推荐）

如果 `adata.X` 中只有原始 counts，设置 `do_magic=True` 即可自动执行 LogNormalize + 按条件分组 MAGIC 插补并运行全部 4 步：

```python
import scanpy as sc
import pyscdns as sd

adata = sc.read_h5ad("your_data.h5ad")

# 直接从 AnnData 构建 ScDNSObject（开启自动分组 MAGIC 插补）
obj = sd.anndata_to_scdns(
    adata,
    group_by="Type",          # adata.obs 中包含两个处理条件的列名（如 CTRL vs GEM24H）
    counts_layer=None,        # 默认使用 adata.X 作为原始 counts（或指定 layer 名）
    imputed_layer=None,       # 若已有 MAGIC 结果在 adata.layers["MAGIC_RNA"]，可直接指定
    do_magic=True,            # 当 imputed_layer=None 时自动按组运行 MAGIC
    device="cpu",             # "cpu"（每组 <2000 细胞推荐）、"cuda" 或 "auto"
    seed=42,
)

# 一键运行完整 4 步流水线
obj = sd.run_scdns_pipeline(
    obj,
    rep_time=5,               # NEA 零模型稳健性重复次数
    filter_dremi=True,        # 按零模型 DREMI 阈值过滤非条件特异边
    dremi_rm_p=0.01,
    compute_sc_contribution=True,
    q_th=0.1,                 # Step 4 计算 scZscore 的 BH-FDR 显著性阈值
)

# 查看扰动最显著的基因
top_genes = obj.zscore.sort_values("combined_z", ascending=False)
print(top_genes[["Gene", "degree", "combined_z", "p_comb", "p_adj"]].head(20))

# 单细胞扰动评分矩阵：DataFrame (n_sig_genes × n_cells)
print(obj.sc_zscore.shape)
```

### 2. 分步调用（NumPy / SciPy / Pandas 矩阵）

矩阵维度遵循 `scDNS` 规范：**`(n_genes, n_cells)`**（行为基因，列为细胞）。

```python
import pyscdns as sd

# 可选 Step 0：过滤低表达基因 + 手动按条件分组 MAGIC 插补
counts_f, genes_f, _ = sd.rm_not_expressed_genes(counts_mat, gene_names, min_cells=3)
norm_mat = sd.normalize_data(counts_f)
magic_mat = sd.magic_impute_by_group(
    norm_mat,
    group_label=group_labels,
    knn=5,
    t=3,
    n_pca=100,
    backend="builtin",        # 默认内置零冲突实现，也支持 "magic-impute"
    seed=42,
)

# 构建 ScDNSObject（network=None 时自动加载内置 scDNSBioNet）
obj = sd.create_scdns_object(
    counts=counts_f,
    data=magic_mat,
    gene_names=genes_f,
    cell_names=cell_names,
    group_label=group_labels,
    network=None,             # 也可传入自定义 DataFrame [Symbol.1, Symbol.2, ...]
    k=10,
    n_grid=60,
    n_coarse=20,
    device="cpu",
    seed=42,
)

# Step 1：计算 2D 联合/条件密度与边级散度（Div, cDiv_D1, cDiv_D2, MI, DREMI）
obj = sd.scdns_1_cal_divs(obj)

# Step 2：构建三套 NEA 零模型（randNet, shuffleLabel, RandDistrubution）
obj = sd.scdns_2_create_nea_model(obj, rep_time=5)

# Step 2.5：基于零模型 DREMI 过滤非特异性互作边
obj = sd.filter_network_from_dremi(obj, rm_p=0.01)

# Step 3：计算基因扰动评分与 Stouffer 合并 combined_z
obj = sd.scdns_3_gene_zscore(obj)

# Step 4：计算单细胞级扰动贡献度 scZscore
obj = sd.scdns_4_sc_contribution(obj, q_th=0.1)
```

---

## R `scDNS` ↔ `pyscdns` 函数对照表

| 分析阶段 | R `scDNS` v0.2.1 | `pyscdns` v0.2.1 |
|---|---|---|
| 过滤未表达基因 | `rmNotExpressedGene(sob)` | `sd.rm_not_expressed_genes(counts, gene_names)` |
| 按条件分组 MAGIC | `Magic4MultipleData(sob, split.by=...)` | `sd.magic_impute_by_group(norm_mat, group_label)` 或 `do_magic=True` |
| 构建对象 | `CreatScDNSobject(...)` / `seurat2scDNSObj(...)` | `sd.create_scdns_object(...)` / `sd.anndata_to_scdns(...)` |
| Step 1：网络散度 | `scDNS_1_CalDivs(obj)` | `sd.scdns_1_cal_divs(obj)` |
| Step 2：NEA 零模型 | `scDNS_2_creatNEAModel_v2(obj)` | `sd.scdns_2_create_nea_model(obj)` |
| DREMI 边过滤 | `filterNetowrkFromDREMI(obj, rmP=0.01)` | `sd.filter_network_from_dremi(obj, rm_p=0.01)` |
| Step 3：基因 Z-score | `scDNS_3_GeneZscore_v2(obj)` | `sd.scdns_3_gene_zscore(obj)` |
| Step 4：单细胞贡献 | `scDNS_4_scContribution(obj, q.th=0.1)` | `sd.scdns_4_sc_contribution(obj, q_th=0.1)` |
| 一键全流程 | — | `sd.run_scdns_pipeline(obj)` |

---

## 核心输出结果说明

运行完成后，结果直接保存在 `obj` 对象中：

- **`obj.network`**（`pd.DataFrame`）：过滤后的互作边表，含 `MI_*`、`DREMI_1_*`、`DREMI_2_*`、`Div`、`cDiv_D1`、`cDiv_D2` 以及 `Div.chiSquare.LR` / `cDiv_*.chiSquare.LR`。
- **`obj.zscore`**（`pd.DataFrame`）：基因级扰动结果表，含 `Gene`、`degree`、`Zscores.Div`、`Zscores.cDiv`、`Zscores.ZsPlus`、三套零模型得分（`randNet` / `shuffleLabel` / `RandDistrubution`）以及最终的 **`combined_z`**、**`p_comb`**、**`p_adj`**。
- **`obj.sc_zscore`**（`pd.DataFrame`，形状 `n_sig_genes × n_cells`）：每个显著扰动基因在每个单细胞中的带符号扰动贡献评分。

---

## 可视化套件（`pyscdns.plotting`）

`pyscdns` 内置 **9 套出版级静态图（PNG/PDF/SVG）+ 零依赖离线可拖拽交互式网络 HTML**：

```python
# 1. 表达变化 (log2FC) vs 网络扰动 (combined_z) 象限图（突出静默 Non-DEG 重塑基因）
sd.plot_diff_fc_zscore(obj, fc_th=0.25, zs_th=3.0, top_n=12, save_path="fc_vs_zscore.png")

# 2. 单边 3×3 双条件 2D 联合密度 (DS) & DREVI 响应曲线对比（含 Δ 行数据点与简约曲线拟合）
sd.plot_density_compare(obj, gene1="RPL22", fit_curve=True, curve_models="all", show_delta=True, save_path="density_RPL22.png")

# 2b. 单基因多边 DREVI 对比（默认展示变化最大的 Top-5 互作伙伴）
sd.plot_density_compare_multi(obj, gene="RPL22", top_k=5, curve_models="best", show_delta=True, save_path="density_multi_RPL22.png")

# 3. 单基因 scZscore 的 UMAP 空间投影 + 条件小提琴图
sd.plot_sc_zscore_embedding(obj, gene="RPL22", embedding=adata, obsm_key="X_umap", save_path="sc_RPL22.png")

# 4. 基因集合的单细胞网络扰动评分（UMAP + 分组小提琴图）
sd.plot_geneset_sc_score(
    obj, genes=["RPL22", "RPS27", "RPS25", "RPL41"], embedding=adata,
    set_name="Ribosome Module", agg="mean_abs", save_path="geneset_score.png"
)

# 5. 可拖拽交互式力导向 HTML 网络（边粗细=融合散度，边颜色=ΔDREMI，点大小=基因扰动强度）
#    支持自选基因集 `genes=[...]` 与 `include_neighbors=False/True`（页面内可实时切换 1-hop 伙伴）
sd.plot_interactive_network(
    obj, output_html="scdns_network.html",
    genes=["RPL22", "RPS27", "RPS25", "RPL41", "RPL30"],
    include_neighbors=True, top_edges=200,
)

# 5b. 静态出版级网络图（PNG / PDF / SVG，相同视觉编码与 `include_neighbors` 支持）
sd.plot_network(
    obj, genes=["RPL22", "RPS27", "RPS25", "RPL41", "RPL30"],
    include_neighbors=True, top_edges=120, save_path="scdns_network.png",
)

# 6. 边级 DREMI(A) vs DREMI(B) 增强/断裂四象限图
sd.plot_rewiring_quadrant(obj, top_label=10, save_path="rewiring_quadrant.png")

# 7. 单基因互作伙伴重塑分解图（融合散度棒棒糖 + DREMI 偏移哑铃图）
sd.plot_gene_ego_rewiring(obj, gene="RPL22", top_k=15, save_path="ego_RPL22.png")

# 8. Top 扰动基因 × 单细胞/亚型 scZscore 聚类热图
sd.plot_sc_zscore_heatmap(obj, top_genes=20, save_path="sczscore_heatmap.png")
```

### 真实数据可视化展示（`PANC1GEM24H`：`CTRL` vs `GEM24H`）

- **可拖拽交互式网络**：下载并在任意浏览器打开 [docs/scdns_interactive_network.html](docs/scdns_interactive_network.html)，即可拖拽/固定节点、缩放平移、搜索基因、动态滑动阈值过滤边并一键导出 PNG。

**静态出版级网络图（`plot_network`，自选核心基因 + 1-hop 互作伙伴）**：
![Static Perturbation Network](docs/figures/demo_static_network.png)

| 表达差异 vs 网络扰动（`plot_diff_fc_zscore`） | 边级 DREMI 重塑四象限（`plot_rewiring_quadrant`） |
|---|---|
| ![FC vs Zscore](docs/figures/demo_fc_vs_zscore.png) | ![Rewiring Quadrant](docs/figures/demo_rewiring_quadrant.png) |

**3×3 双条件 2D 联合 & DREVI 密度对比（`plot_density_compare`）**：
![Density Compare](docs/figures/demo_density_compare.png)

**单基因 Top-5 多边 DREVI 互作重塑对比（`plot_density_compare_multi`）**：
![Multi-Edge DREVI Compare](docs/figures/demo_density_compare_multi.png)

**单基因互作伙伴重塑分解（`plot_gene_ego_rewiring`）**：
![Gene Ego Rewiring](docs/figures/demo_gene_ego_rewiring.png)

**单基因（`plot_sc_zscore_embedding`）与基因集（`plot_geneset_sc_score`）单细胞评分**：
![Single-Gene scZscore](docs/figures/demo_sc_single_gene.png)
![Gene-Set scZscore](docs/figures/demo_sc_geneset.png)

**单细胞扰动热图（`plot_sc_zscore_heatmap`）**：
![scZscore Heatmap](docs/figures/demo_sczscore_heatmap.png)

---

## 精度一致性与计算效率对比（vs R `scDNS` v0.2.1）

在真实单细胞数据集 `PANC1GEM24H`（350 基因 × 600 细胞 [250 `CTRL` vs 350 `GEM24H`]，5,788 条 `scDNSBioNet` 互作边，`repTime = 3`）上实测：

- **Step 1 零噪声逐元素精度**：边级 `Div` Pearson $r = 0.9999999998$，`cDiv` $r = 0.999997$，`DREMI` $r > 0.99997$；
- **端到端生物学结果一致性**：基因 `combined_z` Pearson $r = 0.9982$（Spearman $\rho = 0.9978$），Top-30 显著基因重合度 **29 / 30**，单细胞 `scZscore` 中位相关 $r = 0.9961$；
- **全流程耗时**：8 核 R `scDNS` v0.2.1 耗时 **426.2 s** → `pyscdns` CPU 仅需 **59.9 s（提速 7.1×）**、`pyscdns` GPU（RTX A6000）**78.5 s（提速 5.4×）**。

![Accuracy Parity](docs/figures/pyscdns_vs_R_accuracy_comparison.png)

![Speed Comparison](docs/figures/pyscdns_vs_R_speed_comparison.png)

---

## 文献引用

如果您在研究中使用了 **pyscdns** 或 **scDNS**，请引用我们的论文：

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

原版 R 语言仓库：[https://github.com/xiaolab-xjtu/scDNS](https://github.com/xiaolab-xjtu/scDNS)

### 相关基础方法参考
- **DREMI / DREVI**：Krishnaswamy, S. *et al.* Conditional density-based analysis of T cell signaling in single-cell data. *Science* **346**, 1250689 (2014).
- **MAGIC**：van Dijk, D. *et al.* Recovering Gene Interactions from Single-Cell Data Using Data Diffusion. *Cell* **174**, 716–729 (2018).

## 许可协议

仅限学术研究使用；未经事先书面许可，严禁用于商业用途。
