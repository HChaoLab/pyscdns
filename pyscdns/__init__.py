"""pyscdns: Fast Python implementation of scDNS (Single-Cell Network Divergence Analysis).

Features:
- 1:1 algorithmic parity with R scDNS v0.2.1 (N-normalized 2D kNN density + unified seed)
- Dual compute backends: multi-core CPU (Numba JIT 2D KD-Tree) and optional GPU (PyTorch CUDA)
- Built-in scDNSBioNet reference network
"""

from .contribution import sc_contribution_v5, scdns_4_sc_contribution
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
from .density_gpu import cuda_is_available
from .divergence import get_kld_ckld_network, resolve_device, scdns_1_cal_divs
from .magic import magic_impute, magic_impute_by_group
from .nea import (
    create_nea_model_robustness,
    filter_network_from_dremi,
    scdns_2_create_nea_model,
)
from .object import ScDNSObject, anndata_to_scdns, create_scdns_object
from .pipeline import run_scdns_pipeline
from .plotting import (
    compute_geneset_sc_score,
    plot_density_compare,
    plot_density_compare_multi,
    plot_diff_fc_zscore,
    plot_gene_ego_rewiring,
    plot_geneset_sc_score,
    plot_interactive_network,
    plot_network,
    plot_rewiring_quadrant,
    plot_sc_zscore_embedding,
    plot_sc_zscore_heatmap,
)
from .preprocess import (
    cal_gene_inf_amount,
    detect_duplicate_edges,
    get_double_dropout,
    load_scdns_bionet,
    normalize_data,
    pre_filter_net,
    rm_not_expressed_genes,
)
from .zscore import combine_stouffer, get_zscore_v2, scdns_3_gene_zscore

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "ScDNSObject",
    "create_scdns_object",
    "anndata_to_scdns",
    "load_scdns_bionet",
    "normalize_data",
    "magic_impute",
    "magic_impute_by_group",
    "rm_not_expressed_genes",
    "detect_duplicate_edges",
    "pre_filter_net",
    "get_double_dropout",
    "cal_gene_inf_amount",
    "cuda_is_available",
    "resolve_device",
    "default_div_weight",
    "compute_group_knn_density_cpu",
    "compute_group_kde_density_cpu",
    "compute_conditional_density",
    "remove_noise_in_cds_two_ds",
    "mi_from_density_2d",
    "jsd_batch_raw_matrix",
    "jsd_batch_robust_matrix",
    "kld_batch_matrix",
    "get_kld_ckld_network",
    "scdns_1_cal_divs",
    "create_nea_model_robustness",
    "scdns_2_create_nea_model",
    "filter_network_from_dremi",
    "get_zscore_v2",
    "combine_stouffer",
    "scdns_3_gene_zscore",
    "sc_contribution_v5",
    "scdns_4_sc_contribution",
    "run_scdns_pipeline",
    "compute_geneset_sc_score",
    "plot_diff_fc_zscore",
    "plot_density_compare",
    "plot_density_compare_multi",
    "plot_sc_zscore_embedding",
    "plot_geneset_sc_score",
    "plot_interactive_network",
    "plot_network",
    "plot_rewiring_quadrant",
    "plot_gene_ego_rewiring",
    "plot_sc_zscore_heatmap",
]
