"""Convenience end-to-end pipeline wrapper for pyscdns."""

from __future__ import annotations

from typing import Optional, Sequence

from .contribution import scdns_4_sc_contribution
from .divergence import scdns_1_cal_divs
from .nea import filter_network_from_dremi, scdns_2_create_nea_model
from .object import ScDNSObject
from .zscore import scdns_3_gene_zscore


def run_scdns_pipeline(
    scdns_obj: ScDNSObject,
    rep_time: int = 5,
    filter_dremi: bool = True,
    dremi_rm_p: float = 0.01,
    compute_sc_contribution: bool = True,
    q_th: float = 0.05,
    top_gene: Optional[int] = None,
    sig_gene: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
) -> ScDNSObject:
    """Run the full 4-step scDNS v0.2.1 workflow end-to-end with unified seed control."""
    if seed is not None:
        scdns_obj.div_parameters["seed"] = seed
        scdns_obj.nea_parameters["seed"] = seed

    scdns_1_cal_divs(scdns_obj)
    scdns_2_create_nea_model(scdns_obj, rep_time=rep_time)
    if filter_dremi:
        filter_network_from_dremi(scdns_obj, rm_p=dremi_rm_p)
    scdns_3_gene_zscore(scdns_obj)
    if compute_sc_contribution:
        scdns_4_sc_contribution(scdns_obj, top_gene=top_gene, sig_gene=sig_gene, q_th=q_th)
    return scdns_obj
