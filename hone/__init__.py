"""Hone: Gauge-canonical, iterative quotient-manifold statistical refinement engine."""

from .butterfly import ButterflyOrthogonalLinear
from .config import HoneConfig, make_scale0_cpu_config, make_scale1_gpu_config, make_scale2_gpu_config
from .export_sram import HoneCpuSramRuntime, export_hone_sram_package, load_hone_sram_into_model
from .gauge import GaugeSphereLinear, KeyBiasGauge, RotaryCache, SphereRMSNorm, StandardRMSNorm, apply_rope
from .memory import (
    DecoupledAssociativeMemory,
    MatchedDenseFFNNull,
    QuadraticKVAttentionControl,
    WoodburyCausalContextLayer,
    WoodburyContextCompiler,
)
from .model import BaselineTransformer, HoneModel, analytical_profile_from_config, compute_model_profile
from .objective import compute_hone_loss
from .phase2_hooks import DataGaugeQuotientTransform, MultigridHierarchyHook
from .plasticity import (
    WishartMicroAdapter,
    WishartSkillPatchReceipt,
    attach_wishart_adapters,
    collect_anchor_grams,
    compute_anchor_leakage_ratio,
    compute_pullback_projector,
    export_wishart_skill_patch,
    verify_wishart_skill_patch,
)
from .quant_sram import CODEBOOK_Q2, CODEBOOK_Q4, GaugeQuantLinear, HoneSRAMKernel, load_sram_c_lib
from .refine import (
    IterativeRefinementCore,
    ProximalConstraintProjector,
    RefinementBlock,
    StepPhaseConditioner,
    project_linear_conservation,
)

__all__ = [
    "ButterflyOrthogonalLinear",
    "HoneConfig",
    "make_scale0_cpu_config",
    "make_scale1_gpu_config",
    "make_scale2_gpu_config",
    "HoneCpuSramRuntime",
    "export_hone_sram_package",
    "load_hone_sram_into_model",
    "GaugeSphereLinear",
    "KeyBiasGauge",
    "RotaryCache",
    "SphereRMSNorm",
    "StandardRMSNorm",
    "apply_rope",
    "DecoupledAssociativeMemory",
    "MatchedDenseFFNNull",
    "QuadraticKVAttentionControl",
    "WoodburyCausalContextLayer",
    "WoodburyContextCompiler",
    "BaselineTransformer",
    "HoneModel",
    "analytical_profile_from_config",
    "compute_model_profile",
    "compute_hone_loss",
    "DataGaugeQuotientTransform",
    "MultigridHierarchyHook",
    "WishartMicroAdapter",
    "WishartSkillPatchReceipt",
    "attach_wishart_adapters",
    "collect_anchor_grams",
    "compute_anchor_leakage_ratio",
    "compute_pullback_projector",
    "export_wishart_skill_patch",
    "verify_wishart_skill_patch",
    "CODEBOOK_Q2",
    "CODEBOOK_Q4",
    "GaugeQuantLinear",
    "HoneSRAMKernel",
    "load_sram_c_lib",
    "IterativeRefinementCore",
    "ProximalConstraintProjector",
    "RefinementBlock",
    "StepPhaseConditioner",
    "project_linear_conservation",
]
