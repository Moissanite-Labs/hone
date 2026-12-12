"""Configuration and exact parameter/FLOP accounting for Hone and matched baselines."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Literal


GaugeMode = Literal["sphere", "euclidean"]
QuantMode = Literal["none", "ternary", "q2", "q4"]


@dataclass
class HoneConfig:
    """Modular configuration toggling every Hone pillar (H1-H7) and matched null.

    Pillars:
        H1 (use_decoupled_memory): O(sqrt(M)) spherical product-key associative memory
            vs matched iso-param dense FFN null (use_dense_ffn_null=True).
        H2 (gauge_mode="sphere", use_key_bias_gauge=True): Canonical quotient-manifold
            unit-sphere weight rows + SphereRMSNorm + 0-bpw linear-RoPE key bias.
        H3 (n_core_layers, k_max): Compact shared iterative refinement operator T_theta
            operating in continuous latent space with sinusoidal + rank-2 step phase.
        H4 (adaptive_depth=True): Differentiable ACT + relative-residual halting gate
            vs matched fixed-depth uniform loop null (adaptive_depth=False).
        H5 (surprise_weight_alpha > 0): Failure-boundary surprise reweighting
            w_{it} = 1 + alpha * (p_err_{it} - p_bar_i) + ponder/contraction MDL reg
            vs matched uniform-CE null (surprise_weight_alpha=0.0).
        H6 (quant_mode in {"ternary", "q2", "q4"}): Native gauge-canonical low-bit QAT
            with PC-WSC Wishart curvature weighting (use_wishart_quant=True)
            vs un-gauged Euclidean quantization null (gauge_mode="euclidean", use_wishart_quant=False).
        H7 (wishart_a_rel=0.05): Wishart-pullback orthogonal micro-plasticity g_a = J^T J + aI.
    """

    # Core dimensions
    vocab_size: int = 4096
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1344
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    dropout: float = 0.0

    # H2: Canonical Quotient-Manifold Geometry
    gauge_mode: GaugeMode = "sphere"
    use_sphere_norm: bool = True
    sphere_learnable_scale: bool = False
    use_key_bias_gauge: bool = True
    gauge_eps: float = 1e-8

    # H3 & H4: Adaptive-Depth Iterative Refinement Operator T_theta
    n_core_layers: int = 2
    k_max: int = 6
    k_target: float = 3.0
    k_fixed: int = 3
    adaptive_depth: bool = True
    step_cond_rank: int = 2
    halt_eps: float = 0.01
    residual_halt_thresh: float = 0.03
    use_sparse_experts: bool = False
    n_experts: int = 1
    top_k_experts: int = 1

    # H1: Decoupled Content-Addressed Associative Memory Bank
    use_decoupled_memory: bool = True
    use_dense_ffn_null: bool = False
    memory_subkeys: int = 128          # S -> M = S^2 = 16,384 slots
    memory_key_dim: int = 64           # d_k per half-key (total query dim = 2 * H * d_k)
    memory_val_dim: int = 512          # d_v (matches d_model by default)
    memory_heads: int = 1              # H >= 1 parallel spherical product-key routing heads
    memory_top_k: int = 8
    memory_sub_top_k: int = 16
    memory_temperature: float = 12.0
    quantize_memory_values: bool = False  # H6 O(K)-active spherical ternary QAT on memory values

    # H5: Surprise-Weighted Failure-Boundary MDL Objective
    surprise_weight_alpha: float = 1.0
    ponder_loss_weight: float = 0.05
    contraction_loss_weight: float = 0.01

    # H6: Native Low-Bit Gauge-Canonical Quantization + Wishart Curvature
    quant_mode: QuantMode = "none"
    use_wishart_quant: bool = True
    quant_wishart_a_rel: float = 0.05
    quant_ema_decay: float = 0.95
    quant_block_size: int = 32

    # H7: Wishart-Pullback Orthogonal Micro-Plasticity
    wishart_a_rel: float = 0.05
    plasticity_rank: int = 8

    # Layer-2 Unlocks (H8, H11, H12, H13, H14)
    # H8: Closed-form rank-r Woodbury fast-weight context compiler
    use_woodbury_context: bool = False
    woodbury_key_dim: int = 64
    woodbury_ridge: float = 0.25
    woodbury_rank: int = 0             # 0 = full key_dim; >0 = rank-r truncated operator
    # H11: Exact O(d log d) Cayley-Butterfly orthogonal linear operators & hybrid braiding
    use_butterfly_linear: bool = False
    butterfly_stacks: int = 2
    use_butterfly_step_mixer: bool = False  # Non-destructive orthogonal multi-hop step mixer
    butterfly_mixer_stacks: int = 2
    use_hierarchical_routing: bool = False  # Vectorized Butterfly-orthogonal pathway router (core/mem/woodbury)
    # H12: Delta-sparse residual propagation (|Delta x_i| > eps * rms(x))
    delta_sparse_mode: bool = False
    delta_sparse_eps: float = 0.05
    delta_sparse_random_null: bool = False
    # H13: Alternating proximal constraint projection Pi_C(T_theta(x_k))
    use_proximal_projection: bool = False
    proximal_constraint: str = "typed_sphere"  # "sphere_radius", "conservation_zero_sum", "typed_sphere"
    proximal_groups: int = 4
    # H14: O(1)-memory implicit fixed-point / phantom-gradient adjoint
    implicit_adjoint: bool = False
    phantom_grad_steps: int = 1
    # H14a-Contractive: Law-2 steelman Banach contractive fixed-point operator
    contractive_implicit: bool = False
    contractive_gamma: float = 0.75
    contractive_damping: float = 0.80
    contractive_spectral_norm: bool = True
    contractive_spec_bound: float = 2.5
    contractive_unrolled: bool = False

    # Baseline Transformer control (only used by BaselineTransformer)
    n_baseline_layers: int = 6
    d_ff_baseline: int = 1408

    # Misc
    tie_embeddings: bool = True
    seed: int = 42
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {self.k_max}")
        if self.k_fixed < 1 or self.k_fixed > self.k_max:
            raise ValueError(f"k_fixed ({self.k_fixed}) must be in [1, k_max={self.k_max}]")
        if self.use_decoupled_memory and self.use_dense_ffn_null:
            raise ValueError("Cannot enable both use_decoupled_memory and use_dense_ffn_null simultaneously")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def memory_slots(self) -> int:
        return self.memory_subkeys * self.memory_subkeys

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def clone(self, **overrides: Any) -> "HoneConfig":
        data = self.to_dict()
        data.update(overrides)
        return HoneConfig(**data)


def make_scale0_cpu_config(**overrides: Any) -> HoneConfig:
    """Tiny Scale-0 CPU config (d=64, <300 MiB RSS) for fast local R4 tests."""
    cfg = HoneConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        n_core_layers=1,
        k_max=4,
        k_target=2.0,
        k_fixed=2,
        memory_subkeys=16,      # M = 256 slots
        memory_key_dim=16,
        memory_val_dim=64,
        memory_top_k=4,
        memory_sub_top_k=8,
        n_baseline_layers=3,
        d_ff_baseline=144,
    )
    return cfg.clone(**overrides) if overrides else cfg


def make_scale1_gpu_config(**overrides: Any) -> HoneConfig:
    """Scale-1 (~19.8M params) iso-param & iso-FLOP config for cloud GPU ablation ladder."""
    cfg = HoneConfig(
        vocab_size=4096,
        d_model=512,
        n_heads=8,
        n_kv_heads=4,
        d_ff=1344,
        max_seq_len=256,
        n_core_layers=2,
        k_max=6,
        k_target=3.0,
        k_fixed=3,
        memory_subkeys=152,     # M = 23,104 slots -> ~11.83M memory params
        memory_key_dim=64,
        memory_val_dim=512,
        memory_top_k=8,
        memory_sub_top_k=16,
        n_baseline_layers=6,
        d_ff_baseline=1408,     # 6 layers -> ~19.8M total params, ~35.4M active FLOPs/tok
    )
    return cfg.clone(**overrides) if overrides else cfg


def make_scale2_gpu_config(**overrides: Any) -> HoneConfig:
    """Scale-2 (~131M params) braided Hone-0 config iso-param (<2%) & iso-FLOP (<2%) matched to Baseline.

    Braids all verified Scale-1 winners without destructive interference:
      - H1: 4-head O(sqrt(M)) spherical product-key associative memory (M=65,536 slots, d_v=896)
      - H2+H6: Quotient-sphere + 0-bpw KeyBiasGauge + Wishart spherical ternary QAT (1.67 bpw)
      - H3/H4: 6-layer shared adaptive-depth refinement core (k_max=4, k_target=2.0)
      - H5: Surprise-weighted failure-boundary MDL objective
      - H8: Closed-form causal Woodbury fast-weight context compiler (d_k=64)
      - H11: Hybrid Cayley-Butterfly orthogonal step mixer + vectorized hierarchical pathway router
      - H12: Delta-sparse residual propagation (eps=0.05)
      - H13: Alternating proximal typed-sphere constraint projection (8 groups)
    """
    cfg = HoneConfig(
        vocab_size=8192,
        d_model=1024,
        n_heads=16,
        n_kv_heads=4,
        d_ff=2496,
        max_seq_len=256,
        n_core_layers=6,
        k_max=4,
        k_target=2.0,
        k_fixed=2,
        adaptive_depth=True,
        use_decoupled_memory=True,
        memory_subkeys=256,          # M = 65,536 slots (exact uint16 index)
        memory_key_dim=64,
        memory_val_dim=896,
        memory_heads=4,
        memory_top_k=8,
        memory_sub_top_k=16,
        quantize_memory_values=True,
        quant_mode="ternary",
        use_wishart_quant=True,
        quant_wishart_a_rel=0.05,
        use_woodbury_context=True,
        woodbury_key_dim=64,
        woodbury_ridge=0.25,
        use_butterfly_linear=False,
        use_butterfly_step_mixer=True,
        butterfly_mixer_stacks=2,
        use_hierarchical_routing=True,
        delta_sparse_mode=True,
        delta_sparse_eps=0.05,
        use_proximal_projection=True,
        proximal_constraint="typed_sphere",
        proximal_groups=8,
        plasticity_rank=8,
        wishart_a_rel=0.05,
        n_baseline_layers=12,
        d_ff_baseline=2528,          # 12 layers -> ~133.0M total params, ~261.8M active FLOPs/tok
    )
    return cfg.clone(**overrides) if overrides else cfg
