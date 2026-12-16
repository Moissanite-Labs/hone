import HoneX24CausalCert

-- Exact axiom audit for every exported theorem in HoneX24CausalCert.
-- All theorems must depend only on axioms ⊆ {propext} (zero Classical.choice,
-- Quot.sound, sorryAx, or custom axioms).

#print axioms HoneX24CausalCert.state_bits_eq_192
#print axioms HoneX24CausalCert.state_bytes_eq_24
#print axioms HoneX24CausalCert.compression_ratio_w2048_exact
#print axioms HoneX24CausalCert.pack192_lt_pow192
#print axioms HoneX24CausalCert.unpack192_pack192
#print axioms HoneX24CausalCert.pack192_injective
#print axioms HoneX24CausalCert.encodeI64_lt_u64Mod
#print axioms HoneX24CausalCert.decodeI64_encodeI64
#print axioms HoneX24CausalCert.clampInt_bounds
#print axioms HoneX24CausalCert.clampInt_le_right
#print axioms HoneX24CausalCert.clampInt_eq_self
#print axioms HoneX24CausalCert.fshr_zero
#print axioms HoneX24CausalCert.c11_neg_fshr_exact
#print axioms HoneX24CausalCert.fshr_nonneg
#print axioms HoneX24CausalCert.fshr_le_of_mul_ge
#print axioms HoneX24CausalCert.fshr_ge_of_mul_le
#print axioms HoneX24CausalCert.fshr_abs_le
#print axioms HoneX24CausalCert.fshr_mono_right
#print axioms HoneX24CausalCert.default_config_p10_valid
#print axioms HoneX24CausalCert.default_config_p05_valid
#print axioms HoneX24CausalCert.init_in_box
#print axioms HoneX24CausalCert.in_box_fits_int64
#print axioms HoneX24CausalCert.state24_pack_unpack_roundtrip
#print axioms HoneX24CausalCert.step_scale_bounds
#print axioms HoneX24CausalCert.step_prod_and_adj_no_overflow
#print axioms HoneX24CausalCert.step_eta_and_tau_no_overflow
#print axioms HoneX24CausalCert.step_debt_and_drift_no_overflow
#print axioms HoneX24CausalCert.step_no_overflow_all_intermediates
#print axioms HoneX24CausalCert.step_preserves_box
#print axioms HoneX24CausalCert.step_esc_binary
#print axioms HoneX24CausalCert.trace_preserves_box
#print axioms HoneX24CausalCert.init_upper_debt_safe
#print axioms HoneX24CausalCert.step_preserves_upper_debt_safe
#print axioms HoneX24CausalCert.step_debt_super_telescoping
#print axioms HoneX24CausalCert.trace_super_telescoping
#print axioms HoneX24CausalCert.unconditional_adversarial_budget_bound
#print axioms HoneX24CausalCert.exact_telescoping_conservation
#print axioms HoneX24CausalCert.unsaturated_window_two_sided_bound
#print axioms HoneX24CausalCert.anti_windup_hard_cap_still_descends
#print axioms HoneX24CausalCert.step_jump_single_step_growth_obstruction
