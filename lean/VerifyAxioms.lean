/-
  VerifyAxioms.lean
  Prints axioms for every exported HoneCore theorem so automated checks can assert
  zero custom axioms and zero classical/propext/quotient dependencies (literal [] axioms).
-/

import HoneCore

-- Module 1: GaugeInvariance (14 theorems)
#print axioms HoneCore.Gauge.int_sq_nonneg
#print axioms HoneCore.Gauge.normSq2_nonneg
#print axioms HoneCore.Gauge.normSq4_nonneg
#print axioms HoneCore.Gauge.normSq2_scale
#print axioms HoneCore.Gauge.dot2_scale_left
#print axioms HoneCore.Gauge.cosine_sq_gauge_invariant_2d
#print axioms HoneCore.Gauge.normSq4_scale
#print axioms HoneCore.Gauge.dot4_scale_left
#print axioms HoneCore.Gauge.cosine_sq_gauge_invariant_4d
#print axioms HoneCore.Gauge.rope2_key_bias_split_x
#print axioms HoneCore.Gauge.rope2_key_bias_split_y
#print axioms HoneCore.Gauge.rope2_logit_bias_separation
#print axioms HoneCore.Gauge.rope2_normSq_identity
#print axioms HoneCore.Gauge.rope2_dot_invariance

-- Module 2: ContractiveRefinement (11 theorems)
#print axioms HoneCore.Refinement.geometric_contraction_nat
#print axioms HoneCore.Refinement.strict_residual_descent
#print axioms HoneCore.Refinement.geom_telescoping_identity
#print axioms HoneCore.Refinement.banach_halting_envelope
#print axioms HoneCore.Refinement.sumNat_replicate_add
#print axioms HoneCore.Refinement.sumNat_map_mul
#print axioms HoneCore.Refinement.sumNat_le_len_mul
#print axioms HoneCore.Refinement.sumNat_map_sub_const
#print axioms HoneCore.Refinement.arg_weight_unit_mean_conservation
#print axioms HoneCore.Refinement.arg_weight_upper_bound
#print axioms HoneCore.Refinement.arg_weight_flat_invariance

-- Module 3: WishartPullback (9 theorems)
#print axioms HoneCore.Wishart.pullback_ge_ridge
#print axioms HoneCore.Wishart.pullback_strict_pos_def
#print axioms HoneCore.Wishart.rank1_outer_det_zero
#print axioms HoneCore.Wishart.wishart_ridge_det_identity
#print axioms HoneCore.Wishart.wishart_ridge_det_pos
#print axioms HoneCore.Wishart.orthogonal_adapter_preserves_output
#print axioms HoneCore.Wishart.orthogonal_adapter_pure_ridge_cost
#print axioms HoneCore.Wishart.pullback_polarization_identity
#print axioms HoneCore.Wishart.pullback_pythagorean_orthogonal

-- Module 4: SphericalQuantization (9 theorems)
#print axioms HoneCore.Quantization.errSq2_expand
#print axioms HoneCore.Quantization.spherical_voronoi_max_dot_imp_min_err
#print axioms HoneCore.Quantization.spherical_voronoi_min_err_imp_max_dot
#print axioms HoneCore.Quantization.ungauged_radial_distortion_amplification
#print axioms HoneCore.Quantization.canonical_bounded_distortion_2d
#print axioms HoneCore.Quantization.ternary_mac_eq_add_sub
#print axioms HoneCore.Quantization.gramDet2_lagrange_identity
#print axioms HoneCore.Quantization.gramDet2_nonneg
#print axioms HoneCore.Quantization.gramDet2_rope_invariance

-- Module 5: Layer2Operators (25 theorems — H8 through H14)
#print axioms HoneCore.Layer2.woodbury_inner_proj
#print axioms HoneCore.Layer2.woodbury_rank1_exact_inverse_x
#print axioms HoneCore.Layer2.woodbury_rank1_exact_inverse_y
#print axioms HoneCore.Layer2.woodbury_denom_pos
#print axioms HoneCore.Layer2.woodbury_exact_reversibility_x
#print axioms HoneCore.Layer2.woodbury_exact_reversibility_y
#print axioms HoneCore.Layer2.galerkin_coarse_energy_conservation
#print axioms HoneCore.Layer2.multigrid_restriction_prolongation_adjoint
#print axioms HoneCore.Layer2.quotient_loss_orbit_invariance
#print axioms HoneCore.Layer2.quotient_loss_diff_zero
#print axioms HoneCore.Layer2.quotient_empirical_risk_invariant
#print axioms HoneCore.Layer2.cayley_pythagorean_factor
#print axioms HoneCore.Layer2.cayley_block_normSq_preservation
#print axioms HoneCore.Layer2.cayley_block_dot_preservation
#print axioms HoneCore.Layer2.householder2_normSq_preservation
#print axioms HoneCore.Layer2.householder2_involution_x
#print axioms HoneCore.Layer2.householder2_involution_y
#print axioms HoneCore.Layer2.linear_delta_update_exact
#print axioms HoneCore.Layer2.zero_delta_zero_work
#print axioms HoneCore.Layer2.sparse_coord_zero_contrib
#print axioms HoneCore.Layer2.subspace_proj_nonexpansive_2d
#print axioms HoneCore.Layer2.prox_composed_contraction_nat
#print axioms HoneCore.Layer2.fixed_point_perturbation_bound_nat
#print axioms HoneCore.Layer2.orthogonal_patches_zero_cross_term
#print axioms HoneCore.Layer2.orthogonal_patches_additive_energy

-- Module 6: BedrockHorizon (35 theorems — H15 through H23 + Layer-6 Stop Sign)
#print axioms HoneCore.Bedrock.fiber_bundle_capacity_split
#print axioms HoneCore.Bedrock.hyperbolic_pythagorean_factor
#print axioms HoneCore.Bedrock.minkowski_hyperbolic_boost_invariant
#print axioms HoneCore.Bedrock.symplectic_area_shear_x_invariant
#print axioms HoneCore.Bedrock.symplectic_area_shear_p_invariant
#print axioms HoneCore.Bedrock.symplectic_area_cayley_preserve
#print axioms HoneCore.Bedrock.set_valued_interval_width_monotone
#print axioms HoneCore.Bedrock.mode_split_barycentre_conservation
#print axioms HoneCore.Bedrock.mode_split_variance_lift
#print axioms HoneCore.Bedrock.mode_split_variance_nonneg
#print axioms HoneCore.Bedrock.pareto_scalarization_monotone_weights
#print axioms HoneCore.Bedrock.pareto_revealed_preference_ineq
#print axioms HoneCore.Bedrock.pareto_higher_price_lower_cost
#print axioms HoneCore.Bedrock.active_bisection_volume_contract
#print axioms HoneCore.Bedrock.active_bisection_strict_drop
#print axioms HoneCore.Bedrock.active_bisection_beats_linear
#print axioms HoneCore.Bedrock.mzi_cascaded_unitary_norm_preserve
#print axioms HoneCore.Bedrock.analog_digital_split_nonexpansive
#print axioms HoneCore.Bedrock.stall_excludes_contraction
#print axioms HoneCore.Bedrock.cayley_basis_contraction_forward
#print axioms HoneCore.Bedrock.cayley_basis_contraction_reflect
#print axioms HoneCore.Bedrock.bounded_levin_budget_bound
#print axioms HoneCore.Bedrock.blackwell_sufficient_risk_invariance
#print axioms HoneCore.Bedrock.blackwell_postprocessing_risk_ge_opt
#print axioms HoneCore.Bedrock.dyadic_codebook_mdl_balance
#print axioms HoneCore.Bedrock.dyadic_codebook_mdl_strict_win
#print axioms HoneCore.Bedrock.dyadic_codebook_lossless_roundtrip
#print axioms HoneCore.Bedrock.reversible_bijection_injective
#print axioms HoneCore.Bedrock.reversible_zero_landauer_floor
#print axioms HoneCore.Bedrock.dissipative_landauer_energy_pos
#print axioms HoneCore.Bedrock.landauer_trajectory_additive
#print axioms HoneCore.Bedrock.layers_1_to_5_buildable
#print axioms HoneCore.Bedrock.layer_6_stop_all_ge_6
#print axioms HoneCore.Bedrock.peeling_total_hypotheses_23
#print axioms HoneCore.Bedrock.peeling_monotone_nonincreasing

-- Module 7: SphereCoveringS3 (13 theorems — exact S³ global minimax covering, 600-cell & E₈ shaping)
#print axioms HoneCore.SphereCovering.f4Codebook48_card
#print axioms HoneCore.SphereCovering.f4Codebook48_norms_exact
#print axioms HoneCore.SphereCovering.f4_witness_2110_exact_three_quarters
#print axioms HoneCore.SphereCovering.f4_pell_deep_hole_239_99_99_41
#print axioms HoneCore.SphereCovering.f4_deep_hole_orbit1_equidistant_zsqrt2
#print axioms HoneCore.SphereCovering.f4_deep_hole_orbit2_equidistant_zsqrt2
#print axioms HoneCore.SphereCovering.f4_chamber_half_bound
#print axioms HoneCore.SphereCovering.f4_chamber_exact_minimax_universal
#print axioms HoneCore.SphereCovering.cell600_tetrahedral_deep_hole_zsqrt5
#print axioms HoneCore.SphereCovering.cell600_covering_exceeds_85_and_81_pct
#print axioms HoneCore.SphereCovering.d4_shell3_lifts_f4_deep_holes_above_85_pct
#print axioms HoneCore.SphereCovering.e8_equal_rate_vs_two_bit_shaping_exact
#print axioms HoneCore.SphereCovering.hone0_scale2_exact_byte_footprints
