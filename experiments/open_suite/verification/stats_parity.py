"""Field-specific numerical tolerances for independent aggregate reconstruction."""

GENERAL_FMS_ATOL = 1.0e-16
GENERAL_FMS_RTOL = 1.0e-9
CROSS_OS_POLAR_ATOL = 1.0e-15
CROSS_OS_POLAR_RTOL = 1.0e-6


def _assert_fms_parity(
    published: dict,
    rebuilt: dict,
    has_mn: bool,
    has_fm: bool,
    has_km: bool,
    require_raw: bool,
) -> None:
    """Assert untouched published FINAL_MASTER_STATS.json matches rebuilt temp copy (#21)."""
    def _skip_optional(path_tup: tuple[str, ...]) -> bool:
        if path_tup in (
            ("generated_at_utc",),
            ("step8_remediation", "step8e_cpu_replay_parity", "raw_data_checks", "cache_dir_redacted"),
        ):
            return True
        if require_raw:
            return False
        if not (has_mn and has_fm and has_km) and path_tup == (
            "step8_remediation",
            "step8e_cpu_replay_parity",
            "raw_data_checks",
        ):
            return True
        if len(path_tup) >= 3 and path_tup[:2] == ("step8_remediation", "centered_image_field_rescoring"):
            if path_tup[2] == "dc_energy_fraction" and len(path_tup) >= 4:
                enc = path_tup[3]
                if (enc == "mnist_spatial" and not has_mn) or (enc == "fmnist_spatial" and not has_fm) or (enc == "kmnist_spatial" and not has_km):
                    return True
            if path_tup[2] == "rescoring_cells":
                if not (has_mn and has_fm and has_km):
                    if len(path_tup) == 3:
                        return False
                    cname = path_tup[3]
                    if ("fmnist" in cname and not has_fm) or ("kmnist" in cname and not has_km) or ("mnist" in cname and "fmnist" not in cname and "kmnist" not in cname and not has_mn):
                        return True
        if len(path_tup) >= 4 and path_tup[:3] == ("step8_remediation", "step8i_posthoc_cross_dataset_transfer", "matched_5p04_per_image_and_wavelength"):
            sub = path_tup[3]
            if sub in ("per_image_available", "per_image_datasets_computed") and not (has_mn and has_fm and has_km):
                return True
            if sub in (
                "mnist", "pool_sqrt_i_mnist", "equal_width_area_binning_mnist",
                "input_shift_1px_mnist", "gamma_response_sweep_mnist",
                "gaussian_spatial_input_phase_mnist", "horizontal_mirror_5x5_mnist",
                "mnist_coherent_mode_photon_budget_1e10",
                "mnist_coherent_mode_zero_count_summary",
                "direct_noisy_field_mc_check_mnist",
                "per_image_mse_threshold_acceptance_mnist",
            ) and not has_mn:
                return True
            if sub in ("intensity_photon_budget_504", "adjacent_wl_intensity_crosstalk_504"):
                if not (has_mn or has_fm or has_km):
                    return True
                if len(path_tup) >= 5:
                    ds_pb_s = path_tup[4]
                    if (ds_pb_s == "mnist" and not has_mn) or (ds_pb_s == "kmnist" and not has_km) or (ds_pb_s == "fmnist" and not has_fm):
                        return True
                    if len(path_tup) >= 6 and path_tup[5] == "pre_fixed_mnist_train_illum" and not has_mn:
                        return True
                    if ds_pb_s == "mnist" and len(path_tup) >= 6 and path_tup[5] == "mnist_fitted_readout_cross_corpus_transfer_p1e10":
                        if not (has_km or has_fm):
                            return True
                        if len(path_tup) >= 7:
                            xf_k = path_tup[6]
                            if (xf_k == "kmnist_transfer" and not has_km) or (xf_k == "fmnist_transfer" and not has_fm):
                                return True
            if sub == "fixed_mnist_scale_multipliers" and not (has_mn and has_fm and has_km):
                return True
            if sub == "intensity_only_mse_control":
                if not (has_mn or has_fm or has_km):
                    return True
                if len(path_tup) >= 5:
                    ds_io = path_tup[4]
                    if (ds_io == "mnist" and not has_mn) or (ds_io == "kmnist" and not has_km) or (ds_io == "fmnist" and not has_fm):
                        return True
            if sub == "kmnist" and not has_km:
                return True
            if sub == "fmnist_posthoc_third_corpus" and not has_fm:
                return True
            if sub == "intensity_sqrt_encoding_sensitivity":
                if not (has_mn or has_km):
                    return True
                if len(path_tup) >= 5:
                    ds_sq = path_tup[4]
                    if (ds_sq == "mnist_sqrt" and not has_mn) or (ds_sq == "kmnist_sqrt" and not has_km):
                        return True
            if sub in ("exact_train_test_byte_duplicates", "exact_pooled_5x5_duplicates") and not (has_mn and has_fm and has_km):
                return True
            if sub == "per_wavelength" and len(path_tup) >= 5 and path_tup[4] in ("i3b_mnist_wins_of_10000_ch", "i3b_mnist_majority_wl_count") and not has_mn:
                return True
        if path_tup == ("step8_remediation", "step8i_posthoc_cross_dataset_transfer", "readout_gain_calibration_controls", "pre_gain_additive_noise_nu_crossover", "train_mean_baseline_mnist") and not has_mn:
            return True
        if path_tup in (
            ("step8_remediation", "self_review_9fe5807c_diagnostics", "i2_vs_i3b_mnist_decomposition", "per_image_interference_counterfactual"),
            ("step8_remediation", "self_review_9fe5807c_diagnostics", "i2_vs_i3b_mnist_decomposition", "per_image_win_margin_and_phase_sensitivity"),
        ) and not has_mn:
            return True
        return False

    gen_max_abs, gen_max_rel, gen_max_ratio = 0.0, 0.0, 0.0
    gen_worst_key = "<none>"
    pol_max_abs, pol_max_rel, pol_max_ratio = 0.0, 0.0, 0.0
    pol_worst_key = "<none>"

    def _walk(p_val, r_val, pth: tuple[str, ...]) -> None:
        nonlocal gen_max_abs, gen_max_rel, gen_max_ratio, gen_worst_key, pol_max_abs, pol_max_rel, pol_max_ratio, pol_worst_key
        if _skip_optional(pth) or pth == ("generated_at_utc",):
            return
        if pth == ("step8_remediation", "step8e_cpu_replay_parity", "raw_data_checks", "max_raw_pca_diff"):
            assert 0.0 <= float(p_val) <= 1e-8 and 0.0 <= float(r_val) <= 1e-8, f"PCA diff out of tolerance at {'.'.join(pth)}: pub={p_val} reb={r_val}"
            return
        if pth == ("step8_remediation", "step8e_cpu_replay_parity", "raw_data_checks", "max_raw_spatial_diff"):
            assert 0.0 <= float(p_val) <= 1e-12 and 0.0 <= float(r_val) <= 1e-12, f"Spatial diff out of tolerance at {'.'.join(pth)}: pub={p_val} reb={r_val}"
            return
        if isinstance(p_val, bool):
            assert isinstance(r_val, bool) and p_val is r_val, f"FMS parity bool mismatch at {'.'.join(pth)}"
            return
        if isinstance(p_val, (int, float)) and not isinstance(p_val, bool):
            fp, fr = float(p_val), float(r_val)
            diff_abs = abs(fp - fr)
            diff_rel = diff_abs / abs(fp) if abs(fp) > 0.0 else 0.0
            key_str = ".".join(pth)
            # Cross-OS libm float32 cosf/sinf (1 ULP in build_target_matrices torch.polar) affects
            # only archived_mask_calibration_and_codebook_controls; keep strict 1e-16/1e-9 everywhere else.
            if len(pth) >= 2 and pth[:2] == ("step8_remediation", "archived_mask_calibration_and_codebook_controls"):
                tol_fms = max(CROSS_OS_POLAR_ATOL, CROSS_OS_POLAR_RTOL * abs(fp))
                pol_max_abs = max(pol_max_abs, diff_abs)
                pol_ratio_cur = diff_abs / tol_fms
                if pol_ratio_cur > pol_max_ratio or (pol_ratio_cur == pol_max_ratio and diff_abs > 0.0 and pol_worst_key == "<none>"):
                    pol_max_ratio = pol_ratio_cur
                    pol_worst_key = key_str
                if abs(fp) >= CROSS_OS_POLAR_ATOL / CROSS_OS_POLAR_RTOL:
                    pol_max_rel = max(pol_max_rel, diff_rel)
            else:
                tol_fms = max(GENERAL_FMS_ATOL, GENERAL_FMS_RTOL * abs(fp))
                gen_max_abs = max(gen_max_abs, diff_abs)
                gen_ratio_cur = diff_abs / tol_fms
                if gen_ratio_cur > gen_max_ratio or (gen_ratio_cur == gen_max_ratio and diff_abs > 0.0 and gen_worst_key == "<none>"):
                    gen_max_ratio = gen_ratio_cur
                    gen_worst_key = key_str
                if abs(fp) >= GENERAL_FMS_ATOL / GENERAL_FMS_RTOL:
                    gen_max_rel = max(gen_max_rel, diff_rel)
            assert diff_abs <= tol_fms, f"FMS parity float mismatch at {key_str}: pub={fp} reb={fr} (tol={tol_fms:.3e})"
            return
        if isinstance(p_val, dict):
            assert isinstance(r_val, dict), f"FMS parity dict expected at {'.'.join(pth)}"
            if not require_raw:
                p_keys = {k for k in p_val if not _skip_optional(pth + (k,))}
                r_keys = {k for k in r_val if not _skip_optional(pth + (k,))}
            else:
                p_keys = set(p_val.keys())
                r_keys = set(r_val.keys())
            assert p_keys == r_keys, (
                f"FMS parity key mismatch at {'.'.join(pth)}: pub-reb={sorted(p_keys - r_keys)}, reb-pub={sorted(r_keys - p_keys)}"
            )
            for k in sorted(p_keys):
                _walk(p_val[k], r_val[k], pth + (k,))
            return
        if isinstance(p_val, list):
            assert isinstance(r_val, list) and len(p_val) == len(r_val), f"FMS parity list mismatch at {'.'.join(pth)}"
            for idx, (pi, ri) in enumerate(zip(p_val, r_val)):
                _walk(pi, ri, pth + (f"[{idx}]",))
            return
        assert p_val == r_val, f"FMS parity mismatch at {'.'.join(pth)}: pub={p_val!r} reb={r_val!r}"

    _walk(published, rebuilt, ())
    print(
        f"  FINAL_MASTER_STATS parity worst observed: general(max_abs={gen_max_abs:.3e}, max_rel(|ref|>=atol/rtol)={gen_max_rel:.3e}, max_tol_ratio={gen_max_ratio:.3e}, "
        f"worst_key={gen_worst_key}, tol=max({GENERAL_FMS_ATOL:.0e}, {GENERAL_FMS_RTOL:.0e}*|ref|)); "
        f"polar_libm(max_abs={pol_max_abs:.3e}, max_rel(|ref|>=atol/rtol)={pol_max_rel:.3e}, max_tol_ratio={pol_max_ratio:.3e}, "
        f"worst_key={pol_worst_key}, tol=max({CROSS_OS_POLAR_ATOL:.0e}, {CROSS_OS_POLAR_RTOL:.0e}*|ref|))"
    )
