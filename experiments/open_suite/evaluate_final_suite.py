#!/usr/bin/env python3
"""evaluate_final_suite.py

Master statistical analysis & zero-refit blind-test evaluator for the
Open-Boundary Optical Scaling Law Paper Suite (paper_suite_20261116).

Strictly read-only with respect to PREREGISTERED_PREDICTIONS.json (verifies
SHA-256 lock before evaluating blind tests). Reads per-entry metrics via
metric_reader.read_per_entry_metrics (dividing legacy eps_dist_c128_mean by
Ni_side**2 strictly when input_dist != 'uniform' or (input_dim is not None and
int(input_dim) < Ni_side**2), and using full-space eps_c128_mean directly for
implicit or explicit full-rank uniform runs) and cross-checks it against
rel_eps_dist_c128_mean.

Outputs:
  open_suite/analysis/FINAL_MASTER_STATS.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_SELF_DIR = str(Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

from metric_reader import read_per_entry_metrics  # noqa: E402


def _configure_paths(project_root: Path) -> None:
    global BASE, STEP1_DIR, WAVE1_DIR, OS_DIR, S2_DIR, S3_DIR, S4_DIR
    global JAC_PATH, HIGH_MC_PATH, JAC_S4H_PATH, PREREG_PATH, LEGACY_BAND25K_PATH, OUT_PATH
    BASE = project_root.resolve()
    STEP1_DIR = BASE / "patch_controls" / "results_step1"
    WAVE1_DIR = BASE / "results"
    OS_DIR = BASE / "open_suite"
    S2_DIR = OS_DIR / "results" / "merged"
    S3_DIR = OS_DIR / "results_step3" / "merged"
    S4_DIR = OS_DIR / "results_step4" / "merged"
    JAC_PATH = OS_DIR / "results_step3" / "jacobian_5x5_open.json"
    HIGH_MC_PATH = OS_DIR / "results_step4" / "high_mc_ceilings_M48_W10.json"
    JAC_S4H_PATH = OS_DIR / "results_step4" / "jacobian_5x5_trained_and_seed1.json"
    PREREG_PATH = OS_DIR / "analysis" / "PREREGISTERED_PREDICTIONS.json"
    LEGACY_BAND25K_PATH = OS_DIR / "band25k_legacy_summary.json"
    OUT_PATH = OS_DIR / "analysis" / "FINAL_MASTER_STATS.json"


_configure_paths(Path(__file__).resolve().parent.parent)

EXPECTED_PREREG_SHA256 = "56bc04117d55b68384a46c03c98a93ac2316cd776a9892814a7f22ed9341f4f3"


def _safe_lin_cross_positive(v3: float, v2: float, n2: float, n3: float) -> tuple[float | None, str]:
    """Solve (n3 - n2) + (v3 - v2)*(1e10 / P) = 0 cleanly for P > 0."""
    if not (math.isfinite(v3) and math.isfinite(v2) and math.isfinite(n2) and math.isfinite(n3)):
        return None, "non_finite_input"
    den_c = n2 - n3
    if abs(den_c) <= 1.0e-30:
        return None, "zero_denominator"
    num_c = (v3 - v2) * 1.0e10
    if not math.isfinite(num_c):
        return None, "non_finite_input"
    val_c = num_c / den_c
    if (not math.isfinite(val_c)) or val_c <= 0.0:
        return None, "non_positive_crossover"
    return float(val_c), "valid_analytic_positive"


def _student_t_975(df: int) -> float:
    """Return exact two-sided 95% Student-t critical value (t_{0.975, df}) for df >= 1."""
    table = {
        1: 12.706204736432095,
        2: 4.302652729911275,
        3: 3.182446305284263,
        4: 2.7764451051977987,
        5: 2.570581835636314,
        6: 2.4469118511449692,
        7: 2.3646242515927844,
        8: 2.306004135204166,
        9: 2.262157162798205,
        10: 2.228138851986273,
        11: 2.200985160091639,
        12: 2.1788128296672295,
        15: 2.1314495455597754,
        20: 2.0859634472658644,
        24: 2.0638985616280205,
        30: 2.0422724563012373,
    }
    if int(df) in table:
        return table[int(df)]
    try:
        from scipy.stats import t as _sp_t
        return float(_sp_t.ppf(0.975, int(df)))
    except Exception:
        # Cornish-Fisher approximation for df not in exact table
        z = 1.959963984540054
        d = float(max(int(df), 1))
        return float(z + (z ** 3 + z) / (4.0 * d) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96.0 * d * d))


def _bracket_and_bisect_log10(
    fn_eval,
    lo_init: float = 10.0,
    hi_init: float = 18.0,
    tol: float = 1.0e-12,
    scale_fn=None,
    rel_tol: float = 1.0e-9,
    allow_expand: bool = False,
) -> tuple[float | None, str]:
    """Bracket and bisect fn_eval(log10_P) = 0 assuming monotonic/single-root behavior in the bracket.

    Note: Frozen-readout curves are strictly affine a + b/P (solved analytically by
    _safe_lin_cross_positive). Per-budget refitted readout curves re-optimize readout
    weights as P varies and can be non-monotonic (e.g., rising between P=1e10 and P=1e11).
    This helper checks only [lo_init, hi_init] and mid0 on the initial bracket; callers of
    potentially non-monotonic curves must pair it with a dense log10(P) grid scan.
    """
    def _tol_at(lp: float) -> float:
        if scale_fn is None:
            return tol
        sv = abs(float(scale_fn(lp)))
        return max(tol, rel_tol * sv) if math.isfinite(sv) else tol

    mid0 = 0.5 * (lo_init + hi_init)
    f_lo = fn_eval(lo_init)
    f_hi = fn_eval(hi_init)
    f_mid0 = fn_eval(mid0)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi) and math.isfinite(f_mid0)):
        return None, "non_finite_endpoint"
    t_lo = _tol_at(lo_init)
    t_hi = _tol_at(hi_init)
    t_mid0 = _tol_at(mid0)
    if f_lo == 0.0 and f_hi == 0.0 and f_mid0 == 0.0:
        return None, "identically_zero_within_tol"
    if (scale_fn is not None) and abs(f_lo) <= t_lo and abs(f_hi) <= t_hi and abs(f_mid0) <= t_mid0:
        return None, "indistinguishable_within_tol"
    if f_lo == 0.0:
        return float(10.0 ** lo_init), "valid_endpoint"
    if f_hi == 0.0:
        return float(10.0 ** hi_init), "valid_endpoint"

    lo_p, hi_p = lo_init, hi_init
    expanded = False
    if f_lo * f_hi > 0.0:
        if abs(f_lo) <= t_lo and abs(f_hi) <= t_hi and abs(f_mid0) <= t_mid0:
            return None, "indistinguishable_within_tol"
        if not allow_expand:
            return None, "no_root_in_bracket"
        grid_p = np.linspace(8.0, 20.0, 25)
        grid_v = [fn_eval(float(gp)) for gp in grid_p]
        for gp, gv in zip(grid_p, grid_v):
            if gv == 0.0:
                return float(10.0 ** float(gp)), "valid_endpoint_expanded"
        found_br = False
        for gi in range(len(grid_p) - 1):
            va, vb = grid_v[gi], grid_v[gi + 1]
            if math.isfinite(va) and math.isfinite(vb) and (va * vb < 0.0):
                lo_p, hi_p = float(grid_p[gi]), float(grid_p[gi + 1])
                f_lo = va
                f_hi = vb
                found_br = True
                expanded = True
                break
        if not found_br:
            if all(math.isfinite(gv) and abs(gv) <= _tol_at(float(gp)) for gp, gv in zip(grid_p, grid_v)):
                return None, "indistinguishable_within_tol"
            return None, "no_root_in_bracket"

    for _ in range(70):
        mid_p = 0.5 * (lo_p + hi_p)
        f_m = fn_eval(mid_p)
        if not math.isfinite(f_m):
            return None, "non_finite_midpoint"
        if f_m == 0.0:
            return float(10.0 ** mid_p), "valid_bracketed_expanded" if expanded else "valid_bracketed"
        if (f_m > 0.0) == (f_lo > 0.0):
            lo_p = mid_p
            f_lo = f_m
        else:
            hi_p = mid_p
    mid_fin = 0.5 * (lo_p + hi_p)
    f_fin = fn_eval(mid_fin)
    if not math.isfinite(f_fin):
        return None, "non_finite_midpoint"
    return float(10.0 ** mid_fin), "valid_bracketed_expanded" if expanded else "valid_bracketed"


def bootstrap_ols_log10(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit log10(y) = intercept + slope * log10(x) with percentile bootstrap 95% CIs."""
    lx = np.log10(np.asarray(x, dtype=np.float64))
    ly = np.log10(np.asarray(y, dtype=np.float64))
    n = len(lx)
    if n < 3:
        raise ValueError(f"Need >=3 points for OLS, got {n}")
    X = np.column_stack([np.ones(n), lx])
    beta, *_ = np.linalg.lstsq(X, ly, rcond=None)
    pred = X @ beta
    resid = ly - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rms_dex = float(np.sqrt(ss_res / n))

    rng = np.random.default_rng(seed)
    slopes = np.empty(n_boot, dtype=np.float64)
    intercepts = np.empty(n_boot, dtype=np.float64)
    deg_cnt = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(lx[idx]) < 1e-12:
            deg_cnt += 1
            slopes[b] = beta[1]
            intercepts[b] = beta[0]
            continue
        Xb = X[idx]
        bb, *_ = np.linalg.lstsq(Xb, ly[idx], rcond=None)
        intercepts[b] = bb[0]
        slopes[b] = bb[1]

    return {
        "n_points": int(n),
        "intercept_log10": float(beta[0]),
        "prefactor": float(10.0 ** beta[0]),
        "slope": float(beta[1]),
        "slope_ci95": [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))],
        "intercept_ci95": [float(np.percentile(intercepts, 2.5)), float(np.percentile(intercepts, 97.5))],
        "r2_log": float(r2),
        "rms_dex": float(rms_dex),
        "degenerate_fallback_count": int(deg_cnt),
        "_boot_slopes": slopes,  # stripped before JSON dump
    }


def strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): strip_private(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def rel_path(p: Path) -> str:
    """Return a clean POSIX path relative to BASE for portable release metadata."""
    try:
        return p.resolve().relative_to(BASE.resolve()).as_posix()
    except ValueError:
        return p.name


def load_run(rf: Path) -> dict[str, Any]:
    d = json.loads(rf.read_text(encoding="utf-8"))
    cfg = d["config"]
    der = d["derived"]

    pm = read_per_entry_metrics(d)
    Ni = pm["Ni"]
    No = pm["No"]
    uses_cov = pm["uses_cov"]
    eps_full = pm["eps_full_mean"]
    eps_full_med = pm["eps_full_median"]
    rel_full = pm["rel_full_mean"]
    eps_dist_true = pm["eps_dist_mean"]
    eps_dist_med_true = pm["eps_dist_median"]
    rel_dist = pm["rel_dist_mean"]

    bw_rel = float(der.get("bw_rel", cfg.get("band_width") or (cfg.get("lambda_max_factor", 1.0875) - cfg.get("lambda_min_factor", 0.9125))))
    K = int(cfg["K"])
    M = int(cfg["M_layer"])
    W = int(cfg["W"])
    d_eff_in = float(der.get("d_eff_input", Ni))
    phi_spec = bw_rel * K * M / float(W)
    phi_spec_eff = bw_rel * K * M * float(Ni) / float(W * max(d_eff_in, 1e-9))
    n_over_d_full = float(der.get("N_over_D_full", der.get("N_over_D", (K * M * M) / (2.0 * W * Ni * No))))
    n_over_d_eff = float(der.get("N_over_D_eff", n_over_d_full))

    d["_derived_eval"] = {
        "source_path": rel_path(rf),
        "Ni": Ni,
        "No": No,
        "d_eff_input": d_eff_in,
        "uses_cov": uses_cov,
        "eps_full": eps_full,
        "eps_full_median": eps_full_med,
        "rel_eps_full": rel_full,
        "eps_dist_true": eps_dist_true,
        "eps_dist_median_true": eps_dist_med_true,
        "rel_eps_dist": rel_dist,
        "ratio_eps_dist_over_rel_div3": (eps_dist_true / (rel_dist / 3.0)) if rel_dist > 1e-18 else 1.0,
        "bw_rel": bw_rel,
        "phi_spec": phi_spec,
        "phi_spec_eff": phi_spec_eff,
        "N_over_D_full": n_over_d_full,
        "N_over_D_eff": n_over_d_eff,
    }
    return d


def load_dir(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    if not root.is_dir():
        return out
    for rf in sorted(root.glob("*/result.json")):
        try:
            d = load_run(rf)
            if d.get("status") == "PASS":
                out[d["config"]["run_id"]] = d
        except Exception as e:
            print(f"[WARN] Failed loading {rf}: {e}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate all open-boundary results into FINAL_MASTER_STATS.json.")
    ap.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--dataset_cache_dir", type=Path, default=None)
    ap.add_argument("--require_raw_data", action="store_true")
    ap.add_argument("--out_json", type=Path, default=None, help="Optional output JSON path (atomic write; defaults to open_suite/analysis/FINAL_MASTER_STATS.json).")
    args = ap.parse_args()
    _configure_paths(args.project_root)

    s1 = load_dir(STEP1_DIR)
    s2 = load_dir(S2_DIR)
    s3 = load_dir(S3_DIR)
    s4 = load_dir(S4_DIR)
    all_runs = {**s1, **s2, **s3, **s4}

    # Load paired Wave 1 periodic M=50 baselines
    w1_m50 = {}
    for rf in sorted(WAVE1_DIR.glob("set*/*M50*/result.json")):
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
            rid = d.get("config", {}).get("run_id", rf.parent.name)
            if rid.startswith("st3a_M50_") and ("_s0" in rid) and d.get("status") == "PASS":
                w1_m50[rid] = (d, str(rf))
        except Exception:
            pass

    jac_summary = json.loads(JAC_PATH.read_text(encoding="utf-8")) if JAC_PATH.is_file() else None
    jac_s4h = json.loads(JAC_S4H_PATH.read_text(encoding="utf-8")) if JAC_S4H_PATH.is_file() else None
    jac_total_svds = (len(jac_summary.get("runs", [])) if isinstance(jac_summary, dict) else 0) + (
        (len(jac_s4h.get("seed1_init_runs", [])) + len(jac_s4h.get("trained_optimum_runs", [])))
        if isinstance(jac_s4h, dict) else 0
    )

    stats: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "step1_pilot_pass": len(s1),
            "step2_open_suite_pass": len(s2),
            "step3_finale_pass": len(s3),
            "step4_remediation_pass": len(s4),
            "total_open_runs_pass": len(s1) + len(s2) + len(s3) + len(s4),
            "jacobian_5x5_present": JAC_PATH.is_file(),
            "jacobian_5x5_total_svds": jac_total_svds,
            "high_mc_ceilings_present": HIGH_MC_PATH.is_file(),
        },
        "calibration_note": (
            "load_run reads eps_dist_per_entry_c128_mean/median directly when present. "
            "For legacy records lacking eps_dist_per_entry_c128_*, uses_cov holds iff "
            "input_dist != 'uniform' or (input_dim is not None and int(input_dim) < Ni_side**2), "
            "in which case legacy eps_dist_c128_* is divided once by Ni_side**2; full-rank "
            "uniform runs (implicit or explicit input_dim == Ni_side**2) use eps_c128_* directly."
        ),
    }

    # =========================================================================
    # PILLAR 1: Open-Boundary Physics Audit + Multi-Scale Collapse + Dual Bound
    # =========================================================================
    p1_paired = []
    for rid, d in sorted(s1.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if rid.startswith("p1a_rs2M_M50_K8_") or rid.startswith("p1c_blasm4M_M50_K8_"):
            btag = "Bnone" if cfg["B"] is None else f"B{cfg['B']}"
            w_eps, w_eta, w_rid = None, None, None
            for cand in (f"st3a_M50_W{cfg['W']}_{btag}_s0_ep50", f"st3a_M50_W{cfg['W']}_{btag}_s0"):
                if cand in w1_m50:
                    wd, _ = w1_m50[cand]
                    w_eps = float(wd["metrics"]["eps_c128_mean"])
                    w_eta = float(wd["metrics"]["eta_mean"])
                    w_rid = cand
                    break
            cc = d.get("cross_checks", {})
            pad4_diff = None
            for v in cc.values():
                if isinstance(v, dict) and "max_abs_matrix_diff" in v:
                    pad4_diff = float(v["max_abs_matrix_diff"])
            p1_paired.append({
                "run_id": rid,
                "prop_mode": cfg["prop_mode"],
                "pad_factor": cfg["pad_factor"],
                "W": cfg["W"],
                "B": cfg["B"],
                "N_over_D": ev["N_over_D_full"],
                "eps_open": ev["eps_full"],
                "eps_open_median": ev["eps_full_median"],
                "eta_open": float(d["metrics"]["eta_mean"]),
                "pad4_max_abs_matrix_diff": pad4_diff,
                "paired_periodic_run_id": w_rid,
                "eps_periodic": w_eps,
                "eta_periodic": w_eta,
                "eps_ratio_open_over_periodic": (ev["eps_full"] / w_eps) if (w_eps and w_eps > 0) else None,
                "eta_ratio_periodic_over_open": (w_eta / float(d["metrics"]["eta_mean"])) if (w_eta and d["metrics"]["eta_mean"] > 0) else None,
                "source_path": ev["source_path"],
            })

    # Multi-scale M in {36, 48, 72, 96} (seed=0, target_seed=0, phase_init=zero, uniform, full-dim)
    ms_b8, ms_bnone = [], []
    for rid, d in sorted(s2.items()):
        if not rid.startswith("m1_M"):
            continue
        cfg = d["config"]
        ev = d["_derived_eval"]
        if cfg["seed"] != 0 or cfg["target_seed"] != 0 or cfg["phase_init"] != "zero":
            continue
        row = {
            "run_id": rid,
            "M": cfg["M_layer"],
            "K": cfg["K"],
            "W": cfg["W"],
            "B": cfg["B"],
            "N_params": d["derived"]["N_params"],
            "N_over_D": ev["N_over_D_full"],
            "phi_spec": ev["phi_spec"],
            "eps_mean": ev["eps_full"],
            "eps_median": ev["eps_full_median"],
            "eta_mean": float(d["metrics"]["eta_mean"]),
            "source_path": ev["source_path"],
        }
        if cfg["B"] == 8:
            ms_b8.append(row)
        elif cfg["B"] is None:
            ms_bnone.append(row)

    # Spatial-regime fits (phi_spec >= 5.0)
    b8_spatial = [r for r in ms_b8 if r["N_over_D"] >= 1.35 and r["phi_spec"] >= 5.0]
    b8_far = [r for r in ms_b8 if r["N_over_D"] >= 2.0 and r["phi_spec"] >= 5.0]
    b8_crowded = [r for r in ms_b8 if r["N_over_D"] >= 1.35 and r["phi_spec"] < 5.0]
    bnone_crowded = [r for r in ms_bnone if r["N_over_D"] >= 1.2 and r["phi_spec"] < 5.0]

    fit_spatial = bootstrap_ols_log10(
        [r["N_over_D"] for r in b8_spatial],
        [r["eps_mean"] for r in b8_spatial],
    )
    fit_spatial["source_run_ids"] = [r["run_id"] for r in b8_spatial]
    fit_spatial["filter"] = "N/D >= 1.35 and phi_spec >= 5.0"

    # Leave-one-aperture-out (LOAO) out-of-aperture prediction error and log(N/D) vs log(Phi) correlation
    loao_resids_dex = []
    loao_ratios = []
    loao_by_ap = {}
    ap_vals = sorted({int(r["M"]) for r in b8_spatial})
    for held_m in ap_vals:
        tr_sub = [r for r in b8_spatial if int(r["M"]) != held_m]
        te_sub = [r for r in b8_spatial if int(r["M"]) == held_m]
        f_sub = bootstrap_ols_log10(
            [r["N_over_D"] for r in tr_sub],
            [r["eps_mean"] for r in tr_sub],
            n_boot=200,
        )
        ap_ratios = []
        for r in te_sub:
            ly_pred = f_sub["intercept_log10"] + f_sub["slope"] * math.log10(r["N_over_D"])
            ly_obs = math.log10(r["eps_mean"])
            loao_resids_dex.append(ly_obs - ly_pred)
            rat = 10.0 ** (ly_obs - ly_pred)
            loao_ratios.append(rat)
            ap_ratios.append(rat)
        loao_by_ap[f"M{held_m}"] = {
            "n_held": len(te_sub),
            "train_slope": float(f_sub["slope"]),
            "obs_over_pred": ap_ratios,
        }
    lx_nd = np.log10([r["N_over_D"] for r in b8_spatial])
    lx_phi = np.log10([r["phi_spec"] for r in b8_spatial])
    fit_spatial["loao_held_aperture_rms_dex"] = float(np.sqrt(np.mean(np.square(loao_resids_dex))))
    fit_spatial["loao_obs_over_pred_min"] = float(min(loao_ratios))
    fit_spatial["loao_obs_over_pred_max"] = float(max(loao_ratios))
    fit_spatial["loao_by_aperture"] = loao_by_ap
    fit_spatial["corr_log10_nd_log10_phi"] = float(np.corrcoef(lx_nd, lx_phi)[0, 1])
    X_two = np.column_stack([np.ones_like(lx_nd), lx_nd, lx_phi])
    y_two = np.log10([r["eps_mean"] for r in b8_spatial])
    beta_two, *_ = np.linalg.lstsq(X_two, y_two, rcond=None)
    pred_two = X_two @ beta_two
    ss_res_two = float(np.sum((y_two - pred_two) ** 2))
    ss_tot_two = float(np.sum((y_two - np.mean(y_two)) ** 2))
    fit_spatial["exploratory_two_predictor_ols"] = {
        "n_points": len(b8_spatial),
        "intercept_log10": float(beta_two[0]),
        "slope_log10_nd": float(beta_two[1]),
        "slope_log10_phi": float(beta_two[2]),
        "r2_log": float(1.0 - ss_res_two / ss_tot_two) if ss_tot_two > 0 else 1.0,
        "rms_dex": float(np.sqrt(ss_res_two / len(b8_spatial))),
        "corr_log10_nd_log10_phi": float(fit_spatial["corr_log10_nd_log10_phi"]),
        "note": (
            "Exploratory correlated two-predictor regression log10(eps) ~ b0 + b1*log10(N/D) + b2*log10(Phi_spec) "
            "across the 10 selected seed-0 points; high predictor collinearity (r=0.819) prevents identifying two independent exponents precisely."
        ),
    }

    fit_far = bootstrap_ols_log10(
        [r["N_over_D"] for r in b8_far],
        [r["eps_mean"] for r in b8_far],
    )
    fit_far["source_run_ids"] = [r["run_id"] for r in b8_far]
    fit_far["filter"] = "N/D >= 2.0 and phi_spec >= 5.0"

    # Also test joint (N/D, phi_spec) diagnostics across ALL M1 B=8 N/D>=1.35 points
    b8_all_over = [r for r in ms_b8 if r["N_over_D"] >= 1.35]
    fit_naive_no_phi = bootstrap_ols_log10(
        [r["N_over_D"] for r in b8_all_over],
        [r["eps_mean"] for r in b8_all_over],
    )
    fit_naive_no_phi["source_run_ids"] = [r["run_id"] for r in b8_all_over]
    fit_naive_no_phi["filter"] = "ALL N/D >= 1.35 (including spectrally crowded phi_spec < 5.0)"

    # Ten-row LOAO / LOWO CV diagnostics (#14 from 39-page review)
    def _cv_ten_row(group_key: str) -> dict:
        grp_vals = sorted({int(r[group_key]) for r in b8_spatial})
        models = {
            "const_only": lambda rs: np.ones((len(rs), 1), dtype=np.float64),
            "nd_only": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["N_over_D"] for r in rs])]),
            "phi_only": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["phi_spec"] for r in rs])]),
            "nd_and_phi": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["N_over_D"] for r in rs]), np.log10([r["phi_spec"] for r in rs])]),
        }
        pooled_err = {m_k: [] for m_k in models}
        for held_v in grp_vals:
            tr_r = [r for r in b8_spatial if int(r[group_key]) != held_v]
            te_r = [r for r in b8_spatial if int(r[group_key]) == held_v]
            y_tr = np.log10([r["eps_mean"] for r in tr_r])
            y_te = np.log10([r["eps_mean"] for r in te_r])
            for m_k, x_fn in models.items():
                beta_m, *_ = np.linalg.lstsq(x_fn(tr_r), y_tr, rcond=None)
                pred_te = x_fn(te_r) @ beta_m
                pooled_err[m_k].extend((y_te - pred_te).tolist())
        return {
            "n_points": len(b8_spatial),
            "n_folds": len(grp_vals),
            **{f"{m_k}_rms_dex": float(np.sqrt(np.mean(np.square(pooled_err[m_k])))) for m_k in models},
        }

    def _cv_simultaneous_mw() -> dict:
        models = {
            "const_only": lambda rs: np.ones((len(rs), 1), dtype=np.float64),
            "nd_only": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["N_over_D"] for r in rs])]),
            "phi_only": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["phi_spec"] for r in rs])]),
            "nd_and_phi": lambda rs: np.column_stack([np.ones(len(rs)), np.log10([r["N_over_D"] for r in rs]), np.log10([r["phi_spec"] for r in rs])]),
        }
        pooled_err = {m_k: [] for m_k in models}
        fold_sizes = []
        for row_te in b8_spatial:
            m_held, w_held = int(row_te["M"]), int(row_te["W"])
            tr_r = [r for r in b8_spatial if int(r["M"]) != m_held and int(r["W"]) != w_held]
            te_r = [row_te]
            fold_sizes.append(len(tr_r))
            y_tr = np.log10([r["eps_mean"] for r in tr_r])
            y_te = np.log10([r["eps_mean"] for r in te_r])
            for m_k, x_fn in models.items():
                beta_m, *_ = np.linalg.lstsq(x_fn(tr_r), y_tr, rcond=None)
                pred_te = x_fn(te_r) @ beta_m
                pooled_err[m_k].extend((y_te - pred_te).tolist())
        return {
            "n_points": len(b8_spatial),
            "n_folds": len(b8_spatial),
            "train_fold_sizes_min_max": [min(fold_sizes), max(fold_sizes)],
            **{f"{m_k}_rms_dex": float(np.sqrt(np.mean(np.square(pooled_err[m_k])))) for m_k in models},
        }

    within_w_slopes = {}
    pool_xw, pool_yw = [], []
    for w_val in sorted({int(r["W"]) for r in b8_spatial}):
        sub_w = [r for r in b8_spatial if int(r["W"]) == w_val]
        if len(sub_w) >= 2:
            lx_w = np.log10([r["N_over_D"] for r in sub_w])
            ly_w = np.log10([r["eps_mean"] for r in sub_w])
            sl_w = float(-np.polyfit(lx_w, ly_w, 1)[0])
            within_w_slopes[f"W{w_val}"] = {"n_points": len(sub_w), "alpha_N_within_w": sl_w}
            pool_xw.extend((lx_w - np.mean(lx_w)).tolist())
            pool_yw.extend((ly_w - np.mean(ly_w)).tolist())
    within_w_slopes["shared_slope_within_w_alpha_N"] = float(
        -np.sum(np.asarray(pool_xw) * np.asarray(pool_yw)) / np.sum(np.asarray(pool_xw) ** 2)
    )

    fit_spatial["ten_row_loao_lowo_cv"] = {
        "leave_one_aperture_out": _cv_ten_row("M"),
        "leave_one_w_out": _cv_ten_row("W"),
        "leave_same_aperture_and_w_out": _cv_simultaneous_mw(),
        "within_w_slopes": within_w_slopes,
    }

    # Avoid duplicate read later if already loaded above
    if jac_summary is None and JAC_PATH.is_file():
        jac_summary = json.loads(JAC_PATH.read_text(encoding="utf-8"))

    stats["pillar1_physics_and_multiscale"] = {
        "step1_periodic_vs_open_M50": p1_paired,
        "multiscale_B8_points": ms_b8,
        "multiscale_Bnone_points": ms_bnone,
        "fit_B8_spatial_regime": fit_spatial,
        "fit_B8_far_overparam": fit_far,
        "fit_B8_naive_unfiltered": fit_naive_no_phi,
        "spectral_crowding_peeloff_B8": b8_crowded,
        "spectral_crowding_peeloff_Bnone": bnone_crowded,
        "jacobian_5x5_open": jac_summary,
    }

    # =========================================================================
    # PILLAR 2: Precision Scaling Law + QAT/PTQ + Exchange Rate + 4 Ceilings
    # =========================================================================
    prec_by_W: dict[int, list[dict[str, Any]]] = {}
    prec_bnone_by_W: dict[int, dict[str, Any]] = {}
    ptq_src_by_W: dict[int, dict[int, float]] = {}
    for rid, d in sorted(s2.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if cfg["K"] == 8 and cfg["M_layer"] == 48 and cfg["W"] in (4, 10, 14, 19) and cfg["epochs"] == 50 and cfg["seed"] == 0 and cfg["target_seed"] == 0 and cfg["input_dist"] == "uniform" and cfg["input_dim"] is None and cfg["target_mode"] == "polar" and cfg["fixed_dataset_size"] is None and cfg["phase_init"] == "zero" and cfg["lr"] == 0.02 and cfg.get("dll_lam") is None and cfg.get("band_width") is None:
            W = cfg["W"]
            if cfg["B"] is not None:
                prec_by_W.setdefault(W, []).append({
                    "run_id": rid,
                    "W": W,
                    "B": int(cfg["B"]),
                    "levels": 2 ** int(cfg["B"]),
                    "N_over_D": ev["N_over_D_full"],
                    "eps_mean": ev["eps_full"],
                    "eps_median": ev["eps_full_median"],
                    "source_path": ev["source_path"],
                })
            else:
                prec_bnone_by_W[W] = {
                    "run_id": rid,
                    "W": W,
                    "N_over_D": ev["N_over_D_full"],
                    "phi_spec": ev["phi_spec"],
                    "eps_mean": ev["eps_full"],
                    "eps_median": ev["eps_full_median"],
                    "source_path": ev["source_path"],
                }
                if d.get("ptq_noise", {}).get("ptq"):
                    ptq_src_by_W[W] = {int(r["B"]): float(r["eps_c128"]["mean"]) for r in d["ptq_noise"]["ptq"]}

    prec_excess = {}
    for W in (4, 10, 14, 19):
        if W in prec_by_W and W in prec_bnone_by_W:
            row_map = {int(r["B"]): r for r in prec_by_W[W]}
            bs_common = [4, 6, 8, 10]
            if all(b in row_map for b in bs_common):
                bnone_e = float(prec_bnone_by_W[W]["eps_mean"])
                tot_vals = np.array([float(row_map[b]["eps_mean"]) for b in bs_common], dtype=np.float64)
                exc_vals = tot_vals - bnone_e
                bs_arr = np.array(bs_common, dtype=np.float64)
                s_tot = float(-np.polyfit(bs_arr, np.log2(tot_vals), 1)[0])
                s_exc = float(-np.polyfit(bs_arr, np.log2(exc_vals), 1)[0]) if np.all(exc_vals > 0) else None
                prec_excess[f"W{W}"] = {
                    "W": W,
                    "N_over_D": float(row_map[4]["N_over_D"]),
                    "phi_spec": float(prec_bnone_by_W[W]["phi_spec"]),
                    "bnone_run_id": prec_bnone_by_W[W]["run_id"],
                    "bnone_eps": bnone_e,
                    "b10_total_eps": float(tot_vals[-1]),
                    "continuous_share_of_b10_pct": float(100.0 * bnone_e / tot_vals[-1]),
                    "excess_b4": float(exc_vals[0]),
                    "excess_b10": float(exc_vals[-1]),
                    "excess_drop_b4_to_b10": float(exc_vals[0] / exc_vals[-1]),
                    "slope_total_B4_6_8_10": s_tot,
                    "slope_excess_B4_6_8_10": s_exc,
                }

    prec_fits = {}
    for W, rows in sorted(prec_by_W.items()):
        rows.sort(key=lambda r: r["B"])
        # Deduplicate by B
        uniq = {}
        for r in rows:
            uniq[r["B"]] = r
        rows_u = [uniq[b] for b in sorted(uniq)]
        prec_by_W[W] = rows_u
        # Fit B>=3 where power-law holds cleanly (or all B if 4+ points)
        fit_rows = [r for r in rows_u if r["B"] >= 3] if len([r for r in rows_u if r["B"] >= 3]) >= 4 else rows_u
        if len(fit_rows) >= 4:
            f = bootstrap_ols_log10([r["levels"] for r in fit_rows], [r["eps_mean"] for r in fit_rows])
            f["source_run_ids"] = [r["run_id"] for r in fit_rows]
            f["W"] = W
            f["N_over_D"] = fit_rows[0]["N_over_D"]
            prec_fits[f"W{W}"] = f

    # Bootstrap CI for Neurons-per-bit exchange rate: 2^(alpha_B / alpha_N)
    boot_alpha_N = -fit_spatial["_boot_slopes"]
    boot_alpha_B = -prec_fits["W10"]["_boot_slopes"]
    fit_spatial["ten_row_loao_lowo_cv"]["within_w_slopes"]["w10_two_pt_exchange_rate_pct"] = float(
        100.0 * (2.0 ** ((-float(prec_fits["W10"]["slope"])) / within_w_slopes["W10"]["alpha_N_within_w"]) - 1.0)
    )
    fit_spatial["ten_row_loao_lowo_cv"]["within_w_slopes"]["shared_within_w_exchange_rate_pct"] = float(
        100.0 * (2.0 ** ((-float(prec_fits["W10"]["slope"])) / within_w_slopes["shared_slope_within_w_alpha_N"]) - 1.0)
    )
    fit_spatial["ten_row_loao_lowo_cv"]["within_w_slopes"]["pooled_10pt_exchange_rate_pct"] = float(
        100.0 * (2.0 ** ((-float(prec_fits["W10"]["slope"])) / (-float(fit_spatial["slope"]))) - 1.0)
    )
    boot_mult = 2.0 ** (boot_alpha_B / np.clip(boot_alpha_N, 1e-6, None))
    alpha_N_pt = -fit_spatial["slope"]
    alpha_B_pt = -prec_fits["W10"]["slope"]
    mult_pt = float(2.0 ** (alpha_B_pt / alpha_N_pt))

    # Joint union bootstrap across unique P1 (10) & W10 precision (7) runs (#28)
    w10_fit_rows = [r for r in prec_by_W[10] if r["B"] >= 3]
    p1_er_map = {r["run_id"]: (math.log10(r["N_over_D"]), math.log10(r["eps_mean"])) for r in b8_spatial}
    p2_er_map = {r["run_id"]: (math.log10(r["levels"]), math.log10(r["eps_mean"])) for r in w10_fit_rows}
    shared_er_ids = sorted(set(p1_er_map) & set(p2_er_map))
    union_er_ids = sorted(set(p1_er_map) | set(p2_er_map))
    rng_er_j = np.random.default_rng(42)
    j_er_mults, j_er_skip = [], 0
    for _ in range(4000):
        draws_j = [union_er_ids[i] for i in rng_er_j.integers(0, len(union_er_ids), size=len(union_er_ids))]
        dp1 = [p1_er_map[k] for k in draws_j if k in p1_er_map]
        dp2 = [p2_er_map[k] for k in draws_j if k in p2_er_map]
        if len(dp1) < 2 or len(dp2) < 2:
            j_er_skip += 1
            continue
        x1_j, y1_j = np.array([z[0] for z in dp1]), np.array([z[1] for z in dp1])
        x2_j, y2_j = np.array([z[0] for z in dp2]), np.array([z[1] for z in dp2])
        if np.std(x1_j) < 1e-12 or np.std(x2_j) < 1e-12:
            j_er_skip += 1
            continue
        b1_j = float(np.linalg.lstsq(np.column_stack([np.ones(len(x1_j)), x1_j]), y1_j, rcond=None)[0][1])
        b2_j = float(np.linalg.lstsq(np.column_stack([np.ones(len(x2_j)), x2_j]), y2_j, rcond=None)[0][1])
        if -b1_j > 1e-6:
            j_er_mults.append((2.0 ** ((-b2_j) / (-b1_j)) - 1.0) * 100.0)

    # Also compute far-overparam exchange rate
    boot_alpha_N_far = -fit_far["_boot_slopes"]
    boot_alpha_B_w4 = -prec_fits["W4"]["_boot_slopes"]
    boot_mult_far = 2.0 ** (boot_alpha_B_w4 / np.clip(boot_alpha_N_far, 1e-6, None))
    mult_far_pt = float(2.0 ** ((-prec_fits["W4"]["slope"]) / (-fit_far["slope"])))

    qat_vs_ptq = []
    for W in (4, 10, 14, 19):
        if W not in prec_by_W or W not in ptq_src_by_W:
            continue
        for r in prec_by_W[W]:
            B = r["B"]
            if B in ptq_src_by_W[W]:
                eq = r["eps_mean"]
                ep = ptq_src_by_W[W][B]
                ratio = ep / eq
                free_bits = math.log2(ratio) / alpha_B_pt if ratio > 0 else 0.0
                qat_vs_ptq.append({
                    "W": W,
                    "N_over_D": r["N_over_D"],
                    "B": B,
                    "eps_qat": eq,
                    "eps_ptq": ep,
                    "ptq_over_qat": ratio,
                    "free_bits_equiv": free_bits,
                    "qat_run_id": r["run_id"],
                })

    # Four physical calibration ceilings: legacy n=3 (m1_M48_W10_Bnone_s0) and primary n=20 Set 4G
    legacy_ceilings: dict[str, Any] = {}
    ceilings: dict[str, Any] = {}
    ref_bnone = s2.get("m1_M48_W10_Bnone_s0")
    aB = prec_fits["W10"]["intercept_log10"]
    sB = prec_fits["W10"]["slope"]  # negative

    def equiv_bits(eps_val: float) -> float:
        # log10(eps) = aB + sB * B * log10(2) -> B = (log10(eps) - aB) / (sB * log10(2))
        return float((math.log10(max(eps_val, 1e-30)) - aB) / (sB * math.log10(2.0)))

    if ref_bnone:
        rough = ref_bnone.get("ptq_noise", {}).get("roughness_nm", [])
        dn = ref_bnone.get("misalignment", {}).get("delta_n", [])
        ax = ref_bnone.get("misalignment", {}).get("axial_sigma_lam", [])
        lat = ref_bnone.get("misalignment", {}).get("lateral_sigma_dx", [])

        for cname, rows, xkey, fit_max_eps in [
            ("roughness_nm", rough, "sigma_nm", 0.05),
            ("delta_n", dn, "delta_n", 0.05),
            ("axial_sigma_lam", ax, "sigma_z_lam", 0.05),
            ("lateral_sigma_dx", lat, "sigma_xy_dx", 0.10),
        ]:
            enriched = []
            for item in rows:
                ev_val = float(item["eps_c128_mean"])
                enriched.append({
                    xkey: float(item[xkey]),
                    "eps_mean": ev_val,
                    "B_eff_qat_equiv": equiv_bits(ev_val),
                    "draws": item.get("draws"),
                })
            small = [e for e in enriched if e["eps_mean"] <= fit_max_eps]
            slope_fit = bootstrap_ols_log10([e[xkey] for e in small], [e["eps_mean"] for e in small]) if len(small) >= 3 else None
            legacy_ceilings[cname] = {
                "source_run_id": "m1_M48_W10_Bnone_s0",
                "source_path": ref_bnone["_derived_eval"]["source_path"],
                "points": enriched,
                "small_noise_power_fit": slope_fit,
            }

    high_mc = json.loads(HIGH_MC_PATH.read_text(encoding="utf-8")) if HIGH_MC_PATH.is_file() else None
    if high_mc:
        for cname, xkey in [
            ("roughness_nm", "sigma_nm"),
            ("delta_n", "delta_n"),
            ("axial_sigma_lam", "sigma_z_lam"),
            ("lateral_sigma_dx", "sigma_xy_dx"),
        ]:
            enriched_hi = []
            for item in high_mc[cname]:
                ev_val = float(item["eps_mean"])
                enriched_hi.append({
                    xkey: float(item[xkey]),
                    "eps_mean": ev_val,
                    "eps_std": float(item.get("eps_std", 0.0)),
                    "eps_median": float(item.get("eps_median", ev_val)),
                    "eps_min": float(item.get("eps_min", ev_val)),
                    "eps_max": float(item.get("eps_max", ev_val)),
                    "n_draws": int(item.get("n_draws", 1)),
                    "B_eff_qat_equiv": equiv_bits(ev_val),
                })
            ceilings[cname] = {
                "source_run_id": "high_mc_ceilings_M48_W10",
                "source_path": rel_path(HIGH_MC_PATH),
                "n_mc_stochastic": int(high_mc.get("n_mc_stochastic", 20)),
                "points": enriched_hi,
                "small_noise_power_fit": high_mc["small_noise_power_fits"][cname],
            }
    else:
        ceilings = legacy_ceilings

    stats["pillar2_precision_and_ceilings"] = {
        "precision_curves_by_W": {f"W{k}": v for k, v in sorted(prec_by_W.items())},
        "precision_continuous_refs": {f"W{k}": v for k, v in sorted(prec_bnone_by_W.items())},
        "precision_excess_analysis": prec_excess,
        "precision_fits": prec_fits,
        "exchange_rate_nominal": {
            "alpha_N": float(alpha_N_pt),
            "alpha_B": float(alpha_B_pt),
            "N_multiplier_per_lost_bit": mult_pt,
            "N_multiplier_ci95": [float(np.percentile(boot_mult, 2.5)), float(np.percentile(boot_mult, 97.5))],
            "extra_N_pct_per_lost_bit": (mult_pt - 1.0) * 100.0,
            "extra_N_pct_ci95": [(float(np.percentile(boot_mult, 2.5)) - 1.0) * 100.0, (float(np.percentile(boot_mult, 97.5)) - 1.0) * 100.0],
            "p1_degenerate_fallbacks": int(fit_spatial.get("degenerate_fallback_count", 0)),
            "p2_w10_degenerate_fallbacks": int(prec_fits["W10"].get("degenerate_fallback_count", 0)),
            "shared_run_ids": shared_er_ids,
            "joint_union_bootstrap_ci95": {
                "n_unique_runs": len(union_er_ids),
                "n_boot": 4000,
                "skipped_degenerate_draws": int(j_er_skip),
                "extra_N_pct_ci95": [float(np.percentile(j_er_mults, 2.5)), float(np.percentile(j_er_mults, 97.5))],
            },
            "bootstrap_method_note": (
                "Conditional row-level bootstrap (n_boot=4000, default seed=42 in both fits, index-paired slope draws); "
                "degenerate single-distinct-x resamples fall back to the full OLS slope (prob=1/9 for n=3 distinct x). "
                "Both regressions share observation m1_M48_W10_B8_s0 and seed-0 channels."
            ),
        },
        "exchange_rate_far_overparam": {
            "alpha_N": float(-fit_far["slope"]),
            "alpha_B_W4": float(-prec_fits["W4"]["slope"]),
            "N_multiplier_per_lost_bit": mult_far_pt,
            "N_multiplier_ci95": [float(np.percentile(boot_mult_far, 2.5)), float(np.percentile(boot_mult_far, 97.5))],
            "extra_N_pct_per_lost_bit": (mult_far_pt - 1.0) * 100.0,
        },
        "qat_vs_ptq": qat_vs_ptq,
        "physical_calibration_ceilings_M48_W10": ceilings,
        "legacy_n3_ceilings_M48_W10": legacy_ceilings,
    }

    # =========================================================================
    # PILLAR 3: De-Confounded Iso-N Architecture + Fresnel dll + BW Crowding
    # =========================================================================
    isoN_fixed_spacing = []
    isoN_fixed_ar = []
    dll_sweep_broad = []
    dll_sweep_narrow = []
    bw_sweep = []

    for rid, d in sorted(s2.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if rid.startswith("m3_isoN"):
            isoN_fixed_spacing.append({
                "run_id": rid,
                "group": "23k" if "23k" in rid else "20k",
                "K": cfg["K"],
                "M": cfg["M_layer"],
                "N_params": d["derived"]["N_params"],
                "W": cfg["W"],
                "B": cfg["B"],
                "N_over_D": ev["N_over_D_full"],
                "dil_lam": d["derived"]["dil_lam"],
                "dll_lam": d["derived"]["dll_lam"],
                "fresnel_N_F": (0.5 * cfg["M_layer"]) ** 2 / float(d["derived"]["dll_lam"]),
                "eps_mean": ev["eps_full"],
                "eta_mean": float(d["metrics"]["eta_mean"]),
                "source_path": ev["source_path"],
            })
        elif rid.startswith("m3_dll"):
            rec = {
                "run_id": rid,
                "dll_lam": float(d["derived"]["dll_lam"]),
                "aperture_lam": 0.5 * cfg["M_layer"],
                "fresnel_N_F": (0.5 * cfg["M_layer"]) ** 2 / float(d["derived"]["dll_lam"]),
                "bw_rel": ev["bw_rel"],
                "phi_spec": ev["phi_spec"],
                "eps_mean": ev["eps_full"],
                "eta_mean": float(d["metrics"]["eta_mean"]),
                "source_path": ev["source_path"],
            }
            if "narrow" in rid:
                dll_sweep_narrow.append(rec)
            else:
                dll_sweep_broad.append(rec)
        elif rid.startswith("m3_bw"):
            bw_sweep.append({
                "run_id": rid,
                "K": cfg["K"],
                "M": cfg["M_layer"],
                "W": cfg["W"],
                "B": cfg["B"],
                "bw_rel": ev["bw_rel"],
                "phi_spec": ev["phi_spec"],
                "N_over_D": ev["N_over_D_full"],
                "eps_mean": ev["eps_full"],
                "eta_mean": float(d["metrics"]["eta_mean"]),
                "source_path": ev["source_path"],
            })

    for rid, d in sorted(s3.items()):
        if rid.startswith("x3_isoN20k_fixedAR_"):
            cfg = d["config"]
            ev = d["_derived_eval"]
            isoN_fixed_ar.append({
                "run_id": rid,
                "K": cfg["K"],
                "M": cfg["M_layer"],
                "N_params": d["derived"]["N_params"],
                "W": cfg["W"],
                "B": cfg["B"],
                "N_over_D": ev["N_over_D_full"],
                "dil_lam": d["derived"]["dil_lam"],
                "dll_lam": d["derived"]["dll_lam"],
                "fresnel_N_F": (0.5 * cfg["M_layer"]) ** 2 / float(d["derived"]["dll_lam"]),
                "eps_mean": ev["eps_full"],
                "eta_mean": float(d["metrics"]["eta_mean"]),
                "source_path": ev["source_path"],
            })

    # Include Step 1B iso-N fixed-spacing runs as well (K=4,M=72 and K=16,M=36 at W=11,17)
    step1b_isoN = []
    for rid, d in sorted(s1.items()):
        if rid.startswith("p1b_isoN_"):
            cfg = d["config"]
            ev = d["_derived_eval"]
            step1b_isoN.append({
                "run_id": rid,
                "K": cfg["K"],
                "M": cfg["M_layer"],
                "N_params": d["derived"]["N_params"],
                "W": cfg["W"],
                "N_over_D": ev["N_over_D_full"],
                "dil_lam": d["derived"]["dil_lam"],
                "dll_lam": d["derived"]["dll_lam"],
                "eps_mean": ev["eps_full"],
                "eta_mean": float(d["metrics"]["eta_mean"]),
                "source_path": ev["source_path"],
            })

    dll_sweep_broad.sort(key=lambda r: r["dll_lam"])
    dll_sweep_narrow.sort(key=lambda r: r["dll_lam"])
    bw_sweep.sort(key=lambda r: (str(r["B"]), r["bw_rel"]))

    stats["pillar3_architecture_fresnel_bandwidth"] = {
        "isoN_fixed_physical_spacing": isoN_fixed_spacing,
        "isoN_fixed_fresnel_aspect_ratio": isoN_fixed_ar,
        "step1b_isoN_pilot": step1b_isoN,
        "dll_sweep_broadband": dll_sweep_broad,
        "dll_sweep_narrowband": dll_sweep_narrow,
        "bw_crowding_open_boundary": bw_sweep,
        "legacy_band25k_periodic_archive": json.loads(LEGACY_BAND25K_PATH.read_text(encoding="utf-8")) if LEGACY_BAND25K_PATH.is_file() else [],
    }

    # =========================================================================
    # PILLAR 4: Optimization Budget + Sample-Complexity Cliff + Controls
    # =========================================================================
    opt_by_W: dict[int, list[dict[str, Any]]] = {}
    for rid, d in sorted(s2.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if cfg["K"] == 8 and cfg["M_layer"] == 48 and cfg["W"] in (10, 15, 22) and cfg["B"] == 8 and cfg["seed"] == 0 and cfg["target_seed"] == 0 and cfg["lr"] == 0.02 and cfg["phase_init"] == "zero" and cfg["input_dist"] == "uniform" and cfg["input_dim"] is None and cfg["fixed_dataset_size"] is None and cfg["target_mode"] == "polar" and cfg.get("dll_lam") is None and cfg.get("band_width") is None:
            if rid.startswith("m4_ep_") or rid in ("m1_M48_W10_B8_s0", "m1_M48_W15_B8_s0", "m1_M48_W22_B8_s0"):
                opt_by_W.setdefault(cfg["W"], []).append({
                    "run_id": rid,
                    "W": cfg["W"],
                    "N_over_D": ev["N_over_D_full"],
                    "epochs": cfg["epochs"],
                    "eps_mean": ev["eps_full"],
                    "source_path": ev["source_path"],
                })
    opt_fits = {}
    for W, rows in sorted(opt_by_W.items()):
        rows.sort(key=lambda r: r["epochs"])
        if len(rows) >= 4:
            f = bootstrap_ols_log10([r["epochs"] for r in rows], [r["eps_mean"] for r in rows])
            f["source_run_ids"] = [r["run_id"] for r in rows]
            opt_fits[f"W{W}"] = f

    # Sample complexity: combine Step 2 m4_ndata* + Step 3 x3_ndata*
    ndata_bnone, ndata_b8 = [], []
    for src in (s2, s3):
        for rid, d in sorted(src.items()):
            if "ndata" not in rid:
                continue
            cfg = d["config"]
            ev = d["_derived_eval"]
            rec = {
                "run_id": rid,
                "N_data": int(cfg["fixed_dataset_size"]),
                "Ni": ev["Ni"],
                "N_data_over_Ni": float(cfg["fixed_dataset_size"]) / float(ev["Ni"]),
                "B": cfg["B"],
                "eps_mean": ev["eps_full"],
                "eps_median": ev["eps_full_median"],
                "source_path": ev["source_path"],
            }
            if cfg["B"] is None:
                ndata_bnone.append(rec)
            elif cfg["B"] == 8:
                ndata_b8.append(rec)
    ndata_bnone.sort(key=lambda r: r["N_data"])
    ndata_b8.sort(key=lambda r: r["N_data"])

    # Controls: LR, decoupled seeds, phase_init, cross-GPU reproducibility
    lr_ctrl = []
    seed_ctrl = []
    init_ctrl = []
    repro_ctrl = []
    for rid, d in sorted(s2.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if rid.startswith("m4_lr") or rid in ("m1_M48_W10_B8_s0", "m1_M48_W15_B8_s0", "m1_M48_W22_B8_s0"):
            lr_ctrl.append({
                "run_id": rid,
                "W": cfg["W"],
                "lr": cfg["lr"],
                "eps_mean": ev["eps_full"],
                "source_path": ev["source_path"],
            })
        if ("_s1t10" in rid) or ("_s2t20" in rid) or ("_decouple" in rid) or rid in ("m1_M48_W10_B8_s0", "m1_M48_W15_B8_s0", "m1_M48_W22_B8_s0", "m2_M48_W10_B4_s0", "m2_M48_W10_B6_s0"):
            seed_ctrl.append({
                "run_id": rid,
                "W": cfg["W"],
                "B": cfg["B"],
                "seed": cfg["seed"],
                "target_seed": cfg["target_seed"],
                "eps_mean": ev["eps_full"],
                "source_path": ev["source_path"],
            })
        if ("_randinit" in rid) or rid in ("m1_M48_W10_B8_s0", "m1_M48_W15_B8_s0"):
            init_ctrl.append({
                "run_id": rid,
                "W": cfg["W"],
                "B": cfg["B"],
                "phase_init": cfg["phase_init"],
                "eps_mean": ev["eps_full"],
                "source_path": ev["source_path"],
            })
    # Reproducibility across GPUs & chunk sizes for (K=8, M=48, W=10, B=8, s0)
    for src in (s2, s3):
        for rid, d in sorted(src.items()):
            if rid == "m1_M48_W10_B8_s0" or rid.startswith("x3_repro_"):
                ev = d["_derived_eval"]
                repro_ctrl.append({
                    "run_id": rid,
                    "gpu": d.get("provenance", {}).get("device_name"),
                    "hostname": d.get("provenance", {}).get("hostname"),
                    "chunk_size": d["config"]["chunk_size"],
                    "eps_mean": ev["eps_full"],
                    "eta_mean": float(d["metrics"]["eta_mean"]),
                    "source_path": ev["source_path"],
                })

    # Seed CV% summary by (W, B)
    seed_cv = {}
    for key_wb in sorted({(r["W"], r["B"]) for r in seed_ctrl}):
        W, B = key_wb
        vals = [r["eps_mean"] for r in seed_ctrl if r["W"] == W and r["B"] == B]
        arr = np.array(vals, dtype=np.float64)
        seed_cv[f"W{W}_B{B}"] = {
            "n_runs": len(vals),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(vals) > 1 else 0.0,
            "cv_pct": float(100.0 * arr.std(ddof=1) / arr.mean()) if len(vals) > 1 else 0.0,
        }

    stats["pillar4_compute_data_controls"] = {
        "opt_budget_curves": {f"W{k}": v for k, v in sorted(opt_by_W.items())},
        "opt_budget_fits": opt_fits,
        "sample_complexity_Bnone": ndata_bnone,
        "sample_complexity_B8": ndata_b8,
        "lr_control": lr_ctrl,
        "seed_control": seed_ctrl,
        "seed_cv_by_W": seed_cv,
        "phase_init_control": init_ctrl,
        "cross_gpu_reproducibility": repro_ctrl,
    }

    # =========================================================================
    # PILLAR 5: Covariance Effective Capacity + Spectral Smoothness + Real Data
    # =========================================================================
    lowrank_rows = []
    subspace_rows = []
    smooth_rows = []
    real_img_rows = []
    for rid, d in sorted(s2.items()):
        cfg = d["config"]
        ev = d["_derived_eval"]
        if rid.startswith("m5_lowrank_"):
            lowrank_rows.append({
                "run_id": rid,
                "target_rank": cfg["target_rank"],
                "W": cfg["W"],
                "N_over_D_full": ev["N_over_D_full"],
                "eps_mean": ev["eps_full"],
                "source_path": ev["source_path"],
            })
        elif rid.startswith("m5_subspace_"):
            subspace_rows.append({
                "run_id": rid,
                "input_dim": cfg["input_dim"],
                "W": cfg["W"],
                "N_over_D_full": ev["N_over_D_full"],
                "N_over_D_eff": ev["N_over_D_eff"],
                "phi_spec": ev["phi_spec"],
                "phi_spec_eff": ev["phi_spec_eff"],
                "eps_full": ev["eps_full"],
                "eps_dist_true": ev["eps_dist_true"],
                "eps_dist_median_true": ev["eps_dist_median_true"],
                "rel_eps_dist": ev["rel_eps_dist"],
                "calibration_check_eps_over_rel_div3": ev["ratio_eps_dist_over_rel_div3"],
                "source_path": ev["source_path"],
            })
        elif rid.startswith("m5_smooth_"):
            smooth_rows.append({
                "run_id": rid,
                "smooth_sigma_frac": cfg["smooth_sigma_frac"],
                "W": cfg["W"],
                "W_eff_spectral": float(d["derived"]["W_eff_spectral"]),
                "N_over_D_full": ev["N_over_D_full"],
                "N_over_D_eff": ev["N_over_D_eff"],
                "bw_rel": ev["bw_rel"],
                "eps_mean": ev["eps_full"],
                "source_path": ev["source_path"],
            })
        elif rid.startswith("m5_mnist_") or rid.startswith("m5_fmnist_"):
            cm = d.get("cov_meta") or {}
            real_img_rows.append({
                "run_id": rid,
                "input_dist": cfg["input_dist"],
                "W": cfg["W"],
                "N_over_D_full": ev["N_over_D_full"],
                "N_over_D_eff_pr": ev["N_over_D_eff"],
                "d_eff_pr": cm.get("effective_rank_pr"),
                "d_eff_95": cm.get("effective_rank_95"),
                "d_eff_99": cm.get("effective_rank_99"),
                "phi_spec": ev["phi_spec"],
                "eps_full_ood": ev["eps_full"],
                "eps_dist_true": ev["eps_dist_true"],
                "rel_eps_dist": ev["rel_eps_dist"],
                "ood_over_indist_ratio": (ev["eps_full"] / ev["eps_dist_true"]) if ev["eps_dist_true"] > 0 else None,
                "source_path": ev["source_path"],
            })

    # Add uniform M=48 B=8 baselines at matching W for direct real-image comparison
    uniform_m48_b8 = {
        r["W"]: {"run_id": r["run_id"], "eps_mean": r["eps_mean"], "N_over_D": r["N_over_D"], "phi_spec": r["phi_spec"]}
        for r in ms_b8
        if r["M"] == 48
    }

    # Check subspace collapse onto the spatial B=8 scaling law (for phi_spec >= 5.0, N/D_eff >= 1.35)
    sub_spatial = [r for r in subspace_rows if r["N_over_D_eff"] >= 1.35 and r["phi_spec"] >= 5.0]
    sub_fit = (
        bootstrap_ols_log10([r["N_over_D_eff"] for r in sub_spatial], [r["eps_dist_true"] for r in sub_spatial])
        if len(sub_spatial) >= 4
        else None
    )
    if sub_fit:
        sub_fit["source_run_ids"] = [r["run_id"] for r in sub_spatial]

    smooth_rows.sort(key=lambda r: r["smooth_sigma_frac"])
    subspace_rows.sort(key=lambda r: (r["input_dim"], r["W"]))
    real_img_rows.sort(key=lambda r: (r["input_dist"], r["W"]))

    stats["pillar5_covariance_and_real_images"] = {
        "lowrank_target_invariance": lowrank_rows,
        "input_subspace_collapse": subspace_rows,
        "input_subspace_fit_spatial": sub_fit,
        "smooth_spectral_Weff": smooth_rows,
        "real_images_mnist_fmnist": real_img_rows,
        "uniform_M48_B8_reference": uniform_m48_b8,
    }

    # =========================================================================
    # PILLAR 6: Pre-Registered Zero-Refit Blind Extrapolation Evaluation
    # =========================================================================
    prereg_raw = PREREG_PATH.read_text(encoding="utf-8")
    prereg = json.loads(prereg_raw)
    # Recompute SHA-256 the same way fit_and_preregister.py locked it (on payload without sha256 field)
    prereg_no_sha = {k: v for k, v in prereg.items() if k != "sha256"}
    recomputed_sha = hashlib.sha256(json.dumps(prereg_no_sha, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    recorded_sha = prereg.get("sha256")
    sha_ok = (recorded_sha == EXPECTED_PREREG_SHA256) and (recomputed_sha == recorded_sha)

    blind_eval = []
    valid_dex_errors = []
    valid_in_pi95 = 0
    valid_total = 0
    tight_dex_errors = []
    tight_obs_over_pred = []
    tight_in_pi95 = 0
    tight_total = 0
    all_overparam_dex_errors = []
    all_overparam_in_pi95 = 0
    all_overparam_total = 0

    for case in prereg["cases"]:
        rid = case["config"]["run_id"]
        pred = case["prediction"]
        obs = s3.get(rid)
        rec: dict[str, Any] = {
            "run_id": rid,
            "regime": pred["regime"],
            "N_over_D_eff": pred["N_over_D_eff"],
            "phi_spec": pred["phi_spec"],
            "B": case["config"]["B"],
            "K": case["config"]["K"],
            "M": case["config"]["M_layer"],
            "Ni_side": case["config"]["Ni_side"],
            "W": case["config"]["W"],
            "input_dim": case["config"].get("input_dim"),
            "prediction": pred,
            "completed": obs is not None,
        }
        if obs is not None:
            ev = obs["_derived_eval"]
            eps_obs = ev["eps_dist_true"]
            rec["eps_obs"] = eps_obs
            rec["eps_obs_full"] = ev["eps_full"]
            rec["rel_eps_obs"] = ev["rel_eps_dist"]
            rec["source_path"] = ev["source_path"]
            if "eps_pred" in pred:
                log_err = math.log10(eps_obs) - math.log10(pred["eps_pred"])
                in_pi = (pred["pi95_lo"] <= eps_obs <= pred["pi95_hi"])
                obs_pred_ratio = eps_obs / pred["eps_pred"]
                rec["log10_err_dex"] = log_err
                rec["obs_over_pred"] = obs_pred_ratio
                rec["in_pi95"] = in_pi
                all_overparam_total += 1
                all_overparam_dex_errors.append(log_err)
                if in_pi:
                    all_overparam_in_pi95 += 1
                if pred["regime"] in ("overparam", "subspace_overparam"):
                    tight_total += 1
                    tight_dex_errors.append(log_err)
                    tight_obs_over_pred.append(obs_pred_ratio)
                    if in_pi:
                        tight_in_pi95 += 1
                if pred["phi_spec"] >= 5.0:
                    valid_total += 1
                    valid_dex_errors.append(log_err)
                    if in_pi:
                        valid_in_pi95 += 1
            else:
                # underparam_wall range prediction
                in_rng = (pred["eps_pred_min"] <= eps_obs <= pred["eps_pred_max"])
                rec["in_predicted_wall_range"] = in_rng
        blind_eval.append(rec)

    stats["pillar6_preregistered_blind_test"] = {
        "preregistered_at_utc": prereg["preregistered_at_utc"],
        "recorded_sha256": recorded_sha,
        "recomputed_sha256": recomputed_sha,
        "sha256_matches_locked_expectation": sha_ok,
        "formula": prereg["formula"],
        "locked_parameters": prereg["parameters"],
        "n_completed": sum(1 for r in blind_eval if r["completed"]),
        "n_total": len(blind_eval),
        "tight_overparam_summary": {
            "note": "8 strict/tight overparameterized point predictions (5 strict 6x6 + 3 Sub d=10, excluding W=11 bridge and W=16 wall)",
            "n_evaluated": tight_total,
            "in_pi95_count": tight_in_pi95,
            "in_pi95_rate": (tight_in_pi95 / tight_total) if tight_total > 0 else None,
            "rms_dex": float(np.sqrt(np.mean(np.square(tight_dex_errors)))) if tight_dex_errors else None,
            "mean_bias_dex": float(np.mean(tight_dex_errors)) if tight_dex_errors else None,
            "obs_over_pred_range": [float(min(tight_obs_over_pred)), float(max(tight_obs_over_pred))] if tight_obs_over_pred else None,
        },
        "spatial_valid_phi_ge_5_summary": {
            "note": "Raw phi_spec >= 5.0 filter (includes W=11 near_cliff_bridge and excludes Sub d=10 W=14 whose raw phi_spec=4.05)",
            "n_evaluated": valid_total,
            "in_pi95_count": valid_in_pi95,
            "in_pi95_rate": (valid_in_pi95 / valid_total) if valid_total > 0 else None,
            "rms_dex": float(np.sqrt(np.mean(np.square(valid_dex_errors)))) if valid_dex_errors else None,
            "mean_bias_dex": float(np.mean(valid_dex_errors)) if valid_dex_errors else None,
        },
        "all_point_predictions_summary": {
            "n_evaluated": all_overparam_total,
            "in_pi95_count": all_overparam_in_pi95,
            "in_pi95_rate": (all_overparam_in_pi95 / all_overparam_total) if all_overparam_total > 0 else None,
            "rms_dex": float(np.sqrt(np.mean(np.square(all_overparam_dex_errors)))) if all_overparam_dex_errors else None,
        },
        "cases": blind_eval,
    }

    # Blind-test subset breakdown (critical review A1: 6x6 negative bias vs d_in=10 positive offset)
    import statistics as _stats
    c_6x6_over = [r for r in blind_eval if r.get("completed") and "b3_fov6x6" in r["run_id"] and r.get("regime") == "overparam"]
    c_6x6_pts = [r for r in blind_eval if r.get("completed") and "b3_fov6x6" in r["run_id"] and r.get("log10_err_dex") is not None]
    c_sub10 = [r for r in blind_eval if r.get("completed") and "b3_sub10" in r["run_id"] and r.get("log10_err_dex") is not None]
    stats["pillar6_preregistered_blind_test"]["subset_breakdown"] = {
        "fov6x6_strict_overparam_W5_W8": {
            "n": len(c_6x6_over),
            "mean_bias_dex": _stats.mean(r["log10_err_dex"] for r in c_6x6_over),
            "rms_dex": float(np.sqrt(np.mean([r["log10_err_dex"] ** 2 for r in c_6x6_over]))),
            "obs_over_pred_range": [min(r["obs_over_pred"] for r in c_6x6_over), max(r["obs_over_pred"] for r in c_6x6_over)],
        },
        "fov6x6_all_point_predictions_incl_W11": {
            "n": len(c_6x6_pts),
            "mean_bias_dex": _stats.mean(r["log10_err_dex"] for r in c_6x6_pts),
            "rms_dex": float(np.sqrt(np.mean([r["log10_err_dex"] ** 2 for r in c_6x6_pts]))),
        },
        "subspace_d10_M54_K6": {
            "n": len(c_sub10),
            "mean_bias_dex": _stats.mean(r["log10_err_dex"] for r in c_sub10),
            "rms_dex": float(np.sqrt(np.mean([r["log10_err_dex"] ** 2 for r in c_sub10]))),
        },
    }
    cases_by_id = {c["run_id"]: c for c in blind_eval if c.get("completed")}
    bit_slope_pairs = {}
    for lbl_b, id_lo, id_hi, d_b in (
        ("fov6x6_W5_B6_to_B8", "b3_fov6x6_K10_M60_W5_B6_s100", "b3_fov6x6_K10_M60_W5_B8_s100", 2.0),
        ("fov6x6_W8_B6_to_B8", "b3_fov6x6_K10_M60_W8_B6_s100", "b3_fov6x6_K10_M60_W8_B8_s100", 2.0),
        ("fov6x6_W8_B8_to_B10", "b3_fov6x6_K10_M60_W8_B8_s100", "b3_fov6x6_K10_M60_W8_B10_s100", 2.0),
        ("sub10_W10_B6_to_B8", "b3_sub10_K6_M54_W10_B6_s100", "b3_sub10_K6_M54_W10_B8_s100", 2.0),
    ):
        if id_lo in cases_by_id and id_hi in cases_by_id:
            bit_slope_pairs[lbl_b] = float(
                math.log2(cases_by_id[id_lo]["eps_obs"] / cases_by_id[id_hi]["eps_obs"]) / d_b
            )
    cap_slope_pairs = {}
    for lbl_c, id_hi_nd, id_lo_nd in (
        ("fov6x6_B6_W5_to_W8", "b3_fov6x6_K10_M60_W5_B6_s100", "b3_fov6x6_K10_M60_W8_B6_s100"),
        ("fov6x6_B8_W5_to_W8", "b3_fov6x6_K10_M60_W5_B8_s100", "b3_fov6x6_K10_M60_W8_B8_s100"),
        ("sub10_B8_W10_to_W14", "b3_sub10_K6_M54_W10_B8_s100", "b3_sub10_K6_M54_W14_B8_s100"),
    ):
        if id_hi_nd in cases_by_id and id_lo_nd in cases_by_id:
            ca_c, cb_c = cases_by_id[id_hi_nd], cases_by_id[id_lo_nd]
            cap_slope_pairs[lbl_c] = float(
                math.log(cb_c["eps_obs"] / ca_c["eps_obs"])
                / math.log(ca_c["N_over_D_eff"] / cb_c["N_over_D_eff"])
            )
    stats["pillar6_preregistered_blind_test"]["pairwise_local_slopes"] = {
        "bit_depth_slopes": bit_slope_pairs,
        "capacity_slopes": cap_slope_pairs,
        "source_note": "Step-3 preregistered blind-test cases (seed 100); capacity pairs co-vary W and wavelength spacing over a fixed 0.175 relative band.",
    }

    # STEP 4 REMEDIATION & CONTROL SYNTHESIS (Sets 4A-4E + eta_FOV Audit)
    def _rec(d: dict[str, Any]) -> dict[str, Any]:
        c = d["config"]
        drv = d["derived"]
        m = d["metrics"]
        bw_rel = (
            float(drv["bw_rel"]) if "bw_rel" in drv else (
                float(c["band_width"]) if c.get("band_width") is not None
                else float(c.get("lambda_max_factor", 1.0875)) - float(c.get("lambda_min_factor", 0.9125))
            )
        )
        phi = bw_rel * float(c["K"]) * float(c["M_layer"]) / float(c["W"])
        N_p = int(drv["N_params"]) if "N_params" in drv else int(c["K"]) * (int(c["M_layer"]) ** 2)
        D_f = 2 * int(c["W"]) * (int(c["Ni_side"]) ** 2) * (int(c["No_side"]) ** 2)
        nod = float(drv["N_over_D_full"]) if "N_over_D_full" in drv else float(N_p) / float(D_f)
        return {
            "run_id": c["run_id"],
            "K": int(c["K"]),
            "M": int(c["M_layer"]),
            "W": int(c["W"]),
            "B": c.get("B"),
            "epochs": int(c["epochs"]),
            "seed": int(c["seed"]),
            "bw_rel": bw_rel,
            "N_params": N_p,
            "N_over_D": nod,
            "dll_lam": float(drv["dll_lam"]) if "dll_lam" in drv else None,
            "fresnel_N_F": (0.5 * int(c["M_layer"])) ** 2 / float(drv["dll_lam"]) if "dll_lam" in drv else None,
            "loss_eps": float(c.get("loss_eps", 1e-10)),
            "phi_spec": float(phi),
            "eps_mean": float(m["eps_c128_mean"]),
            "eta_mean": float(m["eta_mean"]),
            "min_ch_eta": float(min(d["per_channel"]["eta"])),
            "max_ch_eta": float(max(d["per_channel"]["eta"])),
            "min_ch_eps": float(min(d["per_channel"]["eps_c128"])),
            "max_ch_eps": float(max(d["per_channel"]["eps_c128"])),
            "prop_mode": c["prop_mode"],
            "aperture_outside": float(c["aperture_outside"]),
            "source_path": d["_derived_eval"]["source_path"],
        }

    # Set 4A: 6-point E=400 vs matched E=50 spatial fit (M=36, 48, B=8, Phi_spec >= 5)
    ep400_ids = [
        "r4a_ep400_M36_W2_B8_s0",
        "r4a_ep400_M36_W4_B8_s0",
        "r4a_ep400_M36_W6_B8_s0",
        "r4a_ep400_M48_W4_B8_s0",
        "r4a_ep400_M48_W6_B8_s0",
        "m4_ep_M48_W10_B8_ep400_s0",
    ]
    ep50_match_ids = [
        "m1_M36_W2_B8_s0",
        "m1_M36_W4_B8_s0",
        "m1_M36_W6_B8_s0",
        "m1_M48_W4_B8_s0",
        "m1_M48_W6_B8_s0",
        "m1_M48_W10_B8_s0",
    ]
    rows_4a_400 = [_rec(all_runs[rid]) for rid in ep400_ids]
    rows_4a_50 = [_rec(all_runs[rid]) for rid in ep50_match_ids]
    for r400, r50 in zip(rows_4a_400, rows_4a_50):
        r400["eps_ep50"] = r50["eps_mean"]
        r400["ratio_ep50_over_ep400"] = r50["eps_mean"] / r400["eps_mean"]
    fit_4a_400 = bootstrap_ols_log10([r["N_over_D"] for r in rows_4a_400], [r["eps_mean"] for r in rows_4a_400])
    fit_4a_50m = bootstrap_ols_log10([r["N_over_D"] for r in rows_4a_50], [r["eps_mean"] for r in rows_4a_50])

    # Set 4B: B=6 multi-scale fit across M=36 (W=2,4,6) and M=48 (W=4,10) with Phi_spec >= 5
    b6_ms_ids = [
        "r4b_M36_W2_B6_s0",
        "r4b_M36_W4_B6_s0",
        "r4b_M36_W6_B6_s0",
        "m2_M48_W4_B6_s0",
        "m2_M48_W10_B6_s0",
    ]
    rows_4b = [_rec(all_runs[rid]) for rid in b6_ms_ids]
    fit_4b_b6 = bootstrap_ols_log10([r["N_over_D"] for r in rows_4b], [r["eps_mean"] for r in rows_4b])

    # Set 4C: Near-cliff multi-seed (W=13, 16), W=13 ep200, and 4-way boundary audit at W=16 + BL-ASM 4M->6M
    w13_seeds = [_rec(all_runs[rid]) for rid in ("p1a_rs2M_M50_K8_W13_Bnone_s0", "r4c_rs2M_M50_W13_Bnone_s1", "r4c_rs2M_M50_W13_Bnone_s2")]
    w16_seeds = [_rec(all_runs[rid]) for rid in ("p1a_rs2M_M50_K8_W16_Bnone_s0", "r4c_rs2M_M50_W16_Bnone_s1", "r4c_rs2M_M50_W16_Bnone_s2")]
    w13_ep200 = _rec(all_runs["r4c_rs2M_M50_W13_Bnone_ep200_s0"])
    w16_asm_ao0 = _rec(all_runs["r4c_asm2M_ao0_M50_W16_Bnone_s0"])
    w16_asm_ao1 = _rec(all_runs["r4c_asm2M_ao1_M50_W16_Bnone_s0"])
    p1c_w13 = all_runs["p1c_blasm4M_M50_K8_W13_Bnone_s0"]
    p1c_w16 = all_runs["p1c_blasm4M_M50_K8_W16_Bnone_s0"]
    p1a_w13 = all_runs["p1a_rs2M_M50_K8_W13_Bnone_s0"]

    # Set 4D: Complete like-for-like B=None iso-N=20,736 comparison (Fixed physical spacing vs Fixed N_F=0.75L)
    s4d_fixed = {
        "K4_M72": _rec(all_runs["p1b_isoN_K4_M72_W11_Bnone_s0"]),
        "K9_M48": _rec(all_runs["r4d_isoN20k_K9_M48_W11_Bnone_fixed_s0"]),
        "K16_M36": _rec(all_runs["p1b_isoN_K16_M36_W11_Bnone_s0"]),
    }
    s4d_aspect_k9 = [_rec(all_runs[rid]) for rid in ("x3_isoN20k_fixedAR_K9_M48_W11_Bnone_s0", "r4d_isoN20k_K9_M48_W11_Bnone_aspect_s1", "r4d_isoN20k_K9_M48_W11_Bnone_aspect_s2")]
    s4d_aspect_k16 = [_rec(all_runs[rid]) for rid in ("x3_isoN20k_fixedAR_K16_M36_W11_Bnone_s0", "r4d_isoN20k_K16_M36_W11_Bnone_aspect_s1", "r4d_isoN20k_K16_M36_W11_Bnone_aspect_s2")]
    s4d_aspect_k4_3seeds = [_rec(all_runs[rid]) for rid in ("x3_isoN20k_fixedAR_K4_M72_W11_Bnone_s0", "r4j_isoN20k_K4_M72_W11_Bnone_aspect_s1", "r4j_isoN20k_K4_M72_W11_Bnone_aspect_s2")]
    s4d_aspect_k4 = s4d_aspect_k4_3seeds[0]

    # Set 4E: Unconfounded W=6 (N/D=2.4576) BW sweep vs W=12 (N/D=1.2288)
    w6_bw_ids = [
        "r4e_bw_0p01_M48_W6_B8",
        "r4e_bw_0p0227_M48_W6_B8",
        "r4e_bw_0p05_M48_W6_B8",
        "r4e_bw_0p075_M48_W6_B8",
        "r4e_bw_0p10_M48_W6_B8",
        "m1_M48_W6_B8_s0",
        "r4e_bw_0p30_M48_W6_B8",
    ]
    rows_4e_w6 = [_rec(all_runs[rid]) for rid in w6_bw_ids]

    # Set 4F: Loss-clamp (eps=1e-30 vs 1e-10) Fresnel-vs-throughput ablation
    s4f_dll = [_rec(all_runs[rid]) for rid in (
        "r4f_noclamp_dll36_M48_W10_Bnone",
        "r4f_noclamp_dll54_M48_W10_Bnone",
        "r4f_noclamp_dll72_M48_W10_Bnone",
    )]
    d24_ref = _rec(all_runs["m3_dll_broad_d24_W10_Bnone"])
    s4f_k9_fix = _rec(all_runs["r4f_noclamp_isoN_K9_M48_W11_fixed"])
    s4f_k16_fix = _rec(all_runs["r4f_noclamp_isoN_K16_M36_W11_fixed"])
    s4f_k16_w11_ar = _rec(all_runs["r4f_noclamp_isoN_K16_M36_W11_aspect"])
    s4f_k16_w15_ar = _rec(all_runs["r4f_noclamp_isoN_K16_M36_W15_aspect"])
    w15_k16_clamped = _rec(all_runs["x3_isoN20k_fixedAR_K16_M36_W15_Bnone_s0"])
    w15_k9_clamped = _rec(all_runs["x3_isoN20k_fixedAR_K9_M48_W15_Bnone_s0"])

    # Set 4F-ext: extended loss_eps=1e-30 controls (K8 M54, K9 W15, M72 W30/W33, M96 W40)
    s4f_ext_pairs = [
        ("K8_M54_W12_fixed", "r4f_noclamp_isoN23k_K8_M54_W12_fixed", "m3_isoN23k_K8_M54_W12_Bnone_s0"),
        ("K9_M48_W15_aspect", "r4f_noclamp_isoN_K9_M48_W15_aspect", "x3_isoN20k_fixedAR_K9_M48_W15_Bnone_s0"),
        ("M72_W30_B8", "r4f_noclamp_M72_W30_B8", "m1_M72_W30_B8_s0"),
        ("M72_W33_Bnone", "r4f_noclamp_M72_W33_Bnone", "m1_M72_W33_Bnone_s0"),
        ("M96_W40_B8", "r4f_noclamp_M96_W40_B8", "m1_M96_W40_B8_s0"),
    ]
    s4f_ext_dict = {}
    for label, nc_id, cl_id in s4f_ext_pairs:
        nc_r = _rec(all_runs[nc_id])
        cl_r = _rec(all_runs[cl_id])
        nc_r["clamped_baseline_run_id"] = cl_id
        nc_r["clamped_baseline_eps"] = cl_r["eps_mean"]
        nc_r["clamped_over_unclamped_ratio"] = cl_r["eps_mean"] / nc_r["eps_mean"]
        s4f_ext_dict[label] = nc_r

    # Set 4I: i.i.d. complex Gaussian target ensemble invariance
    s4i_pairs = [
        ("r4i_gauss_M48_W4_B8", "m1_M48_W4_B8_s0"),
        ("r4i_gauss_M48_W6_B8", "m1_M48_W6_B8_s0"),
        ("r4i_gauss_M48_W10_B8", "m1_M48_W10_B8_s0"),
        ("r4i_gauss_M48_W10_B6", "m2_M48_W10_B6_s0"),
        ("r4i_gauss_M48_W10_B10", "m2_M48_W10_B10_s0"),
    ]
    s4i_rows = []
    for g_id, p_id in s4i_pairs:
        gr = _rec(all_runs[g_id])
        pr = _rec(all_runs[p_id])
        gr["target_mode"] = all_runs[g_id]["config"]["target_mode"]
        gr["polar_baseline_run_id"] = p_id
        gr["polar_baseline_eps"] = pr["eps_mean"]
        gr["gauss_over_polar_ratio"] = gr["eps_mean"] / pr["eps_mean"]
        s4i_rows.append(gr)
    fit_4i_gauss_alphaN = bootstrap_ols_log10([r["N_over_D"] for r in s4i_rows[:3]], [r["eps_mean"] for r in s4i_rows[:3]])
    fit_4i_polar_alphaN = bootstrap_ols_log10([r["polar_baseline_eps"] and _rec(all_runs[r["polar_baseline_run_id"]])["N_over_D"] for r in s4i_rows[:3]], [r["polar_baseline_eps"] for r in s4i_rows[:3]])
    fit_4i_gauss_alphaB = bootstrap_ols_log10([2 ** r["B"] for r in (s4i_rows[3], s4i_rows[2], s4i_rows[4])], [r["eps_mean"] for r in (s4i_rows[3], s4i_rows[2], s4i_rows[4])])
    fit_4i_polar_alphaB = bootstrap_ols_log10([2 ** r["B"] for r in (s4i_rows[3], s4i_rows[2], s4i_rows[4])], [r["polar_baseline_eps"] for r in (s4i_rows[3], s4i_rows[2], s4i_rows[4])])

    # Set 4J: K4 3-seed + W=16 unclamped boundary cliff check
    r4j_w16_nc = _rec(all_runs["r4j_noclamp_rs2M_M50_W16_Bnone_s0"])
    p1a_w16_cl = _rec(all_runs["p1a_rs2M_M50_K8_W16_Bnone_s0"])
    r4j_w16_nc["clamped_s0_eps"] = p1a_w16_cl["eps_mean"]
    r4j_w16_nc["clamped_over_unclamped_ratio"] = p1a_w16_cl["eps_mean"] / r4j_w16_nc["eps_mean"]

    # eta_FOV summary across key boundary, Fresnel, and BW sweeps
    w1_per_m50 = {r["run_id"]: r for r in stats["pillar1_physics_and_multiscale"]["step1_periodic_vs_open_M50"]}

    stats["step4_remediation"] = {
        "set4a_ep400_spatial_fit": {
            "points": rows_4a_400,
            "fit_ep400_6pt": fit_4a_400,
            "fit_ep50_matched_6pt": fit_4a_50m,
            "improvement_factor_range": [
                min(r["ratio_ep50_over_ep400"] for r in rows_4a_400),
                max(r["ratio_ep50_over_ep400"] for r in rows_4a_400),
            ],
        },
        "set4b_B6_multiscale_fit": {
            "points": rows_4b,
            "fit_B6_5pt": fit_4b_b6,
        },
        "set4c_near_cliff_and_boundary_controls": {
            "W13_Bnone_3seeds": {
                "runs": w13_seeds,
                "mean_eps": _stats.mean(r["eps_mean"] for r in w13_seeds),
                "std_eps": _stats.stdev(r["eps_mean"] for r in w13_seeds),
                "ep200_run": w13_ep200,
                "ep50_s0_over_ep200_ratio": w13_seeds[0]["eps_mean"] / w13_ep200["eps_mean"],
            },
            "W16_Bnone_3seeds": {
                "runs": w16_seeds,
                "mean_eps": _stats.mean(r["eps_mean"] for r in w16_seeds),
                "std_eps": _stats.stdev(r["eps_mean"] for r in w16_seeds),
                "cv_pct": 100.0 * _stats.stdev(r["eps_mean"] for r in w16_seeds) / _stats.mean(r["eps_mean"] for r in w16_seeds),
            },
            "W16_4way_boundary_audit": {
                "rs_exact_2M_ao0_mean": _stats.mean(r["eps_mean"] for r in w16_seeds),
                "rs_exact_2M_ao0_eta_mean": _stats.mean(r["eta_mean"] for r in w16_seeds),
                "asm_2M_ao0": w16_asm_ao0,
                "asm_2M_ao1": w16_asm_ao1,
                "wave1_periodic_ao1": {
                    "run_id": w1_per_m50["p1a_rs2M_M50_K8_W16_Bnone_s0"]["paired_periodic_run_id"],
                    "eps_mean": w1_per_m50["p1a_rs2M_M50_K8_W16_Bnone_s0"]["eps_periodic"],
                    "eta_mean": w1_per_m50["p1a_rs2M_M50_K8_W16_Bnone_s0"]["eta_periodic"],
                },
            },
            "blasm_4M_vs_rs2M_cross_checks": {
                "p1a_rs2M_W13_native": float(p1a_w13["metrics"]["eps_c128_mean"]),
                "p1a_rs2M_W13_pad4_rs_eps": float(p1a_w13["cross_checks"]["rs_exact_pad4"]["eps_c128"]["mean"]),
                "p1a_rs2M_W13_pad4_max_abs_diff": float(p1a_w13["cross_checks"]["rs_exact_pad4"]["max_abs_matrix_diff"]),
                "p1a_rs2M_W13_pad4_blasm_eps": float(p1a_w13["cross_checks"]["bl_asm_pad4"]["eps_c128"]["mean"]),
                "p1c_blasm4M_W13_native": float(p1c_w13["metrics"]["eps_c128_mean"]),
                "p1c_blasm4M_W13_pad6_blasm_eps": float(p1c_w13["cross_checks"]["bl_asm_pad6"]["eps_c128"]["mean"]),
                "p1c_blasm4M_W13_pad6_max_abs_diff": float(p1c_w13["cross_checks"]["bl_asm_pad6"]["max_abs_matrix_diff"]),
                "p1c_blasm4M_W13_pad2_rs_eps": float(p1c_w13["cross_checks"]["rs_exact_pad2"]["eps_c128"]["mean"]),
                "p1c_blasm4M_W16_native": float(p1c_w16["metrics"]["eps_c128_mean"]),
                "p1c_blasm4M_W16_pad6_blasm_eps": float(p1c_w16["cross_checks"]["bl_asm_pad6"]["eps_c128"]["mean"]),
                "p1c_blasm4M_W16_pad2_rs_eps": float(p1c_w16["cross_checks"]["rs_exact_pad2"]["eps_c128"]["mean"]),
            },
        },
        "set4d_like_for_like_Bnone_isoN": {
            "fixed_spacing": s4d_fixed,
            "fixed_aspect_ratio": {
                "K4_M72_s0": s4d_aspect_k4,
                "K4_M72_3seeds": s4d_aspect_k4_3seeds,
                "K4_M72_mean_eps": _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
                "K4_M72_std_eps": _stats.stdev(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
                "K4_M72_cv_pct": 100.0 * _stats.stdev(r["eps_mean"] for r in s4d_aspect_k4_3seeds) / _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
                "K4_M72_mean_eta": _stats.mean(r["eta_mean"] for r in s4d_aspect_k4_3seeds),
                "K9_M48_3seeds": s4d_aspect_k9,
                "K9_M48_mean_eps": _stats.mean(r["eps_mean"] for r in s4d_aspect_k9),
                "K9_M48_cv_pct": 100.0 * _stats.stdev(r["eps_mean"] for r in s4d_aspect_k9) / _stats.mean(r["eps_mean"] for r in s4d_aspect_k9),
                "K9_M48_mean_eta": _stats.mean(r["eta_mean"] for r in s4d_aspect_k9),
                "K16_M36_3seeds": s4d_aspect_k16,
                "K16_M36_mean_eps": _stats.mean(r["eps_mean"] for r in s4d_aspect_k16),
                "K16_M36_cv_pct": 100.0 * _stats.stdev(r["eps_mean"] for r in s4d_aspect_k16) / _stats.mean(r["eps_mean"] for r in s4d_aspect_k16),
                "K16_M36_mean_eta": _stats.mean(r["eta_mean"] for r in s4d_aspect_k16),
            },
            "like_for_like_Bnone_gains": {
                "K4_fixed_over_aspect_ratio": s4d_fixed["K4_M72"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
                "K4_fixed_over_aspect_log10": float(np.log10(s4d_fixed["K4_M72"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds))),
                "K9_fixed_over_aspect_ratio": s4d_fixed["K9_M48"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k9),
                "K9_fixed_over_aspect_log10": float(np.log10(s4d_fixed["K9_M48"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k9))),
                "K16_fixed_over_aspect_ratio": s4d_fixed["K16_M36"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k16),
                "K16_fixed_over_aspect_log10": float(np.log10(s4d_fixed["K16_M36"]["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k16))),
            },
        },
        "set4e_unconfounded_W6_bw_sweep": {
            "W6_N_over_D": rows_4e_w6[0]["N_over_D"],
            "points": rows_4e_w6,
            "bw0p01_over_bw0p30_ratio": rows_4e_w6[0]["eps_mean"] / rows_4e_w6[-1]["eps_mean"],
            "bw0p01_over_bw0p175_ratio": rows_4e_w6[0]["eps_mean"] / rows_4e_w6[5]["eps_mean"],
        },
        "set4f_loss_clamp_ablation": {
            "note": "Controls with custom denominator clamp eps=1e-30 (vs default utils.py clamp 1e-10) isolating physical Fresnel escape from the operational eta_FOV ~ 1e-10 throughput floor.",
            "dll_sweep_unclamped": s4f_dll,
            "dll_jumps_over_d24_log10": {
                "d36_over_d24_log10": float(np.log10(s4f_dll[0]["eps_mean"] / d24_ref["eps_mean"])),
                "d54_over_d24_log10": float(np.log10(s4f_dll[1]["eps_mean"] / d24_ref["eps_mean"])),
                "d72_over_d24_log10": float(np.log10(s4f_dll[2]["eps_mean"] / d24_ref["eps_mean"])),
            },
            "isoN_unclamped": {
                "K9_M48_W11_fixed": s4f_k9_fix,
                "K16_M36_W11_fixed": s4f_k16_fix,
                "K16_M36_W11_aspect": s4f_k16_w11_ar,
                "K16_M36_W15_aspect": s4f_k16_w15_ar,
            },
            "comparisons": {
                "K16_W11_aspect_clamped_mean_over_unclamped": _stats.mean(r["eps_mean"] for r in s4d_aspect_k16) / s4f_k16_w11_ar["eps_mean"],
                "K16_W11_aspect_clamped_s0_over_unclamped": s4d_aspect_k16[0]["eps_mean"] / s4f_k16_w11_ar["eps_mean"],
                "K16_W11_fixed_over_aspect_unclamped_log10": float(np.log10(s4f_k16_fix["eps_mean"] / s4f_k16_w11_ar["eps_mean"])),
                "K9_W11_fixed_over_aspect_log10": float(np.log10(s4f_k9_fix["eps_mean"] / _stats.mean(r["eps_mean"] for r in s4d_aspect_k9))),
                "K16_W15_aspect_clamped_over_unclamped": w15_k16_clamped["eps_mean"] / s4f_k16_w15_ar["eps_mean"],
                "W15_K9_clamped_over_K16_unclamped": w15_k9_clamped["eps_mean"] / s4f_k16_w15_ar["eps_mean"],
                "W15_K9_unclamped_over_K16_unclamped": s4f_ext_dict["K9_M48_W15_aspect"]["eps_mean"] / s4f_k16_w15_ar["eps_mean"],
                "K8_M54_unclamped_over_d24_log10": float(np.log10(s4f_ext_dict["K8_M54_W12_fixed"]["eps_mean"] / d24_ref["eps_mean"])),
            },
            "set4f_extended": s4f_ext_dict,
        },
        "set4g_high_mc_ceilings": {
            "source_path": rel_path(HIGH_MC_PATH),
            "raw_high_mc": high_mc,
            "calibrated_ceilings": ceilings,
        },
        "set4h_jacobian_trained_and_seed1": jac_s4h,
        "set4i_gaussian_target_invariance": {
            "runs": s4i_rows,
            "fit_gaussian_alphaN_B8_W4_6_10": fit_4i_gauss_alphaN,
            "fit_polar_matched_alphaN_B8_W4_6_10": fit_4i_polar_alphaN,
            "fit_gaussian_alphaB_W10_B6_8_10": fit_4i_gauss_alphaB,
            "fit_polar_matched_alphaB_W10_B6_8_10": fit_4i_polar_alphaB,
        },
        "set4j_k4_3seed_and_w16_noclamp": {
            "K4_M72_W11_aspect_3seeds": s4d_aspect_k4_3seeds,
            "K4_M72_W11_mean_eps": _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
            "K4_M72_W11_std_eps": _stats.stdev(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
            "K4_M72_W11_cv_pct": 100.0 * _stats.stdev(r["eps_mean"] for r in s4d_aspect_k4_3seeds) / _stats.mean(r["eps_mean"] for r in s4d_aspect_k4_3seeds),
            "W16_Bnone_unclamped": r4j_w16_nc,
        },
        "eta_fov_summary": {
            "definition": "P_out_FOV / P_in_FOV under normalized input energy (metrics.eta_mean, zero output diffraction efficiency penalty in loss)",
            "open_M50_W13_Bnone_eta": float(p1a_w13["metrics"]["eta_mean"]),
            "periodic_M50_W13_Bnone_eta": w1_per_m50["p1a_rs2M_M50_K8_W13_Bnone_s0"]["eta_periodic"],
            "open_dll_broadband": [
                {"run_id": r["run_id"], "dll_lam": r["dll_lam"], "N_F": r["fresnel_N_F"], "eta_mean": r.get("eta_mean")}
                for r in stats["pillar3_architecture_fresnel_bandwidth"]["dll_sweep_broadband"]
            ],
            "open_W6_bw_sweep_eta": [{"run_id": r["run_id"], "bw_rel": r["bw_rel"], "phi_spec": r["phi_spec"], "eta_mean": r["eta_mean"]} for r in rows_4e_w6],
        },
    }

    # Spatial-fit Phi_spec threshold sensitivity & leave-one-M-out
    over_b8 = [r for r in ms_b8 if r["N_over_D"] >= 1.35]
    phi_sens = {}
    for s_label, s_fn in (
        ("all_12", lambda _r: True),
        ("phi_ge_4p5", lambda _r: _r["phi_spec"] >= 4.5),
        ("phi_ge_5p0", lambda _r: _r["phi_spec"] >= 5.0),
        ("phi_ge_7p0", lambda _r: _r["phi_spec"] >= 7.0),
    ):
        sub_pts = [r for r in over_b8 if s_fn(r)]
        fit_s = bootstrap_ols_log10([r["N_over_D"] for r in sub_pts], [r["eps_mean"] for r in sub_pts])
        fit_s["source_run_ids"] = [r["run_id"] for r in sub_pts]
        phi_sens[s_label] = fit_s
    lo_m = {}
    for m_out in sorted({r["M"] for r in b8_spatial}):
        sub_m = [r for r in b8_spatial if r["M"] != m_out]
        lo_m[f"leave_out_M{m_out}"] = bootstrap_ols_log10([r["N_over_D"] for r in sub_m], [r["eps_mean"] for r in sub_m])
    stats["pillar1_physics_and_multiscale"]["spatial_fit_phi_sensitivity"] = phi_sens
    stats["pillar1_physics_and_multiscale"]["spatial_fit_leave_one_M_out"] = lo_m

    # Step-5 Remediation Suite aggregation
    s5_dir = OS_DIR / "results_step5"
    if s5_dir.is_dir():
        import statistics as _st5

        p1a = json.loads((s5_dir / "p1_grid_convergence_alex.json").read_text(encoding="utf-8"))
        p1c = json.loads((s5_dir / "p1_grid_convergence_cagatay.json").read_text(encoding="utf-8"))
        p2 = json.loads((s5_dir / "p2_clamp_precision_2x2.json").read_text(encoding="utf-8"))
        p3 = json.loads((s5_dir / "p3_probe_transition.json").read_text(encoding="utf-8"))
        p4 = json.loads((s5_dir / "p4_substitution_and_coverage.json").read_text(encoding="utf-8"))
        p5 = json.loads((s5_dir / "p5_covariance_transfer.json").read_text(encoding="utf-8"))
        p6 = json.loads((s5_dir / "p6_frozen_gain_and_jacobian_v2.json").read_text(encoding="utf-8"))

        p1_cases = p1a["cases"] + p1c["cases"]
        p1_trained_b8 = [c for c in p1_cases if c["tag"].startswith("s5_p1_")]

        # P3 summaries by mode & N_data
        p3_summary = {}
        for mode_k in ("per_sample_gain", "shared_channel_gain"):
            by_n = {}
            for nd_k in (24, 25, 26, 28, 35, 50):
                rs = sorted([r for r in p3["runs"] if r["mode"] == mode_k and r["N_data"] == nd_k], key=lambda x: x["seed"])
                vals = [float(r["eps_c128_mean"]) for r in rs]
                by_n[str(nd_k)] = {
                    "n_seeds": len(vals),
                    "mean_eps": float(_st5.mean(vals)),
                    "median_eps": float(_st5.median(vals)),
                    "min_eps": float(min(vals)),
                    "max_eps": float(max(vals)),
                    "seeds_eps": vals,
                    "min_rank_1e6": min(int(r["input_conditioning"]["min_rank_1e6"]) for r in rs),
                    "cond_median_list": [float(r["input_conditioning"]["cond_median"]) for r in rs],
                }
            p3_summary[mode_k] = by_n

        # P4A summaries by (M_layer, B) (#10: include eta_mean & train runtime ratios)
        p4a_groups: dict[str, list[dict[str, Any]]] = {}
        for r4a in p4["part_4a_substitution"]:
            gkey = f"M{r4a['M_layer']}_B{r4a['B']}"
            p4a_groups.setdefault(gkey, []).append(r4a)
        p4a_summary = {
            gk: {
                "n": len(rs_g),
                "mean_eps": float(_st5.mean([float(r["eps_c128_mean"]) for r in rs_g])),
                "vals": [float(r["eps_c128_mean"]) for r in rs_g],
                "mean_eta_fov": float(_st5.mean([float(r["eta_mean"]) for r in rs_g])),
                "mean_total_sec": float(_st5.mean([float(r["total_sec"]) for r in rs_g])),
            }
            for gk, rs_g in p4a_groups.items()
        }
        p4a_pair_ratios: dict[str, Any] = {}
        for p4_lbl, k_hi, k_lo in (
            ("M60_B7_over_M48_B8", "M60_B7", "M48_B8"),
            ("M60_B6_over_M48_B7", "M60_B6", "M48_B7"),
        ):
            if k_hi in p4a_summary and k_lo in p4a_summary:
                by_s_hi = {int(r["seed"]): r for r in p4a_groups[k_hi]}
                by_s_lo = {int(r["seed"]): r for r in p4a_groups[k_lo]}
                shared_s = sorted(set(by_s_hi) & set(by_s_lo))
                p4a_pair_ratios[p4_lbl] = {
                    "eps_ratio": p4a_summary[k_hi]["mean_eps"] / p4a_summary[k_lo]["mean_eps"],
                    "eta_fov_ratio": p4a_summary[k_hi]["mean_eta_fov"] / p4a_summary[k_lo]["mean_eta_fov"],
                    "total_sec_ratio": p4a_summary[k_hi]["mean_total_sec"] / p4a_summary[k_lo]["mean_total_sec"],
                    "paired_seeds": shared_s,
                    "paired_eps_ratios": [float(by_s_hi[s]["eps_c128_mean"]) / float(by_s_lo[s]["eps_c128_mean"]) for s in shared_s],
                    "paired_eta_fov_ratios": [float(by_s_hi[s]["eta_mean"]) / float(by_s_lo[s]["eta_mean"]) for s in shared_s],
                    "paired_total_sec_ratios": [float(by_s_hi[s]["total_sec"]) / float(by_s_lo[s]["total_sec"]) for s in shared_s],
                }
        if p4a_pair_ratios:
            p4a_summary["transition_ratios"] = p4a_pair_ratios
            p4a_summary["runtime_hardware_note"] = "Step-5 Priority 4A single-host GPU runtimes (seeds 101-103; hardware-specific relative wallclock ratios alongside co-varying M=48->60 geometry and Phi_spec=8.4->10.5)."

        stats["step5_remediation"] = {
            "trained_run_counts": {
                "p1_trained_b8": len(p1_trained_b8),
                "p2_clamp_2x2_plus_m54": len(p2["factorial_2x2"]) + 1,
                "p3_probe_transition": len(p3["runs"]),
                "p4_sub_and_cov": len(p4["part_4a_substitution"]) + len(p4["part_4b_coverage"]),
                "p5_shared_and_heldout": len(p5["shared_subspace_runs"]) + len(p5["heldout_image_runs"]),
                "p6b_matched_trajectories": len(p6["part_6b_matched_jacobians"]),
                "total_trained": (
                    len(p1_trained_b8)
                    + len(p2["factorial_2x2"])
                    + 1
                    + len(p3["runs"])
                    + len(p4["part_4a_substitution"])
                    + len(p4["part_4b_coverage"])
                    + len(p5["shared_subspace_runs"])
                    + len(p5["heldout_image_runs"])
                    + len(p6["part_6b_matched_jacobians"])
                ),
            },
            "p1_grid_convergence": {"untrained_sanity": p1a["untrained_sanity"], "cases": p1_cases},
            "p2_clamp_precision_2x2": {
                "factorial_2x2": p2["factorial_2x2"],
                "m54_nf24_control": p2["m54_nf24_control"],
            },
            "p3_probe_transition": {"summary": p3_summary, "runs": p3["runs"]},
            "p4_substitution_and_coverage": {
                "part_4a_summary": p4a_summary,
                "part_4a_runs": p4["part_4a_substitution"],
                "part_4b_summary": p4["summary"],
                "part_4b_runs": p4["part_4b_coverage"],
                "manifest_sha256": p4["manifest_sha256"],
            },
            "p5_covariance_transfer": {
                "shared_subspace_runs": p5["shared_subspace_runs"],
                "heldout_image_runs": p5["heldout_image_runs"],
                "archived_15_image_tail_eval": p5.get("archived_15_image_tail_eval", []),
            },
            "p6_frozen_gain_and_jacobian": {
                "part_6a_frozen_vs_refit": p6["part_6a_frozen_vs_refit"],
                "part_6b_matched_jacobians": p6["part_6b_matched_jacobians"],
            },
        }

        # Honest 3-baseline natural-image predictor comparison across 18 image runs (15 Step-2 + 3 Step-5 P5B)
        _an = float(fit_spatial["intercept_log10"])
        _alphan = -float(fit_spatial["slope"])
        comp_rows = []
        for r15 in p5.get("archived_15_image_tail_eval", []):
            rid = r15["run_id"]
            src_r = all_runs.get(rid)
            if not src_r:
                continue
            obs = float(r15["eps_obs"])
            w_ch = int(r15["W"])
            m_layer = int(src_r["config"]["M_layer"])
            n_p = int(src_r["derived"]["N_params"])
            phi_raw = 0.175 * float(src_r["config"]["K"]) * float(m_layer) / float(w_ch)
            nd_full = n_p / (2.0 * 25.0 * 25.0 * float(w_ch))
            pred_full = min(1.0 / 3.0, 10.0 ** (_an - _alphan * math.log10(nd_full)))
            pred_dpr = float(r15["pred_dpr_naive"])
            pred_tail = float(r15["pred_tail_aware"])
            e_full = abs(math.log10(obs / pred_full))
            e_tail = abs(math.log10(obs / pred_tail))
            e_dpr = abs(math.log10(obs / pred_dpr))
            outcome = "tie" if abs(e_tail - e_full) < 1e-9 else ("tail_wins" if e_tail < e_full else "full_d25_wins")
            comp_rows.append({
                "run_id": rid,
                "dataset": r15["dataset"],
                "M_layer": m_layer,
                "W": w_ch,
                "phi_spec_raw": phi_raw,
                "eps_obs": obs,
                "pred_dpr": pred_dpr,
                "pred_full_d25": pred_full,
                "pred_tail_aware": pred_tail,
                "obs_over_dpr": obs / pred_dpr,
                "obs_over_full_d25": obs / pred_full,
                "obs_over_tail_aware": obs / pred_tail,
                "abs_log_err_dpr": e_dpr,
                "abs_log_err_full_d25": e_full,
                "abs_log_err_tail_aware": e_tail,
                "tail_vs_full_d25": outcome,
            })
        for h3 in p5.get("heldout_image_runs", []):
            obs = float(h3["eps_dist_calibrated"])
            w_ch = int(h3["W"])
            m_layer = int(h3["M_layer"])
            n_p = int(h3["N_params"])
            phi_raw = 0.175 * 8.0 * float(m_layer) / float(w_ch)
            d_pr = float(h3["d_pr"])
            nd_pr = n_p / (2.0 * d_pr * 25.0 * float(w_ch))
            nd_full = n_p / (2.0 * 25.0 * 25.0 * float(w_ch))
            pred_dpr = min(1.0 / 3.0, 10.0 ** (_an - _alphan * math.log10(nd_pr)))
            pred_full = min(1.0 / 3.0, 10.0 ** (_an - _alphan * math.log10(nd_full)))
            pred_tail = float(h3["pred_tail_aware"])
            e_full = abs(math.log10(obs / pred_full))
            e_tail = abs(math.log10(obs / pred_tail))
            e_dpr = abs(math.log10(obs / pred_dpr))
            outcome = "tie" if abs(e_tail - e_full) < 1e-9 else ("tail_wins" if e_tail < e_full else "full_d25_wins")
            comp_rows.append({
                "run_id": h3["run_id"],
                "dataset": h3["input_dist"],
                "M_layer": m_layer,
                "W": w_ch,
                "phi_spec_raw": phi_raw,
                "eps_obs": obs,
                "pred_dpr": pred_dpr,
                "pred_full_d25": pred_full,
                "pred_tail_aware": pred_tail,
                "obs_over_dpr": obs / pred_dpr,
                "obs_over_full_d25": obs / pred_full,
                "obs_over_tail_aware": obs / pred_tail,
                "abs_log_err_dpr": e_dpr,
                "abs_log_err_full_d25": e_full,
                "abs_log_err_tail_aware": e_tail,
                "tail_vs_full_d25": outcome,
            })

        def _score_counts(subset: list[dict[str, Any]]) -> dict[str, int]:
            return {
                "n_runs": len(subset),
                "tail_wins_vs_full_d25": sum(1 for r in subset if r["tail_vs_full_d25"] == "tail_wins"),
                "ties_vs_full_d25": sum(1 for r in subset if r["tail_vs_full_d25"] == "tie"),
                "losses_vs_full_d25": sum(1 for r in subset if r["tail_vs_full_d25"] == "full_d25_wins"),
            }

        by_dataset_18 = {
            ds: _score_counts([r for r in comp_rows if r["dataset"] == ds])
            for ds in ("fmnist_pca_complex", "fmnist_spatial", "mnist_spatial")
        }
        uncrowded_4 = [r for r in comp_rows if r["phi_spec_raw"] >= 5.0]
        pca_7 = [r for r in comp_rows if r["dataset"] == "fmnist_pca_complex"]
        stats["step5_remediation"]["p5_covariance_transfer"]["three_baseline_comparison_18"] = {
            **_score_counts(comp_rows),
            "by_dataset": by_dataset_18,
            "all_18_pr_ratio_range": [min(r["obs_over_dpr"] for r in comp_rows), max(r["obs_over_dpr"] for r in comp_rows)],
            "all_18_pr_max_run": max(comp_rows, key=lambda r: r["obs_over_dpr"])["run_id"],
            "pca_7_pr_ratio_range": [min(r["obs_over_dpr"] for r in pca_7), max(r["obs_over_dpr"] for r in pca_7)],
            "uncrowded_phi_raw_ge_5": {
                **_score_counts(uncrowded_4),
                "dpr_ratio_min": min(r["obs_over_dpr"] for r in uncrowded_4) if uncrowded_4 else None,
                "dpr_ratio_max": max(r["obs_over_dpr"] for r in uncrowded_4) if uncrowded_4 else None,
                "full_d25_ratio_min": min(r["obs_over_full_d25"] for r in uncrowded_4) if uncrowded_4 else None,
                "full_d25_ratio_max": max(r["obs_over_full_d25"] for r in uncrowded_4) if uncrowded_4 else None,
                "tail_aware_ratio_min": min(r["obs_over_tail_aware"] for r in uncrowded_4) if uncrowded_4 else None,
                "tail_aware_ratio_max": max(r["obs_over_tail_aware"] for r in uncrowded_4) if uncrowded_4 else None,
            },
            "rows": comp_rows,
        }

        # Deduplicate archived quadrature .npz records by exact h_eff SHA-256
        mask_dirs = [OS_DIR / "results_step5" / "archived_masks", OS_DIR / "results_step6" / "archived_masks_q2"]
        npz_list = sorted({p for d_m in mask_dirs if d_m.is_dir() for p in d_m.glob("*.npz")})
        h_groups: dict[str, list[str]] = {}
        for npz_p in npz_list:
            arc = np.load(npz_p)
            h_arr = arc["h_eff"] if "h_eff" in arc else arc[list(arc.keys())[0]]
            hx = hashlib.sha256(np.ascontiguousarray(h_arr).tobytes()).hexdigest()
            h_groups.setdefault(hx, []).append(rel_path(npz_p))
        stats["archived_masks_dedup_summary"] = {
            "total_records": len(npz_list),
            "unique_physical_height_arrays": len(h_groups),
            "duplicate_groups": [{"h_eff_sha256": hx, "records": paths} for hx, paths in h_groups.items() if len(paths) > 1],
        }

    # Step-6 Remediation Suite aggregation
    s6_dir = OS_DIR / "results_step6"
    req_s6_files = (
        "m54_gap_factorial.json",
        "jacobian_null_and_common_cut.json",
        "refinement_aware_training.json",
        "p3_gain_isolation.json",
        "p5a_qshared_seeds.json",
    )
    if s6_dir.is_dir() and all((s6_dir / fn).is_file() for fn in req_s6_files):
        import statistics as _st6
        s6_docs = {fn[:-5]: json.loads((s6_dir / fn).read_text(encoding="utf-8")) for fn in req_s6_files}
        if all(d.get("status") == "PASS" for d in s6_docs.values()):
            m54 = s6_docs["m54_gap_factorial"]
            jac6 = s6_docs["jacobian_null_and_common_cut"]
            ref6 = s6_docs["refinement_aware_training"]
            p3_6 = s6_docs["p3_gain_isolation"]
            p5a_6 = s6_docs["p5a_qshared_seeds"]

            # Summarize refinement_aware_training by (q_train, W, B) at q_eval={1,2,4,6}
            ref_summary = {}
            for q_tr in (1, 2):
                for w_ch in (4, 8):
                    for b_val in (None, 8):
                        sub_r = [r for r in ref6["runs"] if r["q_train"] == q_tr and r["W"] == w_ch and r["B"] == b_val]
                        assert len(sub_r) == 2 and {int(r["seed"]) for r in sub_r} == {0, 1}, (
                            f"Expected 2 seeds {{0,1}} for (q_tr={q_tr}, W={w_ch}, B={b_val}), got {len(sub_r)}"
                        )
                        b_str = "Bnone" if b_val is None else f"B{b_val}"
                        gkey = f"qtr{q_tr}_W{w_ch}_{b_str}"
                        by_qe = {}
                        for qe in (1, 2, 4, 6):
                            qrows = [[q for q in r["q_levels"] if q["q_eval"] == qe][0] for r in sub_r]
                            by_qe[str(qe)] = {
                                "n_seeds": len(qrows),
                                "mean_eps_m_opt": float(_st6.mean(q["eps_m_opt_mean"] for q in qrows)),
                                "mean_eps_m_train": float(_st6.mean(q["eps_m_train_mean"] for q in qrows)),
                                "mean_eta_fov": float(_st6.mean(q["eta_fov_mean"] for q in qrows)),
                                "mean_rel_op_diff_per_wl": float(_st6.mean(q["rel_op_diff_per_wl_gain"] for q in qrows)),
                                "mean_rel_op_diff_pct": float(100.0 * _st6.mean(q["rel_op_diff_global_gain"] for q in qrows)),
                            }
                        ref_summary[gkey] = by_qe

            ref_q6_ratios = {}
            common_q2_to_q6 = {}
            for w_ch in (4, 8):
                for b_val in (None, 8):
                    b_str = "Bnone" if b_val is None else f"B{b_val}"
                    q1_q6 = ref_summary[f"qtr1_W{w_ch}_{b_str}"]["6"]
                    q2_q6 = ref_summary[f"qtr2_W{w_ch}_{b_str}"]["6"]
                    q1_drift = ref_summary[f"qtr1_W{w_ch}_{b_str}"]["1"]["mean_rel_op_diff_per_wl"]
                    q1_drift_2to6 = ref_summary[f"qtr1_W{w_ch}_{b_str}"]["2"]["mean_rel_op_diff_per_wl"]
                    q2_drift = ref_summary[f"qtr2_W{w_ch}_{b_str}"]["2"]["mean_rel_op_diff_per_wl"]
                    ref_q6_ratios[f"W{w_ch}_{b_str}"] = {
                        "target_mse_q6_opt_reduction": q1_q6["mean_eps_m_opt"] / q2_q6["mean_eps_m_opt"],
                        "target_mse_q6_frozen_reduction": q1_q6["mean_eps_m_train"] / q2_q6["mean_eps_m_train"],
                        "op_drift_per_wl_q1_to_q6": q1_drift,
                        "op_drift_per_wl_q2_to_q6": q2_drift,
                        "op_drift_per_wl_reduction": q1_drift / q2_drift,
                        "common_interval_q2_to_q6_qtr1": q1_drift_2to6,
                        "common_interval_q2_to_q6_qtr2": q2_drift,
                        "eta_fov_q6_q1": q1_q6["mean_eta_fov"],
                        "eta_fov_q6_q2": q2_q6["mean_eta_fov"],
                        "eta_fov_q6_decrease": q1_q6["mean_eta_fov"] / q2_q6["mean_eta_fov"],
                    }
                    common_q2_to_q6[f"W{w_ch}_{b_str}"] = {
                        "W": w_ch,
                        "B": "Continuous" if b_val is None else "8-bit",
                        "n_seeds_each": 2,
                        "mse_q6_qtr1": q1_q6["mean_eps_m_opt"],
                        "mse_q6_qtr2": q2_q6["mean_eps_m_opt"],
                        "drift_2to6_qtr1": q1_drift_2to6,
                        "drift_2to6_qtr2": q2_drift,
                        "drift_native_q1_to_q6": q1_drift,
                    }

            # Summarize Step-6 P3 gain isolation
            p3_6_summary = {}
            for nd_k in (24, 25, 26, 28, 35):
                rs = sorted([r for r in p3_6["runs"] if r["N_data"] == nd_k], key=lambda x: x["seed"])
                vals = [float(r["eps_c128_mean"]) for r in rs]
                p3_6_summary[str(nd_k)] = {
                    "n_seeds": len(vals),
                    "mean_eps": float(_st6.mean(vals)),
                    "median_eps": float(_st6.median(vals)),
                    "min_eps": float(min(vals)),
                    "max_eps": float(max(vals)),
                    "seeds_eps": vals,
                }

            stats["step6_remediation"] = {
                "status": "PASS",
                "trained_run_counts": {
                    "m54_gap_factorial": len(m54["cells"]),
                    "jacobian_trajectories": len(jac6["trajectories_e0_to_e50"]),
                    "refinement_aware_training": len(ref6["runs"]),
                    "p3_gain_isolation": len(p3_6["runs"]),
                    "p5a_qshared_seeds": len(p5a_6["runs"]),
                    "total_trained": (
                        len(m54["cells"])
                        + len(jac6["trajectories_e0_to_e50"])
                        + len(ref6["runs"])
                        + len(p3_6["runs"])
                        + len(p5a_6["runs"])
                    ),
                },
                "m54_gap_factorial": m54,
                "jacobian_null_and_common_cut": jac6,
                "refinement_aware_training": {
                    "summary": ref_summary,
                    "q6_ratios": ref_q6_ratios,
                    "common_interval_q2_to_q6": common_q2_to_q6,
                    "runs": ref6["runs"],
                },
                "p3_gain_isolation": {"summary": p3_6_summary, "runs": p3_6["runs"]},
                "p5a_qshared_seeds": p5a_6,
            }

    # Step-7 Deconfounding & Mechanism Suite aggregation
    s7_dir = OS_DIR / "results_step7"
    req_s7_files = (
        "p3_matched_arithmetic.json",
        "m54_gap_seeds_and_split.json",
        "same_solver_boundary_2x2.json",
        "prospective_image_sizing.json",
        "narrowband_residual_projection.json",
    )
    if s7_dir.is_dir() and all((s7_dir / fn).is_file() for fn in req_s7_files):
        import statistics as _st7
        s7_docs = {fn[:-5]: json.loads((s7_dir / fn).read_text(encoding="utf-8")) for fn in req_s7_files}
        if all(d.get("status") == "PASS" for d in s7_docs.values()):
            p3_7 = s7_docs["p3_matched_arithmetic"]
            m54_7 = s7_docs["m54_gap_seeds_and_split"]
            bnd_7 = s7_docs["same_solver_boundary_2x2"]
            prosp_7 = s7_docs["prospective_image_sizing"]
            nb_7 = s7_docs["narrowband_residual_projection"]

            # Enforce unique condition/seed keys in Step-7 results
            p3_keys = {(r["mode"], int(r["N_data"]), int(r["seed"])) for r in p3_7["runs"]}
            expected_p3 = {(m, nd, s) for m in ("per_sample_gain_c128", "shared_output_gain_only_c128") for nd in (24, 25, 26, 28, 35) for s in (0, 1, 2)}
            assert p3_keys == expected_p3 and len(p3_7["runs"]) == 30, f"Step-7 P3 key mismatch: {len(p3_keys)} unique / {len(p3_7['runs'])}"
            m54_keys = {c["cell_id"] for c in m54_7["cells"]}
            assert len(m54_keys) == 6 and len(m54_7["cells"]) == 6, f"Step-7 M54 key mismatch: {m54_keys}"
            bnd_keys = {(c["prop_mode"], float(c["aperture_outside"])) for c in bnd_7["cells"]}
            assert bnd_keys == {("rs_exact", 0.0), ("rs_exact", 1.0), ("asm", 0.0), ("asm", 1.0)} and len(bnd_7["cells"]) == 4
            assert {r["run_id"] for r in prosp_7["prospective_new_runs"]} == {"s7_prosp_mnist_spatial_M60_W15_B8", "s7_prosp_fmnist_spatial_M60_W15_B8"}
            assert {r["bw_label"] for r in nb_7["runs"]} == {"broadband", "narrowband"}

            p3_7_summary = {}
            for mode_k in ("per_sample_gain_c128", "shared_output_gain_only_c128"):
                by_n = {}
                for nd_k in (24, 25, 26, 28, 35):
                    rs = sorted([r for r in p3_7["runs"] if r["mode"] == mode_k and r["N_data"] == nd_k], key=lambda x: x["seed"])
                    vals = [float(r["eps_c128_mean"]) for r in rs]
                    by_n[str(nd_k)] = {
                        "n_seeds": len(vals),
                        "mean_eps": float(_st7.mean(vals)),
                        "median_eps": float(_st7.median(vals)),
                        "min_eps": float(min(vals)),
                        "max_eps": float(max(vals)),
                        "seeds_eps": vals,
                        "max_clamp30_frac": max(float(r["clamp_telemetry"]["den_clamped_1e30_frac"]) for r in rs),
                    }
                p3_7_summary[mode_k] = by_n
            p3_7_ratios = {}
            for nd_k in (24, 25, 26, 28, 35):
                ps_seeds = p3_7_summary["per_sample_gain_c128"][str(nd_k)]["seeds_eps"]
                sh_seeds = p3_7_summary["shared_output_gain_only_c128"][str(nd_k)]["seeds_eps"]
                paired = [p / s for p, s in zip(ps_seeds, sh_seeds)]
                p3_7_ratios[str(nd_k)] = {
                    "ratio_of_group_medians": p3_7_summary["per_sample_gain_c128"][str(nd_k)]["median_eps"] / p3_7_summary["shared_output_gain_only_c128"][str(nd_k)]["median_eps"],
                    "ratio_of_group_means": p3_7_summary["per_sample_gain_c128"][str(nd_k)]["mean_eps"] / p3_7_summary["shared_output_gain_only_c128"][str(nd_k)]["mean_eps"],
                    "paired_seed_ratios": paired,
                    "median_of_paired_ratios": float(_st7.median(paired)),
                    "min_paired_ratio": float(min(paired)),
                    "max_paired_ratio": float(max(paired)),
                    "median_ratio_per_sample_over_shared": p3_7_summary["per_sample_gain_c128"][str(nd_k)]["median_eps"] / p3_7_summary["shared_output_gain_only_c128"][str(nd_k)]["median_eps"],
                    "mean_ratio_per_sample_over_shared": p3_7_summary["per_sample_gain_c128"][str(nd_k)]["mean_eps"] / p3_7_summary["shared_output_gain_only_c128"][str(nd_k)]["mean_eps"],
                }

            m54_6_cells = {c["cell_id"]: c for c in stats.get("step6_remediation", {}).get("m54_gap_factorial", {}).get("cells", [])}
            c1_vals = [float(m54_6_cells["c1_75_30375"]["eps_c128_mean"])] if "c1_75_30375" in m54_6_cells else []
            c1_vals += [float(c["eps_c128_mean"]) for c in m54_7["cells"] if c.get("base_cell") == "c1_75_30375"]
            c3_vals = [float(m54_6_cells["c3_405_30375"]["eps_c128_mean"])] if "c3_405_30375" in m54_6_cells else []
            c3_vals += [float(c["eps_c128_mean"]) for c in m54_7["cells"] if c.get("base_cell") == "c3_405_30375"]

            prosp_new = prosp_7["prospective_new_runs"]
            base18 = stats.get("step5_remediation", {}).get("p5_covariance_transfer", {}).get("three_baseline_comparison_18", {})
            eig_summary = {}
            for ds, cs in prosp_7.get("calibration_stats", {}).items():
                cal_e = np.asarray(cs["cal_eigenvalues"], dtype=np.float64)
                ev_e = np.asarray(cs["eval_eigenvalues"], dtype=np.float64)
                rel_e = np.abs(cal_e - ev_e) / ev_e
                idx_max = int(np.argmax(rel_e))
                eig_summary[ds] = {
                    "n_calibration": int(cs["n_calibration"]),
                    "n_evaluation": int(cs["n_evaluation"]),
                    "top5_max_rel_diff_pct": float(100.0 * np.max(rel_e[:5])),
                    "top10_max_rel_diff_pct": float(100.0 * np.max(rel_e[:10])),
                    "max_rel_diff_pct": float(100.0 * rel_e[idx_max]),
                    "max_rel_diff_rank": idx_max + 1,
                    "max_rel_diff_eval_trace_share_pct": float(100.0 * ev_e[idx_max] / np.sum(ev_e)),
                    "max_abs_diff_over_eval_eig1_pct": float(100.0 * np.max(np.abs(cal_e - ev_e) / np.max(ev_e))),
                }
            def _score_tail_cohort(rows_in: list[dict[str, Any]]) -> dict[str, int]:
                wins = ties = losses = obs_gt_d25 = diff_rows = diff_obs_gt_d25 = 0
                for r in rows_in:
                    e_tail = abs(math.log10(float(r["obs_over_tail_aware"])))
                    e_full = abs(math.log10(float(r["obs_over_full_d25"])))
                    gt_d25 = float(r["eps_obs"]) > float(r["pred_full_d25"])
                    if gt_d25:
                        obs_gt_d25 += 1
                    if abs(float(r["pred_tail_aware"]) - float(r["pred_full_d25"])) > 1e-12 * max(1.0, abs(float(r["pred_full_d25"]))):
                        diff_rows += 1
                        if gt_d25:
                            diff_obs_gt_d25 += 1
                    if abs(e_tail - e_full) < 1e-9:
                        ties += 1
                    elif e_tail < e_full:
                        wins += 1
                    else:
                        losses += 1
                assert wins + ties + losses == len(rows_in)
                return {
                    "n_runs": len(rows_in),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "n_obs_gt_full_d25": obs_gt_d25,
                    "n_diff_rows": diff_rows,
                    "n_diff_obs_gt_full_d25": diff_obs_gt_d25,
                }

            all_18_rows = base18.get("rows", [])
            all_20_rows = [
                *all_18_rows,
                *[{**r, "phi_spec_raw": float(r["Phi_spec_raw"])} for r in prosp_new],
            ]
            uncrowded_20_rows = [r for r in all_20_rows if float(r["phi_spec_raw"]) >= 5.0]
            stats["step7_remediation"] = {
                "status": "PASS",
                "trained_run_counts": {
                    "p3_matched_arithmetic": len(p3_7["runs"]),
                    "m54_gap_seeds_and_split": len(m54_7["cells"]),
                    "same_solver_boundary_2x2": len(bnd_7["cells"]),
                    "prospective_image_sizing": len(prosp_new),
                    "narrowband_residual_projection": len(nb_7["runs"]),
                    "total_trained": (
                        len(p3_7["runs"])
                        + len(m54_7["cells"])
                        + len(bnd_7["cells"])
                        + len(prosp_new)
                        + len(nb_7["runs"])
                    ),
                },
                "p3_matched_arithmetic": {"summary": p3_7_summary, "ratios": p3_7_ratios, "runs": p3_7["runs"]},
                "m54_gap_seeds_and_split": {
                    **m54_7,
                    "c1_3seed_mean_eps": float(_st7.mean(c1_vals)) if c1_vals else None,
                    "c3_3seed_mean_eps": float(_st7.mean(c3_vals)) if c3_vals else None,
                },
                "same_solver_boundary_2x2": bnd_7,
                "prospective_image_sizing": {
                    **prosp_7,
                    "eigenvalue_diff_summary": eig_summary,
                    "prospective_20_summary": {
                        "n_archived": len(all_18_rows),
                        "n_prospective_new": len(prosp_new),
                        "n_total": len(all_20_rows),
                        "archived_18_tail_vs_d25": _score_tail_cohort(all_18_rows),
                        "combined_20_tail_vs_d25": _score_tail_cohort(all_20_rows),
                        "uncrowded_6_tail_vs_d25": _score_tail_cohort(uncrowded_20_rows),
                    },
                },
                "narrowband_residual_projection": nb_7,
            }

    # Step-8 Mechanism & Cross-Verification Suite aggregation
    s8_dir = OS_DIR / "results_step8"
    req_s8_files = (
        "calibrated_jacobian_narrowband.json",
        "frozen_boundary_cross_eval.json",
        "q8_quadrature_extension.json",
    )
    if s8_dir.is_dir() and all((s8_dir / fn).is_file() for fn in req_s8_files):
        s8_docs = {fn[:-5]: json.loads((s8_dir / fn).read_text(encoding="utf-8")) for fn in req_s8_files}
        if all(d.get("status") == "PASS" for d in s8_docs.values()):
            jac8 = s8_docs["calibrated_jacobian_narrowband"]
            bnd8 = s8_docs["frozen_boundary_cross_eval"]
            q8_doc = s8_docs["q8_quadrature_extension"]
            n_jac_tr = int(jac8.get("n_trained_runs", 4))
            n_bnd_tr = int(bnd8.get("n_trained_runs", 4))
            n_q8_tr = int(q8_doc.get("n_trained_runs", 0))

            # 8A summary: raw (PJ) vs calibrated P(mJ) conditioning, grad FD subset vs all-12, E=50 cumulative curves
            cond_pairs = []
            grad_fd_all = []
            grad_fd_nb_e50 = []
            cum_curves = {}
            max_obj_rel_all = 0.0
            for snap in jac8["snapshots"]:
                bw_l = snap["bw_label"]
                sd = int(snap["seed"])
                ep = int(snap["epoch"])
                k_raw = float(snap["raw_proj"]["cond_nontriv"])
                k_cal = float(snap["cal_proj"]["cond_nontriv"])
                if ep in (0, 50):
                    cond_pairs.append({
                        "bw_label": bw_l,
                        "seed": sd,
                        "epoch": ep,
                        "mean_abs_m_w": float(snap["gain_m_abs_mean"]),
                        "cond_raw_PJ": k_raw,
                        "cond_cal_PmJ": k_cal,
                        "after_over_before": k_cal / max(k_raw, 1e-30),
                    })
                fdv = snap["fd_verification"]
                max_obj_rel_all = max(max_obj_rel_all, float(fdv["max_objective_rel_err"]))
                for d_chk in fdv["directions"]:
                    if "grad" in str(d_chk["direction"]):
                        val = float(d_chk["fd_dL_rel_err"])
                        grad_fd_all.append(val)
                        if bw_l == "narrowband" and ep == 50:
                            grad_fd_nb_e50.append({"seed": sd, "fd_dL_rel_err": val})
                if ep == 50:
                    cp = snap["cal_proj"]
                    bk = cp["buckets_self_cut"]
                    s_min_ratio = 1.0 / max(k_cal, 1e-30)
                    pts = []
                    for thr in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                        if thr == 1e-4:
                            ef = float(bk["lt_1e4"]["energy_frac"])
                            ir = float(bk["lt_1e4"]["isotropic_ref"])
                        elif thr == 1e-3:
                            ef = float(bk["lt_1e3"]["energy_frac"])
                            ir = float(bk["lt_1e3"]["isotropic_ref"])
                        elif thr == 1e-2:
                            ef = float(bk["lt_1e2"]["energy_frac"])
                            ir = float(bk["lt_1e2"]["isotropic_ref"])
                        elif thr == 1e-1:
                            ef = float(bk["lt_1e1"]["energy_frac"])
                            ir = float(bk["lt_1e1"]["isotropic_ref"])
                        else:
                            ef = 1.0
                            ir = 1.0
                        pts.append({
                            "rel_sigma_threshold": thr,
                            "cum_residual_energy_frac": ef,
                            "isotropic_ref_frac": ir,
                        })
                    cum_curves[f"{bw_l}_s{sd}"] = {
                        "bw_label": bw_l,
                        "seed": sd,
                        "sigma_max": float(cp["sigma_max"]),
                        "sigma_7488": float(cp["sigma_7488"]),
                        "cond_cal_PmJ": k_cal,
                        "min_sigma_over_smax": s_min_ratio,
                        "points": pts,
                    }

            # 8B summary: exact zero-output target MSE + native 2M/4M/6M behavior
            import sys as _sys8
            _s8_exp = str(s8_dir.parent / "step8_experiments")
            if _s8_exp not in _sys8.path:
                _sys8.path.insert(0, _s8_exp)
            import step8_common as _s8c
            _T16 = _s8c.build_target_matrices(16, 25, 25, target_seed=0)
            zero_out_mse = float((_T16.abs() ** 2).mean().item())
            native_rows = []
            transp_4m6m = []
            asm_ao0_summary = {}
            for mk in bnd8["masks"]:
                pm = mk["trained_prop_mode"]
                ao = float(mk["trained_aperture_outside"])
                cmap = {
                    int(ce["pad_factor"]): float(ce["eps_c128_mean"])
                    for ce in mk["cross_evaluations"]
                    if ce["prop_mode"] == pm and abs(float(ce["aperture_outside"]) - ao) < 1e-12
                }
                row_b = {
                    "run_id": mk["run_id"],
                    "prop_mode": pm,
                    "aperture_outside": ao,
                    "mse_2M": cmap[2],
                    "mse_4M": cmap[4],
                    "mse_6M": cmap[6],
                }
                if abs(ao - 1.0) < 1e-12:
                    transp_4m6m.extend([cmap[4], cmap[6]])
                if pm == "asm" and abs(ao) < 1e-12:
                    bd = mk["box_expansion_diffs"]
                    asm_ao0_summary = {
                        "mse_2M": cmap[2],
                        "mse_4M": cmap[4],
                        "mse_6M": cmap[6],
                        "mse_4M_over_2M_ratio": cmap[4] / cmap[2],
                        "op_drift_2M_to_4M_per_wl": float(bd["asm_ao0_2M_to_4M"]["rel_op_diff_per_wl_gain"]),
                        "op_drift_4M_to_6M_per_wl": float(bd["asm_ao0_4M_to_6M"]["rel_op_diff_per_wl_gain"]),
                    }
                native_rows.append(row_b)

            # 8C summary
            q8_cases = q8_doc["cases"]
            stats["step8_remediation"] = {
                "status": "PASS",
                "trained_run_counts": {
                    "calibrated_jacobian_narrowband": n_jac_tr,
                    "frozen_boundary_cross_eval": n_bnd_tr,
                    "q8_quadrature_extension": n_q8_tr,
                    "total_trained": n_jac_tr + n_bnd_tr + n_q8_tr,
                },
                "calibrated_jacobian_summary": {
                    "n_snapshots": len(jac8["snapshots"]),
                    "cond_raw_vs_cal_e0_e50": cond_pairs,
                    "grad_fd_dL_rel_err_all12_range": [min(grad_fd_all), max(grad_fd_all)],
                    "grad_fd_dL_rel_err_nb_e50": grad_fd_nb_e50,
                    "max_objective_rel_err_all48": max_obj_rel_all,
                    "e50_cumulative_residual_curves": cum_curves,
                },
                "frozen_boundary_summary": {
                    "n_masks": len(bnd8["masks"]),
                    "zero_output_ref_mse": zero_out_mse,
                    "native_box_rows": native_rows,
                    "native_transparent_4m6m_mse_range": [min(transp_4m6m), max(transp_4m6m)],
                    "asm_opaque_detail": asm_ao0_summary,
                },
                "q8_summary": {
                    "n_cases": len(q8_cases),
                    "q6_parity_abs_diffs": {c["tag"]: float(c["q6_step6_parity_abs_diff"]) for c in q8_cases},
                    "q6_to_q8_refit_mse_rel_rise_range": [
                        min(float(c["q6_to_q8_refit_mse_rel_rise"]) for c in q8_cases),
                        max(float(c["q6_to_q8_refit_mse_rel_rise"]) for c in q8_cases),
                    ],
                    "q6_to_q8_frozen_mse_rel_rise_range": [
                        min(float(c["q6_to_q8_frozen_mse_rel_rise"]) for c in q8_cases),
                        max(float(c["q6_to_q8_frozen_mse_rel_rise"]) for c in q8_cases),
                    ],
                    "q6_to_q8_op_drift_per_wl_range": [
                        min(float(c["q6_to_q8_op_drift_per_wl"]) for c in q8_cases),
                        max(float(c["q6_to_q8_op_drift_per_wl"]) for c in q8_cases),
                    ],
                },
                "calibrated_jacobian_narrowband": jac8,
                "frozen_boundary_cross_eval": bnd8,
                "q8_quadrature_extension": q8_doc,
            }
            ax_path = s8_dir / "axial_span_control.json"
            if ax_path.is_file():
                ax_doc = json.loads(ax_path.read_text(encoding="utf-8"))
                if ax_doc.get("status") == "PASS":
                    def _compact_ax(rows: list[dict]) -> list[dict]:
                        return [
                            {k: r[k] for k in (
                                "level", "n_mc", "eps_refit", "eps_frozen",
                                "ratio_frozen_over_refit", "ratio_ci95_bootstrap",
                                "B_eff_refit", "B_eff_frozen",
                            )}
                            for r in rows
                        ]
                    stats["step8_remediation"]["axial_span_control"] = {
                        "status": "PASS",
                        "control_type": ax_doc["control_type"],
                        "n_trained_runs": int(ax_doc.get("n_trained_runs", 0)),
                        "mask_source": ax_doc["mask_source"],
                        "h_eff_sha256": ax_doc["h_eff_sha256"],
                        "baseline": ax_doc["baseline"],
                        "independent_free_span": _compact_ax(ax_doc["independent_free_span"]),
                        "independent_carrier_removed": _compact_ax(ax_doc["independent_carrier_removed"]),
                        "fixed_total_span": _compact_ax(ax_doc["fixed_total_span"]),
                    }
            q6dn_path = s8_dir / "q6_index_perturbation_control.json"
            if q6dn_path.is_file():
                q6dn_doc = json.loads(q6dn_path.read_text(encoding="utf-8"))
                if q6dn_doc.get("status") == "PASS":
                    stats["step8_remediation"]["q6_index_perturbation_control"] = {
                        "status": "PASS",
                        "n_trained_runs": int(q6dn_doc.get("n_trained_runs", 0)),
                        "dn_offset": float(q6dn_doc["dn_offset"]),
                        "device_name": q6dn_doc.get("device_name"),
                        "masks": q6dn_doc["masks"],
                    }
            det_path = s8_dir / "wavelength_detuning_control.json"
            if det_path.is_file():
                det_doc = json.loads(det_path.read_text(encoding="utf-8"))
                if det_doc.get("status") == "PASS":
                    stats["step8_remediation"]["wavelength_detuning_control"] = {
                        "status": "PASS",
                        "n_trained_runs": int(det_doc.get("n_trained_runs", 0)),
                        "detunings_nm": list(det_doc.get("detunings_nm", [])),
                        "masks": det_doc["masks"],
                    }
            p3g_path = s8_dir / "p3_same_gpu_n28.json"
            if p3g_path.is_file():
                p3g_doc = json.loads(p3g_path.read_text(encoding="utf-8"))
                if p3g_doc.get("status") == "PASS":
                    n_p3g = int(p3g_doc.get("n_runs", len(p3g_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["p3_same_gpu_n28"] = n_p3g
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_p3g
                    stats["step8_remediation"]["p3_same_gpu_n28"] = p3g_doc
            q8w8_path = s8_dir / "q8_quadrature_extension_w8.json"
            if q8w8_path.is_file():
                q8w8_doc = json.loads(q8w8_path.read_text(encoding="utf-8"))
                if q8w8_doc.get("status") == "PASS":
                    w8_cases = q8w8_doc.get("cases", [])
                    n_q8w8 = int(q8w8_doc.get("n_trained_runs", 0))
                    stats["step8_remediation"]["trained_run_counts"]["q8_quadrature_extension_w8"] = n_q8w8
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_q8w8
                    stats["step8_remediation"]["q8_summary_w8"] = {
                        "n_cases": len(w8_cases),
                        "q6_parity_abs_diffs": {c["tag"]: float(c["q6_step6_parity_abs_diff"]) for c in w8_cases},
                        "q6_to_q8_refit_mse_rel_rise_range": [
                            min(float(c["q6_to_q8_refit_mse_rel_rise"]) for c in w8_cases),
                            max(float(c["q6_to_q8_refit_mse_rel_rise"]) for c in w8_cases),
                        ],
                        "q6_to_q8_frozen_mse_rel_rise_range": [
                            min(float(c["q6_to_q8_frozen_mse_rel_rise"]) for c in w8_cases),
                            max(float(c["q6_to_q8_frozen_mse_rel_rise"]) for c in w8_cases),
                        ],
                        "q6_to_q8_op_drift_per_wl_range": [
                            min(float(c["q6_to_q8_op_drift_per_wl"]) for c in w8_cases),
                            max(float(c["q6_to_q8_op_drift_per_wl"]) for c in w8_cases),
                        ],
                    }
                    stats["step8_remediation"]["q8_quadrature_extension_w8"] = q8w8_doc
            imgbw_path = s8_dir / "image_bw_fixed_gain_control.json"
            if imgbw_path.is_file():
                imgbw_doc = json.loads(imgbw_path.read_text(encoding="utf-8"))
                if imgbw_doc.get("status") == "PASS":
                    n_imgbw = int(imgbw_doc.get("n_runs", len(imgbw_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_fixed_gain_control"] = n_imgbw
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_imgbw
                    stats["step8_remediation"]["image_bw_fixed_gain_control"] = imgbw_doc
                    ood_groups: dict[str, list[float]] = {}
                    for r8d in imgbw_doc.get("runs", []):
                        ck = f"{r8d['input_dist']}__bw{r8d['band_width']}"
                        ood_groups.setdefault(ck, []).append(float(r8d["eps_full_ood_per_entry"]))
                    stats["step8_remediation"]["image_bw_fixed_gain_control_full_ood_means"] = {
                        ck: float(sum(vs) / len(vs)) for ck, vs in sorted(ood_groups.items())
                    }
                    # Secondary locked-forecast scorecard across Step-8D 24 runs (kept separate from historical 20 runs)
                    lock8d_path = s8_dir / "image_bw_fixed_gain_lock.json"
                    if lock8d_path.is_file():
                        lock8d_doc = json.loads(lock8d_path.read_text(encoding="utf-8"))
                        fc8d = lock8d_doc.get("forecasts_by_encoding", {})
                        sc8d_all = {"wins": 0, "ties": 0, "losses": 0, "n_runs": 0, "rows": []}
                        sc8d_unc = {"wins": 0, "ties": 0, "losses": 0, "n_runs": 0}
                        for r8d in imgbw_doc.get("runs", []):
                            enc = r8d["input_dist"]
                            fc = fc8d[enc]
                            pf = float(fc["pred_full_d25"])
                            pt = float(fc["pred_tail_aware"])
                            obs = float(r8d["eps_test_refit_per_entry"])
                            ef = abs(math.log10(obs / pf))
                            et = abs(math.log10(obs / pt))
                            if abs(et - ef) < 1e-12:
                                out_k = "tie"
                                sc8d_all["ties"] += 1
                            elif et < ef:
                                out_k = "tail_wins"
                                sc8d_all["wins"] += 1
                            else:
                                out_k = "full_d25_wins"
                                sc8d_all["losses"] += 1
                            sc8d_all["n_runs"] += 1
                            in_dom = float(r8d["band_width"]) >= 0.175
                            if in_dom:
                                sc8d_unc["n_runs"] += 1
                                if out_k == "tie":
                                    sc8d_unc["ties"] += 1
                                elif out_k == "tail_wins":
                                    sc8d_unc["wins"] += 1
                                else:
                                    sc8d_unc["losses"] += 1
                            sc8d_all["rows"].append({
                                "run_id": r8d["run_id"],
                                "input_dist": enc,
                                "band_width": float(r8d["band_width"]),
                                "phi_spec_raw": float(r8d["phi_spec_raw"]),
                                "seed": int(r8d["seed"]),
                                "in_uncrowded_domain": bool(in_dom),
                                "eps_test_refit": obs,
                                "pred_full_d25": pf,
                                "pred_tail_aware": pt,
                                "abs_log_err_full_d25": ef,
                                "abs_log_err_tail_aware": et,
                                "abs_dex_diff": abs(ef - et),
                                "tail_vs_full_d25": out_k,
                            })
                        stats["step8_remediation"]["image_bw_fixed_gain_scorecard_secondary"] = {
                            "note": (
                                "Secondary review calculation on the 24 Step-8D runs under the absolute-log-error rule; "
                                "kept separate from historical 20-run scorecard (0 wins, 10 ties, 10 losses). "
                                "BW in {0.05, 0.10} (Phi_raw in {1.60, 3.20}) fall outside the uncrowded fit domain; "
                                "all 12 FMNIST PCA runs tie by construction (d*=25)."
                            ),
                            "all_24_runs": {k: v for k, v in sc8d_all.items() if k != "rows"},
                            "uncrowded_12_runs": sc8d_unc,
                            "rows": sc8d_all["rows"],
                        }

            s8e_path = s8_dir / "image_bw_replayable_extension.json"
            if s8e_path.is_file():
                s8e_doc = json.loads(s8e_path.read_text(encoding="utf-8"))
                if s8e_doc.get("status") == "PASS":
                    n_s8e = int(s8e_doc.get("n_runs", len(s8e_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_replayable_extension"] = n_s8e
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_s8e
                    stats["step8_remediation"]["image_bw_replayable_extension"] = s8e_doc
                    if (s8_dir / "archived_image_optics" / "image_second_moments.npz").is_file() and not (
                        (s8_dir / "image_bw_step8f_controls.json").is_file()
                        or (s8_dir / "image_bw_step8g_identifiability.json").is_file()
                        or (s8_dir / "image_bw_step8h_2d_scaling.json").is_file()
                        or (s8_dir / "image_bw_step8i_generalization.json").is_file()
                    ):
                        from verification.replay_step8e_image_optics import verify_replay
                        stats["step8_remediation"]["step8e_cpu_replay_parity"] = verify_replay(
                            s8_dir.parents[1],
                            dataset_cache_dir=args.dataset_cache_dir,
                            require_raw_data=args.require_raw_data,
                        )

            s8f_path = s8_dir / "image_bw_step8f_controls.json"
            s8g_path = s8_dir / "image_bw_step8g_identifiability.json"
            s8h_path = s8_dir / "image_bw_step8h_2d_scaling.json"
            s8i_path = s8_dir / "image_bw_step8i_generalization.json"
            has_s8f = False
            has_s8g = False
            has_s8h = False
            has_s8i = False
            if s8f_path.is_file():
                s8f_doc = json.loads(s8f_path.read_text(encoding="utf-8"))
                if s8f_doc.get("status") == "PASS":
                    has_s8f = True
                    n_s8f = int(s8f_doc.get("n_runs", len(s8f_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_step8f_controls"] = n_s8f
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_s8f
                    stats["step8_remediation"]["image_bw_step8f_controls"] = s8f_doc

                    # Aggregate 8-width same-GPU M60_W15 MNIST curve & unified cross-geometry comparisons (#2, #3, #4)
                    l8f_doc = json.loads((s8_dir / "image_bw_step8f_controls_lock.json").read_text(encoding="utf-8"))
                    s8f_runs = s8f_doc.get("runs", [])
                    m60_f4 = [r for r in s8f_runs if r["cohort"] == "F4_dense_crossover_M60_W15"]
                    s8e_e3 = [r for r in stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", []) if r["cohort"] == "E3_mnist_spatial_M60_W15_transition"]
                    s8d_mn = [r for r in stats["step8_remediation"].get("image_bw_fixed_gain_control", {}).get("runs", []) if r["input_dist"] == "mnist_spatial"]
                    dense8 = {}
                    for r in s8d_mn + s8e_e3 + m60_f4:
                        bw_k = round(float(r["band_width"]), 6)
                        dense8.setdefault(bw_k, []).append(float(r["eps_test_refit_per_entry"]))
                    dense_curve = [
                        {
                            "band_width": bw_k,
                            "phi_spec_raw": bw_k * 8.0 * 60.0 / 15.0,
                            "bw_over_m": bw_k / 60.0,
                            "adjacent_bw_spacing": bw_k / 14.0,
                            "n_seeds": len(vals),
                            "mean_mse": sum(vals) / len(vals),
                            "min_mse": min(vals),
                            "max_mse": max(vals),
                        }
                        for bw_k, vals in sorted(dense8.items())
                    ]
                    stats["step8_remediation"]["mnist_M60_W15_dense_8width_curve"] = dense_curve
                    stats["step8_remediation"]["step8f_lock_forecasts"] = l8f_doc.get("forecasts_by_geometry", {})
                    stats["step8_remediation"]["step8f_predeclared_interpolations"] = l8f_doc.get("predeclared_geometry_interpolations", {})
                    stats["step8_remediation"]["step8f_tail_vs_d25_scorecard"] = s8f_doc.get("summary", {}).get("tail_vs_d25_scorecard", {})

                    # Primary uniform rule: linear-x vs log10(MSE) with constant endpoint clamping (#2)
                    ref_pts = sorted(
                        (
                            float(p["phi_spec_raw"]),
                            float(p["band_width"]) / 60.0,
                            float(p["band_width"]),
                            float(p["adjacent_bw_spacing"]),
                            float(p["obs_mean_mse"]),
                        )
                        for p in l8f_doc["reference_M60_W15_training_curve_prior"]
                    )
                    max_ref_adj = max(p[3] for p in ref_pts)

                    def _linx_interp(xs: list[float], ys: list[float], xq: float) -> float:
                        pairs = sorted(zip(xs, ys), key=lambda kv: kv[0])
                        xa = np.array([p[0] for p in pairs], dtype=np.float64)
                        ly = np.log10(np.array([p[1] for p in pairs], dtype=np.float64))
                        return float(10.0 ** float(np.interp(float(xq), xa, ly)))

                    def _logx_interp(xs: list[float], ys: list[float], xq: float) -> float:
                        pairs = sorted(zip(xs, ys), key=lambda kv: kv[0])
                        lx = [math.log10(p[0]) for p in pairs]
                        ly = [math.log10(p[1]) for p in pairs]
                        lq = math.log10(xq)
                        if lq <= lx[0]:
                            t = (lq - lx[0]) / (lx[1] - lx[0])
                            return 10.0 ** (ly[0] + t * (ly[1] - ly[0]))
                        if lq >= lx[-1]:
                            t = (lq - lx[-2]) / (lx[-1] - lx[-2])
                            return 10.0 ** (ly[-2] + t * (ly[-1] - ly[-2]))
                        for ii in range(len(lx) - 1):
                            if lx[ii] <= lq <= lx[ii + 1]:
                                t = (lq - lx[ii]) / (lx[ii + 1] - lx[ii])
                                return 10.0 ** (ly[ii] + t * (ly[ii + 1] - ly[ii]))
                        raise RuntimeError("logx_interp unreachable")

                    s8e_all = stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", [])

                    def _score_geom_runs(rs_geom: list[dict]) -> list[dict]:
                        by_bw = {}
                        for rr in rs_geom:
                            by_bw.setdefault(round(float(rr["band_width"]), 6), []).append(rr)
                        out_rows = []
                        for _bwk, rlist in sorted(by_bw.items()):
                            r0 = rlist[0]
                            ph = float(r0["phi_spec_raw"])
                            bw_v = float(r0["band_width"])
                            bwm_v = bw_v / float(r0["M_layer"])
                            adj_v = bw_v / (float(r0["W"]) - 1.0)
                            obs_m = sum(float(rr["eps_test_refit_per_entry"]) for rr in rlist) / len(rlist)
                            p_phi = _linx_interp([p[0] for p in ref_pts], [p[4] for p in ref_pts], ph)
                            p_bwm = _linx_interp([p[1] for p in ref_pts], [p[4] for p in ref_pts], bwm_v)
                            p_bw = _linx_interp([p[2] for p in ref_pts], [p[4] for p in ref_pts], bw_v)
                            p_adj = _linx_interp([p[3] for p in ref_pts], [p[4] for p in ref_pts], adj_v)
                            pl_phi = _logx_interp([p[0] for p in ref_pts], [p[4] for p in ref_pts], ph)
                            pl_bwm = _logx_interp([p[1] for p in ref_pts], [p[4] for p in ref_pts], bwm_v)
                            pl_bw = _logx_interp([p[2] for p in ref_pts], [p[4] for p in ref_pts], bw_v)
                            pl_adj = _logx_interp([p[3] for p in ref_pts], [p[4] for p in ref_pts], adj_v)
                            out_rows.append({
                                "cohort": r0["cohort"],
                                "phi_spec_raw": ph,
                                "band_width": bw_v,
                                "adj_clamped_above_ref": bool(adj_v > max_ref_adj + 1e-12),
                                "obs_mean": obs_m,
                                "pred_by_phi_raw": p_phi,
                                "pred_by_bw_over_m": p_bwm,
                                "pred_by_bw": p_bw,
                                "pred_by_adj_spacing": p_adj,
                                "log10_err_phi": math.log10(obs_m / p_phi),
                                "log10_err_bw_over_m": math.log10(obs_m / p_bwm),
                                "log10_err_bw": math.log10(obs_m / p_bw),
                                "log10_err_adj": math.log10(obs_m / p_adj),
                                "seed_log10_err_phi": {
                                    str(rr["seed"]): math.log10(float(rr["eps_test_refit_per_entry"]) / p_phi)
                                    for rr in sorted(rlist, key=lambda z: z["seed"])
                                },
                                "loglog_err_phi": math.log10(obs_m / pl_phi),
                                "loglog_err_bw_over_m": math.log10(obs_m / pl_bwm),
                                "loglog_err_bw": math.log10(obs_m / pl_bw),
                                "loglog_err_adj": math.log10(obs_m / pl_adj),
                            })
                        return out_rows

                    def _rms(vals: list[float]) -> float:
                        return math.sqrt(sum(v * v for v in vals) / len(vals))

                    def _blk(rlist: list[dict]) -> dict:
                        return {
                            "n_checkpoints": len(rlist),
                            "clamped_adj_queries": sum(1 for x in rlist if x["adj_clamped_above_ref"]),
                            "mean_signed_err_phi": sum(x["log10_err_phi"] for x in rlist) / len(rlist),
                            "rms_dex_phi_raw": _rms([x["log10_err_phi"] for x in rlist]),
                            "rms_dex_bw_over_m": _rms([x["log10_err_bw_over_m"] for x in rlist]),
                            "rms_dex_bw": _rms([x["log10_err_bw"] for x in rlist]),
                            "rms_dex_adj_spacing": _rms([x["log10_err_adj"] for x in rlist]),
                            "sensitivity_log_log_rms": {
                                "phi_raw": _rms([x["loglog_err_phi"] for x in rlist]),
                                "bw_over_m": _rms([x["loglog_err_bw_over_m"] for x in rlist]),
                                "bw": _rms([x["loglog_err_bw"] for x in rlist]),
                                "adj_spacing": _rms([x["loglog_err_adj"] for x in rlist]),
                            },
                            "rows": rlist,
                        }

                    e2_rows = _score_geom_runs([r for r in s8e_all if r["cohort"] == "E2_mnist_spatial_M48_W10"])
                    f2_rows = _score_geom_runs([r for r in s8f_runs if r["cohort"] == "F2_geom_K10_M48_W12"])
                    f3_rows = _score_geom_runs([r for r in s8f_runs if r["cohort"] == "F3_geom_K6_M60_W11"])
                    stats["step8_remediation"]["step8f_cross_geometry_summary"] = {
                        "primary_interpolation_rule": "linear-x vs log10(MSE) with constant endpoint clamping (E2+F2+F3 unified under 8F locked rule #2)",
                        "E2_locked_interp": _blk(e2_rows),
                        "F2_locked_interp": _blk(f2_rows),
                        "F3_locked_interp": _blk(f3_rows),
                        "F2_plus_F3_7pt": _blk(f2_rows + f3_rows),
                        "E2_F2_F3_10pt": _blk(e2_rows + f2_rows + f3_rows),
                    }

            if s8g_path.is_file():
                s8g_doc = json.loads(s8g_path.read_text(encoding="utf-8"))
                if s8g_doc.get("status") == "PASS":
                    has_s8g = True
                    n_s8g = int(s8g_doc.get("n_runs", len(s8g_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_step8g_identifiability"] = n_s8g
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_s8g
                    stats["step8_remediation"]["image_bw_step8g_identifiability"] = s8g_doc
                    # Reconstruct Step-8G summary independently from individual rows & lock (#21)
                    l8g_doc = json.loads((s8_dir / "image_bw_step8g_identifiability_lock.json").read_text(encoding="utf-8"))
                    from step8_experiments.step8_image_bw_step8g_identifiability import summarize_runs as summarize_8g
                    rec_8g = summarize_8g(s8g_doc["runs"], l8g_doc)
                    stored_8g = s8g_doc.get("summary", {})
                    for pool_k in ("G1_G2_G3_mnist_9pt", "G1_to_G4_all_11pt"):
                        for mk in ("rms_dex_phi_raw", "rms_dex_bw_over_m", "rms_dex_bw", "rms_dex_adj_spacing", "mean_signed_err_phi"):
                            assert abs(float(rec_8g["geometry_predictor_comparison"][pool_k][mk]) - float(stored_8g["geometry_predictor_comparison"][pool_k][mk])) <= 1e-12, (
                                f"Step-8G stored summary mismatch on {pool_k}.{mk}"
                            )
                    # Add exploratory (N/D / 1.536)^(-2.754727) scaling diagnostic on G1-G4 (#4) and G5 contrasts (#9)
                    alpha_frozen = float(stats["pillar1_physics_and_multiscale"]["fit_B8_spatial_regime"]["slope"]) * -1.0
                    nd_ref_g = (8 * 60 * 60) / float(2 * 625 * 15)
                    g_obs_m = {}
                    for rg in s8g_doc["runs"]:
                        g_obs_m.setdefault((rg["cohort"], round(float(rg["phi_spec_raw"]), 6)), []).append(float(rg["eps_test_refit_per_entry"]))
                    g_nd_m = {rg["cohort"]: float(rg["N_over_D_full"]) for rg in s8g_doc["runs"]}
                    e2d_mn, e2d_all = [], []
                    for coh_g, rows_g in l8g_doc["predeclared_geometry_interpolations"].items():
                        fac_g = (g_nd_m[coh_g] / nd_ref_g) ** (-alpha_frozen)
                        for prg in rows_g:
                            m_obs_g = sum(g_obs_m[(coh_g, round(float(prg["phi_spec_raw"]), 6))]) / 3.0
                            err_2d = math.log10(m_obs_g / (float(prg["pred_by_phi_raw"]) * fac_g))
                            e2d_all.append(err_2d)
                            if not coh_g.startswith("G4"):
                                e2d_mn.append(err_2d)
                    rec_8g["exploratory_nd_scaling_2d_phi"] = {
                        "alpha_N": alpha_frozen,
                        "N_over_D_ref": nd_ref_g,
                        "mnist_9pt_rms_dex": math.sqrt(sum(x * x for x in e2d_mn) / len(e2d_mn)),
                        "all_11pt_rms_dex": math.sqrt(sum(x * x for x in e2d_all) / len(e2d_all)),
                    }
                    g5a = rec_8g["g5_factorial_2x2"]
                    rec_8g["g5_contrasts"] = {
                        "floor_within_c64_per_seed_pct": {s: 100.0 * (g5a["c64_e30"]["mse_by_seed"][s] / g5a["c64_e10"]["mse_by_seed"][s] - 1.0) for s in ("301", "302", "303")},
                        "floor_within_c128_per_seed_pct": {s: 100.0 * (g5a["c128_e30"]["mse_by_seed"][s] / g5a["c128_e10"]["mse_by_seed"][s] - 1.0) for s in ("301", "302", "303")},
                        "prec_at_1e10_per_seed_pct": {s: 100.0 * (g5a["c128_e10"]["mse_by_seed"][s] / g5a["c64_e10"]["mse_by_seed"][s] - 1.0) for s in ("301", "302", "303")},
                    }
                    stats["step8_remediation"]["step8g_identifiability_summary"] = rec_8g

            if s8h_path.is_file():
                s8h_doc = json.loads(s8h_path.read_text(encoding="utf-8"))
                if s8h_doc.get("status") == "PASS":
                    has_s8h = True
                    n_s8h = int(s8h_doc.get("n_runs", len(s8h_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_step8h_2d_scaling"] = n_s8h
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_s8h
                    stats["step8_remediation"]["image_bw_step8h_2d_scaling"] = s8h_doc
                    l8h_doc = json.loads((s8_dir / "image_bw_step8h_2d_scaling_lock.json").read_text(encoding="utf-8"))
                    from step8_experiments.step8_image_bw_step8h_2d_scaling import summarize_runs as summarize_8h
                    rec_8h = summarize_8h(s8h_doc["runs"], l8h_doc)
                    stored_8h = s8h_doc.get("summary", {})
                    h_pool_rec = rec_8h["geometry_predictor_comparison"]["H1_H2_H3_heldout_9pt"]
                    h_pool_sto = stored_8h["geometry_predictor_comparison"]["H1_H2_H3_heldout_9pt"]
                    for mk, mv in h_pool_rec["rms_dex"].items():
                        assert abs(float(mv) - float(h_pool_sto["rms_dex"][mk])) <= 1e-12, f"Step-8H stored summary mismatch on {mk}"
                    for mk, mv in h_pool_rec["adv_2d_phi_over_others_dex"].items():
                        assert abs(float(mv) - float(h_pool_sto["adv_2d_phi_over_others_dex"][mk])) <= 1e-12, f"Step-8H adv mismatch on {mk}"
                    for coh_c in ("H0_ref_K8_M60_W15", "H1_lowND_K6_M60_W13", "H2_highND_K8_M60_W10", "H3_highND_K10_M48_W8"):
                        for mk, mv in rec_8h["geometry_predictor_comparison"][coh_c]["rms_dex"].items():
                            assert abs(float(mv) - float(stored_8h["geometry_predictor_comparison"][coh_c]["rms_dex"][mk])) <= 1e-12, (
                                f"Step-8H per-cohort RMS mismatch {coh_c}.{mk}"
                            )
                    assert abs(float(h_pool_rec["matched_ND_H2_vs_H3"]["rms_diff_dex"]) - float(h_pool_sto["matched_ND_H2_vs_H3"]["rms_diff_dex"])) <= 1e-12, (
                        "Step-8H matched_ND_H2_vs_H3 rms_diff_dex mismatch"
                    )
                    assert abs(float(h_pool_rec["ref_repeat_H0_rms_dex"]) - float(h_pool_sto["ref_repeat_H0_rms_dex"])) <= 1e-12, (
                        "Step-8H ref_repeat_H0_rms_dex mismatch"
                    )
                    assert h_pool_rec["bidirectional_sign_vs_H0"]["h1_all_positive"] == h_pool_sto["bidirectional_sign_vs_H0"]["h1_all_positive"]
                    assert h_pool_rec["bidirectional_sign_vs_H0"]["h23_all_negative"] == h_pool_sto["bidirectional_sign_vs_H0"]["h23_all_negative"]
                    for ck_b, cv_b in h_pool_rec["criteria_evaluation"].items():
                        assert bool(cv_b) == bool(h_pool_sto["criteria_evaluation"][ck_b]), f"Step-8H criteria_evaluation[{ck_b}] mismatch (#18)"
                        assert bool(cv_b), f"Step-8H criterion {ck_b} is False!"
                    stats["step8_remediation"]["step8h_2d_scaling_summary"] = rec_8h

            if s8i_path.is_file():
                s8i_doc = json.loads(s8i_path.read_text(encoding="utf-8"))
                if s8i_doc.get("status") == "PASS":
                    has_s8i = True
                    n_s8i = int(s8i_doc.get("n_runs", len(s8i_doc.get("runs", []))))
                    stats["step8_remediation"]["trained_run_counts"]["image_bw_step8i_generalization"] = n_s8i
                    stats["step8_remediation"]["trained_run_counts"]["total_trained"] += n_s8i
                    stats["step8_remediation"]["image_bw_step8i_generalization"] = s8i_doc
                    l8i_doc = json.loads((s8_dir / "image_bw_step8i_generalization_lock.json").read_text(encoding="utf-8"))
                    from step8_experiments.step8_image_bw_step8i_generalization import summarize_runs as summarize_8i
                    rec_8i = summarize_8i(s8i_doc["runs"], l8i_doc, res_dir=s8_dir, is_shard=False)
                    sto_8i = s8i_doc.get("summary", {})

                    def _assert_nested_close_8i(got_v, exp_v, tag_p: str, tol: float = 1e-12) -> None:
                        if isinstance(exp_v, bool) or exp_v is None or isinstance(exp_v, str):
                            assert got_v == exp_v, f"Step-8I {tag_p} mismatch: {got_v!r} != {exp_v!r}"
                        elif isinstance(exp_v, (int, float)):
                            gv = float(got_v)
                            ev = float(exp_v)
                            assert abs(gv - ev) <= max(tol, 1e-9 * abs(ev)), f"Step-8I {tag_p} mismatch: {gv} != {ev}"
                        elif isinstance(exp_v, dict):
                            assert isinstance(got_v, dict) and set(got_v.keys()) == set(exp_v.keys()), (
                                f"Step-8I {tag_p} keys mismatch: {sorted(got_v.keys()) if isinstance(got_v, dict) else type(got_v)} != {sorted(exp_v.keys())}"
                            )
                            for k_sub in exp_v:
                                _assert_nested_close_8i(got_v[k_sub], exp_v[k_sub], f"{tag_p}.{k_sub}", tol=tol)
                        elif isinstance(exp_v, list):
                            assert isinstance(got_v, list) and len(got_v) == len(exp_v), f"Step-8I {tag_p} len mismatch"
                            for i_sub, (gi, ei) in enumerate(zip(got_v, exp_v)):
                                _assert_nested_close_8i(gi, ei, f"{tag_p}[{i_sub}]", tol=tol)

                    _assert_nested_close_8i(
                        sto_8i.get("geometry_predictor_comparison"),
                        rec_8i["geometry_predictor_comparison"],
                        "geometry_predictor_comparison",
                    )
                    _assert_nested_close_8i(
                        sto_8i.get("kmnist_evaluation"),
                        rec_8i["kmnist_evaluation"],
                        "kmnist_evaluation",
                    )
                    _assert_nested_close_8i(
                        sto_8i.get("i4_floor_control"),
                        rec_8i["i4_floor_control"],
                        "i4_floor_control",
                    )
                    _assert_nested_close_8i(
                        sto_8i.get("cross_stage_diagnostics"),
                        rec_8i["cross_stage_diagnostics"],
                        "cross_stage_diagnostics",
                    )
                    _assert_nested_close_8i(
                        sto_8i.get("criteria_evaluation"),
                        rec_8i["criteria_evaluation"],
                        "criteria_evaluation",
                    )
                    _assert_nested_close_8i(
                        sto_8i.get("tail_vs_d25_scorecard"),
                        rec_8i["tail_vs_d25_scorecard"],
                        "tail_vs_d25_scorecard",
                    )
                    ce_8i = rec_8i["criteria_evaluation"]
                    assert (
                        ce_8i.get("evaluation_scope") == "COMPLETE_MERGED"
                        and ce_8i.get("H_I_offnode_2d_interp") is True
                        and ce_8i.get("H_I_kmnist_bw_sweep") is True
                        and ce_8i.get("H_I_diagnostics_recorded") is True
                        and ce_8i.get("quantitative_gates_passed") is True
                        and ce_8i.get("all_predeclared_gates_passed") is True
                    ), f"Step-8I predeclared criteria check failed: {ce_8i}"
                    stats["step8_remediation"]["step8i_generalization_summary"] = rec_8i

            # Common-rule (1e-6 dex) scorecard reconciliation across 8D-8I noting distinct prediction counts (#22)
            common_sc = {}
            for tag_c, runs_c, fc_getter in [
                (
                    "8D_24",
                    stats["step8_remediation"].get("image_bw_fixed_gain_control", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_fixed_gain_lock.json").read_text(encoding="utf-8"))["forecasts_by_encoding"][r["input_dist"]]),
                ),
                (
                    "8E_36",
                    stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_replayable_extension_lock.json").read_text(encoding="utf-8"))["forecasts_by_geometry_encoding"][f"M{r['M_layer']}_W{r['W']}"][r["input_dist"]]),
                ),
                (
                    "8F_39",
                    stats["step8_remediation"].get("image_bw_step8f_controls", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_step8f_controls_lock.json").read_text(encoding="utf-8"))["forecasts_by_geometry"][f"K{r['K']}_M{r['M_layer']}_W{r['W']}"]),
                ),
                (
                    "8G_45",
                    stats["step8_remediation"].get("image_bw_step8g_identifiability", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_step8g_identifiability_lock.json").read_text(encoding="utf-8"))["forecasts_by_cohort_geometry"][r["cohort"]]),
                ),
                (
                    "8H_60",
                    stats["step8_remediation"].get("image_bw_step8h_2d_scaling", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_step8h_2d_scaling_lock.json").read_text(encoding="utf-8"))["forecasts_by_cohort_geometry"][r["cohort"]]),
                ),
                (
                    "8I_48",
                    stats["step8_remediation"].get("image_bw_step8i_generalization", {}).get("runs", []),
                    lambda r: (json.loads((s8_dir / "image_bw_step8i_generalization_lock.json").read_text(encoding="utf-8"))["forecasts_by_cohort_geometry"][r["cohort"]]),
                ),
            ]:
                if not runs_c:
                    continue
                cw = ct_ = cl = ndist = 0
                for rc in runs_c:
                    fc_c = fc_getter(rc)
                    if int(fc_c["optimal_d_tail"]) != 25:
                        ndist += 1
                    obs_c = float(rc["eps_test_refit_per_entry"])
                    ef_c = abs(math.log10(obs_c / float(fc_c["pred_full_d25"])))
                    et_c = abs(math.log10(obs_c / float(fc_c["pred_tail_aware"])))
                    if abs(et_c - ef_c) <= 1e-6:
                        ct_ += 1
                    elif et_c < ef_c:
                        cw += 1
                    else:
                        cl += 1
                common_sc[tag_c] = {
                    "n_runs": len(runs_c),
                    "wins_1e6": cw,
                    "ties_1e6": ct_,
                    "losses_1e6": cl,
                    "n_distinct_tail_predictions": ndist,
                }
            stats["step8_remediation"]["tail_vs_d25_common_rule_summary"] = common_sc

            if (s8_dir / "archived_image_optics" / "image_second_moments.npz").is_file() and (has_s8f or has_s8g or has_s8h or has_s8i):
                from verification.replay_step8e_image_optics import verify_replay
                rep_out = verify_replay(
                    s8_dir.parents[1],
                    dataset_cache_dir=args.dataset_cache_dir,
                    require_step8f=has_s8f,
                    require_step8g=has_s8g,
                    require_step8h=has_s8h,
                    require_step8i=has_s8i,
                    require_raw_data=args.require_raw_data,
                )
                if args.require_raw_data:
                    assert rep_out["raw_data_checks"]["status"] == "EXECUTED"
                stats["step8_remediation"]["step8e_cpu_replay_parity"] = rep_out

            # Archived 75/120/180/228-operator gain magnitude summary (#10)
            gain_summary = {}
            g_all = []
            for gk_tag, rel_dir in (
                ("step8e", "archived_image_optics"),
                ("step8f", "archived_image_optics_step8f"),
                ("step8g", "archived_image_optics_step8g"),
                ("step8h", "archived_image_optics_step8h"),
                ("step8i", "archived_image_optics_step8i"),
            ):
                gdir = s8_dir / rel_dir
                if not gdir.is_dir():
                    continue
                entries = []
                for nf in sorted(gdir.glob("*.npz")):
                    with np.load(nf) as zd:
                        if "A_hat_c128" not in zd.files or "m_train_c128" not in zd.files:
                            continue
                        vals = np.abs(zd["m_train_c128"]).astype(np.float64)
                        lo_idx = int(np.argmin(vals))
                        hi_idx = int(np.argmax(vals))
                        entries.append((float(vals[lo_idx]), nf.name, lo_idx, float(vals[hi_idx]), nf.name, hi_idx))
                if entries:
                    mn = min(entries, key=lambda x: x[0])
                    mx = max(entries, key=lambda x: x[3])
                    gain_summary[gk_tag] = {
                        "n_operators": len(entries),
                        "min_abs_m_train": mn[0],
                        "min_run_channel": f"{mn[1]}[ch={mn[2]}]",
                        "max_abs_m_train": mx[3],
                        "max_run_channel": f"{mx[4]}[ch={mx[5]}]",
                    }
                    g_all.extend(entries)
            if g_all:
                mn = min(g_all, key=lambda x: x[0])
                mx = max(g_all, key=lambda x: x[3])
                gain_summary["combined_all_archived"] = {
                    "n_operators": len(g_all),
                    "min_abs_m_train": mn[0],
                    "min_run_channel": f"{mn[1]}[ch={mn[2]}]",
                    "max_abs_m_train": mx[3],
                    "max_run_channel": f"{mx[4]}[ch={mx[5]}]",
                }
                stats["step8_remediation"]["archived_image_gain_magnitude_summary"] = gain_summary

            # Centered vs. uncentered spatial test-field rescoring (#11/#19/#21/#29) — decoupled per-dataset cache checks
            import open_optical_runner as oor_mod
            c_dir = oor_mod._resolve_dataset_cache(args.dataset_cache_dir)
            has_mn_idx = (c_dir / "mnist_train_images.gz").is_file() and (c_dir / "mnist_test_images.gz").is_file()
            has_fm_idx = (c_dir / "fmnist_train_images.gz").is_file() and (c_dir / "fmnist_test_images.gz").is_file()
            has_km_idx = bool(has_s8i and (c_dir / "kmnist_train_images.gz").is_file() and (c_dir / "kmnist_test_images.gz").is_file())
            if args.require_raw_data:
                req_idx = ["mnist_train_images.gz", "mnist_test_images.gz", "fmnist_train_images.gz", "fmnist_test_images.gz"]
                if has_s8i:
                    req_idx.extend(["kmnist_train_images.gz", "kmnist_test_images.gz"])
                missing_idx = [fn for fn in req_idx if not (c_dir / fn).is_file()]
                assert not missing_idx, f"--require_raw_data enabled but missing IDX file(s) in {c_dir}: {missing_idx}"
            raw_te_arrays: dict[str, np.ndarray] = {}
            raw_tr_arrays: dict[str, np.ndarray] = {}
            cent_stats = {"dc_energy_fraction": {}, "rescoring_cells": {}}
            avail_cent_encs = (
                (["mnist_spatial"] if has_mn_idx else [])
                + (["fmnist_spatial"] if has_fm_idx else [])
                + (["kmnist_spatial"] if has_km_idx else [])
            )
            if avail_cent_encs:
                from verification.replay_step8e_image_optics import _eval_with_gain_np, _fit_channel_gains_np
                sig_cent_map = {}
                for enc_c in avail_cent_encs:
                    trc, tec, _meta = oor_mod.build_image_field_pools(enc_c, 5, cache_dir=c_dir)
                    tr_np = trc.detach().cpu().numpy().astype(np.complex128)
                    te_np = tec.detach().cpu().numpy().astype(np.complex128)
                    raw_tr_arrays[enc_c] = np.asarray(tr_np.real, dtype=np.float64)
                    raw_te_arrays[enc_c] = np.asarray(te_np.real, dtype=np.float64)
                    sig_raw = (te_np.T @ np.conj(te_np)) / float(te_np.shape[0])
                    te_demean = te_np - te_np.mean(axis=0, keepdims=True)
                    te_trmean = te_np - tr_np.mean(axis=0, keepdims=True)
                    sig_dm = (te_demean.T @ np.conj(te_demean)) / float(te_demean.shape[0])
                    sig_tm = (te_trmean.T @ np.conj(te_trmean)) / float(te_trmean.shape[0])
                    tr_raw = float(np.real(np.trace(sig_raw)))
                    tr_dm = float(np.real(np.trace(sig_dm)))
                    tr_tm = float(np.real(np.trace(sig_tm)))
                    cent_stats["dc_energy_fraction"][enc_c] = {
                        "trace_raw": tr_raw,
                        "trace_centered": tr_dm,
                        "trace_train_mean_centered": tr_tm,
                        "mean_field_energy_fraction": 1.0 - (tr_dm / tr_raw),
                    }
                    sig_cent_map[enc_c] = (sig_raw, sig_dm * (tr_raw / tr_dm), sig_tm * (tr_raw / tr_tm))

                s8e_r = stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", [])
                s8f_r = stats["step8_remediation"].get("image_bw_step8f_controls", {}).get("runs", [])
                s8g_r = stats["step8_remediation"].get("image_bw_step8g_identifiability", {}).get("runs", [])
                s8h_r = stats["step8_remediation"].get("image_bw_step8h_2d_scaling", {}).get("runs", [])
                s8i_r = stats["step8_remediation"].get("image_bw_step8i_generalization", {}).get("runs", [])
                target_sets = [
                    ("E1_fmnist_spatial_bw0p30", [r for r in s8e_r if r["cohort"] == "E1_fmnist_spatial_M60_W15" and abs(float(r["band_width"]) - 0.30) < 1e-6]),
                    ("F4_mnist_spatial_bw0p20", [r for r in s8f_r if r["cohort"] == "F4_dense_crossover_M60_W15" and abs(float(r["band_width"]) - 0.20) < 1e-6]),
                    ("E2_mnist_spatial_phi9p6", [r for r in s8e_r if r["cohort"] == "E2_mnist_spatial_M48_W10" and abs(float(r["phi_spec_raw"]) - 9.6) < 1e-3]),
                    ("F2_mnist_spatial_phi9p6", [r for r in s8f_r if r["cohort"] == "F2_geom_K10_M48_W12" and abs(float(r["phi_spec_raw"]) - 9.6) < 1e-3]),
                    ("F3_mnist_spatial_phi9p6", [r for r in s8f_r if r["cohort"] == "F3_geom_K6_M60_W11" and abs(float(r["phi_spec_raw"]) - 9.6) < 1e-3]),
                ]
                if s8g_r:
                    target_sets.extend([
                        ("G1_mnist_spatial_phi5p6", [r for r in s8g_r if r["cohort"] == "G1_geom_K12_M60_W15" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("G2_mnist_spatial_phi5p6", [r for r in s8g_r if r["cohort"] == "G2_geom_K8_M60_W8" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("G3_mnist_spatial_phi5p6", [r for r in s8g_r if r["cohort"] == "G3_geom_K6_M72_W10" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("G4_fmnist_spatial_phi5p6", [r for r in s8g_r if r["cohort"] == "G4_fmnist_geom_K8_M60_W8" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                    ])
                if s8h_r:
                    target_sets.extend([
                        ("H0_mnist_spatial_phi5p6", [r for r in s8h_r if r["cohort"] == "H0_ref_K8_M60_W15" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("H1_mnist_spatial_phi5p6", [r for r in s8h_r if r["cohort"] == "H1_lowND_K6_M60_W13" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("H2_mnist_spatial_phi5p6", [r for r in s8h_r if r["cohort"] == "H2_highND_K8_M60_W10" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("H3_mnist_spatial_phi5p6", [r for r in s8h_r if r["cohort"] == "H3_highND_K10_M48_W8" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                    ])
                if s8i_r:
                    target_sets.extend([
                        ("I1_mnist_spatial_phi5p6", [r for r in s8i_r if r["cohort"] == "I1_paired_G1_K12_M60_W15" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-3]),
                        ("I2_mnist_spatial_phi8p32", [r for r in s8i_r if r["cohort"] == "I2_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 8.32) < 1e-3]),
                        ("I2_mnist_spatial_phi12p0", [r for r in s8i_r if r["cohort"] == "I2_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 12.00) < 1e-3]),
                        ("I3a_kmnist_spatial_bw0p30", [r for r in s8i_r if r["cohort"] == "I3a_kmnist_bw_K8_M60_W15" and abs(float(r["band_width"]) - 0.30) < 1e-6]),
                        ("I3b_kmnist_spatial_phi5p04", [r for r in s8i_r if r["cohort"] == "I3b_kmnist_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 5.04) < 1e-3]),
                    ])
                for gname, rs_t in target_sets:
                    if not rs_t or rs_t[0]["input_dist"] not in sig_cent_map:
                        continue
                    froz_rats, refit_rats, tm_froz_rats, tm_refit_rats, raw_vals, dm_froz_vals, dm_refit_vals = [], [], [], [], [], [], []
                    for rr in sorted(rs_t, key=lambda z: z["seed"]):
                        npz_f = BASE / rr["optics_npz_relpath"]
                        if not npz_f.is_file():
                            continue
                        with np.load(npz_f) as zd:
                            At = zd["A_target_c128"].astype(np.complex128)
                            Ah = zd["A_hat_c128"].astype(np.complex128)
                            mtr = zd["m_train_c128"].astype(np.complex128)
                        s_raw, s_cn, s_tm = sig_cent_map[rr["input_dist"]]
                        e_raw_f, _ = _eval_with_gain_np(At, Ah, s_raw, mtr)
                        e_cn_f, _ = _eval_with_gain_np(At, Ah, s_cn, mtr)
                        mc = _fit_channel_gains_np(At, Ah, s_cn)
                        e_cn_r, _ = _eval_with_gain_np(At, Ah, s_cn, mc)
                        e_tm_f, _ = _eval_with_gain_np(At, Ah, s_tm, mtr)
                        mt = _fit_channel_gains_np(At, Ah, s_tm)
                        e_tm_r, _ = _eval_with_gain_np(At, Ah, s_tm, mt)
                        raw_vals.append(float(rr["eps_test_refit_per_entry"]))
                        dm_froz_vals.append(e_cn_f)
                        dm_refit_vals.append(e_cn_r)
                        froz_rats.append(e_cn_f / e_raw_f)
                        refit_rats.append(e_cn_r / float(rr["eps_test_refit_per_entry"]))
                        tm_froz_rats.append(e_tm_f / e_raw_f)
                        tm_refit_rats.append(e_tm_r / float(rr["eps_test_refit_per_entry"]))
                    if froz_rats:
                        cent_stats["rescoring_cells"][gname] = {
                            "n_runs": len(froz_rats),
                            "uncentered_test_refit_mean": sum(raw_vals) / len(raw_vals),
                            "centered_frozen_mtrain_mean": sum(dm_froz_vals) / len(dm_froz_vals),
                            "centered_refit_mean": sum(dm_refit_vals) / len(dm_refit_vals),
                            "centered_frozen_over_uncentered_range": [min(froz_rats), max(froz_rats)],
                            "centered_refit_over_uncentered_range": [min(refit_rats), max(refit_rats)],
                            "train_mean_centered_frozen_over_uncentered_range": [min(tm_froz_rats), max(tm_froz_rats)],
                            "train_mean_centered_refit_over_uncentered_range": [min(tm_refit_rats), max(tm_refit_rats)],
                        }
                if args.require_raw_data:
                    req_cent_keys = {
                        "E1_fmnist_spatial_bw0p30",
                        "F4_mnist_spatial_bw0p20",
                        "E2_mnist_spatial_phi9p6",
                        "F2_mnist_spatial_phi9p6",
                        "F3_mnist_spatial_phi9p6",
                    }
                    if has_s8g:
                        req_cent_keys.update({
                            "G1_mnist_spatial_phi5p6",
                            "G2_mnist_spatial_phi5p6",
                            "G3_mnist_spatial_phi5p6",
                            "G4_fmnist_spatial_phi5p6",
                        })
                    if has_s8h:
                        req_cent_keys.update({
                            "H0_mnist_spatial_phi5p6",
                            "H1_mnist_spatial_phi5p6",
                            "H2_mnist_spatial_phi5p6",
                            "H3_mnist_spatial_phi5p6",
                        })
                    if has_s8i:
                        req_cent_keys.update({
                            "I1_mnist_spatial_phi5p6",
                            "I2_mnist_spatial_phi8p32",
                            "I2_mnist_spatial_phi12p0",
                            "I3a_kmnist_spatial_bw0p30",
                            "I3b_kmnist_spatial_phi5p04",
                        })
                    assert set(cent_stats["rescoring_cells"].keys()) == req_cent_keys, (
                        f"--require_raw_data centered rescoring exact key mismatch: got={sorted(cent_stats['rescoring_cells'].keys())} exp={sorted(req_cent_keys)}"
                    )
            stats["step8_remediation"]["centered_image_field_rescoring"] = cent_stats

            # Structured Step-8D / 8E-E1 / 8I-I3a paired bandwidth endpoint attribution & cell counts (#1, #4)
            s8d_runs_list = stats["step8_remediation"].get("image_bw_fixed_gain_control", {}).get("runs", [])
            s8e_runs_list = stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", [])
            s8f_runs_list = stats["step8_remediation"].get("image_bw_step8f_controls", {}).get("runs", [])
            s8g_runs_list = stats["step8_remediation"].get("image_bw_step8g_identifiability", {}).get("runs", [])
            s8h_runs_list = stats["step8_remediation"].get("image_bw_step8h_2d_scaling", {}).get("runs", [])
            s8i_runs_list = stats["step8_remediation"].get("image_bw_step8i_generalization", {}).get("runs", [])

            def _build_bw_pairs(stage_lbl: str, cohort_lbl: str, enc_lbl: str, src_runs: list[dict], ref_d25: float = 3.9313e-5) -> dict:
                by_s: dict[int, dict[float, dict]] = {}
                for r_bw in src_runs:
                    if str(r_bw.get("input_dist")) != enc_lbl:
                        continue
                    if cohort_lbl and str(r_bw.get("cohort", cohort_lbl)) != cohort_lbl:
                        continue
                    bw_v = round(float(r_bw.get("band_width", -1.0)), 6)
                    if bw_v in (0.05, 0.30):
                        by_s.setdefault(int(r_bw["seed"]), {})[bw_v] = r_bw
                pair_rows = []
                for sd_v in sorted(by_s):
                    if 0.05 in by_s[sd_v] and 0.30 in by_s[sd_v]:
                        r05, r30 = by_s[sd_v][0.05], by_s[sd_v][0.30]
                        m05 = float(r05["eps_test_refit_per_entry"])
                        m30 = float(r30["eps_test_refit_per_entry"])
                        pair_rows.append({
                            "stage": stage_lbl,
                            "cohort": str(r30.get("cohort", cohort_lbl)),
                            "encoding": enc_lbl,
                            "seed": sd_v,
                            "narrow_run_id": r05["run_id"],
                            "wide_run_id": r30["run_id"],
                            "narrow_mse": m05,
                            "wide_mse": m30,
                            "paired_drop_ratio": m05 / m30,
                            "wide_below_d25": m30 < ref_d25,
                        })
                return {
                    "stage": stage_lbl,
                    "cohort": cohort_lbl or stage_lbl,
                    "encoding": enc_lbl,
                    "n_pairs": len(pair_rows),
                    "n_endpoint_runs": 2 * len(pair_rows),
                    "min_paired_drop_ratio": min((x["paired_drop_ratio"] for x in pair_rows), default=None),
                    "max_paired_drop_ratio": max((x["paired_drop_ratio"] for x in pair_rows), default=None),
                    "wide_below_d25_count": sum(1 for x in pair_rows if x["wide_below_d25"]),
                    "pairs": pair_rows,
                }

            bw_grp_8d_mn = _build_bw_pairs("8D", "", "mnist_spatial", s8d_runs_list)
            bw_grp_8d_pca = _build_bw_pairs("8D", "", "fmnist_pca_complex", s8d_runs_list)
            bw_grp_8e_e1 = _build_bw_pairs("8E", "E1_fmnist_spatial_M60_W15", "fmnist_spatial", s8e_runs_list)
            bw_grp_8i_i3a = _build_bw_pairs("8I", "I3a_kmnist_bw_K8_M60_W15", "kmnist_spatial", s8i_runs_list)

            def _agg_bw(groups: list[dict]) -> dict:
                all_p = [p for g in groups for p in g["pairs"]]
                return {
                    "n_pairs": len(all_p),
                    "n_endpoint_runs": 2 * len(all_p),
                    "min_paired_drop_ratio": min((p["paired_drop_ratio"] for p in all_p), default=None),
                    "max_paired_drop_ratio": max((p["paired_drop_ratio"] for p in all_p), default=None),
                    "wide_below_d25_count": sum(1 for p in all_p if p["wide_below_d25"]),
                    "above_d25_wide_run_ids": [p["wide_run_id"] for p in all_p if not p["wide_below_d25"]],
                }

            stats["step8_remediation"]["step8_bw_paired_endpoints_summary"] = {
                "ref_d25_M60_W15": 3.9313e-5,
                "groups": {
                    "8D_mnist_spatial": bw_grp_8d_mn,
                    "8D_fmnist_pca_complex": bw_grp_8d_pca,
                    "8E_E1_fmnist_spatial": bw_grp_8e_e1,
                    "8I_I3a_kmnist_spatial": bw_grp_8i_i3a,
                },
                "step8d_only": _agg_bw([bw_grp_8d_mn, bw_grp_8d_pca]),
                "step8e_e1_only": _agg_bw([bw_grp_8e_e1]),
                "step8d_plus_e1": _agg_bw([bw_grp_8d_mn, bw_grp_8d_pca, bw_grp_8e_e1]),
                "step8i_i3a_only": _agg_bw([bw_grp_8i_i3a]),
                "combined_8d_e1_i3a": _agg_bw([bw_grp_8d_mn, bw_grp_8d_pca, bw_grp_8e_e1, bw_grp_8i_i3a]),
            }

            cell_map_all: dict[tuple, list[int]] = {}
            for st_tag, st_rs in (
                ("8D", s8d_runs_list),
                ("8E", s8e_runs_list),
                ("8F", s8f_runs_list),
                ("8G", s8g_runs_list),
                ("8H", s8h_runs_list),
                ("8I", s8i_runs_list),
            ):
                for r_c in st_rs:
                    ck_c = (
                        st_tag,
                        str(r_c.get("cohort", r_c.get("input_dist"))),
                        str(r_c.get("input_dist")),
                        int(r_c.get("K", 8)),
                        int(r_c.get("M_layer", 60)),
                        int(r_c.get("W", 15)),
                        round(float(r_c.get("band_width", 0.0)), 6),
                        str(r_c.get("loss_precision", "complex64")),
                        float(r_c.get("loss_eps", 1e-10)),
                    )
                    cell_map_all.setdefault(ck_c, []).append(int(r_c["seed"]))
            stats["step8_remediation"]["step8d_to_8i_cell_counts"] = {
                "total_cells": len(cell_map_all),
                "total_runs": sum(len(v) for v in cell_map_all.values()),
                "three_seed_cells": sum(1 for v in cell_map_all.values() if len(v) == 3),
                "single_seed_cells": [
                    {"stage": k[0], "cohort": k[1], "band_width": k[6], "seeds": v}
                    for k, v in sorted(cell_map_all.items()) if len(v) != 3
                ],
            }

            # Post-hoc Step-8I diagnostics & 228-op OOD/in-dist ratio summary (#2, #6, #7, #8, #9, #11, #23)
            if has_s8i:
                from verification.replay_step8e_image_optics import _eval_with_gain_np, _fit_channel_gains_np
                s8i_runs_all = s8i_runs_list
                s8h_runs_all = s8h_runs_list
                s8i_mom_p = s8_dir / "archived_image_optics_step8i" / "step8i_second_moments.npz"
                if s8i_mom_p.is_file():
                    with np.load(s8i_mom_p) as mzd_i:
                        sig_m_tr = mzd_i["sigma_train_mnist_spatial_c128"].astype(np.complex128)
                        sig_m_te = mzd_i["sigma_test_mnist_spatial_c128"].astype(np.complex128)
                        sig_k_tr = mzd_i["sigma_train_kmnist_spatial_c128"].astype(np.complex128)
                        sig_k_te = mzd_i["sigma_test_kmnist_spatial_c128"].astype(np.complex128)

                    def _score_op_np(
                        op_path: Path,
                        sigma_mat: np.ndarray,
                        refit: bool = False,
                        max_ch: int | None = None,
                        cal_sigma: np.ndarray | None = None,
                    ) -> float:
                        with np.load(op_path) as zd_op:
                            At_op = zd_op["A_target_c128"].astype(np.complex128)
                            Ah_op = zd_op["A_hat_c128"].astype(np.complex128)
                            mtr_op = zd_op["m_train_c128"].astype(np.complex128)
                        if max_ch is not None:
                            At_op = At_op[:max_ch]
                            Ah_op = Ah_op[:max_ch]
                            mtr_op = mtr_op[:max_ch]
                        if cal_sigma is not None:
                            g_op = _fit_channel_gains_np(At_op, Ah_op, cal_sigma)
                        elif refit:
                            g_op = _fit_channel_gains_np(At_op, Ah_op, sigma_mat)
                        else:
                            g_op = mtr_op
                        mse_op, _ = _eval_with_gain_np(At_op, Ah_op, sigma_mat, g_op)
                        return float(mse_op)

                    cross_by_cell = {}
                    for coh_p, tag_p, phis_p in (
                        ("I2_offnode_K9_M54_W12", "I2", (2.4, 5.04, 8.32, 12.0)),
                        ("I3b_kmnist_offnode_K9_M54_W12", "I3b", (5.04,)),
                        ("I3a_kmnist_bw_K8_M60_W15", "I3a", (1.6, 3.2, 5.6, 9.6)),
                    ):
                        is_fwd_c = (tag_p == "I2")
                        tr_corp = "mnist_spatial" if is_fwd_c else "kmnist_spatial"
                        te_cr_corp = "kmnist_spatial" if is_fwd_c else "mnist_spatial"
                        for ph_v in phis_p:
                            rs_p = sorted(
                                [r for r in s8i_runs_all if r["cohort"] == coh_p and abs(float(r["phi_spec_raw"]) - ph_v) < 1e-4],
                                key=lambda x: int(x["seed"]),
                            )
                            if not rs_p:
                                continue
                            m_fr_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, False) for r in rs_p}
                            k_fr_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_k_te, False) for r in rs_p}
                            m_rf_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, True) for r in rs_p}
                            k_rf_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_k_te, True) for r in rs_p}
                            m_trc_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, cal_sigma=sig_m_tr) for r in rs_p}
                            k_trc_s = {str(r["seed"]): _score_op_np(BASE / r["optics_npz_relpath"], sig_k_te, cal_sigma=sig_k_tr) for r in rs_p}
                            m_fr = sum(m_fr_s.values()) / len(rs_p)
                            k_fr = sum(k_fr_s.values()) / len(rs_p)
                            m_rf = sum(m_rf_s.values()) / len(rs_p)
                            k_rf = sum(k_rf_s.values()) / len(rs_p)
                            m_trc = sum(m_trc_s.values()) / len(rs_p)
                            k_trc = sum(k_trc_s.values()) / len(rs_p)
                            per_seed_fr = {
                                sd_k: (k_fr_s[sd_k] / m_fr_s[sd_k]) if is_fwd_c else (m_fr_s[sd_k] / k_fr_s[sd_k])
                                for sd_k in sorted(m_fr_s)
                            }
                            cross_by_cell[f"{tag_p}_phi{ph_v:g}"] = {
                                "cohort": coh_p,
                                "train_corpus": tr_corp,
                                "test_cross_corpus": te_cr_corp,
                                "phi_spec_raw": ph_v,
                                "eta_fov_mean": sum(float(r["eta_fov_mean"]) for r in rs_p) / len(rs_p),
                                "frozen_mnist_mse": m_fr,
                                "frozen_kmnist_mse": k_fr,
                                "frozen_cross_over_in_ratio": (k_fr / m_fr) if is_fwd_c else (m_fr / k_fr),
                                "per_seed_frozen_cross_over_in_ratio": per_seed_fr,
                                "refit_mnist_mse": m_rf,
                                "refit_kmnist_mse": k_rf,
                                "refit_cross_over_in_ratio": (k_rf / m_rf) if is_fwd_c else (m_rf / k_rf),
                                "target_train_cal_mnist_mse": m_trc,
                                "target_train_cal_kmnist_mse": k_trc,
                                "target_train_cal_cross_over_in_ratio": (k_trc / m_fr) if is_fwd_c else (m_trc / k_fr),
                            }

                    # Outer-16 / inner-9 residual decomposition & generalized-eigenmode concentration at matched Phi=5.04 (#6)
                    outer_m5 = np.ones((5, 5), dtype=bool)
                    outer_m5[1:4, 1:4] = False
                    outer_f5 = outer_m5.ravel().astype(np.complex128)
                    inner_f5 = (~outer_m5).ravel().astype(np.complex128)
                    sig_m_norm = sig_m_te / float(np.real(np.trace(sig_m_te)))
                    sig_k_norm = sig_k_te / float(np.real(np.trace(sig_k_te)))
                    ew_m, ev_m = np.linalg.eigh(sig_m_norm.real)
                    mm_inv_half = (ev_m / np.sqrt(ew_m)) @ ev_m.T
                    mm_half = (ev_m * np.sqrt(ew_m)) @ ev_m.T
                    ge_evals, ge_U = np.linalg.eigh(mm_inv_half @ sig_k_norm.real @ mm_inv_half)
                    ge_ord = np.argsort(ge_evals)[::-1]
                    ge_evals = ge_evals[ge_ord]
                    ge_U_orig = (mm_half @ ge_U[:, ge_ord]).astype(np.complex128)

                    def _decomp_504(rows_504: list[dict], include_geneig: bool = False) -> dict:
                        res_out = {}
                        for c_lbl, sig_raw, sig_norm in (("kmnist", sig_k_te, sig_k_norm), ("mnist", sig_m_te, sig_m_norm)):
                            t_vals, b_vals, c_vals, x_vals = [], [], [], []
                            t1_k_l, t1_m_l, t3_k_l = [], [], []
                            for r_5 in rows_504:
                                with np.load(BASE / r_5["optics_npz_relpath"]) as z_5:
                                    E_5 = z_5["A_target_c128"].astype(np.complex128) - z_5["m_train_c128"].astype(np.complex128)[:, None, None] * z_5["A_hat_c128"].astype(np.complex128)
                                tot_v, _ = _eval_with_gain_np(E_5, np.zeros_like(E_5), sig_raw, np.zeros(E_5.shape[0], dtype=np.complex128))
                                brd_v, _ = _eval_with_gain_np(E_5 * outer_f5[None, None, :], np.zeros_like(E_5), sig_raw, np.zeros(E_5.shape[0], dtype=np.complex128))
                                ctr_v, _ = _eval_with_gain_np(E_5 * inner_f5[None, None, :], np.zeros_like(E_5), sig_raw, np.zeros(E_5.shape[0], dtype=np.complex128))
                                t_vals.append(tot_v)
                                b_vals.append(brd_v)
                                c_vals.append(ctr_v)
                                x_vals.append(tot_v - brd_v - ctr_v)
                                if include_geneig and c_lbl == "kmnist":
                                    tk_n = float(np.real(np.sum((E_5 @ sig_k_norm) * np.conj(E_5), axis=(-2, -1)).mean() / E_5.shape[1]))
                                    tm_n = float(np.real(np.sum((E_5 @ sig_m_norm) * np.conj(E_5), axis=(-2, -1)).mean() / E_5.shape[1]))
                                    kb = [
                                        float(np.real(np.sum((E_5 @ (ge_evals[j] * np.outer(ge_U_orig[:, j], np.conj(ge_U_orig[:, j])))) * np.conj(E_5), axis=(-2, -1)).mean() / E_5.shape[1]))
                                        for j in range(25)
                                    ]
                                    u0 = np.outer(ge_U_orig[:, 0], np.conj(ge_U_orig[:, 0]))
                                    m0_v = float(np.real(np.sum((E_5 @ u0) * np.conj(E_5), axis=(-2, -1)).mean() / E_5.shape[1]))
                                    t1_k_l.append(kb[0] / tk_n)
                                    t1_m_l.append(m0_v / tm_n)
                                    t3_k_l.append(sum(kb[:3]) / tk_n)
                            res_out[c_lbl] = {
                                "total_mse": sum(t_vals) / len(t_vals),
                                "outer16_mse": sum(b_vals) / len(b_vals),
                                "inner9_mse": sum(c_vals) / len(c_vals),
                                "signed_cross_mse": sum(x_vals) / len(x_vals),
                            }
                            if include_geneig and c_lbl == "kmnist":
                                res_out["geneig_kmnist_in_mnist_coords"] = {
                                    "top1_kmnist_err_frac": sum(t1_k_l) / len(t1_k_l),
                                    "top1_mnist_err_frac": sum(t1_m_l) / len(t1_m_l),
                                    "top3_kmnist_err_frac": sum(t3_k_l) / len(t3_k_l),
                                }
                        return res_out

                    i2_504_rs = sorted([r for r in s8i_runs_all if r["cohort"] == "I2_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 5.04) < 1e-4], key=lambda x: int(x["seed"]))
                    i3b_504_rs = sorted([r for r in s8i_runs_all if r["cohort"] == "I3b_kmnist_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 5.04) < 1e-4], key=lambda x: int(x["seed"]))
                    c_i2_504 = cross_by_cell.get("I2_phi5.04", {})
                    c_i3b_504 = cross_by_cell.get("I3b_phi5.04", {})
                    c_i2_240 = cross_by_cell.get("I2_phi2.4", {})
                    c_i2_120 = cross_by_cell.get("I2_phi12", {})

                    spec_geom = {}
                    for ds_n, s_mat in (("mnist_test", sig_m_te), ("kmnist_test", sig_k_te)):
                        ev_s = np.clip(np.linalg.eigvalsh(s_mat.real), 0.0, None)
                        p_s = ev_s / float(ev_s.sum())
                        diag_s = np.diag(s_mat.real).reshape(5, 5)
                        border_frac = float((diag_s.sum() - diag_s[1:4, 1:4].sum()) / diag_s.sum())
                        spec_geom[ds_n] = {
                            "effective_rank_pr": float(1.0 / np.sum(p_s ** 2)),
                            "border_pixel_energy_fraction": border_frac,
                            "min_over_max_diag_ratio": float(diag_s.min() / diag_s.max()),
                            "uncentered_mean_square_amplitude_min_over_max_diag": float(diag_s.min() / diag_s.max()),
                        }
                    def _cohort_wl_and_eff_504(rows_coh: list[dict]) -> dict:
                        tr_m = float(np.real(np.trace(sig_m_te)))
                        tr_k = float(np.real(np.trace(sig_k_te)))
                        wl_m_seeds, wl_k_seeds = [], []
                        coh_b_list, coh_m_list, coh_k_list, coh_u_list, fov_wl_list = [], [], [], [], []
                        for r_c in rows_coh:
                            with np.load(BASE / r_c["optics_npz_relpath"]) as z_c:
                                At_c = z_c["A_target_c128"].astype(np.complex128)
                                Ah_c = z_c["A_hat_c128"].astype(np.complex128)
                                mtr_c = z_c["m_train_c128"].astype(np.complex128)
                                fov_w = z_c["eta_fov_ch_f64"].astype(np.float64)
                            W_c, No_c, Ni_c = Ah_c.shape
                            E_c = At_c - mtr_c[:, None, None] * Ah_c
                            wm_row, wk_row = [], []
                            cb_row, cm_row, ck_row, cu_row = [], [], [], []
                            u_coh = np.ones(Ni_c, dtype=np.complex128) / math.sqrt(float(Ni_c))
                            for w_idx in range(W_c):
                                Q_w = (E_c[w_idx].conj().T @ E_c[w_idx]).real / float(No_c)
                                wm_row.append(float(np.real(np.trace(Q_w @ sig_m_te))) / tr_m)
                                wk_row.append(float(np.real(np.trace(Q_w @ sig_k_te))) / tr_k)
                                H_w = Ah_c[w_idx]
                                cb_row.append(float(np.real(np.trace(H_w @ H_w.conj().T))) / float(Ni_c))
                                cm_row.append(float(np.real(np.trace(H_w @ sig_m_te @ H_w.conj().T))) / tr_m)
                                ck_row.append(float(np.real(np.trace(H_w @ sig_k_te @ H_w.conj().T))) / tr_k)
                                cu_row.append(float(np.sum(np.abs(H_w @ u_coh) ** 2)))
                            wl_m_seeds.append(wm_row)
                            wl_k_seeds.append(wk_row)
                            coh_b_list.append(float(np.mean(cb_row)))
                            coh_m_list.append(float(np.mean(cm_row)))
                            coh_k_list.append(float(np.mean(ck_row)))
                            coh_u_list.append(float(np.mean(cu_row)))
                            fov_wl_list.append(fov_w)
                        return {
                            "wl_m_seeds": np.asarray(wl_m_seeds, dtype=np.float64),
                            "wl_k_seeds": np.asarray(wl_k_seeds, dtype=np.float64),
                            "eta_fov_per_wl_mean": np.mean(np.asarray(fov_wl_list, dtype=np.float64), axis=0),
                            "basis_probe_eta_fov": float(np.mean(fov_wl_list)),
                            "basis_probe_eta_coh": float(np.mean(coh_b_list)),
                            "coherent_in_phase_uniform_eta_coh": float(np.mean(coh_u_list)),
                            "mnist_image_eta_coh": float(np.mean(coh_m_list)),
                            "kmnist_image_eta_coh": float(np.mean(coh_k_list)),
                        }

                    wl_eff_i2 = _cohort_wl_and_eff_504(i2_504_rs)
                    wl_eff_i3b = _cohort_wl_and_eff_504(i3b_504_rs)
                    bw_504 = float(i2_504_rs[0]["band_width"])
                    wls_504_nm = [float(x) for x in np.linspace(550.0 * (1.0 - bw_504 / 2.0), 550.0 * (1.0 + bw_504 / 2.0), int(i2_504_rs[0]["W"]))]
                    i2_wl_m_mean = np.mean(wl_eff_i2["wl_m_seeds"], axis=0)
                    i3b_wl_m_mean = np.mean(wl_eff_i3b["wl_m_seeds"], axis=0)
                    i2_wl_k_mean = np.mean(wl_eff_i2["wl_k_seeds"], axis=0)
                    i3b_wl_k_mean = np.mean(wl_eff_i3b["wl_k_seeds"], axis=0)
                    wl_ratio_m = i2_wl_m_mean / i3b_wl_m_mean
                    wl_ratio_k = i2_wl_k_mean / i3b_wl_k_mean

                    wl_delta_m = i2_wl_m_mean - i3b_wl_m_mean
                    wl_others_m = wl_delta_m[1:]
                    wl_single_thr_m = wl_others_m / (wl_others_m - wl_delta_m[0])

                    per_img_block: dict[str, Any] = {
                        "per_image_available": bool("mnist_spatial" in raw_te_arrays and "kmnist_spatial" in raw_te_arrays),
                        "per_image_datasets_computed": [],
                        "per_wavelength": {
                            "wavelengths_nm": wls_504_nm,
                            "i2_mnist_ch": [float(x) for x in i2_wl_m_mean],
                            "i3b_mnist_ch": [float(x) for x in i3b_wl_m_mean],
                            "i2_over_i3b_mnist_ch": [float(x) for x in wl_ratio_m],
                            "i3b_wl_wins_mnist": int(np.sum(i3b_wl_m_mean < i2_wl_m_mean)),
                            "i3b_seed_wl_wins_mnist": int(np.sum(wl_eff_i3b["wl_m_seeds"] < wl_eff_i2["wl_m_seeds"])),
                            "min_wl_ratio_mnist": float(np.min(wl_ratio_m)),
                            "min_wl_ratio_mnist_idx": int(np.argmin(wl_ratio_m)),
                            "i2_kmnist_ch": [float(x) for x in i2_wl_k_mean],
                            "i3b_kmnist_ch": [float(x) for x in i3b_wl_k_mean],
                            "i2_over_i3b_kmnist_ch": [float(x) for x in wl_ratio_k],
                            "i3b_wl_wins_kmnist": int(np.sum(i3b_wl_k_mean < i2_wl_k_mean)),
                            "i3b_seed_wl_wins_kmnist": int(np.sum(wl_eff_i3b["wl_k_seeds"] < wl_eff_i2["wl_k_seeds"])),
                            "i2_eta_fov_per_wl": [float(x) for x in wl_eff_i2["eta_fov_per_wl_mean"]],
                            "i2_eta_fov_per_wl_min": float(np.min(wl_eff_i2["eta_fov_per_wl_mean"])),
                            "i2_eta_fov_per_wl_max": float(np.max(wl_eff_i2["eta_fov_per_wl_mean"])),
                            "i3b_eta_fov_per_wl": [float(x) for x in wl_eff_i3b["eta_fov_per_wl_mean"]],
                            "i3b_eta_fov_per_wl_min": float(np.min(wl_eff_i3b["eta_fov_per_wl_mean"])),
                            "i3b_eta_fov_per_wl_max": float(np.max(wl_eff_i3b["eta_fov_per_wl_mean"])),
                            "i2_shortest_wl_loss_weight_crossover": float(wl_others_m.mean() / (wl_others_m.mean() - wl_delta_m[0])),
                            "i2_shortest_wl_loss_weight_min_arbitrary": float(np.min(wl_single_thr_m)),
                            "i2_shortest_wl_loss_weight_max_arbitrary": float(np.max(wl_single_thr_m)),
                            "i2_shortest_wl_min_ch_1based": int(np.argmin(wl_single_thr_m) + 2),
                            "i2_shortest_wl_max_ch_1based": int(np.argmax(wl_single_thr_m) + 2),
                        },
                    }
                    def _score_per_img_504(rows_coh: list[dict], X_mat: np.ndarray) -> tuple[np.ndarray, float, float]:
                        mean_e_x = float(np.mean(np.sum(X_mat ** 2, axis=1)))
                        e_img = np.sum(X_mat ** 2, axis=1)
                        S_loc = (X_mat.T @ X_mat) / float(X_mat.shape[0])
                        trS_loc = float(np.trace(S_loc))
                        seed_arrs, self_norm_means, coh_means = [], [], []
                        for r_p in rows_coh:
                            with np.load(BASE / r_p["optics_npz_relpath"]) as z_p:
                                Ah_p = z_p["A_hat_c128"].astype(np.complex128)
                                E_p = z_p["A_target_c128"].astype(np.complex128) - z_p["m_train_c128"].astype(np.complex128)[:, None, None] * Ah_p
                            Q_p = np.einsum("woi,woj->ij", E_p.conj(), E_p).real / float(E_p.shape[0] * E_p.shape[1])
                            raw_quad = np.einsum("ni,ij,nj->n", X_mat, Q_p, X_mat)
                            seed_arrs.append(raw_quad / mean_e_x)
                            self_norm_means.append(float(np.mean(raw_quad / e_img)))
                            coh_w = [float(np.real(np.trace(Ah_p[w] @ S_loc @ Ah_p[w].conj().T))) / trS_loc for w in range(Ah_p.shape[0])]
                            coh_means.append(float(np.mean(coh_w)))
                        return np.asarray(seed_arrs, dtype=np.float64), float(np.mean(self_norm_means)), float(np.mean(coh_means))

                    def _summarize_pair_per_img(X_mat: np.ndarray, include_quartiles: bool = False) -> dict:
                        arr_i2, sn2, coh2 = _score_per_img_504(i2_504_rs, X_mat)
                        arr_i3b, sn3, coh3 = _score_per_img_504(i3b_504_rs, X_mat)
                        a2 = np.mean(arr_i2, axis=0)
                        a3 = np.mean(arr_i3b, axis=0)
                        diff_23 = a2 - a3
                        i3b_wins = int(np.sum(a3 < a2))
                        i2_wins = int(np.sum(a2 < a3))
                        ties = int(np.sum(a2 == a3))
                        seed_win_cnts = np.sum(arr_i3b < arr_i2, axis=0)
                        disagree = int(np.sum((seed_win_cnts > 0) & (seed_win_cnts < len(i2_504_rs))))
                        out_d = {
                            "i2": {
                                "mean": float(np.mean(a2)),
                                "median": float(np.median(a2)),
                                "p95": float(np.percentile(a2, 95)),
                                "p99": float(np.percentile(a2, 99)),
                                "top1pct_error_share_pct": float(np.sort(a2)[-100:].sum() / a2.sum() * 100.0),
                            },
                            "i3b": {
                                "mean": float(np.mean(a3)),
                                "median": float(np.median(a3)),
                                "p95": float(np.percentile(a3, 95)),
                                "p99": float(np.percentile(a3, 99)),
                                "top1pct_error_share_pct": float(np.sort(a3)[-100:].sum() / a3.sum() * 100.0),
                            },
                            "i2_over_i3b_mean_ratio": float(np.mean(a2) / np.mean(a3)),
                            "i3b_wins_of_10000": i3b_wins,
                            "i2_wins_of_10000": i2_wins,
                            "ties_of_10000": ties,
                            "seed_disagreement_count": disagree,
                            "i2_per_seed_wins_of_10000": [int(np.sum(arr_i2[si] < arr_i3b[si])) for si in range(len(i2_504_rs))],
                            "i3b_per_seed_wins_of_10000": [int(np.sum(arr_i3b[si] < arr_i2[si])) for si in range(len(i2_504_rs))],
                            "i2_all3_seeds_win_of_10000": int(np.sum(np.all(arr_i2 < arr_i3b, axis=0))),
                            "i3b_all3_seeds_win_of_10000": int(np.sum(np.all(arr_i3b < arr_i2, axis=0))),
                            "i3b_per_seed_win_pct": [float(np.mean(arr_i3b[si] < arr_i2[si]) * 100.0) for si in range(len(i2_504_rs))],
                            "top100_net_improvement_share_pct": float(np.sort(diff_23)[-100:].sum() / diff_23.sum() * 100.0),
                            "self_energy_norm_i2_over_i3b_ratio": float(sn2 / sn3),
                            "i2_image_eta_coh": coh2,
                            "i3b_image_eta_coh": coh3,
                            "i2_over_i3b_image_coh_ratio": float(coh2 / coh3),
                        }
                        if include_quartiles:
                            grid = X_mat.reshape(-1, 5, 5)
                            inner9 = grid[:, 1:4, 1:4].reshape(-1, 9)
                            tot_e = np.sum(X_mat ** 2, axis=1)
                            out_frac = (tot_e - np.sum(inner9 ** 2, axis=1)) / tot_e
                            order_o = np.argsort(out_frac)
                            q_sz = len(X_mat) // 4
                            out_d["outer16_energy_quartile_i3b_win_pct"] = [
                                float(np.mean(a3[order_o[q * q_sz:(q + 1) * q_sz]] < a2[order_o[q * q_sz:(q + 1) * q_sz]]) * 100.0)
                                for q in range(4)
                            ]
                        return out_d

                    def _score_intensity_only_504(X_mat: np.ndarray) -> dict:
                        X_c128 = X_mat.astype(np.complex128)
                        def _per_cohort_int(rows_coh: list[dict]) -> np.ndarray:
                            s_list = []
                            for r_i in rows_coh:
                                with np.load(BASE / r_i["optics_npz_relpath"]) as z_i:
                                    At_i = z_i["A_target_c128"].astype(np.complex128)
                                    Ah_i = z_i["A_hat_c128"].astype(np.complex128)
                                    mt_i = z_i["m_train_c128"].astype(np.complex128)
                                Yt_i = np.abs(np.einsum("woi,ni->nwo", At_i, X_c128)) ** 2
                                Yh_i = np.abs(np.einsum("w,woi,ni->nwo", mt_i, Ah_i, X_c128)) ** 2
                                s_list.append(np.mean((Yt_i - Yh_i) ** 2, axis=(1, 2)))
                            return np.mean(np.asarray(s_list, dtype=np.float64), axis=0)
                        m2_i = _per_cohort_int(i2_504_rs)
                        m3_i = _per_cohort_int(i3b_504_rs)
                        return {
                            "i3b_wins_of_10000": int(np.sum(m3_i < m2_i)),
                            "i2_mean": float(np.mean(m2_i)),
                            "i3b_mean": float(np.mean(m3_i)),
                            "i2_over_i3b_mean_ratio": float(np.mean(m2_i) / np.mean(m3_i)),
                            "i2_p95": float(np.percentile(m2_i, 95)),
                            "i3b_p95": float(np.percentile(m3_i, 95)),
                            "i2_p99": float(np.percentile(m2_i, 99)),
                            "i3b_p99": float(np.percentile(m3_i, 99)),
                            "scaling_note": "Unnormalized |Ax|^2 vs |gHx|^2 squared MSE scales with fourth power of input amplitude.",
                        }

                    int_only_ctrl: dict[str, Any] = {}
                    if "mnist_spatial" in raw_te_arrays:
                        per_img_block["mnist"] = _summarize_pair_per_img(raw_te_arrays["mnist_spatial"], include_quartiles=True)
                        per_img_block["per_image_datasets_computed"].append("mnist_spatial")
                        int_only_ctrl["mnist"] = _score_intensity_only_504(raw_te_arrays["mnist_spatial"])
                        arr_i2_mn_acc, _, _ = _score_per_img_504(i2_504_rs, raw_te_arrays["mnist_spatial"])
                        arr_i3b_mn_acc, _, _ = _score_per_img_504(i3b_504_rs, raw_te_arrays["mnist_spatial"])
                        a2_mn_acc = np.mean(arr_i2_mn_acc, axis=0)
                        a3_mn_acc = np.mean(arr_i3b_mn_acc, axis=0)
                        acc_rows_mn = {}
                        for thr_k, thr_val in (("thr_2e_5", 2e-5), ("thr_4e_5", 4e-5), ("thr_5e_5", 5e-5), ("thr_1e_4", 1e-4), ("thr_2e_4", 2e-4)):
                            p2_mask = a2_mn_acc <= thr_val
                            p3_mask = a3_mn_acc <= thr_val
                            acc_rows_mn[thr_k] = {
                                "threshold": thr_val,
                                "i2_pass": int(np.sum(p2_mask)),
                                "i3b_pass": int(np.sum(p3_mask)),
                                "both_pass": int(np.sum(p2_mask & p3_mask)),
                                "both_fail": int(np.sum((~p2_mask) & (~p3_mask))),
                                "i3b_minus_i2_pass": int(np.sum(p3_mask) - np.sum(p2_mask)),
                                "per_seed_i2_pass": [int(np.sum(arr_i2_mn_acc[si] <= thr_val)) for si in range(len(i2_504_rs))],
                                "per_seed_i3b_pass": [int(np.sum(arr_i3b_mn_acc[si] <= thr_val)) for si in range(len(i3b_504_rs))],
                                "i2_all3_seeds_pass": int(np.sum(np.all(arr_i2_mn_acc <= thr_val, axis=0))),
                                "i3b_all3_seeds_pass": int(np.sum(np.all(arr_i3b_mn_acc <= thr_val, axis=0))),
                            }
                        per_img_block["per_image_mse_threshold_acceptance_mnist"] = acc_rows_mn
                    if "kmnist_spatial" in raw_te_arrays:
                        per_img_block["kmnist"] = _summarize_pair_per_img(raw_te_arrays["kmnist_spatial"], include_quartiles=False)
                        per_img_block["per_image_datasets_computed"].append("kmnist_spatial")
                        int_only_ctrl["kmnist"] = _score_intensity_only_504(raw_te_arrays["kmnist_spatial"])
                    if "fmnist_spatial" in raw_te_arrays:
                        per_img_block["fmnist_posthoc_third_corpus"] = _summarize_pair_per_img(raw_te_arrays["fmnist_spatial"], include_quartiles=False)
                        per_img_block["per_image_datasets_computed"].append("fmnist_spatial")
                        int_only_ctrl["fmnist"] = _score_intensity_only_504(raw_te_arrays["fmnist_spatial"])
                    if int_only_ctrl:
                        per_img_block["intensity_only_mse_control"] = int_only_ctrl
                        # Intensity Poisson shot noise at P=1e10, linear/energy estimators (#7), adjacent-WL crosstalk (#10), & scale multipliers (#11)
                        import torch  # noqa: E402
                        pb_ctrl: dict[str, Any] = {}
                        xt_ctrl: dict[str, Any] = {}
                        sc_map_int: dict[str, float] = {}
                        def _int_sq_dgemm(X_r: np.ndarray, M_c: np.ndarray) -> np.ndarray:
                            Wm_i, Om_i, Im_i = M_c.shape
                            Mr_i = np.ascontiguousarray(M_c.real.reshape(Wm_i * Om_i, Im_i).T)
                            Mi_i = np.ascontiguousarray(M_c.imag.reshape(Wm_i * Om_i, Im_i).T)
                            return ((X_r @ Mr_i) ** 2 + (X_r @ Mi_i) ** 2).reshape(X_r.shape[0], Wm_i, Om_i)

                        mnist_tr_weights: dict[str, dict[str, Any]] = {}
                        ctr9_idx = [6, 7, 8, 11, 12, 13, 16, 17, 18]
                        def _feat_mat(X_in: np.ndarray) -> np.ndarray:
                            E_in = np.sum(X_in ** 2, axis=1)
                            S25_in = np.sum(X_in, axis=1)
                            C9_in = np.sum(X_in[:, ctr9_idx], axis=1)
                            return np.column_stack([np.ones(X_in.shape[0], dtype=np.float64), E_in, S25_in, C9_in])

                        mean_E_tr_mnist: float | None = None
                        for ds_pb, enc_pb in (("mnist", "mnist_spatial"), ("kmnist", "kmnist_spatial"), ("fmnist", "fmnist_spatial")):
                            if enc_pb not in raw_te_arrays:
                                continue
                            X_te_pb = raw_te_arrays[enc_pb]
                            X_tr_pb = raw_tr_arrays.get(enc_pb)
                            E_te_pb = np.sum(X_te_pb ** 2, axis=1)
                            me_pb = float(np.mean(E_te_pb))
                            if ds_pb == "mnist" and X_tr_pb is not None:
                                mean_E_tr_mnist = float(np.mean(np.sum(X_tr_pb ** 2, axis=1)))
                            te_u8_pb, _ = oor_mod.load_idx_images_with_meta(ds_pb, "test", cache_dir=c_dir)
                            X_u_pb = torch.nn.functional.adaptive_avg_pool2d(te_u8_pb[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64)
                            sc_map_int[ds_pb] = math.sqrt(me_pb / float(np.mean(np.sum(X_u_pb ** 2, axis=1))))
                            p_wl_1e10 = 1.0e10 / 12.0
                            pb_ds: dict[str, Any] = {"dataset_scale_factor": sc_map_int[ds_pb]}
                            xt_ds: dict[str, Any] = {}
                            per_img_noiseless_u: dict[str, np.ndarray] = {}
                            per_img_var_u_coef: dict[str, np.ndarray] = {}
                            raw_v_means: dict[str, float] = {}
                            for coh_k, rows_k in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                zero_l, n0_l, var_u_l, var_f_l, raw_v_l, xt05_comb_l, var_u05_l, xta_l, xtb_l, xtc_l, xt05_l = [], [], [], [], [], [], [], [], [], [], []
                                nless_img_acc = np.zeros(X_te_pb.shape[0], dtype=np.float64)
                                vu_img_acc = np.zeros(X_te_pb.shape[0], dtype=np.float64)
                                for r_k in rows_k:
                                    with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                        At_k = z_k["A_target_c128"].astype(np.complex128)
                                        Ah_k = z_k["A_hat_c128"].astype(np.complex128)
                                        mt_k = z_k["m_train_c128"].astype(np.complex128)
                                    Yt_k = _int_sq_dgemm(X_te_pb, At_k)
                                    Yo_k = _int_sq_dgemm(X_te_pb, Ah_k)
                                    g2_k = (np.abs(mt_k) ** 2)[None, :, None]
                                    Yh_k = g2_k * Yo_k
                                    zero_l.append(float(np.mean(Yt_k ** 2)))
                                    n0_k = float(np.mean((Yt_k - Yh_k) ** 2))
                                    n0_l.append(n0_k)
                                    raw_v_k = float(np.mean((g2_k ** 2) * Yo_k))
                                    raw_v_l.append(raw_v_k)
                                    var_f_l.append((me_pb * raw_v_k) / p_wl_1e10)
                                    var_u_l.append(float(np.mean(E_te_pb[:, None, None] * (g2_k ** 2) * Yo_k)) / p_wl_1e10)
                                    nless_img_acc += np.mean((Yt_k - Yh_k) ** 2, axis=(1, 2))
                                    vu_img_acc += (12.0 * E_te_pb) * np.mean((g2_k ** 2) * Yo_k, axis=(1, 2))
                                    Dc_k = np.zeros_like(Yo_k)
                                    Dc_k[:, 1:-1] = 0.5 * (Yo_k[:, :-2] + Yo_k[:, 2:]) - Yo_k[:, 1:-1]
                                    Dc_k[:, 0] = 0.5 * (Yo_k[:, 1] - Yo_k[:, 0])
                                    Dc_k[:, -1] = 0.5 * (Yo_k[:, -2] - Yo_k[:, -1])
                                    D_g = Dc_k * g2_k
                                    xta_l.append(n0_k)
                                    xtb_l.append(float(np.mean((Yh_k - Yt_k) * D_g)))
                                    xtc_l.append(float(np.mean(D_g ** 2)))
                                    mse05_nless = float(np.mean((Yh_k - Yt_k + 0.05 * D_g) ** 2))
                                    xt05_l.append(mse05_nless)
                                    Yo05_k = Yo_k + 0.05 * Dc_k
                                    vu05_k = float(np.mean(E_te_pb[:, None, None] * (g2_k ** 2) * Yo05_k)) / p_wl_1e10
                                    var_u05_l.append(vu05_k)
                                    xt05_comb_l.append(mse05_nless + vu05_k)
                                per_img_noiseless_u[coh_k] = nless_img_acc / len(rows_k)
                                per_img_var_u_coef[coh_k] = vu_img_acc / len(rows_k)
                                n0_m = float(sum(n0_l) / len(n0_l))
                                vu_m = float(sum(var_u_l) / len(var_u_l))
                                vf_m = float(sum(var_f_l) / len(var_f_l))
                                raw_v_means[coh_k] = float(sum(raw_v_l) / len(raw_v_l))
                                pb_ds["zero_intensity_mse"] = float(sum(zero_l) / len(zero_l))
                                pb_ds[coh_k] = {
                                    "noiseless_mse": n0_m,
                                    "p1e10_unit_energy_norm_mse": n0_m + vu_m,
                                    "p1e10_unit_energy_shot_var": vu_m,
                                    "p1e10_fixed_illum_mse": n0_m + vf_m,
                                    "p1e10_fixed_illum_shot_var": vf_m,
                                }
                                a_x, b_x, c_x = sum(xta_l) / len(xta_l), sum(xtb_l) / len(xtb_l), sum(xtc_l) / len(xtc_l)
                                l_dbl = (-b_x + math.sqrt(max(0.0, b_x * b_x + a_x * c_x))) / c_x
                                nless05_m = float(sum(xt05_l) / len(xt05_l))
                                vu05_m = float(sum(var_u05_l) / len(var_u05_l))
                                xt_ds[coh_k] = {
                                    "doubling_leakage_pct": 100.0 * l_dbl,
                                    "mse_at_5pct_leakage": nless05_m,
                                    "noiseless_mse_at_5pct_leakage": nless05_m,
                                    "p1e10_unit_mse_at_5pct_leakage": nless05_m + vu05_m,
                                    "p1e10_unit_shot_var_at_5pct_leakage": vu05_m,
                                }

                            p_star, st_p_star = _safe_lin_cross_positive(
                                pb_ds["i3b"]["p1e10_unit_energy_shot_var"],
                                pb_ds["i2"]["p1e10_unit_energy_shot_var"],
                                pb_ds["i2"]["noiseless_mse"],
                                pb_ds["i3b"]["noiseless_mse"],
                            )
                            p_star_fixed, st_p_fixed = _safe_lin_cross_positive(
                                pb_ds["i3b"]["p1e10_fixed_illum_shot_var"],
                                pb_ds["i2"]["p1e10_fixed_illum_shot_var"],
                                pb_ds["i2"]["noiseless_mse"],
                                pb_ds["i3b"]["noiseless_mse"],
                            )
                            p_star_xt05, st_xt05 = _safe_lin_cross_positive(
                                xt_ds["i3b"]["p1e10_unit_shot_var_at_5pct_leakage"],
                                xt_ds["i2"]["p1e10_unit_shot_var_at_5pct_leakage"],
                                xt_ds["i2"]["noiseless_mse_at_5pct_leakage"],
                                xt_ds["i3b"]["noiseless_mse_at_5pct_leakage"],
                            )
                            pb_ds["unit_energy_crossover_photons"] = p_star
                            pb_ds["fixed_illum_crossover_photons"] = p_star_fixed
                            pb_ds["crossover_status"] = {"unit_energy": st_p_star, "fixed_illum": st_p_fixed}
                            if mean_E_tr_mnist is not None:
                                vf_pre_i2 = (mean_E_tr_mnist * raw_v_means["i2"]) / p_wl_1e10
                                vf_pre_i3b = (mean_E_tr_mnist * raw_v_means["i3b"]) / p_wl_1e10
                                p_star_pref, st_pref = _safe_lin_cross_positive(
                                    vf_pre_i3b,
                                    vf_pre_i2,
                                    pb_ds["i2"]["noiseless_mse"],
                                    pb_ds["i3b"]["noiseless_mse"],
                                )
                                pb_ds["pre_fixed_mnist_train_illum"] = {
                                    "mean_E_tr_mnist": mean_E_tr_mnist,
                                    "i2_p1e10_mse": pb_ds["i2"]["noiseless_mse"] + vf_pre_i2,
                                    "i3b_p1e10_mse": pb_ds["i3b"]["noiseless_mse"] + vf_pre_i3b,
                                    "crossover_photons": p_star_pref,
                                    "crossover_status": st_pref,
                                }
                            pb_ds["per_image_i3b_expected_mse_wins_at_unit_pstar"] = (
                                int(
                                    np.sum(
                                        (per_img_noiseless_u["i3b"] + per_img_var_u_coef["i3b"] / p_star)
                                        < (per_img_noiseless_u["i2"] + per_img_var_u_coef["i2"] / p_star)
                                    )
                                )
                                if p_star is not None
                                else None
                            )
                            xt_ds["p1e10_unit_crossover_at_5pct_leakage"] = p_star_xt05
                            xt_ds["crossover_status"] = {"p1e10_unit_at_5pct_leakage": st_xt05}
                            if "mnist" == ds_pb and X_tr_pb is not None:
                                # Streaming/chunked OLS accumulation (chunk_size=5000) to avoid large temporary arrays (#15, #2, #3, #6, #16)
                                chunk_sz = 5000
                                n_tr_pb = X_tr_pb.shape[0]
                                n_te_pb = X_te_pb.shape[0]
                                F_tr_full = _feat_mat(X_tr_pb)
                                F_te_full = _feat_mat(X_te_pb)
                                FF_tr = F_tr_full.T @ F_tr_full
                                FF_te = F_te_full.T @ F_te_full
                                def _f26_mat(X_in: np.ndarray) -> np.ndarray:
                                    return np.column_stack([np.ones(X_in.shape[0], dtype=np.float64), X_in ** 2])
                                F26_tr = _f26_mat(X_tr_pb)
                                F26_te = _f26_mat(X_te_pb)
                                FF26_tr = F26_tr.T @ F26_tr
                                FF26_te = F26_te.T @ F26_te
                                P26_energy = np.zeros((26, 2), dtype=np.float64)
                                P26_energy[0, 0] = 1.0
                                P26_energy[1:, 1] = 1.0
                                P26_rows = np.zeros((26, 6), dtype=np.float64)
                                P26_rows[0, 0] = 1.0
                                for r_i_f in range(5):
                                    P26_rows[1 + 5 * r_i_f : 1 + 5 * (r_i_f + 1), 1 + r_i_f] = 1.0
                                P26_rowcol = np.zeros((26, 10), dtype=np.float64)
                                P26_rowcol[:, :6] = P26_rows
                                for c_i_f in range(4):
                                    P26_rowcol[1 + c_i_f :: 5, 6 + c_i_f] = 1.0
                                P26_cells = np.eye(26, dtype=np.float64)
                                E_tr_pb = F_tr_full[:, 1]
                                mean_E_tr_pb = float(np.mean(E_tr_pb))
                                vE_pb = float(np.var(E_tr_pb))
                                est_mn: dict[str, Any] = {}
                                feat_sens: dict[str, Any] = {}
                                readout_stats: dict[str, list[dict[str, Any]]] = {"i2": [], "i3b": []}
                                wl_noise_c_acc = np.zeros(12, dtype=np.float64)
                                cal_bisect_seeds: dict[str, list[dict[str, Any]]] = {"i2": [], "i3b": []}
                                dig_exact_mses: list[float] = []
                                dig_exact_maxabs: list[float] = []
                                for coh_k, rows_k in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                    r_sc, r_lin, r_unkE, r_kn, no_m_l, no_e_l = [], [], [], [], [], []
                                    fs_no_map: dict[str, list[float]] = {"energy_only": [], "energy_plus_sum25": [], "energy_plus_sum25_plus_center3x3": []}
                                    fs_opt_map: dict[str, list[float]] = {"energy_only": [], "energy_plus_sum25": [], "energy_plus_sum25_plus_center3x3": []}
                                    mnist_tr_weights[coh_k] = []
                                    for r_k in rows_k:
                                        with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                            At_k = z_k["A_target_c128"].astype(np.complex128)
                                            Ah_k = z_k["A_hat_c128"].astype(np.complex128)
                                            mt_k = z_k["m_train_c128"].astype(np.complex128)
                                        FYt_tr = np.zeros((4, 12, 25), dtype=np.float64)
                                        FYo_tr = np.zeros((4, 12, 25), dtype=np.float64)
                                        Yt2_tr = np.zeros((12, 25), dtype=np.float64)
                                        Yo2_tr = np.zeros((12, 25), dtype=np.float64)
                                        YtYo_tr = np.zeros((12, 25), dtype=np.float64)
                                        v_tr_unit_sum = np.zeros((12, 25), dtype=np.float64)
                                        Z_tr_sum = np.zeros((12, 25), dtype=np.float64)
                                        Z2_tr_sum = np.zeros((12, 25), dtype=np.float64)
                                        YtZ_tr_sum = np.zeros((12, 25), dtype=np.float64)
                                        vz_tr_unit_sum = np.zeros((12, 25), dtype=np.float64)
                                        F26Yt_tr = np.zeros((26, 12, 25), dtype=np.float64)
                                        F26Yo_tr = np.zeros((26, 12, 25), dtype=np.float64)
                                        YY_tr_pw = np.zeros((12, 25, 25), dtype=np.float64)
                                        YT_tr_pw = np.zeros((12, 25, 25), dtype=np.float64)
                                        g2_k = (np.abs(mt_k) ** 2)
                                        for st_i in range(0, n_tr_pb, chunk_sz):
                                            en_i = min(n_tr_pb, st_i + chunk_sz)
                                            Xc = X_tr_pb[st_i:en_i]
                                            Fc = F_tr_full[st_i:en_i]
                                            F26c = F26_tr[st_i:en_i]
                                            Ec = Fc[:, 1]
                                            Ytc = _int_sq_dgemm(Xc, At_k)
                                            Yoc = _int_sq_dgemm(Xc, Ah_k)
                                            sc_unk_c = (mean_E_tr_pb / Ec)[:, None, None]
                                            Zc = sc_unk_c * Yoc
                                            FYt_tr += np.einsum("nd,nwo->dwo", Fc, Ytc)
                                            FYo_tr += np.einsum("nd,nwo->dwo", Fc, Yoc)
                                            Yt2_tr += np.sum(Ytc * Ytc, axis=0)
                                            Yo2_tr += np.sum(Yoc * Yoc, axis=0)
                                            YtYo_tr += np.sum(Ytc * Yoc, axis=0)
                                            v_tr_unit_sum += np.sum(Ec[:, None, None] * Yoc, axis=0)
                                            Z_tr_sum += np.sum(Zc, axis=0)
                                            Z2_tr_sum += np.sum(Zc * Zc, axis=0)
                                            YtZ_tr_sum += np.sum(Ytc * Zc, axis=0)
                                            vz_tr_unit_sum += np.sum(((mean_E_tr_pb ** 2) / Ec)[:, None, None] * Yoc, axis=0)
                                            F26Yt_tr += np.einsum("nd,nwo->dwo", F26c, Ytc)
                                            F26Yo_tr += np.einsum("nd,nwo->dwo", F26c, Yoc)
                                            YY_tr_pw += np.einsum("nwo,nwp->wop", Yoc, Yoc)
                                            YT_tr_pw += np.einsum("nwo,nwp->wop", Yoc, Ytc)
                                        wl_noise_c_acc += (12.0 * (g2_k ** 2) * np.mean(v_tr_unit_sum / float(n_tr_pb), axis=1)) / (2.0 * len(rows_k))
                                        FYt_te = np.zeros((4, 12, 25), dtype=np.float64)
                                        FYo_te = np.zeros((4, 12, 25), dtype=np.float64)
                                        Yt2_te = np.zeros((12, 25), dtype=np.float64)
                                        Yo2_te = np.zeros((12, 25), dtype=np.float64)
                                        YtYo_te = np.zeros((12, 25), dtype=np.float64)
                                        v_te_unit_sum = np.zeros((12, 25), dtype=np.float64)
                                        Z_te_sum = np.zeros((12, 25), dtype=np.float64)
                                        Z2_te_sum = np.zeros((12, 25), dtype=np.float64)
                                        YtZ_te_sum = np.zeros((12, 25), dtype=np.float64)
                                        vz_te_unit_sum = np.zeros((12, 25), dtype=np.float64)
                                        F26Yt_te = np.zeros((26, 12, 25), dtype=np.float64)
                                        F26Yo_te = np.zeros((26, 12, 25), dtype=np.float64)
                                        YY_te_pw = np.zeros((12, 25, 25), dtype=np.float64)
                                        YT_te_pw = np.zeros((12, 25, 25), dtype=np.float64)
                                        TT_te_tr_v = np.zeros(12, dtype=np.float64)
                                        if coh_k == "i2":
                                            dig_sq_err_acc = 0.0
                                            dig_max_abs = 0.0
                                        for st_i in range(0, n_te_pb, chunk_sz):
                                            en_i = min(n_te_pb, st_i + chunk_sz)
                                            Xc = X_te_pb[st_i:en_i]
                                            Fc = F_te_full[st_i:en_i]
                                            F26c = F26_te[st_i:en_i]
                                            Ec = Fc[:, 1]
                                            Ytc = _int_sq_dgemm(Xc, At_k)
                                            Yoc = _int_sq_dgemm(Xc, Ah_k)
                                            if coh_k == "i2":
                                                Yt_ref_dig = np.abs(np.einsum("woi,ni->nwo", At_k, Xc.astype(np.complex128))) ** 2
                                                X_dig = np.sqrt(Xc ** 2)
                                                W_d, O_d, I_d = At_k.shape
                                                Y_dig = ((X_dig @ At_k.real.reshape(W_d * O_d, I_d).T) ** 2 + (X_dig @ At_k.imag.reshape(W_d * O_d, I_d).T) ** 2).reshape(Xc.shape[0], W_d, O_d)
                                                dig_sq_err_acc += float(np.sum((Yt_ref_dig - Y_dig) ** 2))
                                                dig_max_abs = max(dig_max_abs, float(np.max(np.abs(Yt_ref_dig - Y_dig))))
                                            Zc = (mean_E_tr_pb / Ec)[:, None, None] * Yoc
                                            FYt_te += np.einsum("nd,nwo->dwo", Fc, Ytc)
                                            FYo_te += np.einsum("nd,nwo->dwo", Fc, Yoc)
                                            Yt2_te += np.sum(Ytc * Ytc, axis=0)
                                            Yo2_te += np.sum(Yoc * Yoc, axis=0)
                                            YtYo_te += np.sum(Ytc * Yoc, axis=0)
                                            v_te_unit_sum += np.sum(Ec[:, None, None] * Yoc, axis=0)
                                            Z_te_sum += np.sum(Zc, axis=0)
                                            Z2_te_sum += np.sum(Zc * Zc, axis=0)
                                            YtZ_te_sum += np.sum(Ytc * Zc, axis=0)
                                            vz_te_unit_sum += np.sum(((mean_E_tr_pb ** 2) / Ec)[:, None, None] * Yoc, axis=0)
                                            F26Yt_te += np.einsum("nd,nwo->dwo", F26c, Ytc)
                                            F26Yo_te += np.einsum("nd,nwo->dwo", F26c, Yoc)
                                            YY_te_pw += np.einsum("nwo,nwp->wop", Yoc, Yoc)
                                            YT_te_pw += np.einsum("nwo,nwp->wop", Yoc, Ytc)
                                            TT_te_tr_v += np.sum(Ytc * Ytc, axis=(0, 2))
                                        if coh_k == "i2":
                                            dig_exact_mses.append(dig_sq_err_acc / float(n_te_pb * 12 * 25))
                                            dig_exact_maxabs.append(dig_max_abs)
                                        readout_stats[coh_k].append({
                                            "F26Yt_tr": F26Yt_tr, "F26Yo_tr": F26Yo_tr,
                                            "YY_tr_pw": YY_tr_pw, "YT_tr_pw": YT_tr_pw,
                                            "v_tr_unit_mean": v_tr_unit_sum / float(n_tr_pb),
                                            "F26Yt_te": F26Yt_te, "F26Yo_te": F26Yo_te,
                                            "YY_te_pw": YY_te_pw, "YT_te_pw": YT_te_pw,
                                            "TT_te_tr_mean": TT_te_tr_v / float(n_te_pb),
                                            "v_te_unit_mean": v_te_unit_sum / float(n_te_pb),
                                        })

                                        # Exact P=1e10 closed-form estimators from sufficient statistics
                                        v_tr_sum = v_tr_unit_sum / p_wl_1e10
                                        v_te_mean = (v_te_unit_sum / float(n_te_pb)) / p_wl_1e10
                                        c_wl = np.maximum(np.sum(YtYo_tr, axis=1) / np.sum(Yo2_tr + v_tr_sum, axis=1), 0.0)
                                        r_sc.append(float(np.mean(
                                            Yt2_te / float(n_te_pb)
                                            - 2.0 * c_wl[:, None] * (YtYo_te / float(n_te_pb))
                                            + (c_wl[:, None] ** 2) * (Yo2_te / float(n_te_pb) + v_te_mean)
                                        )))
                                        mt_y = FYt_tr[0] / float(n_tr_pb)
                                        mo_y = FYo_tr[0] / float(n_tr_pb)
                                        cov_ty = YtYo_tr / float(n_tr_pb) - mt_y * mo_y
                                        var_yo = Yo2_tr / float(n_tr_pb) - (mo_y ** 2) + (v_tr_sum / float(n_tr_pb))
                                        s_wl = np.mean(cov_ty, axis=1) / np.mean(var_yo, axis=1)
                                        b_wo = mt_y - s_wl[:, None] * mo_y
                                        mse_lin_te = (
                                            Yt2_te / float(n_te_pb)
                                            + (s_wl[:, None] ** 2) * (Yo2_te / float(n_te_pb) + v_te_mean)
                                            + (b_wo ** 2)
                                            - 2.0 * s_wl[:, None] * (YtYo_te / float(n_te_pb))
                                            - 2.0 * b_wo * (FYt_te[0] / float(n_te_pb))
                                            + 2.0 * s_wl[:, None] * b_wo * (FYo_te[0] / float(n_te_pb))
                                        )
                                        r_lin.append(float(np.mean(mse_lin_te)))
                                        # Unknown-E train-mean-scaled readout (#3)
                                        mz_y = Z_tr_sum / float(n_tr_pb)
                                        cov_tz = YtZ_tr_sum / float(n_tr_pb) - mt_y * mz_y
                                        vz_tr_sum = vz_tr_unit_sum / p_wl_1e10
                                        vz_te_mean = (vz_te_unit_sum / float(n_te_pb)) / p_wl_1e10
                                        var_zz = Z2_tr_sum / float(n_tr_pb) - (mz_y ** 2) + (vz_tr_sum / float(n_tr_pb))
                                        s_wl_u = np.mean(cov_tz, axis=1) / np.mean(var_zz, axis=1)
                                        b_wo_u = mt_y - s_wl_u[:, None] * mz_y
                                        mse_unkE_te = (
                                            Yt2_te / float(n_te_pb)
                                            + (s_wl_u[:, None] ** 2) * (Z2_te_sum / float(n_te_pb) + vz_te_mean)
                                            + (b_wo_u ** 2)
                                            - 2.0 * s_wl_u[:, None] * (YtZ_te_sum / float(n_te_pb))
                                            - 2.0 * b_wo_u * (FYt_te[0] / float(n_te_pb))
                                            + 2.0 * s_wl_u[:, None] * b_wo_u * (Z_te_sum / float(n_te_pb))
                                        )
                                        r_unkE.append(float(np.mean(mse_unkE_te)))
                                        mse_nom_te = Yt2_te / float(n_te_pb) - 2.0 * mt_y * (FYt_te[0] / float(n_te_pb)) + (mt_y ** 2)
                                        no_m_l.append(float(np.mean(mse_nom_te)))

                                        # General subset OLS for [1, E], [1, E, S25], [1, E, S25, C9] (#3)
                                        def _subset_ols_mse(feat_idx: list[int], p_tot_val: float) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
                                            k_d = len(feat_idx)
                                            G_tr = FF_tr[np.ix_(feat_idx, feat_idx)]
                                            G_te = FF_te[np.ix_(feat_idx, feat_idx)]
                                            Ft_sub_tr = FYt_tr[feat_idx].reshape(k_d, 300)
                                            Fo_sub_tr = FYo_tr[feat_idx].reshape(k_d, 300)
                                            Ft_sub_te = FYt_te[feat_idx].reshape(k_d, 300)
                                            Fo_sub_te = FYo_te[feat_idx].reshape(k_d, 300)
                                            B_t = np.linalg.solve(G_tr, Ft_sub_tr).reshape(k_d, 12, 25)
                                            B_o = np.linalg.solve(G_tr, Fo_sub_tr).reshape(k_d, 12, 25)
                                            # No-optics MSE
                                            quad_no = np.einsum("dwo,de,ewo->wo", B_t, G_te, B_t)
                                            cross_no = np.einsum("dwo,dwo->wo", B_t, Ft_sub_te.reshape(k_d, 12, 25))
                                            mse_no = float(np.mean((Yt2_te - 2.0 * cross_no + quad_no) / float(n_te_pb)))
                                            # Optics + features MSE
                                            proj_to = np.einsum("dwo,dwo->wo", Ft_sub_tr.reshape(k_d, 12, 25), B_o)
                                            proj_oo = np.einsum("dwo,dwo->wo", Fo_sub_tr.reshape(k_d, 12, 25), B_o)
                                            p_wl_v = p_tot_val / 12.0
                                            num_s = np.sum(YtYo_tr - proj_to, axis=1)
                                            den_s = np.sum(Yo2_tr - proj_oo + (v_tr_unit_sum / p_wl_v), axis=1)
                                            s_sub = num_s / den_s
                                            B_opt = B_t - s_sub[None, :, None] * B_o
                                            quad_op = np.einsum("dwo,de,ewo->wo", B_opt, G_te, B_opt)
                                            cross_yt = np.einsum("dwo,dwo->wo", B_opt, Ft_sub_te.reshape(k_d, 12, 25))
                                            cross_yo = np.einsum("dwo,dwo->wo", B_opt, Fo_sub_te.reshape(k_d, 12, 25))
                                            v_te_cur = (v_te_unit_sum / float(n_te_pb)) / p_wl_v
                                            mse_op = float(np.mean(
                                                (Yt2_te + (s_sub[:, None] ** 2) * Yo2_te - 2.0 * s_sub[:, None] * YtYo_te + quad_op - 2.0 * cross_yt + 2.0 * s_sub[:, None] * cross_yo) / float(n_te_pb)
                                                + (s_sub[:, None] ** 2) * v_te_cur
                                            ))
                                            return mse_no, mse_op, s_sub, B_opt, B_t

                                        no_e_v, kn_e_v, s_oe, B_opt_e, B_no_e = _subset_ols_mse([0, 1], 1.0e10)
                                        no_m_s25, kn_s25, _, _, _ = _subset_ols_mse([0, 1, 2], 1.0e10)
                                        no_c9, kn_c9, _, _, _ = _subset_ols_mse([0, 1, 2, 3], 1.0e10)
                                        no_e_l.append(no_e_v)
                                        r_kn.append(kn_e_v)
                                        fs_no_map["energy_only"].append(no_e_v)
                                        fs_opt_map["energy_only"].append(kn_e_v)
                                        fs_no_map["energy_plus_sum25"].append(no_m_s25)
                                        fs_opt_map["energy_plus_sum25"].append(kn_s25)
                                        fs_no_map["energy_plus_sum25_plus_center3x3"].append(no_c9)
                                        fs_opt_map["energy_plus_sum25_plus_center3x3"].append(kn_c9)
                                        mnist_tr_weights[coh_k].append({
                                            "At_k": At_k, "Ah_k": Ah_k, "s_oe": s_oe,
                                            "b_wo2": B_opt_e[0], "g_wo": B_opt_e[1],
                                            "bE_no": B_no_e[0], "cE_no": B_no_e[1],
                                        })
                                        cal_bisect_seeds[coh_k].append({
                                            "Yt2_te": Yt2_te, "Yo2_te": Yo2_te, "YtYo_te": YtYo_te, "v_te_unit_sum": v_te_unit_sum,
                                            "FYt_te": FYt_te, "FYo_te": FYo_te,
                                            "mt_y": mt_y, "mo_y": mo_y, "cov_ty": cov_ty,
                                            "var_yo_nless": Yo2_tr / float(n_tr_pb) - (mo_y ** 2),
                                            "v_tr_unit_mean": v_tr_unit_sum / float(n_tr_pb),
                                            "B_t_e": np.linalg.solve(FF_tr[:2, :2], FYt_tr[:2].reshape(2, 300)).reshape(2, 12, 25),
                                            "B_o_e": np.linalg.solve(FF_tr[:2, :2], FYo_tr[:2].reshape(2, 300)).reshape(2, 12, 25),
                                            "num_s_e": np.sum(YtYo_tr - np.einsum("dwo,dwo->wo", FYt_tr[:2], np.linalg.solve(FF_tr[:2, :2], FYo_tr[:2].reshape(2, 300)).reshape(2, 12, 25)), axis=1),
                                            "den_s_nless_e": np.sum(Yo2_tr - np.einsum("dwo,dwo->wo", FYo_tr[:2], np.linalg.solve(FF_tr[:2, :2], FYo_tr[:2].reshape(2, 300)).reshape(2, 12, 25)), axis=1),
                                            "v_tr_unit_sum": v_tr_unit_sum,
                                        })

                                    no_e_m = float(sum(no_e_l) / len(no_e_l))
                                    kn_m = float(sum(r_kn) / len(r_kn))
                                    est_mn[coh_k] = {
                                        "train_per_wl_nonneg_scale": float(sum(r_sc) / len(r_sc)),
                                        "train_per_wl_slope_out_intercept": float(sum(r_lin) / len(r_lin)),
                                        "unknown_E_train_mean_scaled": float(sum(r_unkE) / len(r_unkE)),
                                        "no_optics_train_mean": float(sum(no_m_l) / len(no_m_l)),
                                        "no_optics_known_energy_linear": no_e_m,
                                        "optics_plus_known_energy_linear": kn_m,
                                        "optics_vs_known_energy_pct": 100.0 * (kn_m / no_e_m - 1.0),
                                    }
                                    for fk_s in fs_no_map:
                                        if fk_s not in feat_sens:
                                            feat_sens[fk_s] = {"no_optics": float(sum(fs_no_map[fk_s]) / len(fs_no_map[fk_s]))}
                                        feat_sens[fk_s][f"{coh_k}_plus_optics"] = float(sum(fs_opt_map[fk_s]) / len(fs_opt_map[fk_s]))
                                est_mn["i2_vs_i3b_optics_plus_energy_pct"] = 100.0 * (
                                    est_mn["i2"]["optics_plus_known_energy_linear"] / est_mn["i3b"]["optics_plus_known_energy_linear"] - 1.0
                                )
                                pb_ds["mnist_p1e10_estimators"] = est_mn
                                pb_ds["mnist_input_feature_sensitivity_p1e10"] = feat_sens

                                # Calibrated-readout crossover photons P* (wl_slope_out_intercept & optics_plus_known_energy) (#4)
                                def _cal_mse_pair(mode_c: str, logp: float) -> tuple[float, float]:
                                    p_tot_c = 10.0 ** logp
                                    p_wl_c = p_tot_c / 12.0
                                    vals_c = {}
                                    for coh_c in ("i2", "i3b"):
                                        acc_c = 0.0
                                        for st_c in cal_bisect_seeds[coh_c]:
                                            v_te_c = (st_c["v_te_unit_sum"] / float(n_te_pb)) / p_wl_c
                                            if mode_c == "lin":
                                                s_c = np.mean(st_c["cov_ty"], axis=1) / np.mean(st_c["var_yo_nless"] + st_c["v_tr_unit_mean"] / p_wl_c, axis=1)
                                                b_c = st_c["mt_y"] - s_c[:, None] * st_c["mo_y"]
                                                acc_c += float(np.mean(
                                                    st_c["Yt2_te"] / float(n_te_pb)
                                                    + (s_c[:, None] ** 2) * (st_c["Yo2_te"] / float(n_te_pb) + v_te_c)
                                                    + (b_c ** 2)
                                                    - 2.0 * s_c[:, None] * (st_c["YtYo_te"] / float(n_te_pb))
                                                    - 2.0 * b_c * (st_c["FYt_te"][0] / float(n_te_pb))
                                                    + 2.0 * s_c[:, None] * b_c * (st_c["FYo_te"][0] / float(n_te_pb))
                                                ))
                                            else:
                                                s_c = st_c["num_s_e"] / (st_c["den_s_nless_e"] + np.sum(st_c["v_tr_unit_sum"], axis=1) / p_wl_c)
                                                B_opt_c = st_c["B_t_e"] - s_c[None, :, None] * st_c["B_o_e"]
                                                quad_c = np.einsum("dwo,de,ewo->wo", B_opt_c, FF_te[:2, :2], B_opt_c)
                                                cr_t_c = np.einsum("dwo,dwo->wo", B_opt_c, st_c["FYt_te"][:2])
                                                cr_o_c = np.einsum("dwo,dwo->wo", B_opt_c, st_c["FYo_te"][:2])
                                                acc_c += float(np.mean(
                                                    (st_c["Yt2_te"] + (s_c[:, None] ** 2) * st_c["Yo2_te"] - 2.0 * s_c[:, None] * st_c["YtYo_te"] + quad_c - 2.0 * cr_t_c + 2.0 * s_c[:, None] * cr_o_c) / float(n_te_pb)
                                                    + (s_c[:, None] ** 2) * v_te_c
                                                ))
                                        vals_c[coh_c] = acc_c / len(cal_bisect_seeds[coh_c])
                                    return vals_c["i2"], vals_c["i3b"]

                                def _cal_mse_diff(mode_c: str, logp: float) -> float:
                                    m2_c, m3_c = _cal_mse_pair(mode_c, logp)
                                    return m3_c - m2_c

                                def _fit_readout_weights(st_r: dict[str, Any], P_mat: np.ndarray, readout_kind: str, p_tot_cal: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
                                    p_wl_r = p_tot_cal / 12.0
                                    k_f = P_mat.shape[1]
                                    G_tr_r = P_mat.T @ (FF26_tr / float(n_tr_pb)) @ P_mat
                                    Ft_tr_r = (P_mat.T @ (st_r["F26Yt_tr"] / float(n_tr_pb)).reshape(26, 300)).reshape(k_f, 12, 25)
                                    Fo_tr_r = (P_mat.T @ (st_r["F26Yo_tr"] / float(n_tr_pb)).reshape(26, 300)).reshape(k_f, 12, 25)
                                    B_t_r = np.linalg.solve(G_tr_r, Ft_tr_r.reshape(k_f, 300)).reshape(k_f, 12, 25)
                                    B_o_r = np.linalg.solve(G_tr_r, Fo_tr_r.reshape(k_f, 300)).reshape(k_f, 12, 25)
                                    YY_tr_m = st_r["YY_tr_pw"] / float(n_tr_pb)
                                    YT_tr_m = st_r["YT_tr_pw"] / float(n_tr_pb)
                                    v_tr_m = st_r["v_tr_unit_mean"] / p_wl_r
                                    W_list_r, B_opt_list_r = [], []
                                    for w_r in range(12):
                                        res_yy = YY_tr_m[w_r] - (Fo_tr_r[:, w_r, :].T @ B_o_r[:, w_r, :]) + np.diag(v_tr_m[w_r])
                                        res_yt = YT_tr_m[w_r] - (Fo_tr_r[:, w_r, :].T @ B_t_r[:, w_r, :])
                                        if readout_kind == "no_optics":
                                            W_w = np.zeros((25, 25), dtype=np.float64)
                                        elif readout_kind == "wl_sum_1scalar":
                                            W_w = np.ones((25, 1), dtype=np.float64) @ (res_yt.sum(axis=0)[None, :] / res_yy.sum())
                                        elif readout_kind == "shared_wl_slope":
                                            W_w = np.eye(25, dtype=np.float64) * (float(np.trace(res_yt)) / float(np.trace(res_yy)))
                                        elif readout_kind == "per_output_slope":
                                            W_w = np.diag(np.diag(res_yt) / np.diag(res_yy))
                                        else:
                                            W_w = np.linalg.solve(res_yy, res_yt)
                                        B_opt_w = B_t_r[:, w_r, :] - (B_o_r[:, w_r, :] @ W_w)
                                        W_list_r.append(W_w)
                                        B_opt_list_r.append(B_opt_w)
                                    return W_list_r, B_opt_list_r

                                def _eval_frozen_readout_mse(st_r: dict[str, Any], P_mat: np.ndarray, W_list_r: list[np.ndarray], B_opt_list_r: list[np.ndarray], p_tot_eval: float) -> float:
                                    p_wl_r = p_tot_eval / 12.0
                                    k_f = P_mat.shape[1]
                                    G_te_r = P_mat.T @ (FF26_te / float(n_te_pb)) @ P_mat
                                    Ft_te_r = (P_mat.T @ (st_r["F26Yt_te"] / float(n_te_pb)).reshape(26, 300)).reshape(k_f, 12, 25)
                                    Fo_te_r = (P_mat.T @ (st_r["F26Yo_te"] / float(n_te_pb)).reshape(26, 300)).reshape(k_f, 12, 25)
                                    YY_te_m = st_r["YY_te_pw"] / float(n_te_pb)
                                    YT_te_m = st_r["YT_te_pw"] / float(n_te_pb)
                                    v_te_m = st_r["v_te_unit_mean"] / p_wl_r
                                    tot_mse_r = 0.0
                                    for w_r in range(12):
                                        W_w = W_list_r[w_r]
                                        B_opt_w = B_opt_list_r[w_r]
                                        yy_te_noisy = YY_te_m[w_r] + np.diag(v_te_m[w_r])
                                        mse_w = (
                                            st_r["TT_te_tr_mean"][w_r]
                                            - 2.0 * float(np.sum(B_opt_w * Ft_te_r[:, w_r, :]))
                                            - 2.0 * float(np.sum(W_w * YT_te_m[w_r]))
                                            + float(np.sum(B_opt_w * (G_te_r @ B_opt_w)))
                                            + 2.0 * float(np.sum(B_opt_w * (Fo_te_r[:, w_r, :] @ W_w)))
                                            + float(np.sum(W_w * (yy_te_noisy @ W_w)))
                                        ) / 25.0
                                        tot_mse_r += mse_w
                                    return float(tot_mse_r / 12.0)

                                def _eval_readout_mse(st_r: dict[str, Any], P_mat: np.ndarray, readout_kind: str, p_tot_val: float) -> float:
                                    W_list_r, B_opt_list_r = _fit_readout_weights(st_r, P_mat, readout_kind, p_tot_val)
                                    return _eval_frozen_readout_mse(st_r, P_mat, W_list_r, B_opt_list_r, p_tot_val)

                                def _bisect_pstar(mode_c: str, seed_idx: int | None = None) -> tuple[float | None, str]:
                                    if mode_c in ("lin", "eng"):
                                        def _eval_pair_se(lp: float) -> tuple[float, float]:
                                            if seed_idx is None:
                                                return _cal_mse_pair(mode_c, lp)
                                            p_tot_c = 10.0 ** lp
                                            p_wl_c = p_tot_c / 12.0
                                            vals_s = {}
                                            for coh_c in ("i2", "i3b"):
                                                st_c = cal_bisect_seeds[coh_c][seed_idx]
                                                v_te_c = (st_c["v_te_unit_sum"] / float(n_te_pb)) / p_wl_c
                                                s_c = st_c["num_s_e"] / (st_c["den_s_nless_e"] + np.sum(st_c["v_tr_unit_sum"], axis=1) / p_wl_c)
                                                B_opt_c = st_c["B_t_e"] - s_c[None, :, None] * st_c["B_o_e"]
                                                quad_c = np.einsum("dwo,de,ewo->wo", B_opt_c, FF_te[:2, :2], B_opt_c)
                                                cr_t_c = np.einsum("dwo,dwo->wo", B_opt_c, st_c["FYt_te"][:2])
                                                cr_o_c = np.einsum("dwo,dwo->wo", B_opt_c, st_c["FYo_te"][:2])
                                                vals_s[coh_c] = float(np.mean(
                                                    (st_c["Yt2_te"] + (s_c[:, None] ** 2) * st_c["Yo2_te"] - 2.0 * s_c[:, None] * st_c["YtYo_te"] + quad_c - 2.0 * cr_t_c + 2.0 * s_c[:, None] * cr_o_c) / float(n_te_pb)
                                                    + (s_c[:, None] ** 2) * v_te_c
                                                ))
                                            return vals_s["i2"], vals_s["i3b"]
                                        return _bracket_and_bisect_log10(
                                            lambda lp: (_eval_pair_se(lp)[1] - _eval_pair_se(lp)[0]),
                                            scale_fn=lambda lp: max(_eval_pair_se(lp)),
                                            allow_expand=True,
                                        )
                                    def _eval_pair_25(lp: float) -> tuple[float, float]:
                                        p_tot_c = 10.0 ** lp
                                        idxs = [seed_idx] if seed_idx is not None else [0, 1, 2]
                                        m2 = sum(_eval_readout_mse(readout_stats["i2"][si], P26_energy, "all25_pixels_per_wl", p_tot_c) for si in idxs) / len(idxs)
                                        m3 = sum(_eval_readout_mse(readout_stats["i3b"][si], P26_energy, "all25_pixels_per_wl", p_tot_c) for si in idxs) / len(idxs)
                                        return m2, m3
                                    return _bracket_and_bisect_log10(
                                        lambda lp: (_eval_pair_25(lp)[1] - _eval_pair_25(lp)[0]),
                                        scale_fn=lambda lp: max(_eval_pair_25(lp)),
                                        allow_expand=True,
                                    )

                                # Verify closed-form _eval_readout_mse parity & store 5-readout (+vs No-Optics #6) + 4-feature ladders (#5)
                                arch_sens: dict[str, Any] = {}
                                for rk_nm in ("no_optics", "wl_sum_1scalar", "shared_wl_slope", "per_output_slope", "all25_pixels_per_wl"):
                                    m_i2_a = float(sum(_eval_readout_mse(st_r, P26_energy, rk_nm, 1.0e10) for st_r in readout_stats["i2"]) / 3.0)
                                    m_i3_a = float(sum(_eval_readout_mse(st_r, P26_energy, rk_nm, 1.0e10) for st_r in readout_stats["i3b"]) / 3.0)
                                    if rk_nm == "no_optics":
                                        no_e_arch_base = m_i2_a
                                    arch_sens[rk_nm] = {
                                        "i2_mse": m_i2_a,
                                        "i3b_mse": m_i3_a,
                                        "i2_vs_i3b_pct": float(100.0 * (m_i2_a / m_i3_a - 1.0)),
                                        "i2_vs_no_optics_pct": float(100.0 * (m_i2_a / no_e_arch_base - 1.0)),
                                        "i3b_vs_no_optics_pct": float(100.0 * (m_i3_a / no_e_arch_base - 1.0)),
                                    }
                                assert abs(arch_sens["shared_wl_slope"]["i2_mse"] - est_mn["i2"]["optics_plus_known_energy_linear"]) <= 1.0e-11
                                assert abs(arch_sens["shared_wl_slope"]["i3b_mse"] - est_mn["i3b"]["optics_plus_known_energy_linear"]) <= 1.0e-11
                                assert abs(arch_sens["no_optics"]["i2_mse"] - est_mn["i2"]["no_optics_known_energy_linear"]) <= 1.0e-11
                                pb_ds["mnist_readout_architecture_sensitivity_p1e10"] = arch_sens

                                feat_ladder: dict[str, Any] = {}
                                for fn_nm, P_f_mat in (("energy_1", P26_energy), ("rows_5", P26_rows), ("rows_cols_9", P26_rowcol), ("cells_25", P26_cells)):
                                    no_f = float(sum(_eval_readout_mse(st_r, P_f_mat, "no_optics", 1.0e10) for st_r in readout_stats["i2"]) / 3.0)
                                    i2_f = float(sum(_eval_readout_mse(st_r, P_f_mat, "shared_wl_slope", 1.0e10) for st_r in readout_stats["i2"]) / 3.0)
                                    i3_f = float(sum(_eval_readout_mse(st_r, P_f_mat, "shared_wl_slope", 1.0e10) for st_r in readout_stats["i3b"]) / 3.0)
                                    feat_ladder[fn_nm] = {
                                        "no_optics": no_f,
                                        "i2_plus_optics": i2_f,
                                        "i3b_plus_optics": i3_f,
                                        "i2_vs_no_optics_pct": float(100.0 * (i2_f / no_f - 1.0)),
                                        "i3b_vs_no_optics_pct": float(100.0 * (i3_f / no_f - 1.0)),
                                    }
                                feat_ladder["direct_exact_digital_operator_mse"] = float(sum(dig_exact_mses) / len(dig_exact_mses))
                                feat_ladder["direct_exact_digital_operator_max_abs_diff"] = float(max(dig_exact_maxabs))
                                pb_ds["mnist_spatial_feature_ladder_p1e10"] = feat_ladder

                                p_lin_cal, st_lin_cal = _bisect_pstar("lin")
                                p_eng_cal, st_eng_cal = _bisect_pstar("eng")
                                p_all25_cal, st_all25_cal = _bisect_pstar("all25")
                                per_seed_eng_p = [_bisect_pstar("eng", si)[0] for si in range(3)]
                                per_seed_a25_p = [_bisect_pstar("all25", si)[0] for si in range(3)]

                                # Dense log10(P) grid scan [8.0, 20.0] step 0.05 (241 pts) for per-budget refitted readouts (#7)
                                dense_grid_lp = [round(8.0 + 0.05 * gi, 4) for gi in range(241)]
                                dense_scan_res: dict[str, Any] = {}
                                for mode_g, p_bis_g in (("wl_slope_out_intercept", p_lin_cal), ("optics_plus_known_energy", p_eng_cal), ("all25_plus_known_energy", p_all25_cal)):
                                    g_diffs: list[float] = []
                                    for lp_g in dense_grid_lp:
                                        if mode_g == "wl_slope_out_intercept":
                                            m2_g, m3_g = _cal_mse_pair("lin", lp_g)
                                        elif mode_g == "optics_plus_known_energy":
                                            m2_g, m3_g = _cal_mse_pair("eng", lp_g)
                                        else:
                                            p_g_v = 10.0 ** lp_g
                                            m2_g = sum(_eval_readout_mse(readout_stats["i2"][si], P26_energy, "all25_pixels_per_wl", p_g_v) for si in range(3)) / 3.0
                                            m3_g = sum(_eval_readout_mse(readout_stats["i3b"][si], P26_energy, "all25_pixels_per_wl", p_g_v) for si in range(3)) / 3.0
                                        g_diffs.append(float(m3_g - m2_g))
                                    sc_brackets = []
                                    for gi in range(len(dense_grid_lp) - 1):
                                        if g_diffs[gi] == 0.0 or (g_diffs[gi] * g_diffs[gi + 1] < 0.0):
                                            sc_brackets.append([float(dense_grid_lp[gi]), float(dense_grid_lp[gi + 1])])
                                    assert len(sc_brackets) == 1, f"Expected unique sign change for {mode_g}, got {sc_brackets}"
                                    assert p_bis_g is not None and (sc_brackets[0][0] <= math.log10(p_bis_g) <= sc_brackets[0][1])
                                    dec_map = {}
                                    for d_exp in (10, 11, 12, 14, 16):
                                        idx_d = int(round((float(d_exp) - 8.0) / 0.05))
                                        dec_map[f"1e{d_exp}"] = float(g_diffs[idx_d])
                                    dense_scan_res[mode_g] = {
                                        "grid_log10_min": 8.0,
                                        "grid_log10_max": 20.0,
                                        "grid_step": 0.05,
                                        "n_grid_points": len(dense_grid_lp),
                                        "n_sign_changes": len(sc_brackets),
                                        "sign_change_bracket_log10": sc_brackets[0],
                                        "diff_i3b_minus_i2_at_decades": dec_map,
                                    }

                                # Paired test-image bootstrap (2,000 draws, seed 91821) for shared-slope + known-E crossover (#8)
                                E_te_boot = E_te_pb.astype(np.float64)
                                F_te2_boot = F_te_full[:, :2].astype(np.float64)
                                n_te_int = int(n_te_pb)
                                cheb_n = 17
                                lp_b_lo, lp_b_hi = 13.80, 14.30
                                cheb_nodes = [
                                    0.5 * (lp_b_lo + lp_b_hi) + 0.5 * (lp_b_hi - lp_b_lo) * math.cos(math.pi * (2 * j_c + 1) / (2 * cheb_n))
                                    for j_c in range(cheb_n)
                                ]
                                all_lp_evals = list(cheb_nodes) + [10.0, 14.0]
                                mean_img_mat: dict[str, np.ndarray] = {}
                                for coh_b, rows_b in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                    acc_mat = np.zeros((n_te_int, len(all_lp_evals)), dtype=np.float64)
                                    for si_b, r_b in enumerate(rows_b):
                                        st_b = cal_bisect_seeds[coh_b][si_b]
                                        with np.load(BASE / r_b["optics_npz_relpath"]) as z_b:
                                            At_b = z_b["A_target_c128"].astype(np.complex128)
                                            Ah_b = z_b["A_hat_c128"].astype(np.complex128)
                                        Yt_all = _int_sq_dgemm(X_te_pb, At_b)
                                        Yo_all = _int_sq_dgemm(X_te_pb, Ah_b)
                                        for li_b, lp_val in enumerate(all_lp_evals):
                                            p_wl_v = (10.0 ** lp_val) / 12.0
                                            s_b = st_b["num_s_e"] / (st_b["den_s_nless_e"] + np.sum(st_b["v_tr_unit_sum"], axis=1) / p_wl_v)
                                            B_opt_b = st_b["B_t_e"] - s_b[None, :, None] * st_b["B_o_e"]
                                            base_b = np.einsum("nd,dwo->nwo", F_te2_boot, B_opt_b)
                                            pred_b = base_b + s_b[None, :, None] * Yo_all
                                            err_b = (Yt_all - pred_b) ** 2 + (s_b[None, :, None] ** 2) * (E_te_boot[:, None, None] * Yo_all / p_wl_v)
                                            acc_mat[:, li_b] += np.mean(err_b, axis=(1, 2))
                                        del Yt_all, Yo_all, At_b, Ah_b
                                    mean_img_mat[coh_b] = acc_mat / 3.0
                                diff_all_evals = mean_img_mat["i3b"] - mean_img_mat["i2"]
                                diff_at_nodes = diff_all_evals[:, :cheb_n]
                                diff_boot_1e10 = diff_all_evals[:, cheb_n]
                                diff_boot_1e14 = diff_all_evals[:, cheb_n + 1]
                                u_nodes = 2.0 * (np.asarray(cheb_nodes, dtype=np.float64) - lp_b_lo) / (lp_b_hi - lp_b_lo) - 1.0
                                V_cheb = np.cos(np.arccos(u_nodes)[:, None] * np.arange(cheb_n)[None, :])
                                poly_coefs = np.linalg.solve(V_cheb, diff_at_nodes.T)  # (cheb_n, 10000)

                                rng_bt = np.random.default_rng(91821)
                                n_boot_eng = 2000
                                idx_bt = rng_bt.integers(0, n_te_int, size=(n_boot_eng, n_te_int))
                                W_bt = np.zeros((n_boot_eng, n_te_int), dtype=np.float64)
                                for bi_r in range(n_boot_eng):
                                    W_bt[bi_r] = np.bincount(idx_bt[bi_r], minlength=n_te_int) / float(n_te_int)
                                C_bt = W_bt @ poly_coefs.T  # (n_boot_eng, cheb_n)
                                def _eval_cheb_bt(lp_arr: np.ndarray) -> np.ndarray:
                                    u_arr = np.clip(2.0 * (lp_arr - lp_b_lo) / (lp_b_hi - lp_b_lo) - 1.0, -1.0, 1.0)
                                    th_arr = np.arccos(u_arr)
                                    T_mat = np.cos(th_arr[:, None] * np.arange(cheb_n)[None, :])
                                    return np.sum(C_bt * T_mat, axis=1)
                                lo_bt = np.full(n_boot_eng, lp_b_lo, dtype=np.float64)
                                hi_bt = np.full(n_boot_eng, lp_b_hi, dtype=np.float64)
                                f_lo_bt = _eval_cheb_bt(lo_bt)
                                f_hi_bt = _eval_cheb_bt(hi_bt)
                                assert np.all(f_lo_bt > 0.0) and np.all(f_hi_bt < 0.0), "Bootstrap root bracket check failed"
                                for _ in range(55):
                                    mid_bt = 0.5 * (lo_bt + hi_bt)
                                    f_mid_bt = _eval_cheb_bt(mid_bt)
                                    pos_m = f_mid_bt > 0.0
                                    lo_bt = np.where(pos_m, mid_bt, lo_bt)
                                    hi_bt = np.where(pos_m, hi_bt, mid_bt)
                                boot_pstar_vals = 10.0 ** (0.5 * (lo_bt + hi_bt))
                                boot_d10_vals = W_bt @ diff_boot_1e10
                                boot_d14_vals = W_bt @ diff_boot_1e14
                                paired_boot_eng = {
                                    "n_draws": n_boot_eng,
                                    "rng_seed": 91821,
                                    "pstar_ci95_percentile": [float(np.percentile(boot_pstar_vals, 2.5)), float(np.percentile(boot_pstar_vals, 97.5))],
                                    "pstar_boot_mean": float(np.mean(boot_pstar_vals)),
                                    "diff_p1e10_ci95_percentile": [float(np.percentile(boot_d10_vals, 2.5)), float(np.percentile(boot_d10_vals, 97.5))],
                                    "diff_p1e14_ci95_percentile": [float(np.percentile(boot_d14_vals, 2.5)), float(np.percentile(boot_d14_vals, 97.5))],
                                }

                                # Single-budget frozen-weight calibration controls P0 in {1e10, 1e12, 1e14} (#4/#12 exact analytic 1/P)
                                single_p0_cal: dict[str, Any] = {}
                                for p0_lbl, p0_val in (("p0_1e10", 1.0e10), ("p0_1e12", 1.0e12), ("p0_1e14", 1.0e14)):
                                    fr_w2 = [_fit_readout_weights(st_r, P26_energy, "shared_wl_slope", p0_val) for st_r in readout_stats["i2"]]
                                    fr_w3 = [_fit_readout_weights(st_r, P26_energy, "shared_wl_slope", p0_val) for st_r in readout_stats["i3b"]]
                                    nless_2 = float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, math.inf) for st_r, (wl_f, bl_f) in zip(readout_stats["i2"], fr_w2)) / 3.0)
                                    nless_3 = float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, math.inf) for st_r, (wl_f, bl_f) in zip(readout_stats["i3b"], fr_w3)) / 3.0)
                                    m1e10_2 = float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, 1.0e10) for st_r, (wl_f, bl_f) in zip(readout_stats["i2"], fr_w2)) / 3.0)
                                    m1e10_3 = float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, 1.0e10) for st_r, (wl_f, bl_f) in zip(readout_stats["i3b"], fr_w3)) / 3.0)
                                    pstar_fr0, st_fr0 = _safe_lin_cross_positive(m1e10_3 - nless_3, m1e10_2 - nless_2, nless_2, nless_3)
                                    single_p0_cal[p0_lbl] = {
                                        "p0": p0_val,
                                        "pstar": pstar_fr0,
                                        "status": st_fr0,
                                        "i2_noiseless_mse": nless_2,
                                        "i3b_noiseless_mse": nless_3,
                                        "i2_var_coef_at_1e10": m1e10_2 - nless_2,
                                        "i3b_var_coef_at_1e10": m1e10_3 - nless_3,
                                        "i2_mse_at_p1e14": float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, 1.0e14) for st_r, (wl_f, bl_f) in zip(readout_stats["i2"], fr_w2)) / 3.0),
                                        "i3b_mse_at_p1e14": float(sum(_eval_frozen_readout_mse(st_r, P26_energy, wl_f, bl_f, 1.0e14) for st_r, (wl_f, bl_f) in zip(readout_stats["i3b"], fr_w3)) / 3.0),
                                    }

                                pb_ds["mnist_calibrated_readout_crossover_photons"] = {
                                    "wl_slope_out_intercept_pstar": p_lin_cal,
                                    "optics_plus_known_energy_pstar": p_eng_cal,
                                    "per_seed_optics_plus_known_energy_pstar": per_seed_eng_p,
                                    "all25_plus_known_energy_pstar": p_all25_cal,
                                    "per_seed_all25_plus_known_energy_pstar": per_seed_a25_p,
                                    "dense_log10_grid_scan": dense_scan_res,
                                    "paired_test_image_bootstrap_eng": paired_boot_eng,
                                    "status": {
                                        "wl_slope_out_intercept": st_lin_cal,
                                        "optics_plus_known_energy": st_eng_cal,
                                        "all25_plus_known_energy": st_all25_cal,
                                    },
                                    "single_budget_frozen_p0": single_p0_cal,
                                }

                                # Deterministic finite-frame Poisson exposure calibration (n in {64, 256, 1024}, 12 draws, +4-fold CV shrinkage #7)
                                fin_cal: dict[str, Any] = {}
                                ff_mat_ops: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
                                for coh_ff, rows_ff in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                    ff_mat_ops[coh_ff] = []
                                    for r_ff in rows_ff:
                                        with np.load(BASE / r_ff["optics_npz_relpath"]) as z_ff:
                                            ff_mat_ops[coh_ff].append((
                                                int(r_ff["seed"]),
                                                z_ff["A_target_c128"].astype(np.complex128),
                                                z_ff["A_hat_c128"].astype(np.complex128),
                                            ))
                                for n_fr in (64, 256, 1024):
                                    sh2_l, a25_2_l, sh3_l, a25_3_l = [], [], [], []
                                    cv2_l, h5_2_l, cv3_l, h5_3_l = [], [], [], []
                                    lam2_l, lam3_l = [], []
                                    win2_c, win3_c, shw2_c, shw3_c = 0, 0, 0, 0
                                    fold_idx_fr = np.arange(n_fr) % 4
                                    for j_fr in range(12):
                                        idx_fr = np.random.default_rng(6001 + j_fr).choice(n_tr_pb, size=n_fr, replace=False)
                                        X_sub_fr = X_tr_pb[idx_fr]
                                        E_sub_fr = E_tr_pb[idx_fr]
                                        F_sub_fr = F_tr_full[idx_fr, :2]
                                        G_sub_fr = F_sub_fr.T @ F_sub_fr
                                        m_per_dev = {}
                                        lams_dev: dict[str, list[float]] = {}
                                        for dev_i_fr, coh_ff in enumerate(("i2", "i3b")):
                                            d_sh, d_25, d_cv, d_h5, d_lams = [], [], [], [], []
                                            for si_fr, (sd_fr, At_ff, Ah_ff) in enumerate(ff_mat_ops[coh_ff]):
                                                Yt_ff = _int_sq_dgemm(X_sub_fr, At_ff)
                                                Yo_ff = _int_sq_dgemm(X_sub_fr, Ah_ff)
                                                Bt_ff = np.linalg.solve(G_sub_fr, np.einsum("nd,nwo->dwo", F_sub_fr, Yt_ff).reshape(2, 300)).reshape(2, 12, 25)
                                                Ws_sh_ff, Bs_sh_ff, Ws_25_ff, Bs_25_ff = [], [], [], []
                                                Ws_cv_ff, Bs_cv_ff, Ws_h5_ff, Bs_h5_ff = [], [], [], []
                                                for w_ff in range(12):
                                                    rng_p_ff = np.random.default_rng([6027, sd_fr, w_ff, j_fr, n_fr, dev_i_fr])
                                                    lam_ff = p_wl_1e10 * Yo_ff[:, w_ff, :] / E_sub_fr[:, None]
                                                    Y_obs_ff = rng_p_ff.poisson(lam_ff) * (E_sub_fr[:, None] / p_wl_1e10)
                                                    Bo_w_ff = np.linalg.solve(G_sub_fr, F_sub_fr.T @ Y_obs_ff)
                                                    R_o_ff = Y_obs_ff - F_sub_fr @ Bo_w_ff
                                                    R_t_ff = Yt_ff[:, w_ff, :] - F_sub_fr @ Bt_ff[:, w_ff, :]
                                                    s_sh_ff = float(np.sum(R_o_ff * R_t_ff)) / max(float(np.sum(R_o_ff * R_o_ff)), 1.0e-30)
                                                    W_sh_ff = np.eye(25, dtype=np.float64) * s_sh_ff
                                                    B_sh_ff = Bt_ff[:, w_ff, :] - (Bo_w_ff @ W_sh_ff)
                                                    Ws_sh_ff.append(W_sh_ff)
                                                    Bs_sh_ff.append(B_sh_ff)
                                                    W_25_ff, _, _, _ = np.linalg.lstsq(R_o_ff, R_t_ff, rcond=None)
                                                    B_25_ff = Bt_ff[:, w_ff, :] - (Bo_w_ff @ W_25_ff)
                                                    Ws_25_ff.append(W_25_ff)
                                                    Bs_25_ff.append(B_25_ff)
                                                    num_uv, den_uu = 0.0, 0.0
                                                    for k_fold in range(4):
                                                        va_m = fold_idx_fr == k_fold
                                                        tr_m = ~va_m
                                                        F_f_tr, F_f_va = F_sub_fr[tr_m], F_sub_fr[va_m]
                                                        G_f_tr = F_f_tr.T @ F_f_tr
                                                        Bt_f = np.linalg.solve(G_f_tr, F_f_tr.T @ Yt_ff[tr_m, w_ff, :])
                                                        Bo_f = np.linalg.solve(G_f_tr, F_f_tr.T @ Y_obs_ff[tr_m])
                                                        Ro_f = Y_obs_ff[tr_m] - F_f_tr @ Bo_f
                                                        Rt_f = Yt_ff[tr_m, w_ff, :] - F_f_tr @ Bt_f
                                                        s_f = float(np.sum(Ro_f * Rt_f)) / max(float(np.sum(Ro_f * Ro_f)), 1.0e-30)
                                                        W25_f, _, _, _ = np.linalg.lstsq(Ro_f, Rt_f, rcond=None)
                                                        pred_sh_va = F_f_va @ (Bt_f - s_f * Bo_f) + s_f * Y_obs_ff[va_m]
                                                        pred_25_va = F_f_va @ (Bt_f - Bo_f @ W25_f) + Y_obs_ff[va_m] @ W25_f
                                                        u_va = pred_25_va - pred_sh_va
                                                        v_va = Yt_ff[va_m, w_ff, :] - pred_sh_va
                                                        num_uv += float(np.sum(u_va * v_va))
                                                        den_uu += float(np.sum(u_va * u_va))
                                                    lam_cv = float(np.clip(num_uv / max(den_uu, 1.0e-30), 0.0, 1.0))
                                                    d_lams.append(lam_cv)
                                                    Ws_cv_ff.append((1.0 - lam_cv) * W_sh_ff + lam_cv * W_25_ff)
                                                    Bs_cv_ff.append((1.0 - lam_cv) * B_sh_ff + lam_cv * B_25_ff)
                                                    Ws_h5_ff.append(0.5 * W_sh_ff + 0.5 * W_25_ff)
                                                    Bs_h5_ff.append(0.5 * B_sh_ff + 0.5 * B_25_ff)
                                                d_sh.append(_eval_frozen_readout_mse(readout_stats[coh_ff][si_fr], P26_energy, Ws_sh_ff, Bs_sh_ff, 1.0e10))
                                                d_25.append(_eval_frozen_readout_mse(readout_stats[coh_ff][si_fr], P26_energy, Ws_25_ff, Bs_25_ff, 1.0e10))
                                                d_cv.append(_eval_frozen_readout_mse(readout_stats[coh_ff][si_fr], P26_energy, Ws_cv_ff, Bs_cv_ff, 1.0e10))
                                                d_h5.append(_eval_frozen_readout_mse(readout_stats[coh_ff][si_fr], P26_energy, Ws_h5_ff, Bs_h5_ff, 1.0e10))
                                            m_per_dev[coh_ff] = (
                                                float(sum(d_sh) / len(d_sh)),
                                                float(sum(d_25) / len(d_25)),
                                                float(sum(d_cv) / len(d_cv)),
                                                float(sum(d_h5) / len(d_h5)),
                                            )
                                            lams_dev[coh_ff] = float(sum(d_lams) / len(d_lams))
                                        sh2_l.append(m_per_dev["i2"][0])
                                        a25_2_l.append(m_per_dev["i2"][1])
                                        cv2_l.append(m_per_dev["i2"][2])
                                        h5_2_l.append(m_per_dev["i2"][3])
                                        lam2_l.append(lams_dev["i2"])
                                        sh3_l.append(m_per_dev["i3b"][0])
                                        a25_3_l.append(m_per_dev["i3b"][1])
                                        cv3_l.append(m_per_dev["i3b"][2])
                                        h5_3_l.append(m_per_dev["i3b"][3])
                                        lam3_l.append(lams_dev["i3b"])
                                        if m_per_dev["i2"][1] < m_per_dev["i2"][0]:
                                            win2_c += 1
                                        if m_per_dev["i3b"][1] < m_per_dev["i3b"][0]:
                                            win3_c += 1
                                        if m_per_dev["i2"][2] < min(m_per_dev["i2"][0], m_per_dev["i2"][1]):
                                            shw2_c += 1
                                        if m_per_dev["i3b"][2] < min(m_per_dev["i3b"][0], m_per_dev["i3b"][1]):
                                            shw3_c += 1
                                    fin_cal[f"n_{n_fr}"] = {
                                        "n_frames": n_fr,
                                        "n_draws": 12,
                                        "shared_slope_i2_mean": float(sum(sh2_l) / len(sh2_l)),
                                        "all25_i2_mean": float(sum(a25_2_l) / len(a25_2_l)),
                                        "all25_shrink_4fold_cv_i2_mean": float(sum(cv2_l) / len(cv2_l)),
                                        "all25_halfblend_i2_mean": float(sum(h5_2_l) / len(h5_2_l)),
                                        "mean_cv_lambda_i2": float(sum(lam2_l) / len(lam2_l)),
                                        "shared_slope_i3b_mean": float(sum(sh3_l) / len(sh3_l)),
                                        "all25_i3b_mean": float(sum(a25_3_l) / len(a25_3_l)),
                                        "all25_shrink_4fold_cv_i3b_mean": float(sum(cv3_l) / len(cv3_l)),
                                        "all25_halfblend_i3b_mean": float(sum(h5_3_l) / len(h5_3_l)),
                                        "mean_cv_lambda_i3b": float(sum(lam3_l) / len(lam3_l)),
                                        "all25_beats_shared_i2_draws_of_12": win2_c,
                                        "all25_beats_shared_i3b_draws_of_12": win3_c,
                                        "shrink_beats_both_i2_draws_of_12": shw2_c,
                                        "shrink_beats_both_i3b_draws_of_12": shw3_c,
                                    }
                                pb_ds["mnist_finite_frame_poisson_calibration_p1e10"] = fin_cal

                                # Shared MNIST-train spectral photon allocation check at P=1e10 (#4)
                                sqrt_c = np.sqrt(wl_noise_c_acc)
                                p_alloc = sqrt_c / np.sum(sqrt_c)
                                alloc_mse: dict[str, float] = {}
                                for coh_k, rows_k in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                    mses_al = []
                                    for r_k in rows_k:
                                        with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                            At_k = z_k["A_target_c128"].astype(np.complex128)
                                            Ah_k = z_k["A_hat_c128"].astype(np.complex128)
                                            mt_k = z_k["m_train_c128"].astype(np.complex128)
                                        Yt_k = _int_sq_dgemm(X_te_pb, At_k)
                                        Yo_k = _int_sq_dgemm(X_te_pb, Ah_k)
                                        g2_k = (np.abs(mt_k) ** 2)[None, :, None]
                                        n0_al = float(np.mean((Yt_k - g2_k * Yo_k) ** 2))
                                        v_al = float(np.mean(E_te_pb[:, None, None] * (g2_k ** 2) * Yo_k / (1.0e10 * p_alloc[None, :, None])))
                                        mses_al.append(n0_al + v_al)
                                    alloc_mse[coh_k] = float(sum(mses_al) / len(mses_al))
                                pb_ds["mnist_shared_spectral_allocation_p1e10"] = {
                                    "wl_photon_fractions": p_alloc.tolist(),
                                    "min_fraction_pct": float(100.0 * np.min(p_alloc)),
                                    "max_fraction_pct": float(100.0 * np.max(p_alloc)),
                                    "i2_p1e10_unit_mse": alloc_mse["i2"],
                                    "i3b_p1e10_unit_mse": alloc_mse["i3b"],
                                }

                                # Analytical multiplicative input-energy measurement noise E_hat = E*(1 + delta) sensitivity (#14)
                                E2_mean_te_mn = float(FF_te[1, 1] / float(n_te_pb))
                                i2_clean_seed_mses = [float(sum(_eval_readout_mse(st_r, P26_energy, "shared_wl_slope", 1.0e10) for st_r in [readout_stats["i2"][si]]) ) for si in range(3)]
                                i3b_clean_seed_mses = [float(sum(_eval_readout_mse(st_r, P26_energy, "shared_wl_slope", 1.0e10) for st_r in [readout_stats["i3b"][si]]) ) for si in range(3)]
                                no_clean_seed_mses = [float(v) for v in no_e_l]
                                e_noise_sens: dict[str, Any] = {}
                                for sig_e_pct, sig_e_val in (("0pct", 0.0), ("5pct", 0.05), ("10pct", 0.10)):
                                    no_s_list = [
                                        no_clean_seed_mses[si] + float(np.mean(mnist_tr_weights["i2"][si]["cE_no"] ** 2)) * E2_mean_te_mn * (sig_e_val ** 2)
                                        for si in range(3)
                                    ]
                                    i2_s_list = [
                                        i2_clean_seed_mses[si] + float(np.mean(mnist_tr_weights["i2"][si]["g_wo"] ** 2)) * E2_mean_te_mn * (sig_e_val ** 2)
                                        for si in range(3)
                                    ]
                                    i3b_s_list = [
                                        i3b_clean_seed_mses[si] + float(np.mean(mnist_tr_weights["i3b"][si]["g_wo"] ** 2)) * E2_mean_te_mn * (sig_e_val ** 2)
                                        for si in range(3)
                                    ]
                                    m_no_s = float(sum(no_s_list) / 3.0)
                                    m_i2_s = float(sum(i2_s_list) / 3.0)
                                    m_i3b_s = float(sum(i3b_s_list) / 3.0)
                                    e_noise_sens[sig_e_pct] = {
                                        "sigma_delta": sig_e_val,
                                        "no_optics_known_energy_mse": m_no_s,
                                        "i2_optics_plus_known_energy_mse": m_i2_s,
                                        "i3b_optics_plus_known_energy_mse": m_i3b_s,
                                        "i2_vs_no_optics_pct": float(100.0 * (m_i2_s / m_no_s - 1.0)),
                                        "i3b_vs_no_optics_pct": float(100.0 * (m_i3b_s / m_no_s - 1.0)),
                                        "i2_per_seed_vs_no_optics_pct": [float(100.0 * (i2_s_list[si] / no_s_list[si] - 1.0)) for si in range(3)],
                                    }
                                pb_ds["mnist_input_energy_noise_sensitivity_p1e10"] = e_noise_sens

                            if ds_pb in ("kmnist", "fmnist") and "i2" in mnist_tr_weights and "i3b" in mnist_tr_weights:
                                xfer_ds: dict[str, float] = {}
                                no_x_l = []
                                no_x_mn_l = []
                                s_mn_ratio = sc_map_int["mnist"] / sc_map_int[ds_pb] if "mnist" in sc_map_int else None
                                X_te_mn_x = (X_te_pb * s_mn_ratio) if s_mn_ratio is not None else None
                                E_te_mn_x = (np.sum(X_te_mn_x ** 2, axis=1)) if X_te_mn_x is not None else None
                                for coh_k in ("i2", "i3b"):
                                    op_x_l = []
                                    op_x_mn_l = []
                                    for w_obj in mnist_tr_weights[coh_k]:
                                        Yt_x = _int_sq_dgemm(X_te_pb, w_obj["At_k"])
                                        Yo_x = _int_sq_dgemm(X_te_pb, w_obj["Ah_k"])
                                        v_x = (E_te_pb[:, None, None] * Yo_x) / p_wl_1e10
                                        if coh_k == "i2":
                                            pred_no_x = w_obj["cE_no"][None] * E_te_pb[:, None, None] + w_obj["bE_no"][None]
                                            no_x_l.append(float(np.mean((Yt_x - pred_no_x) ** 2)))
                                        s_x = w_obj["s_oe"][None, :, None]
                                        pred_op_x = s_x * Yo_x + w_obj["g_wo"][None] * E_te_pb[:, None, None] + w_obj["b_wo2"][None]
                                        op_x_l.append(float(np.mean((Yt_x - pred_op_x) ** 2 + (s_x ** 2) * v_x)))
                                        if X_te_mn_x is not None and E_te_mn_x is not None:
                                            Yt_xm = _int_sq_dgemm(X_te_mn_x, w_obj["At_k"])
                                            Yo_xm = _int_sq_dgemm(X_te_mn_x, w_obj["Ah_k"])
                                            v_xm = (E_te_mn_x[:, None, None] * Yo_xm) / p_wl_1e10
                                            if coh_k == "i2":
                                                pred_no_xm = w_obj["cE_no"][None] * E_te_mn_x[:, None, None] + w_obj["bE_no"][None]
                                                no_x_mn_l.append(float(np.mean((Yt_xm - pred_no_xm) ** 2)))
                                            pred_op_xm = s_x * Yo_xm + w_obj["g_wo"][None] * E_te_mn_x[:, None, None] + w_obj["b_wo2"][None]
                                            op_x_mn_l.append(float(np.mean((Yt_xm - pred_op_xm) ** 2 + (s_x ** 2) * v_xm)))
                                    xfer_ds[f"{coh_k}_plus_known_energy"] = float(sum(op_x_l) / len(op_x_l))
                                    if op_x_mn_l:
                                        xfer_ds[f"fixed_mnist_scale_{coh_k}_plus_known_energy"] = float(sum(op_x_mn_l) / len(op_x_mn_l))
                                xfer_ds["no_optics_known_energy"] = float(sum(no_x_l) / len(no_x_l))
                                if no_x_mn_l:
                                    xfer_ds["fixed_mnist_scale_no_optics_known_energy"] = float(sum(no_x_mn_l) / len(no_x_mn_l))
                                mnist_xfer = pb_ctrl["mnist"].setdefault("mnist_fitted_readout_cross_corpus_transfer_p1e10", {})
                                mnist_xfer[f"{ds_pb}_transfer"] = xfer_ds

                            pb_ctrl[ds_pb] = pb_ds
                            if ds_pb == "mnist":
                                xt_ds["i2_over_i3b_at_5pct"] = xt_ds["i2"]["mse_at_5pct_leakage"] / xt_ds["i3b"]["mse_at_5pct_leakage"]
                            xt_ctrl[ds_pb] = xt_ds
                        per_img_block["intensity_photon_budget_504"] = pb_ctrl
                        per_img_block["adjacent_wl_intensity_crosstalk_504"] = xt_ctrl
                        if all(k in sc_map_int for k in ("mnist", "kmnist", "fmnist")):
                            exp_scale_chk: dict[str, dict[str, dict[str, float]]] = {}
                            for ds_s, enc_s in (("kmnist", "kmnist_spatial"), ("fmnist", "fmnist_spatial")):
                                s_ratio = sc_map_int["mnist"] / sc_map_int[ds_s]
                                X_orig_s = raw_te_arrays[enc_s]
                                T_orig_s = float(np.mean(np.sum(X_orig_s ** 2, axis=1)))
                                X_mn_s = X_orig_s * s_ratio
                                T_mn_s = float(np.mean(np.sum(X_mn_s ** 2, axis=1)))
                                exp_scale_chk[ds_s] = {}
                                for coh_s, rows_s in (("i2", i2_504_rs), ("i3b", i3b_504_rs)):
                                    un_orig_l, nm_orig_l, un_mn_l, nm_mn_l = [], [], [], []
                                    sig_o = (X_orig_s.astype(np.complex128).T @ X_orig_s.astype(np.complex128).conj()) / float(X_orig_s.shape[0])
                                    sig_m = (X_mn_s.astype(np.complex128).T @ X_mn_s.astype(np.complex128).conj()) / float(X_mn_s.shape[0])
                                    for r_s in rows_s:
                                        with np.load(BASE / r_s["optics_npz_relpath"]) as z_s:
                                            At_s = z_s["A_target_c128"].astype(np.complex128)
                                            Ah_s = z_s["A_hat_c128"].astype(np.complex128)
                                            mt_s = z_s["m_train_c128"].astype(np.complex128)
                                        E_s = At_s - mt_s[:, None, None] * Ah_s
                                        u_o = float(np.mean([np.real(np.trace(E_s[w] @ sig_o @ E_s[w].conj().T)) for w in range(E_s.shape[0])]) / E_s.shape[1])
                                        u_m = float(np.mean([np.real(np.trace(E_s[w] @ sig_m @ E_s[w].conj().T)) for w in range(E_s.shape[0])]) / E_s.shape[1])
                                        un_orig_l.append(u_o)
                                        nm_orig_l.append(u_o / T_orig_s)
                                        un_mn_l.append(u_m)
                                        nm_mn_l.append(u_m / T_mn_s)
                                    exp_scale_chk[ds_s][coh_s] = {
                                        "orig_unnorm_field_sq_err": float(sum(un_orig_l) / len(un_orig_l)),
                                        "mnist_scale_unnorm_field_sq_err": float(sum(un_mn_l) / len(un_mn_l)),
                                        "normalized_complex_mse_orig": float(sum(nm_orig_l) / len(nm_orig_l)),
                                        "normalized_complex_mse_mnist_scale": float(sum(nm_mn_l) / len(nm_mn_l)),
                                    }
                            per_img_block["fixed_mnist_scale_multipliers"] = {
                                "scale_mnist": sc_map_int["mnist"],
                                "scale_kmnist": sc_map_int["kmnist"],
                                "scale_fmnist": sc_map_int["fmnist"],
                                "normalized_complex_mse_mult": 1.0,
                                "kmnist_unnormalized_field_sq_err_mult_s2": (sc_map_int["mnist"] / sc_map_int["kmnist"]) ** 2,
                                "kmnist_raw_noise_var_v_mult_s2": (sc_map_int["mnist"] / sc_map_int["kmnist"]) ** 2,
                                "kmnist_intensity_mse_mult_4th": (sc_map_int["mnist"] / sc_map_int["kmnist"]) ** 4,
                                "fmnist_unnormalized_field_sq_err_mult_s2": (sc_map_int["mnist"] / sc_map_int["fmnist"]) ** 2,
                                "fmnist_raw_noise_var_v_mult_s2": (sc_map_int["mnist"] / sc_map_int["fmnist"]) ** 2,
                                "fmnist_intensity_mse_mult_4th": (sc_map_int["mnist"] / sc_map_int["fmnist"]) ** 4,
                                "explicit_scale_check": exp_scale_chk,
                            }
                    sqrt_sens: dict[str, Any] = {}
                    if "mnist_spatial" in raw_te_arrays:
                        sqrt_sens["mnist_sqrt"] = _summarize_pair_per_img(np.sqrt(np.clip(raw_te_arrays["mnist_spatial"], 0.0, None)), include_quartiles=False)
                    if "kmnist_spatial" in raw_te_arrays:
                        sqrt_sens["kmnist_sqrt"] = _summarize_pair_per_img(np.sqrt(np.clip(raw_te_arrays["kmnist_spatial"], 0.0, None)), include_quartiles=False)
                    if sqrt_sens:
                        per_img_block["intensity_sqrt_encoding_sensitivity"] = sqrt_sens

                    # Exact train-test 28x28 byte duplicate check (#14) & exact pooled 5x5 integer-sum duplicate check (§VI 39p)
                    dup_counts: dict[str, int] = {}
                    pooled_int_sets: dict[str, dict[str, set[bytes]]] = {}
                    pooled_within_dups: dict[str, int] = {}
                    win_rects = [
                        (r_i * 28 // 5, ((r_i + 1) * 28 + 4) // 5, c_i * 28 // 5, ((c_i + 1) * 28 + 4) // 5)
                        for r_i in range(5)
                        for c_i in range(5)
                    ]
                    def _pooled_int_hashes(u8_img: np.ndarray) -> tuple[set[bytes], int]:
                        sums = np.empty((u8_img.shape[0], 25), dtype=np.int64)
                        u64 = u8_img.astype(np.int64)
                        for cell_idx, (r0, r1, c0, c1) in enumerate(win_rects):
                            sums[:, cell_idx] = u64[:, r0:r1, c0:c1].sum(axis=(1, 2))
                        hset = {sums[row_i].tobytes() for row_i in range(sums.shape[0])}
                        return hset, int(sums.shape[0] - len(hset))

                    for ds_d in ("mnist", "kmnist", "fmnist"):
                        tr_gz_d = c_dir / f"{ds_d}_train_images.gz"
                        te_gz_d = c_dir / f"{ds_d}_test_images.gz"
                        if tr_gz_d.is_file() and te_gz_d.is_file():
                            tr_u8_d, _ = oor_mod.load_idx_images_with_meta(ds_d, "train", cache_dir=c_dir)
                            te_u8_d, _ = oor_mod.load_idx_images_with_meta(ds_d, "test", cache_dir=c_dir)
                            tr_arr_b = (tr_u8_d.numpy() * 255.0 + 0.5).astype(np.uint8)
                            te_arr_b = (te_u8_d.numpy() * 255.0 + 0.5).astype(np.uint8)
                            tr_set_b = {tr_arr_b[idx_b].tobytes() for idx_b in range(tr_arr_b.shape[0])}
                            dup_counts[ds_d] = int(sum(1 for idx_b in range(te_arr_b.shape[0]) if te_arr_b[idx_b].tobytes() in tr_set_b))
                            tr_ps, tr_wdup = _pooled_int_hashes(tr_arr_b)
                            te_ps, te_wdup = _pooled_int_hashes(te_arr_b)
                            pooled_int_sets[ds_d] = {"train": tr_ps, "test": te_ps}
                            pooled_within_dups[f"{ds_d}_train"] = tr_wdup
                            pooled_within_dups[f"{ds_d}_test"] = te_wdup
                    if dup_counts:
                        per_img_block["exact_train_test_byte_duplicates"] = dup_counts
                    if pooled_int_sets:
                        cross_p_dups = {}
                        for tr_ds in sorted(pooled_int_sets):
                            for te_ds in sorted(pooled_int_sets):
                                cross_p_dups[f"{tr_ds}_train_vs_{te_ds}_test"] = int(len(pooled_int_sets[tr_ds]["train"] & pooled_int_sets[te_ds]["test"]))
                        per_img_block["exact_pooled_5x5_duplicates"] = {
                            "within_split": pooled_within_dups,
                            "cross_train_test": cross_p_dups,
                        }

                    if "mnist_spatial" in raw_te_arrays:
                        import torch  # noqa: E402
                        mn_te_f32_ctrl, _ = oor_mod.load_idx_images_with_meta("mnist", "test", cache_dir=c_dir)
                        X_mn_raw = raw_te_arrays["mnist_spatial"]
                        me_mn = float(np.mean(np.sum(X_mn_raw ** 2, axis=1)))
                        X_mn_unscaled = torch.nn.functional.adaptive_avg_pool2d(mn_te_f32_ctrl[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64)
                        scale_mn = math.sqrt(me_mn / float(np.mean(np.sum(X_mn_unscaled ** 2, axis=1))))

                        def _load_ab_504(rows_q: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
                            out_ab = []
                            for rq in rows_q:
                                with np.load(BASE / rq["optics_npz_relpath"]) as zq:
                                    Atq = zq["A_target_c128"].astype(np.complex128)
                                    Bq = zq["m_train_c128"].astype(np.complex128)[:, None, None] * zq["A_hat_c128"].astype(np.complex128)
                                out_ab.append((Atq, Bq))
                            return out_ab

                        ab_i2_504 = _load_ab_504(i2_504_rs)
                        ab_i3b_504 = _load_ab_504(i3b_504_rs)

                        def _gram_ab(U: np.ndarray, V: np.ndarray) -> np.ndarray:
                            return np.einsum("woi,woj->ij", U.conj(), V).real / float(U.shape[0] * U.shape[1])

                        def _quad_uv(U_x: np.ndarray, G_m: np.ndarray, V_x: np.ndarray) -> np.ndarray:
                            return np.einsum("ni,ij,nj->n", U_x, G_m, V_x)

                        def _fixed_orig_scores(X_moved: np.ndarray) -> dict:
                            s2_list, s3_list, id_list = [], [], []
                            for (A2_s, B2_s), (_, B3_s) in zip(ab_i2_504, ab_i3b_504):
                                G_aa = _gram_ab(A2_s, A2_s)
                                G_ab2 = _gram_ab(A2_s, B2_s)
                                G_bb2 = _gram_ab(B2_s, B2_s)
                                G_ab3 = _gram_ab(A2_s, B3_s)
                                G_bb3 = _gram_ab(B3_s, B3_s)
                                q_aa = _quad_uv(X_mn_raw, G_aa, X_mn_raw)
                                e2 = (q_aa + _quad_uv(X_moved, G_bb2, X_moved) - 2.0 * _quad_uv(X_mn_raw, G_ab2, X_moved)) / me_mn
                                e3 = (q_aa + _quad_uv(X_moved, G_bb3, X_moved) - 2.0 * _quad_uv(X_mn_raw, G_ab3, X_moved)) / me_mn
                                X_diff = X_mn_raw - X_moved
                                e_id = _quad_uv(X_diff, G_aa, X_diff) / me_mn
                                s2_list.append(e2)
                                s3_list.append(e3)
                                id_list.append(e_id)
                            m2_arr = np.mean(np.asarray(s2_list, dtype=np.float64), axis=0)
                            m3_arr = np.mean(np.asarray(s3_list, dtype=np.float64), axis=0)
                            mid_arr = np.mean(np.asarray(id_list, dtype=np.float64), axis=0)
                            return {
                                "i3b_wins_of_10000": int(np.sum(m3_arr < m2_arr)),
                                "i2_mean": float(np.mean(m2_arr)),
                                "i3b_mean": float(np.mean(m3_arr)),
                                "i2_over_i3b_mean_ratio": float(np.mean(m2_arr) / np.mean(m3_arr)),
                                "ideal_device_mse": float(np.mean(mid_arr)),
                            }

                        # Per-wavelength 515.78..598.12 nm per-image MNIST win counts (#6)
                        wl_i2_seed_img = []
                        wl_i3b_seed_img = []
                        for (A2_s, B2_s), (A3_s, B3_s) in zip(ab_i2_504, ab_i3b_504):
                            E2_s = A2_s - B2_s
                            E3_s = A3_s - B3_s
                            No_s = float(E2_s.shape[1])
                            w2_rows = [np.einsum("ni,ij,nj->n", X_mn_raw, np.einsum("oi,oj->ij", E2_s[w].conj(), E2_s[w]).real / No_s, X_mn_raw) / me_mn for w in range(E2_s.shape[0])]
                            w3_rows = [np.einsum("ni,ij,nj->n", X_mn_raw, np.einsum("oi,oj->ij", E3_s[w].conj(), E3_s[w]).real / No_s, X_mn_raw) / me_mn for w in range(E3_s.shape[0])]
                            wl_i2_seed_img.append(w2_rows)
                            wl_i3b_seed_img.append(w3_rows)
                        wl_i2_mean_img = np.mean(np.asarray(wl_i2_seed_img, dtype=np.float64), axis=0)
                        wl_i3b_mean_img = np.mean(np.asarray(wl_i3b_seed_img, dtype=np.float64), axis=0)
                        per_img_block["per_wavelength"]["i3b_mnist_wins_of_10000_ch"] = [int(np.sum(wl_i3b_mean_img[w] < wl_i2_mean_img[w])) for w in range(wl_i2_mean_img.shape[0])]
                        per_img_block["per_wavelength"]["i3b_mnist_majority_wl_count"] = int(sum(1 for wc in per_img_block["per_wavelength"]["i3b_mnist_wins_of_10000_ch"] if wc > 5000))

                        # Coherent-mode per-MNIST-image photon counts under 1e10 total (1e10/12 per WL) (#10/#11)
                        X_mn_unit_coh = (X_mn_raw / np.linalg.norm(X_mn_raw, axis=1, keepdims=True)).astype(np.complex128)
                        def _img_coh_photons_1e10(rows_coh: list[dict]) -> tuple[float, float, float]:
                            p_means, z_means, zwl_means = [], [], []
                            for r_ph in rows_coh:
                                with np.load(BASE / r_ph["optics_npz_relpath"]) as z_ph:
                                    Ah_ph = z_ph["A_hat_c128"].astype(np.complex128)
                                p_mode = np.abs(np.einsum("woi,ni->nwo", Ah_ph, X_mn_unit_coh)) ** 2
                                mu_mode = (1.0e10 / 12.0) * p_mode
                                p_means.append(float(np.mean(np.sum(mu_mode, axis=(1, 2)))))
                                z_means.append(float(np.mean(np.sum(np.exp(-mu_mode), axis=(1, 2)))))
                                zwl_means.append(float(np.mean(np.exp(-np.sum(mu_mode, axis=2)))))
                            return (
                                float(sum(p_means) / len(p_means)),
                                float(sum(z_means) / len(z_means)),
                                float(sum(zwl_means) / len(zwl_means)),
                            )
                        i2_img_ph, i2_img_z0, i2_img_zwl = _img_coh_photons_1e10(i2_504_rs)
                        i3b_img_ph, i3b_img_z0, i3b_img_zwl = _img_coh_photons_1e10(i3b_504_rs)
                        coh_pb_dict = {
                            "i2_mean_coherent_photons_per_image": i2_img_ph,
                            "i3b_mean_coherent_photons_per_image": i3b_img_ph,
                            "i2_mean_photons_per_mode": i2_img_ph / 300.0,
                            "i3b_mean_photons_per_mode": i3b_img_ph / 300.0,
                            "i2_mean_expected_zero_count_modes_of_300": i2_img_z0,
                            "i3b_mean_expected_zero_count_modes_of_300": i3b_img_z0,
                            "i2_zero_count_mode_pct": 100.0 * (i2_img_z0 / 300.0),
                            "i3b_zero_count_mode_pct": 100.0 * (i3b_img_z0 / 300.0),
                            "i2_zero_count_whole_wl_pct": 100.0 * i2_img_zwl,
                            "i3b_zero_count_whole_wl_pct": 100.0 * i3b_img_zwl,
                        }
                        per_img_block["mnist_coherent_mode_photon_budget_1e10"] = coh_pb_dict
                        per_img_block["mnist_coherent_mode_zero_count_summary"] = {
                            k: coh_pb_dict[k]
                            for k in (
                                "i2_mean_photons_per_mode",
                                "i3b_mean_photons_per_mode",
                                "i2_zero_count_mode_pct",
                                "i3b_zero_count_mode_pct",
                                "i2_zero_count_whole_wl_pct",
                                "i3b_zero_count_whole_wl_pct",
                            )
                        }

                        # #1: pool(sqrt(I)) vs sqrt(pool(I))
                        te_pool_sq = torch.nn.functional.adaptive_avg_pool2d(torch.sqrt(torch.clamp(mn_te_f32_ctrl.double(), min=0.0))[:, None], (5, 5)).reshape(-1, 25).numpy()
                        per_img_block["pool_sqrt_i_mnist"] = _summarize_pair_per_img(te_pool_sq, include_quartiles=False)

                        # Equal-width 5.6-px linear area-overlap binning sensitivity (#4 from 39-page review)
                        W_area = np.zeros((5, 28), dtype=np.float64)
                        bin_w = 28.0 / 5.0
                        for jb in range(5):
                            b0, b1 = jb * bin_w, (jb + 1) * bin_w
                            for px in range(28):
                                ov = min(b1, float(px + 1)) - max(b0, float(px))
                                if ov > 0.0:
                                    W_area[jb, px] = ov / bin_w
                        X_area = np.einsum("ir,nrc,jc->nij", W_area, mn_te_f32_ctrl.numpy().astype(np.float64), W_area).reshape(-1, 25) * scale_mn
                        s_area = _summarize_pair_per_img(X_area, include_quartiles=False)
                        per_img_block["equal_width_area_binning_mnist"] = {
                            "i3b_wins_of_10000": s_area["i3b_wins_of_10000"],
                            "i2_mean": s_area["i2"]["mean"],
                            "i3b_mean": s_area["i3b"]["mean"],
                            "i2_over_i3b_mean_ratio": s_area["i2_over_i3b_mean_ratio"],
                        }

                        # #2 + #6/#7/#8: Zero-padded 1-pixel shifts, continuous sub-pixel crossings, 25x25 train-fitted deshifting, & 4-way summary
                        shift_ctrl = {}
                        f_orig_arrs_2, f_orig_arrs_3 = [], []
                        for sh_lbl, (dr_s, dc_s) in (("left1", (0, -1)), ("right1", (0, 1)), ("up1", (-1, 0)), ("down1", (1, 0))):
                            sh_t = torch.zeros_like(mn_te_f32_ctrl)
                            rs_src = slice(max(0, -dr_s), 28 - max(0, dr_s))
                            rs_dst = slice(max(0, dr_s), 28 - max(0, -dr_s))
                            cs_src = slice(max(0, -dc_s), 28 - max(0, dc_s))
                            cs_dst = slice(max(0, dc_s), 28 - max(0, -dc_s))
                            sh_t[:, rs_dst, cs_dst] = mn_te_f32_ctrl[:, rs_src, cs_src]
                            X_sh = torch.nn.functional.adaptive_avg_pool2d(sh_t[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64) * scale_mn
                            s_sh = _summarize_pair_per_img(X_sh, include_quartiles=False)
                            dX_sh = X_sh - X_mn_raw
                            s2_f_dir, s3_f_dir = [], []
                            a2_q = [0.0, 0.0, 0.0]
                            a3_q = [0.0, 0.0, 0.0]
                            for (A2_s, B2_s), (_, B3_s) in zip(ab_i2_504, ab_i3b_504):
                                G_aa = _gram_ab(A2_s, A2_s)
                                G_ab2 = _gram_ab(A2_s, B2_s)
                                G_bb2 = _gram_ab(B2_s, B2_s)
                                G_ab3 = _gram_ab(A2_s, B3_s)
                                G_bb3 = _gram_ab(B3_s, B3_s)
                                q_aa = _quad_uv(X_mn_raw, G_aa, X_mn_raw)
                                e2_sh = (q_aa + _quad_uv(X_sh, G_bb2, X_sh) - 2.0 * _quad_uv(X_mn_raw, G_ab2, X_sh)) / me_mn
                                e3_sh = (q_aa + _quad_uv(X_sh, G_bb3, X_sh) - 2.0 * _quad_uv(X_mn_raw, G_ab3, X_sh)) / me_mn
                                s2_f_dir.append(e2_sh)
                                s3_f_dir.append(e3_sh)
                                G_e2 = _gram_ab(A2_s - B2_s, A2_s - B2_s)
                                G_e3 = _gram_ab(A2_s - B3_s, A2_s - B3_s)
                                a2_q[0] += float(np.mean(_quad_uv(X_mn_raw, G_e2, X_mn_raw)) / me_mn) / len(ab_i2_504)
                                a2_q[1] += float(np.mean(2.0 * _quad_uv(X_mn_raw, G_bb2 - G_ab2, dX_sh)) / me_mn) / len(ab_i2_504)
                                a2_q[2] += float(np.mean(_quad_uv(dX_sh, G_bb2, dX_sh)) / me_mn) / len(ab_i2_504)
                                a3_q[0] += float(np.mean(_quad_uv(X_mn_raw, G_e3, X_mn_raw)) / me_mn) / len(ab_i3b_504)
                                a3_q[1] += float(np.mean(2.0 * _quad_uv(X_mn_raw, G_bb3 - G_ab3, dX_sh)) / me_mn) / len(ab_i3b_504)
                                a3_q[2] += float(np.mean(_quad_uv(dX_sh, G_bb3, dX_sh)) / me_mn) / len(ab_i3b_504)
                            f_orig_arrs_2.append(np.mean(np.asarray(s2_f_dir, dtype=np.float64), axis=0))
                            f_orig_arrs_3.append(np.mean(np.asarray(s3_f_dir, dtype=np.float64), axis=0))
                            def _quad_root_01(c0: float, c1: float, c2: float) -> float:
                                lo_q, hi_q = 0.0, 1.0
                                f_lo = c0
                                for _ in range(60):
                                    md_q = 0.5 * (lo_q + hi_q)
                                    val_q = c0 + c1 * md_q + c2 * md_q * md_q
                                    if (val_q >= 0.0) == (f_lo >= 0.0):
                                        lo_q = md_q
                                    else:
                                        hi_q = md_q
                                return 0.5 * (lo_q + hi_q)
                            t_eq_sub = _quad_root_01(a2_q[0] - a3_q[0], a2_q[1] - a3_q[1], a2_q[2] - a3_q[2])
                            t_2x_i2 = _quad_root_01(-a2_q[0], a2_q[1], a2_q[2])
                            t_2x_i3b = _quad_root_01(-a3_q[0], a3_q[1], a3_q[2])
                            shift_ctrl[sh_lbl] = {
                                "i3b_wins_of_10000": s_sh["i3b_wins_of_10000"],
                                "i2_mean": s_sh["i2"]["mean"],
                                "i3b_mean": s_sh["i3b"]["mean"],
                                "i2_over_i3b_mean_ratio": s_sh["i2_over_i3b_mean_ratio"],
                                "i2_median": s_sh["i2"]["median"],
                                "i3b_median": s_sh["i3b"]["median"],
                                "fixed_orig": _fixed_orig_scores(X_sh),
                                "subpixel_fixed_orig": {
                                    "equal_mean_mse_t": t_eq_sub,
                                    "i2_2x_aligned_mse_t": t_2x_i2,
                                    "i3b_2x_aligned_mse_t": t_2x_i3b,
                                },
                            }
                        # #7: Train-fitted 25x25 linear de-shifting map on official 60,000 MNIST train left1
                        mn_tr_f32_ds, _ = oor_mod.load_idx_images_with_meta("mnist", "train", cache_dir=c_dir)
                        tr_l1_t = torch.zeros_like(mn_tr_f32_ds)
                        tr_l1_t[:, :, :-1] = mn_tr_f32_ds[:, :, 1:]
                        X_tr_0_p = torch.nn.functional.adaptive_avg_pool2d(mn_tr_f32_ds[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64)
                        X_tr_l1_p = torch.nn.functional.adaptive_avg_pool2d(tr_l1_t[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64)
                        W_ds, *_ = np.linalg.lstsq(X_tr_l1_p, X_tr_0_p, rcond=None)
                        te_l1_t = torch.zeros_like(mn_te_f32_ctrl)
                        te_l1_t[:, :, :-1] = mn_te_f32_ctrl[:, :, 1:]
                        X_te_l1_u = torch.nn.functional.adaptive_avg_pool2d(te_l1_t[:, None], (5, 5)).reshape(-1, 25).numpy().astype(np.float64)
                        X_te_l1_raw_ols = X_te_l1_u @ W_ds
                        clip_below_0 = X_te_l1_raw_ols < 0.0
                        clip_above_1 = X_te_l1_raw_ols > 1.0
                        X_te_l1_ds = np.clip(X_te_l1_raw_ols, 0.0, 1.0) * scale_mn
                        ds_res = _fixed_orig_scores(X_te_l1_ds)
                        ds_res["unclipped_linear_ols"] = _fixed_orig_scores(X_te_l1_raw_ols * scale_mn)
                        ds_res["n_images_clipped"] = int(np.sum(np.any(clip_below_0 | clip_above_1, axis=1)))
                        ds_res["n_coords_below_0"] = int(np.sum(clip_below_0))
                        ds_res["n_coords_above_1"] = int(np.sum(clip_above_1))
                        ds_res["total_coords"] = int(X_te_l1_raw_ols.size)
                        ds_res["method_note"] = "Pre-optical OLS regression fitted on 60k known-direction left1->aligned 5x5 train images, then clipped elementwise to [0,1] before energy rescaling."
                        shift_ctrl["left1_train_fitted_linear_deshift"] = ds_res
                        # #8: Unknown-direction 4-way fixed-original summary
                        m2_4way = np.asarray(f_orig_arrs_2, dtype=np.float64)
                        m3_4way = np.asarray(f_orig_arrs_3, dtype=np.float64)
                        m2_avg4 = np.mean(m2_4way, axis=0)
                        m3_avg4 = np.mean(m3_4way, axis=0)
                        shift_ctrl["unknown_direction_fixed_orig_summary"] = {
                            "single_shot_dir_avg_i3b_win_pct": float(100.0 * np.mean(m3_4way < m2_4way)),
                            "image_avg_4dirs_i3b_wins_of_10000": int(np.sum(m3_avg4 < m2_avg4)),
                            "image_avg_4dirs_i3b_win_pct": float(100.0 * np.mean(m3_avg4 < m2_avg4)),
                            "combined_4dir_i2_mean": float(np.mean(m2_avg4)),
                            "combined_4dir_i3b_mean": float(np.mean(m3_avg4)),
                        }
                        per_img_block["input_shift_1px_mnist"] = shift_ctrl

                        # #3: Grayscale power response gamma sweep + merged & per-seed crossovers
                        def _compact_gamma(X_g: np.ndarray) -> tuple[int, float, float, float, list[int], list[float]]:
                            sg = _summarize_pair_per_img(X_g, include_quartiles=False)
                            a2_g, _, _ = _score_per_img_504(i2_504_rs, X_g)
                            a3_g, _, _ = _score_per_img_504(i3b_504_rs, X_g)
                            sd_wins = [int(np.sum(a3_g[si] < a2_g[si])) for si in range(len(i2_504_rs))]
                            sd_rats = [float(np.mean(a2_g[si]) / np.mean(a3_g[si])) for si in range(len(i2_504_rs))]
                            return sg["i3b_wins_of_10000"], sg["i2"]["mean"], sg["i3b"]["mean"], sg["i2_over_i3b_mean_ratio"], sd_wins, sd_rats
                        gamma_pts = {}
                        for gv in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                            w3g, m2g, m3g, rg, _, _ = _compact_gamma(np.power(np.clip(X_mn_raw, 0.0, None), gv))
                            gamma_pts[f"gamma_{gv:g}".replace(".", "p")] = {
                                "gamma": gv, "i3b_wins_of_10000": w3g, "i2_mean": m2g, "i3b_mean": m3g, "i2_over_i3b_mean_ratio": rg,
                            }
                        lo_gw, hi_gw = 0.5, 1.0
                        for _ in range(40):
                            mid_gw = 0.5 * (lo_gw + hi_gw)
                            if _compact_gamma(np.power(np.clip(X_mn_raw, 0.0, None), mid_gw))[0] > 5000:
                                lo_gw = mid_gw
                            else:
                                hi_gw = mid_gw
                        lo_gm, hi_gm = 1.0, 2.0
                        for _ in range(40):
                            mid_gm = 0.5 * (lo_gm + hi_gm)
                            if _compact_gamma(np.power(np.clip(X_mn_raw, 0.0, None), mid_gm))[3] > 1.0:
                                lo_gm = mid_gm
                            else:
                                hi_gm = mid_gm
                        gamma_seed_win_x, gamma_seed_mean_x = [], []
                        for si in range(len(i2_504_rs)):
                            lw_s, hw_s = 0.5, 1.0
                            for _ in range(40):
                                mw_s = 0.5 * (lw_s + hw_s)
                                if _compact_gamma(np.power(np.clip(X_mn_raw, 0.0, None), mw_s))[4][si] > 5000:
                                    lw_s = mw_s
                                else:
                                    hw_s = mw_s
                            gamma_seed_win_x.append(0.5 * (lw_s + hw_s))
                            lm_s, hm_s = 1.0, 2.0
                            for _ in range(40):
                                mm_s = 0.5 * (lm_s + hm_s)
                                if _compact_gamma(np.power(np.clip(X_mn_raw, 0.0, None), mm_s))[5][si] > 1.0:
                                    lm_s = mm_s
                                else:
                                    hm_s = mm_s
                            gamma_seed_mean_x.append(0.5 * (lm_s + hm_s))
                        per_img_block["gamma_response_sweep_mnist"] = {
                            "points": gamma_pts,
                            "majority_win_crossover_gamma": 0.5 * (lo_gw + hi_gw),
                            "equal_mean_mse_crossover_gamma": 0.5 * (lo_gm + hi_gm),
                            "per_seed_majority_win_crossovers": gamma_seed_win_x,
                            "per_seed_equal_mean_crossovers": gamma_seed_mean_x,
                        }

                        # #4 + #2/#3/#5 (39-page): Gaussian spatial input phase expectation (both targets) + seed 22039 50-trial single-shot MC
                        def _mean_Q_504(rows_q: list[dict]) -> tuple[np.ndarray, np.ndarray]:
                            Qs_r, Qs_c = [], []
                            for rq in rows_q:
                                with np.load(BASE / rq["optics_npz_relpath"]) as zq:
                                    Ahq = zq["A_hat_c128"].astype(np.complex128)
                                    Eq = zq["A_target_c128"].astype(np.complex128) - zq["m_train_c128"].astype(np.complex128)[:, None, None] * Ahq
                                Qs_r.append(np.einsum("woi,woj->ij", Eq.conj(), Eq).real / float(Eq.shape[0] * Eq.shape[1]))
                                Qs_c.append(np.einsum("woi,woj->ij", Eq.conj(), Eq) / float(Eq.shape[0] * Eq.shape[1]))
                            return np.mean(np.asarray(Qs_r, dtype=np.float64), axis=0), np.mean(np.asarray(Qs_c, dtype=np.complex128), axis=0)
                        Q2_mn, Q2_c_mn = _mean_Q_504(i2_504_rs)
                        Q3_mn, Q3_c_mn = _mean_Q_504(i3b_504_rs)
                        q2_full = np.einsum("ni,ij,nj->n", X_mn_raw, Q2_mn, X_mn_raw)
                        q3_full = np.einsum("ni,ij,nj->n", X_mn_raw, Q3_mn, X_mn_raw)
                        q2_diag = np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(Q2_mn))
                        q3_diag = np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(Q3_mn))

                        # Fixed-original-target closed form for Gaussian spatial input phase
                        def _phase_fixed_orig_pt(deg_f: float) -> dict:
                            mu_f = math.exp(-0.5 * (math.radians(deg_f) ** 2))
                            e2_l, e3_l, eid_l = [], [], []
                            for (A2_s, B2_s), (_, B3_s) in zip(ab_i2_504, ab_i3b_504):
                                G_aa = _gram_ab(A2_s, A2_s)
                                G_bb2 = _gram_ab(B2_s, B2_s)
                                G_bb3 = _gram_ab(B3_s, B3_s)
                                G_ab2 = _gram_ab(A2_s, B2_s)
                                G_ab3 = _gram_ab(A2_s, B3_s)
                                G_e2 = G_aa + (mu_f ** 2) * G_bb2 - 2.0 * mu_f * G_ab2
                                G_e3 = G_aa + (mu_f ** 2) * G_bb3 - 2.0 * mu_f * G_ab3
                                d_id = (1.0 - mu_f) ** 2 * _quad_uv(X_mn_raw, G_aa, X_mn_raw) + (1.0 - mu_f ** 2) * np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(G_aa))
                                d_e2 = _quad_uv(X_mn_raw, G_e2, X_mn_raw) + (1.0 - mu_f ** 2) * np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(G_bb2))
                                d_e3 = _quad_uv(X_mn_raw, G_e3, X_mn_raw) + (1.0 - mu_f ** 2) * np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(G_bb3))
                                e2_l.append(d_e2 / me_mn)
                                e3_l.append(d_e3 / me_mn)
                                eid_l.append(d_id / me_mn)
                            m2_f = np.mean(np.asarray(e2_l, dtype=np.float64), axis=0)
                            m3_f = np.mean(np.asarray(e3_l, dtype=np.float64), axis=0)
                            mid_f = np.mean(np.asarray(eid_l, dtype=np.float64), axis=0)
                            return {
                                "sigma_deg": deg_f,
                                "i3b_wins_of_10000": int(np.sum(m3_f < m2_f)),
                                "i2_mean": float(np.mean(m2_f)),
                                "i3b_mean": float(np.mean(m3_f)),
                                "i2_over_i3b_mean_ratio": float(np.mean(m2_f) / np.mean(m3_f)),
                                "ideal_device_mse": float(np.mean(mid_f)),
                            }

                        ph_pts = {}
                        for deg_s in (0.0, 5.0, 15.0, 30.0):
                            c_s = math.exp(-(math.radians(deg_s) ** 2))
                            e2_s = (c_s * q2_full + (1.0 - c_s) * q2_diag) / me_mn
                            e3_s = (c_s * q3_full + (1.0 - c_s) * q3_diag) / me_mn
                            ph_pts[f"sigma_{int(deg_s)}deg"] = {
                                "sigma_deg": deg_s,
                                "i3b_wins_of_10000": int(np.sum(e3_s < e2_s)),
                                "i2_mean": float(np.mean(e2_s)),
                                "i3b_mean": float(np.mean(e3_s)),
                                "i2_over_i3b_mean_ratio": float(np.mean(e2_s) / np.mean(e3_s)),
                            }
                        ph_fixed_pts = {
                            "sigma_1deg": _phase_fixed_orig_pt(1.0),
                            "sigma_13p3deg": _phase_fixed_orig_pt(13.3),
                            "sigma_15deg": _phase_fixed_orig_pt(15.0),
                            "sigma_30deg": _phase_fixed_orig_pt(30.0),
                        }
                        # Perturbed-target counts at 1.0 deg & 13.3 deg for parity table completeness
                        ph_moved_extra = {}
                        for lbl_e, deg_e in (("sigma_1deg", 1.0), ("sigma_13p3deg", 13.3)):
                            ce = math.exp(-(math.radians(deg_e) ** 2))
                            e2e = (ce * q2_full + (1.0 - ce) * q2_diag) / me_mn
                            e3e = (ce * q3_full + (1.0 - ce) * q3_diag) / me_mn
                            ph_moved_extra[lbl_e] = {
                                "sigma_deg": deg_e,
                                "i3b_wins_of_10000": int(np.sum(e3e < e2e)),
                                "i2_mean": float(np.mean(e2e)),
                                "i3b_mean": float(np.mean(e3e)),
                            }

                        lo_pd, hi_pd = 0.0, 30.0
                        for _ in range(40):
                            mid_pd = 0.5 * (lo_pd + hi_pd)
                            c_m = math.exp(-(math.radians(mid_pd) ** 2))
                            if int(np.sum((c_m * q3_full + (1.0 - c_m) * q3_diag) < (c_m * q2_full + (1.0 - c_m) * q2_diag))) <= 5000:
                                lo_pd = mid_pd
                            else:
                                hi_pd = mid_pd
                        # Per-seed expected-MSE strict-majority (>=5001) crossover (#5/#9)
                        per_seed_ph_deg = []
                        for (A2_s, B2_s), (A3_s, B3_s) in zip(ab_i2_504, ab_i3b_504):
                            Q2_s = _gram_ab(A2_s - B2_s, A2_s - B2_s)
                            Q3_s = _gram_ab(A3_s - B3_s, A3_s - B3_s)
                            qf2, qf3 = _quad_uv(X_mn_raw, Q2_s, X_mn_raw), _quad_uv(X_mn_raw, Q3_s, X_mn_raw)
                            qd2, qd3 = np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(Q2_s)), np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(Q3_s))
                            lp_s, hp_s = 0.0, 30.0
                            for _ in range(40):
                                mp_s = 0.5 * (lp_s + hp_s)
                                cm_s = math.exp(-(math.radians(mp_s) ** 2))
                                if int(np.sum((cm_s * qf3 + (1.0 - cm_s) * qd3) < (cm_s * qf2 + (1.0 - cm_s) * qd2))) <= 5000:
                                    lp_s = mp_s
                                else:
                                    hp_s = mp_s
                            per_seed_ph_deg.append(0.5 * (lp_s + hp_s))

                        # Correlated inter-pixel Gaussian phase at sigma=30 deg (#9 analytical expected-MSE + #8 fixed-orig + #4 single-shot MC)
                        corr_phase_30 = {}
                        mu_30_c = math.exp(-0.5 * (math.radians(30.0) ** 2))
                        for rho_v in (0.0, 0.5, 0.8, 0.9, 1.0):
                            c_rho = math.exp(-(math.radians(30.0) ** 2) * (1.0 - rho_v))
                            e2_r = (c_rho * q2_full + (1.0 - c_rho) * q2_diag) / me_mn
                            e3_r = (c_rho * q3_full + (1.0 - c_rho) * q3_diag) / me_mn
                            wins_exp_r = int(np.sum(e3_r < e2_r))
                            fo_e2_l, fo_e3_l = [], []
                            for (A2_s, B2_s), (_, B3_s) in zip(ab_i2_504, ab_i3b_504):
                                G_aa = _gram_ab(A2_s, A2_s)
                                G_bb2 = _gram_ab(B2_s, B2_s)
                                G_bb3 = _gram_ab(B3_s, B3_s)
                                G_ab2 = _gram_ab(A2_s, B2_s)
                                G_ab3 = _gram_ab(A2_s, B3_s)
                                G_fx2 = G_aa + c_rho * G_bb2 - 2.0 * mu_30_c * G_ab2
                                G_fx3 = G_aa + c_rho * G_bb3 - 2.0 * mu_30_c * G_ab3
                                fo_d2 = _quad_uv(X_mn_raw, G_fx2, X_mn_raw) + (1.0 - c_rho) * np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(G_bb2))
                                fo_d3 = _quad_uv(X_mn_raw, G_fx3, X_mn_raw) + (1.0 - c_rho) * np.einsum("ni,i->n", X_mn_raw ** 2, np.diag(G_bb3))
                                fo_e2_l.append(fo_d2 / me_mn)
                                fo_e3_l.append(fo_d3 / me_mn)
                            fo_m2 = np.mean(np.asarray(fo_e2_l, dtype=np.float64), axis=0)
                            fo_m3 = np.mean(np.asarray(fo_e3_l, dtype=np.float64), axis=0)
                            corr_phase_30[f"rho_{rho_v:g}".replace(".", "p")] = {
                                "rho": rho_v,
                                "i3b_wins_of_10000": wins_exp_r,
                                "expected_mse_i3b_wins_of_10000": wins_exp_r,
                                "i2_mean": float(np.mean(e2_r)),
                                "i3b_mean": float(np.mean(e3_r)),
                                "fixed_orig_expected_mse_i3b_wins_of_10000": int(np.sum(fo_m3 < fo_m2)),
                                "fixed_orig_i2_mean": float(np.mean(fo_m2)),
                                "fixed_orig_i3b_mean": float(np.mean(fo_m3)),
                            }

                        # Direct complex-field pre-gain noise MC check on 10,000 MNIST (#1)
                        rng_nv = np.random.default_rng(31415)
                        X_mn_c128 = X_mn_raw.astype(np.complex128)
                        s2_d_nv, s3_d_nv = [], []
                        for r2_n, r3_n in zip(i2_504_rs, i3b_504_rs):
                            with np.load(BASE / r2_n["optics_npz_relpath"]) as z2n, np.load(BASE / r3_n["optics_npz_relpath"]) as z3n:
                                d2_n = np.einsum("woi,ni->nwo", z2n["A_target_c128"].astype(np.complex128), X_mn_c128) - np.einsum("w,woi,ni->nwo", z2n["m_train_c128"].astype(np.complex128), z2n["A_hat_c128"].astype(np.complex128), X_mn_c128)
                                d3_n = np.einsum("woi,ni->nwo", z3n["A_target_c128"].astype(np.complex128), X_mn_c128) - np.einsum("w,woi,ni->nwo", z3n["m_train_c128"].astype(np.complex128), z3n["A_hat_c128"].astype(np.complex128), X_mn_c128)
                                m2_n = z2n["m_train_c128"].astype(np.complex128)
                                m3_n = z3n["m_train_c128"].astype(np.complex128)
                            z_noise = (rng_nv.standard_normal(d2_n.shape) + 1j * rng_nv.standard_normal(d2_n.shape)) / math.sqrt(2.0)
                            s2_d_nv.append((d2_n, m2_n, z_noise))
                            s3_d_nv.append((d3_n, m3_n, z_noise))
                        def _mc_noise_eval(v_raw_in: float) -> dict:
                            m2_vals, m3_vals = [], []
                            for (d2_n, m2_n, zn), (d3_n, m3_n, _) in zip(s2_d_nv, s3_d_nv):
                                n2 = math.sqrt(v_raw_in) * (m2_n[None, :, None] * zn)
                                n3 = math.sqrt(v_raw_in) * (m3_n[None, :, None] * zn)
                                m2_vals.append(float(np.mean(np.abs(d2_n - n2) ** 2) / me_mn))
                                m3_vals.append(float(np.mean(np.abs(d3_n - n3) ** 2) / me_mn))
                            return {
                                "raw_coord_variance_v": v_raw_in,
                                "i2_mean_mse": float(sum(m2_vals) / len(m2_vals)),
                                "i3b_mean_mse": float(sum(m3_vals) / len(m3_vals)),
                            }
                        i2_mg2_tmp = float(sum(float(np.mean(np.abs(np.load(BASE / r["optics_npz_relpath"])["m_train_c128"]) ** 2)) for r in i2_504_rs) / len(i2_504_rs))
                        i3b_mg2_tmp = float(sum(float(np.mean(np.abs(np.load(BASE / r["optics_npz_relpath"])["m_train_c128"]) ** 2)) for r in i3b_504_rs) / len(i3b_504_rs))
                        nu_norm_mn_tmp = (c_i2_504["frozen_mnist_mse"] - c_i3b_504["frozen_mnist_mse"]) / (i3b_mg2_tmp - i2_mg2_tmp)
                        raw_v_mn_tmp = float(np.real(np.trace(sig_m_te))) * nu_norm_mn_tmp
                        per_img_block["direct_noisy_field_mc_check_mnist"] = {
                            "rng_seed": 31415,
                            "at_normalized_value_used_as_raw_v": _mc_noise_eval(nu_norm_mn_tmp),
                            "at_true_raw_variance_v": _mc_noise_eval(raw_v_mn_tmp),
                        }
                        del s2_d_nv, s3_d_nv

                        # Seed-22039 50-trial single-shot MC on perturbed-target protocol (#3)
                        rng_mc = np.random.default_rng(22039)
                        mc_single_shot = {"rng_seed": 22039, "n_trials": 50}
                        for lbl_mc, deg_mc in (("sigma_15deg", 15.0), ("sigma_30deg", 30.0)):
                            sig_r = math.radians(deg_mc)
                            trial_win_pcts = []
                            for _ in range(50):
                                th_mc = rng_mc.normal(0.0, sig_r, size=X_mn_raw.shape)
                                Z_mc = X_mn_raw * np.exp(1j * th_mc)
                                s2_mc = np.einsum("ni,ij,nj->n", Z_mc.conj(), Q2_c_mn, Z_mc).real
                                s3_mc = np.einsum("ni,ij,nj->n", Z_mc.conj(), Q3_c_mn, Z_mc).real
                                trial_win_pcts.append(float(np.mean(s3_mc < s2_mc) * 100.0))
                            arr_wp = np.asarray(trial_win_pcts, dtype=np.float64)
                            mc_single_shot[lbl_mc] = {
                                "single_shot_win_pct_mean": float(np.mean(arr_wp)),
                                "mc_se_pct_pts": float(np.std(arr_wp, ddof=1) / math.sqrt(len(arr_wp))),
                            }

                        rng_corr_mc = np.random.default_rng(2031)
                        for rho_v in (0.0, 0.5, 0.8, 0.9, 1.0):
                            rk = f"rho_{rho_v:g}".replace(".", "p")
                            sig_eff = math.radians(30.0) * math.sqrt(max(0.0, 1.0 - rho_v))
                            if sig_eff == 0.0:
                                corr_phase_30[rk]["single_shot_mc_50draws_seed2031_i3b_win_pct"] = float(np.mean((np.einsum("ni,ij,nj->n", X_mn_raw, Q3_c_mn, X_mn_raw).real) < (np.einsum("ni,ij,nj->n", X_mn_raw, Q2_c_mn, X_mn_raw).real)) * 100.0)
                            else:
                                twp = []
                                for _ in range(50):
                                    th_c = rng_corr_mc.normal(0.0, sig_eff, size=X_mn_raw.shape)
                                    Z_c = X_mn_raw * np.exp(1j * th_c)
                                    s2_c = np.einsum("ni,ij,nj->n", Z_c.conj(), Q2_c_mn, Z_c).real
                                    s3_c = np.einsum("ni,ij,nj->n", Z_c.conj(), Q3_c_mn, Z_c).real
                                    twp.append(float(np.mean(s3_c < s2_c) * 100.0))
                                corr_phase_30[rk]["single_shot_mc_50draws_seed2031_i3b_win_pct"] = float(np.mean(twp))

                        per_img_block["gaussian_spatial_input_phase_mnist"] = {
                            "points": ph_pts,
                            "moved_target_extra_points": ph_moved_extra,
                            "fixed_orig_points": ph_fixed_pts,
                            "majority_win_crossover_deg": 0.5 * (lo_pd + hi_pd),
                            "per_seed_majority_win_crossovers_deg": per_seed_ph_deg,
                            "correlated_phase_30deg_expected_wins": corr_phase_30,
                            "mc_single_shot_50trials": mc_single_shot,
                            "correlation_model_note": "Equicorrelated pairwise coefficient rho (sigma_eff = 30 deg * sqrt(1 - rho) via global-phase cancellation); distance-dependent phase screens not modeled.",
                        }

                        # #5: Horizontal mirror on 5x5 grid preserving outer-16 energy fraction per digit
                        X_mir = X_mn_raw.reshape(-1, 5, 5)[:, :, ::-1].reshape(-1, 25)
                        s_mir = _summarize_pair_per_img(X_mir, include_quartiles=True)
                        a2_orig_arr = _score_per_img_504(i2_504_rs, X_mn_raw)[0].mean(axis=0)
                        a3_orig_arr = _score_per_img_504(i3b_504_rs, X_mn_raw)[0].mean(axis=0)
                        a2_mir_arr = _score_per_img_504(i2_504_rs, X_mir)[0].mean(axis=0)
                        a3_mir_arr = _score_per_img_504(i3b_504_rs, X_mir)[0].mean(axis=0)
                        per_img_block["horizontal_mirror_5x5_mnist"] = {
                            "i3b_wins_of_10000": s_mir["i3b_wins_of_10000"],
                            "winner_flip_count": int(np.sum((a3_orig_arr < a2_orig_arr) != (a3_mir_arr < a2_mir_arr))),
                            "i2_mean": s_mir["i2"]["mean"],
                            "i3b_mean": s_mir["i3b"]["mean"],
                            "i2_over_i3b_mean_ratio": s_mir["i2_over_i3b_mean_ratio"],
                            "outer16_energy_quartile_i3b_win_pct": s_mir["outer16_energy_quartile_i3b_win_pct"],
                            "fixed_orig": _fixed_orig_scores(X_mir),
                        }

                    # Readout phase/amp drift & single shared scalar gain controls (#8, #9) using step8i_second_moments.npz (zero IDX needed)
                    def _eval_cal_controls(rows_cal: list[dict], sig_te_c: np.ndarray, sig_tr_own: np.ndarray) -> dict:
                        tr_c = float(np.real(np.trace(sig_te_c)))
                        def _mse_fac(fac: complex | float) -> float:
                            tot_c = 0.0
                            for r_k in rows_cal:
                                with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                    At_k = z_k["A_target_c128"].astype(np.complex128)
                                    Ah_k = z_k["A_hat_c128"].astype(np.complex128)
                                    m_k = z_k["m_train_c128"].astype(np.complex128)
                                E_k = At_k - (fac * m_k)[:, None, None] * Ah_k
                                tot_c += float(np.mean([np.real(np.trace(E_k[w] @ sig_te_c @ E_k[w].conj().T)) for w in range(E_k.shape[0])]) / (E_k.shape[1] * tr_c))
                            return tot_c / len(rows_cal)
                        base_c = _mse_fac(1.0)
                        th1_r = math.radians(1.0)
                        pm1_c = 0.5 * (_mse_fac(complex(math.cos(th1_r), math.sin(th1_r))) + _mse_fac(complex(math.cos(th1_r), -math.sin(th1_r))))
                        def _bisect_half(fn_ok, lo_b: float, hi_b: float) -> float:
                            for _ in range(80):
                                md_b = 0.5 * (lo_b + hi_b)
                                if fn_ok(md_b) < 2.0 * base_c:
                                    lo_b = md_b
                                else:
                                    hi_b = md_b
                            return 0.5 * (lo_b + hi_b)
                        deg_2x = math.degrees(_bisect_half(lambda mp: 0.5 * (_mse_fac(complex(math.cos(mp), math.sin(mp))) + _mse_fac(complex(math.cos(mp), -math.sin(mp)))), 0.0, math.pi))
                        deg_2x_pos = math.degrees(_bisect_half(lambda mp: _mse_fac(complex(math.cos(mp), math.sin(mp))), 0.0, math.pi))
                        deg_2x_neg = math.degrees(_bisect_half(lambda mp: _mse_fac(complex(math.cos(mp), -math.sin(mp))), 0.0, math.pi))
                        amp_2x_pct = 100.0 * _bisect_half(lambda ma: 0.5 * (_mse_fac(1.0 + ma) + _mse_fac(1.0 - ma)), 0.0, 2.0)
                        amp_2x_pos_pct = 100.0 * _bisect_half(lambda ma: _mse_fac(1.0 + ma), 0.0, 2.0)
                        amp_2x_neg_pct = 100.0 * _bisect_half(lambda ma: _mse_fac(1.0 - ma), 0.0, 2.0)
                        sh_tot = 0.0
                        for r_k in rows_cal:
                            with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                At_k = z_k["A_target_c128"].astype(np.complex128)
                                Ah_k = z_k["A_hat_c128"].astype(np.complex128)
                            num_s = sum(np.trace((Ah_k[w].conj().T @ At_k[w]) @ sig_tr_own) for w in range(Ah_k.shape[0]))
                            den_s = sum(np.real(np.trace((Ah_k[w].conj().T @ Ah_k[w]) @ sig_tr_own)) for w in range(Ah_k.shape[0]))
                            g_sh = num_s / den_s
                            E_k = At_k - g_sh * Ah_k
                            sh_tot += float(np.mean([np.real(np.trace(E_k[w] @ sig_te_c @ E_k[w].conj().T)) for w in range(E_k.shape[0])]) / (E_k.shape[1] * tr_c))
                        return {
                            "ideal_frozen_mse": base_c,
                            "pm1_deg_phase_err_mse": pm1_c,
                            "pm1_deg_ratio": pm1_c / base_c,
                            "doubling_phase_err_deg": deg_2x,
                            "doubling_phase_pos_deg": deg_2x_pos,
                            "doubling_phase_neg_deg": deg_2x_neg,
                            "doubling_amp_err_pct": amp_2x_pct,
                            "doubling_amp_pos_pct": amp_2x_pos_pct,
                            "doubling_amp_neg_pct": amp_2x_neg_pct,
                            "single_shared_scalar_gain_mse": sh_tot / len(rows_cal),
                        }

                    def _per_seed_fr_504(rows_coh: list[dict], sig_te_c: np.ndarray) -> list[float]:
                        tr_c = float(np.real(np.trace(sig_te_c)))
                        vals_s = []
                        for r_k in rows_coh:
                            with np.load(BASE / r_k["optics_npz_relpath"]) as z_k:
                                E_k = z_k["A_target_c128"].astype(np.complex128) - z_k["m_train_c128"].astype(np.complex128)[:, None, None] * z_k["A_hat_c128"].astype(np.complex128)
                            vals_s.append(float(np.mean([np.real(np.trace(E_k[w] @ sig_te_c @ E_k[w].conj().T)) for w in range(E_k.shape[0])]) / (E_k.shape[1] * tr_c)))
                        return vals_s

                    def _per_seed_g2_504(rows_g: list[dict]) -> list[float]:
                        out_g = []
                        for r_g in rows_g:
                            with np.load(BASE / r_g["optics_npz_relpath"]) as z_g:
                                mg = z_g["m_train_c128"].astype(np.complex128)
                            out_g.append(float(np.mean(np.abs(mg) ** 2)))
                        return out_g

                    i2_seed_mg2 = _per_seed_g2_504(i2_504_rs)
                    i3b_seed_mg2 = _per_seed_g2_504(i3b_504_rs)
                    i2_mg2 = float(sum(i2_seed_mg2) / len(i2_seed_mg2))
                    i3b_mg2 = float(sum(i3b_seed_mg2) / len(i3b_seed_mg2))
                    i2_seed_mn_fr = _per_seed_fr_504(i2_504_rs, sig_m_te)
                    i3b_seed_mn_fr = _per_seed_fr_504(i3b_504_rs, sig_m_te)
                    with np.load(s8_dir / "archived_image_optics" / "image_second_moments.npz") as fzm:
                        sig_fm_te = fzm["sigma_test_fmnist_spatial_c128"].astype(np.complex128)
                    fm_i2_fr = sum(_score_op_np(BASE / r["optics_npz_relpath"], sig_fm_te, False) for r in i2_504_rs) / len(i2_504_rs)
                    fm_i3b_fr = sum(_score_op_np(BASE / r["optics_npz_relpath"], sig_fm_te, False) for r in i3b_504_rs) / len(i3b_504_rs)

                    tr_m_nu = float(np.real(np.trace(sig_m_te)))
                    tr_k_nu = float(np.real(np.trace(sig_k_te)))
                    tr_fm_nu = float(np.real(np.trace(sig_fm_te)))
                    nu_mn_norm = (c_i2_504["frozen_mnist_mse"] - c_i3b_504["frozen_mnist_mse"]) / (i3b_mg2 - i2_mg2)
                    nu_km_norm = (c_i2_504["frozen_kmnist_mse"] - c_i3b_504["frozen_kmnist_mse"]) / (i3b_mg2 - i2_mg2)
                    nu_fm_norm = (fm_i2_fr - fm_i3b_fr) / (i3b_mg2 - i2_mg2)
                    nu_mn_seeds = [
                        (e2s - e3s) / (g3s - g2s)
                        for e2s, e3s, g2s, g3s in zip(i2_seed_mn_fr, i3b_seed_mn_fr, i2_seed_mg2, i3b_seed_mg2)
                    ]

                    def _mmse_retuned_crossover(sig_te_mm: np.ndarray) -> float:
                        tr_te_mm = float(np.real(np.trace(sig_te_mm)))
                        def _prep_cohort(rows_mm: list[dict], sig_tr_mm: np.ndarray):
                            items_mm = []
                            for r_mm in rows_mm:
                                with np.load(BASE / r_mm["optics_npz_relpath"]) as z_mm:
                                    At_mm = z_mm["A_target_c128"].astype(np.complex128)
                                    Ah_mm = z_mm["A_hat_c128"].astype(np.complex128)
                                W_mm, No_mm, _ = Ah_mm.shape
                                tr_num = np.array([np.trace((Ah_mm[w].conj().T @ At_mm[w]) @ sig_tr_mm) for w in range(W_mm)], dtype=np.complex128)
                                tr_den = np.array([float(np.real(np.trace((Ah_mm[w].conj().T @ Ah_mm[w]) @ sig_tr_mm))) for w in range(W_mm)], dtype=np.float64)
                                items_mm.append((At_mm, Ah_mm, No_mm, tr_num, tr_den))
                            return items_mm
                        it2_mm = _prep_cohort(i2_504_rs, sig_m_tr)
                        it3_mm = _prep_cohort(i3b_504_rs, sig_k_tr)
                        def _eval_mm(items_mm, v_raw: float) -> float:
                            tot_mm = 0.0
                            for At_mm, Ah_mm, No_mm, tr_num, tr_den in items_mm:
                                g_v = tr_num / (tr_den + float(No_mm) * v_raw)
                                E_mm = At_mm - g_v[:, None, None] * Ah_mm
                                clean_mse = float(np.mean([np.real(np.trace(E_mm[w] @ sig_te_mm @ E_mm[w].conj().T)) for w in range(E_mm.shape[0])]) / (float(No_mm) * tr_te_mm))
                                tot_mm += clean_mse + (v_raw / tr_te_mm) * float(np.mean(np.abs(g_v) ** 2))
                            return tot_mm / len(items_mm)
                        lo_v, hi_v = 0.0, 1.0e-8
                        for _ in range(80):
                            md_v = 0.5 * (lo_v + hi_v)
                            if _eval_mm(it2_mm, md_v) > _eval_mm(it3_mm, md_v):
                                lo_v = md_v
                            else:
                                hi_v = md_v
                        return 0.5 * (lo_v + hi_v)

                    def _zero_output_baseline_mse_mn() -> float:
                        vals_z = []
                        for r_z in i2_504_rs:
                            with np.load(BASE / r_z["optics_npz_relpath"]) as z_z:
                                At_z = z_z["A_target_c128"].astype(np.complex128)
                            vals_z.append(float(np.mean([np.real(np.trace(At_z[w] @ sig_m_te @ At_z[w].conj().T)) for w in range(At_z.shape[0])]) / (At_z.shape[1] * tr_m_nu)))
                        return float(sum(vals_z) / len(vals_z))

                    zero_out_mnist_mse = _zero_output_baseline_mse_mn()
                    i2_zero_v_over_t = (zero_out_mnist_mse - c_i2_504["frozen_mnist_mse"]) / i2_mg2
                    i3b_zero_v_over_t = (zero_out_mnist_mse - c_i3b_504["frozen_mnist_mse"]) / i3b_mg2
                    train_mean_mnist_block = None
                    if "mnist_spatial" in raw_tr_arrays and "mnist_spatial" in raw_te_arrays:
                        xbar_tr_mn = np.mean(raw_tr_arrays["mnist_spatial"], axis=0)
                        X_te_diff_mn = (raw_te_arrays["mnist_spatial"] - xbar_tr_mn[None, :]).astype(np.complex128)
                        sig_tm_raw_mn = (X_te_diff_mn.T @ X_te_diff_mn.conj()) / float(X_te_diff_mn.shape[0])
                        vals_tm = []
                        for r_z in i2_504_rs:
                            with np.load(BASE / r_z["optics_npz_relpath"]) as z_z:
                                At_z = z_z["A_target_c128"].astype(np.complex128)
                            vals_tm.append(float(np.mean([np.real(np.trace(At_z[w] @ sig_tm_raw_mn @ At_z[w].conj().T)) for w in range(At_z.shape[0])]) / (At_z.shape[1] * tr_m_nu)))
                        tm_mn_mse = float(sum(vals_tm) / len(vals_tm))
                        i2_tm_vt = (tm_mn_mse - c_i2_504["frozen_mnist_mse"]) / i2_mg2
                        i3b_tm_vt = (tm_mn_mse - c_i3b_504["frozen_mnist_mse"]) / i3b_mg2
                        train_mean_mnist_block = {
                            "train_mean_predictor_mse": tm_mn_mse,
                            "i2_frozen_train_mean_equiv_v_over_t": i2_tm_vt,
                            "i3b_frozen_train_mean_equiv_v_over_t": i3b_tm_vt,
                            "i2_frozen_train_mean_equiv_raw_v": tr_m_nu * i2_tm_vt,
                            "i3b_frozen_train_mean_equiv_raw_v": tr_m_nu * i3b_tm_vt,
                        }

                    readout_cal_ctrl = {
                        "I2_on_MNIST": _eval_cal_controls(i2_504_rs, sig_m_te, sig_m_tr),
                        "I3b_on_MNIST": _eval_cal_controls(i3b_504_rs, sig_m_te, sig_k_tr),
                        "I2_on_KMNIST": _eval_cal_controls(i2_504_rs, sig_k_te, sig_m_tr),
                        "I3b_on_KMNIST": _eval_cal_controls(i3b_504_rs, sig_k_te, sig_k_tr),
                        "pre_gain_additive_noise_nu_crossover": {
                            "unit_note": "nu_* fields store normalized variance v/T where T=Tr(Sigma_test); raw per-coordinate complex variance v = T * (v/T)",
                            "i2_mean_abs_g_sq": i2_mg2,
                            "i3b_mean_abs_g_sq": i3b_mg2,
                            "test_input_energy_trace_T": {
                                "mnist": tr_m_nu,
                                "kmnist": tr_k_nu,
                                "fmnist": tr_fm_nu,
                            },
                            "mnist_nu_crossover": nu_mn_norm,
                            "mnist_per_seed_nu_crossover": nu_mn_seeds,
                            "kmnist_nu_crossover": nu_km_norm,
                            "fmnist_nu_crossover": nu_fm_norm,
                            "raw_per_coord_complex_variance_v": {
                                "mnist": tr_m_nu * nu_mn_norm,
                                "mnist_per_seed": [tr_m_nu * s for s in nu_mn_seeds],
                                "kmnist": tr_k_nu * nu_km_norm,
                                "fmnist": tr_fm_nu * nu_fm_norm,
                            },
                            "mmse_retuned_gain_raw_variance_v": {
                                "mnist": _mmse_retuned_crossover(sig_m_te),
                                "kmnist": _mmse_retuned_crossover(sig_k_te),
                                "fmnist": _mmse_retuned_crossover(sig_fm_te),
                            },
                            "zero_output_baseline_mnist": {
                                "zero_output_mse": zero_out_mnist_mse,
                                "i2_frozen_zero_equiv_v_over_t": i2_zero_v_over_t,
                                "i3b_frozen_zero_equiv_v_over_t": i3b_zero_v_over_t,
                                "i2_frozen_zero_equiv_raw_v": tr_m_nu * i2_zero_v_over_t,
                                "i3b_frozen_zero_equiv_raw_v": tr_m_nu * i3b_zero_v_over_t,
                                "note": "Separates ranking crossover (2.69e-14) from zero-output accuracy degradation floor (~3.04e-10 / ~1.53e-10) under frozen gains.",
                            },
                            "train_mean_baseline_mnist": train_mean_mnist_block,
                        },
                    }

                    i2_etas_wl = wl_eff_i2["eta_fov_per_wl_mean"]
                    i2_mus_1e10 = [(1.0e10 / 12.0) * float(ev) / 25.0 for ev in i2_etas_wl]
                    i2_p0_1e10 = [math.exp(-mu_v) for mu_v in i2_mus_1e10]
                    i3b_etas_wl = wl_eff_i3b["eta_fov_per_wl_mean"]
                    i3b_mus_1e10 = [(1.0e10 / 12.0) * float(ev) / 25.0 for ev in i3b_etas_wl]
                    i3b_p0_1e10 = [math.exp(-mu_v) for mu_v in i3b_mus_1e10]

                    def _per_seed_photon_stats(rows_ph: list[dict]) -> tuple[list[float], list[float], list[float], float]:
                        zlb_s, eq_s, al_s, fovs_m = [], [], [], []
                        for r_ph in rows_ph:
                            with np.load(BASE / r_ph["optics_npz_relpath"]) as z_ph:
                                fov_s = z_ph["eta_fov_ch_f64"].astype(np.float64)
                            fovs_m.append(fov_s)
                            mus_s = (1.0e10 / 12.0) * fov_s / 25.0
                            zlb_s.append(float(25.0 * np.sum(np.exp(-mus_s))))
                            eq_s.append(float(12.0 * 25.0 * 19.58 / np.min(fov_s)))
                            al_s.append(float(25.0 * 19.58 * np.sum(1.0 / fov_s)))
                        min_fov_ch = np.min(np.asarray(fovs_m, dtype=np.float64), axis=0)
                        fixed_all_al = float(25.0 * 19.58 * np.sum(1.0 / min_fov_ch))
                        return zlb_s, eq_s, al_s, fixed_all_al

                    i2_zlb_s, i2_eq_s, i2_al_s, i2_fixed_all_al = _per_seed_photon_stats(i2_504_rs)
                    i3b_zlb_s, i3b_eq_s, i3b_al_s, i3b_fixed_all_al = _per_seed_photon_stats(i3b_504_rs)

                    # Worst-case generalized eigenproblem Q2 v = lambda Q3b v, per-seed bounds, single-pixel impulse & isotropic MC (#7 39p, #12 39p-rev)
                    def _mean_Q_complex_504(rows_q: list[dict]) -> tuple[np.ndarray, list[np.ndarray]]:
                        Qs_q = []
                        for rq in rows_q:
                            with np.load(BASE / rq["optics_npz_relpath"]) as zq:
                                Eq = zq["A_target_c128"].astype(np.complex128) - zq["m_train_c128"].astype(np.complex128)[:, None, None] * zq["A_hat_c128"].astype(np.complex128)
                            Qs_q.append(np.einsum("woi,woj->ij", Eq.conj(), Eq) / float(Eq.shape[0] * Eq.shape[1]))
                        return np.mean(np.asarray(Qs_q, dtype=np.complex128), axis=0), Qs_q

                    Q2_wc, Q2_seeds = _mean_Q_complex_504(i2_504_rs)
                    Q3_wc, Q3_seeds = _mean_Q_complex_504(i3b_504_rs)
                    def _gen_eigs_c(Qa: np.ndarray, Qb: np.ndarray) -> np.ndarray:
                        eb, vb = np.linalg.eigh(Qb)
                        qbih = (vb / np.sqrt(eb)) @ vb.conj().T
                        return np.linalg.eigvalsh(qbih @ Qa @ qbih)
                    ge_wc_c = _gen_eigs_c(Q2_wc, Q3_wc)
                    per_seed_ge_minmax = [[float(ge_s[0]), float(ge_s[-1])] for ge_s in (_gen_eigs_c(q2s, q3s) for q2s, q3s in zip(Q2_seeds, Q3_seeds))]
                    ew3_r, ev3_r = np.linalg.eigh(Q3_wc.real)
                    q3_inv_half_r = (ev3_r / np.sqrt(ew3_r)) @ ev3_r.T
                    ge_wc_r = np.linalg.eigvalsh(q3_inv_half_r @ Q2_wc.real @ q3_inv_half_r)
                    evals_q2_c = np.linalg.eigvalsh(Q2_wc)
                    evals_q3_c = np.linalg.eigvalsh(Q3_wc)
                    imp_ratios = np.real(np.diag(Q2_wc)) / np.real(np.diag(Q3_wc))
                    rng_iso = np.random.default_rng(824)
                    v_iso = (rng_iso.standard_normal((200000, 25)) + 1j * rng_iso.standard_normal((200000, 25))).astype(np.complex128)
                    v_iso /= np.linalg.norm(v_iso, axis=1, keepdims=True)
                    q2_iso = np.sum((v_iso @ Q2_wc) * v_iso.conj(), axis=1).real
                    q3_iso = np.sum((v_iso @ Q3_wc) * v_iso.conj(), axis=1).real
                    iso_i3b_wins = int(np.sum(q3_iso < q2_iso))
                    iso_i2_wins = int(np.sum(q2_iso < q3_iso))
                    del v_iso, q2_iso, q3_iso

                    stats["step8_remediation"]["step8i_posthoc_cross_dataset_transfer"] = {
                        "matched_5p04_i2_vs_i3b": {
                            "I2_phi5p04": c_i2_504,
                            "I3b_phi5p04": c_i3b_504,
                        },
                        "matched_5p04_fixed_test_comparison": {
                            "i2_over_i3b_on_kmnist_frozen": c_i2_504["frozen_kmnist_mse"] / c_i3b_504["frozen_kmnist_mse"],
                            "i2_over_i3b_on_mnist_frozen": c_i2_504["frozen_mnist_mse"] / c_i3b_504["frozen_mnist_mse"],
                            "i2_eta_fov_mean": c_i2_504["eta_fov_mean"],
                            "i3b_eta_fov_mean": c_i3b_504["eta_fov_mean"],
                        },
                        "matched_5p04_coherent_efficiency": {
                            "I2": {
                                "basis_probe_eta_fov": wl_eff_i2["basis_probe_eta_fov"],
                                "basis_probe_eta_coh": wl_eff_i2["basis_probe_eta_coh"],
                                "coherent_in_phase_uniform_eta_coh": wl_eff_i2["coherent_in_phase_uniform_eta_coh"],
                                "mnist_image_eta_coh": wl_eff_i2["mnist_image_eta_coh"],
                                "kmnist_image_eta_coh": wl_eff_i2["kmnist_image_eta_coh"],
                            },
                            "I3b": {
                                "basis_probe_eta_fov": wl_eff_i3b["basis_probe_eta_fov"],
                                "basis_probe_eta_coh": wl_eff_i3b["basis_probe_eta_coh"],
                                "coherent_in_phase_uniform_eta_coh": wl_eff_i3b["coherent_in_phase_uniform_eta_coh"],
                                "mnist_image_eta_coh": wl_eff_i3b["mnist_image_eta_coh"],
                                "kmnist_image_eta_coh": wl_eff_i3b["kmnist_image_eta_coh"],
                            },
                            "i2_over_i3b_basis_fov": wl_eff_i2["basis_probe_eta_fov"] / wl_eff_i3b["basis_probe_eta_fov"],
                            "i2_over_i3b_mnist_image_coh": wl_eff_i2["mnist_image_eta_coh"] / wl_eff_i3b["mnist_image_eta_coh"],
                            "i2_over_i3b_kmnist_image_coh": wl_eff_i2["kmnist_image_eta_coh"] / wl_eff_i3b["kmnist_image_eta_coh"],
                            "i2_photon_budget_1e10_example": {
                                "incident_system_total": 1.0e10,
                                "incident_12wl_at_1e10_each": 1.2e11,
                                "total_fov_photons": 1.0e10 * wl_eff_i2["basis_probe_eta_fov"],
                                "wl_summed_per_pixel": 1.0e10 * wl_eff_i2["basis_probe_eta_fov"] / 25.0,
                                "per_wl_per_pixel_mean": 1.0e10 * wl_eff_i2["basis_probe_eta_fov"] / 300.0,
                                "per_wl_per_pixel_min": min(i2_mus_1e10),
                                "per_wl_per_pixel_max": max(i2_mus_1e10),
                                "poisson_darkest_channel": {
                                    "min_mu_per_channel_cell": min(i2_mus_1e10),
                                    "max_mu_per_channel_cell": max(i2_mus_1e10),
                                    "darkest_channel_zero_count_pct": 100.0 * max(i2_p0_1e10),
                                    "expected_zero_count_bins_of_300": float(sum(25.0 * p_z for p_z in i2_p0_1e10)),
                                    "total_photons_for_19p58_in_darkest_channel": 12.0 * 25.0 * 19.58 / float(np.min(i2_etas_wl)),
                                },
                            },
                            "photon_budget_jensen_bounds_and_allocation": {
                                "i2_zero_count_lower_bound_of_300": float(sum(25.0 * p_z for p_z in i2_p0_1e10)),
                                "i3b_zero_count_lower_bound_of_300": float(sum(25.0 * p_z for p_z in i3b_p0_1e10)),
                                "i3b_darkest_channel_zero_count_pct": 100.0 * max(i3b_p0_1e10),
                                "i3b_min_mu_per_channel_cell": min(i3b_mus_1e10),
                                "target_wl_summed_photons_per_pixel": 19.58,
                                "i2_equal_wl_photons_for_19p58": 12.0 * 25.0 * 19.58 / float(np.min(i2_etas_wl)),
                                "i3b_equal_wl_photons_for_19p58": 12.0 * 25.0 * 19.58 / float(np.min(i3b_etas_wl)),
                                "i2_allocated_wl_photons_for_19p58": float(25.0 * 19.58 * np.sum(1.0 / np.asarray(i2_etas_wl, dtype=np.float64))),
                                "i3b_allocated_wl_photons_for_19p58": float(25.0 * 19.58 * np.sum(1.0 / np.asarray(i3b_etas_wl, dtype=np.float64))),
                                "i2_per_seed_zero_count_lower_bounds_of_300": i2_zlb_s,
                                "i3b_per_seed_zero_count_lower_bounds_of_300": i3b_zlb_s,
                                "i2_worst_seed_equal_wl_photons_for_19p58": float(max(i2_eq_s)),
                                "i3b_worst_seed_equal_wl_photons_for_19p58": float(max(i3b_eq_s)),
                                "i2_worst_seed_allocated_wl_photons_for_19p58": float(max(i2_al_s)),
                                "i3b_worst_seed_allocated_wl_photons_for_19p58": float(max(i3b_al_s)),
                                "i2_single_fixed_all_seeds_allocated_photons_for_19p58": i2_fixed_all_al,
                                "i3b_single_fixed_all_seeds_allocated_photons_for_19p58": i3b_fixed_all_al,
                                "per_wl_1e10_each_i2_array_mean_mu": float(12.0 * float(np.mean(i2_mus_1e10))),
                                "per_wl_1e10_each_i2_darkest_wl_mu": float(12.0 * min(i2_mus_1e10)),
                                "per_wl_1e10_each_i3b_darkest_wl_mu": float(12.0 * min(i3b_mus_1e10)),
                            },
                        },
                        "matched_5p04_worst_case_generalized_eig": {
                            "complex_unit_input_i2_over_i3b_min": float(ge_wc_c[0]),
                            "complex_unit_input_i2_over_i3b_max": float(ge_wc_c[-1]),
                            "complex_eig_i2_better_count": int(np.sum(ge_wc_c < 1.0)),
                            "complex_eig_i3b_better_count": int(np.sum(ge_wc_c > 1.0)),
                            "per_seed_complex_min_max": per_seed_ge_minmax,
                            "real_signed_input_i2_over_i3b_min": float(ge_wc_r[0]),
                            "real_signed_input_i2_over_i3b_max": float(ge_wc_r[-1]),
                            "i2_worst_unit_complex_input_mse": float(evals_q2_c[-1]),
                            "i3b_worst_unit_complex_input_mse": float(evals_q3_c[-1]),
                            "single_pixel_impulse_i3b_wins_of_25": int(np.sum(imp_ratios > 1.0)),
                            "single_pixel_impulse_i2_win_indices": [int(i) for i in np.where(imp_ratios < 1.0)[0]],
                            "single_pixel_center_i2_over_i3b_ratio": float(imp_ratios[12]),
                            "single_pixel_topleft_i2_over_i3b_ratio": float(imp_ratios[0]),
                            "isotropic_unit_complex_200k_seed824": {"i3b_wins": iso_i3b_wins, "i2_wins": iso_i2_wins},
                        },
                        "matched_5p04_per_image_and_wavelength": per_img_block,
                        "readout_gain_calibration_controls": readout_cal_ctrl,
                        "matched_5p04_residual_decomposition": {
                            "I2_phi5p04": _decomp_504(i2_504_rs, include_geneig=True),
                            "I3b_phi5p04": _decomp_504(i3b_504_rs, include_geneig=False),
                        },
                        "i2_kmnist_frozen_drop_2p40_to_12p00": c_i2_240["frozen_kmnist_mse"] / c_i2_120["frozen_kmnist_mse"],
                        "all_cells": cross_by_cell,
                        "spatial_support_stats": spec_geom,
                    }

                    if s8h_runs_all and (s8_dir / "image_bw_step8h_2d_scaling_lock.json").is_file() and (s8_dir / "image_bw_step8i_generalization_lock.json").is_file():
                        l8h_sens = json.loads((s8_dir / "image_bw_step8h_2d_scaling_lock.json").read_text(encoding="utf-8"))
                        l8i_sens = json.loads((s8_dir / "image_bw_step8i_generalization_lock.json").read_text(encoding="utf-8"))
                        ref_nd_s = float(l8h_sens["reference_curve_params"]["N_over_D_ref"])
                        alpha_lock_s = float(l8h_sens["reference_curve_params"]["alpha_N_frozen"])
                        def _sens_cells(rs_src, lk_src, coh_list, phi_max=None):
                            out_c = []
                            for ch_nm in coh_list:
                                for it_k in lk_src["predeclared_geometry_interpolations"][ch_nm]:
                                    ph_k = float(it_k["phi_spec_raw"])
                                    if phi_max is not None and ph_k > phi_max:
                                        continue
                                    rs_c = [r_s for r_s in rs_src if r_s["cohort"] == ch_nm and abs(float(r_s["phi_spec_raw"]) - ph_k) < 1e-4]
                                    out_c.append({
                                        "cohort": ch_nm,
                                        "phi": ph_k,
                                        "nd": float(rs_c[0]["N_over_D_full"]),
                                        "pred1d": float(it_k["pred_1d_phi_raw"]),
                                        "obs_mean": float(np.mean([float(r_s["eps_test_refit_per_entry"]) for r_s in rs_c])),
                                        "runs": rs_c,
                                    })
                            return out_c
                        def _rms_alpha(cells_a, al_v):
                            errs_a = [math.log10(c_a["obs_mean"]) - math.log10(c_a["pred1d"] * ((c_a["nd"] / ref_nd_s) ** (-al_v))) for c_a in cells_a]
                            return float(math.sqrt(sum(e_a * e_a for e_a in errs_a) / len(errs_a))), errs_a
                        cells_8h_s = _sens_cells(s8h_runs_all, l8h_sens, ["H1_lowND_K6_M60_W13", "H2_highND_K8_M60_W10", "H3_highND_K10_M48_W8"])
                        cells_i1_s = _sens_cells(s8i_runs_all, l8i_sens, ["I1_paired_G1_K12_M60_W15"])
                        cells_i2_s = _sens_cells(s8i_runs_all, l8i_sens, ["I2_offnode_K9_M54_W12"], phi_max=10.0)
                        cells_km_s = _sens_cells(s8i_runs_all, l8i_sens, ["I3a_kmnist_bw_K8_M60_W15", "I3b_kmnist_offnode_K9_M54_W12"])
                        xs_s = np.array([math.log10(c_s["nd"] / ref_nd_s) for c_s in cells_8h_s])
                        ys_s = np.array([math.log10(c_s["obs_mean"] / c_s["pred1d"]) for c_s in cells_8h_s])
                        alpha_8h_opt_s = float(-np.sum(xs_s * ys_s) / np.sum(xs_s * xs_s))
                        A_qs, B_qs, C_qs = float(np.sum(xs_s * xs_s)), float(2.0 * np.sum(xs_s * ys_s)), float(np.sum(ys_s * ys_s) - len(cells_8h_s) * (0.35 ** 2))
                        disc_qs = math.sqrt(B_qs * B_qs - 4.0 * A_qs * C_qs)
                        ci_lo_s, ci_hi_s = [float(v) for v in stats["pillar1_physics_and_multiscale"]["fit_B8_spatial_regime"]["slope_ci95"]]
                        ci_alphas = sorted([-ci_lo_s, -ci_hi_s])
                        _, errs_i2_lock = _rms_alpha(cells_i2_s, alpha_lock_s)
                        i2_sq_sum = sum(x * x for x in errs_i2_lock)
                        def _rt_mean(src_r, ch_n, ph_t):
                            sub_r = [r_t for r_t in src_r if r_t["cohort"] == ch_n and abs(float(r_t["phi_spec_raw"]) - ph_t) < 1e-4]
                            return {
                                "n_runs": len(sub_r),
                                "mean_train_sec": float(np.mean([float(r_t["timing"]["train_sec"]) for r_t in sub_r])),
                                "mean_total_sec": float(np.mean([float(r_t["timing"]["total_sec"]) for r_t in sub_r])),
                            }
                        rt_i1 = _rt_mean(s8i_runs_all, "I1_paired_G1_K12_M60_W15", 3.2)
                        rt_h2 = _rt_mean(s8h_runs_all, "H2_highND_K8_M60_W10", 3.2)
                        rt_h3 = _rt_mean(s8h_runs_all, "H3_highND_K10_M48_W8", 3.2)

                        def _opt_alpha(cells_g: list[dict]) -> float:
                            xg = np.array([math.log10(cg["nd"] / ref_nd_s) for cg in cells_g], dtype=np.float64)
                            yg = np.array([math.log10(cg["obs_mean"] / cg["pred1d"]) for cg in cells_g], dtype=np.float64)
                            return float(-np.sum(xg * yg) / np.sum(xg * xg))

                        sq_9cell = []
                        worst_fac_9cell = {}
                        for ph_9 in (3.2, 4.48, 5.6):
                            v_i1_9 = float(np.mean([float(r["eps_test_refit_per_entry"]) for r in s8i_runs_all if r["cohort"] == "I1_paired_G1_K12_M60_W15" and abs(float(r["phi_spec_raw"]) - ph_9) < 1e-4]))
                            v_h2_9 = float(np.mean([float(r["eps_test_refit_per_entry"]) for r in s8h_runs_all if r["cohort"] == "H2_highND_K8_M60_W10" and abs(float(r["phi_spec_raw"]) - ph_9) < 1e-4]))
                            v_h3_9 = float(np.mean([float(r["eps_test_refit_per_entry"]) for r in s8h_runs_all if r["cohort"] == "H3_highND_K10_M48_W8" and abs(float(r["phi_spec_raw"]) - ph_9) < 1e-4]))
                            lg_9 = np.log10(np.array([v_i1_9, v_h2_9, v_h3_9], dtype=np.float64))
                            sq_9cell.extend(((lg_9 - np.mean(lg_9)) ** 2).tolist())
                            worst_fac_9cell[f"phi_{str(ph_9).replace('.', 'p')}"] = float(math.sqrt(max(v_i1_9, v_h2_9, v_h3_9) / min(v_i1_9, v_h2_9, v_h3_9)))

                        at2_504 = [np.load(BASE / r["optics_npz_relpath"])["A_target_c128"].astype(np.complex128) for r in i2_504_rs]
                        at3_504 = [np.load(BASE / r["optics_npz_relpath"])["A_target_c128"].astype(np.complex128) for r in i3b_504_rs]
                        same_seed_diff = float(max(np.max(np.abs(at2_504[idx_s] - at3_504[idx_s])) for idx_s in range(len(i2_504_rs))))
                        seed_501_502_diff = float(np.max(np.abs(at2_504[0] - at2_504[1])))
                        svs_36_tgt = [float(np.linalg.svd(A_s[w], compute_uv=False)[0]) for A_s in at2_504 for w in range(A_s.shape[0])]
                        _, errs_h1_lock = _rms_alpha([c_g for c_g in cells_8h_s if c_g["cohort"] == "H1_lowND_K6_M60_W13"], alpha_lock_s)
                        _, errs_h23_lock = _rms_alpha([c_g for c_g in cells_8h_s if c_g["cohort"] in ("H2_highND_K8_M60_W10", "H3_highND_K10_M48_W8")], alpha_lock_s)
                        e1_sq_m = float(np.mean(np.square(errs_h1_lock)))
                        e23_sq_m = float(np.mean(np.square(errs_h23_lock)))

                        stats["step8_remediation"]["step8h_8i_exponent_sensitivity_and_per_geom"] = {
                            "alpha_locked": alpha_lock_s,
                            "alpha_8h_diagnostic_opt": alpha_8h_opt_s,
                            "alpha_8h_threshold_0p35_range": [(-B_qs - disc_qs) / (2.0 * A_qs), (-B_qs + disc_qs) / (2.0 * A_qs)],
                            "per_cohort_posthoc_opt_alpha": {
                                "8H_H1_H2_H3_9pt": _opt_alpha(cells_8h_s),
                                "8I_I1_3pt": _opt_alpha(cells_i1_s),
                                "8I_I2_interior_3pt": _opt_alpha(cells_i2_s),
                                "8I_KMNIST_I3a_I3b_5pt": _opt_alpha(cells_km_s),
                            },
                            "nd2304_9cell_2d_structural_floor": {
                                "rms_floor_dex": float(math.sqrt(sum(sq_9cell) / len(sq_9cell))),
                                "per_phi_min_worst_factor": worst_fac_9cell,
                            },
                            "matched_5p04_target_seed_diff": {
                                "same_seed_max_abs_diff": same_seed_diff,
                                "seed_501_vs_502_max_abs_diff": seed_501_502_diff,
                            },
                            "shared_36_target_svd_bounds": {
                                "max_sv_min": float(min(svs_36_tgt)),
                                "max_sv_max": float(max(svs_36_tgt)),
                                "max_energy_gain_min": float(min(svs_36_tgt) ** 2),
                                "max_energy_gain_max": float(max(svs_36_tgt) ** 2),
                                "passive_amplitude_upper_bound_1_over_sv_max": float(1.0 / max(svs_36_tgt)),
                            },
                            "fov_to_aperture_area_ratios": {
                                "m60_fov20_pct": 100.0 * (20.0 / 60.0) ** 2,
                                "m54_fov20_pct": 100.0 * (20.0 / 54.0) ** 2,
                                "m48_fov20_pct": 100.0 * (20.0 / 48.0) ** 2,
                                "m36_fov20_pct": 100.0 * (20.0 / 36.0) ** 2,
                                "m96_fov20_pct": 100.0 * (20.0 / 96.0) ** 2,
                            },
                            "rms_by_alpha": {
                                k_nm: {
                                    "alpha_0": _rms_alpha(c_grp, 0.0)[0],
                                    "alpha_locked": _rms_alpha(c_grp, alpha_lock_s)[0],
                                    "alpha_8h_diagnostic_opt": _rms_alpha(c_grp, alpha_8h_opt_s)[0],
                                    "alpha_ci_low_2p335": _rms_alpha(c_grp, ci_alphas[0])[0],
                                    "alpha_ci_high_3p151": _rms_alpha(c_grp, ci_alphas[1])[0],
                                }
                                for k_nm, c_grp in (
                                    ("8H_H1_H2_H3_9pt", cells_8h_s),
                                    ("8I_I1_3pt", cells_i1_s),
                                    ("8I_I2_interior_3pt", cells_i2_s),
                                    ("8I_KMNIST_I3a_I3b_5pt", cells_km_s),
                                )
                            },
                            "per_geometry_8h_rms": {
                                coh_nm: _rms_alpha([c_g for c_g in cells_8h_s if c_g["cohort"] == coh_nm], alpha_lock_s)[0]
                                for coh_nm in ("H1_lowND_K6_M60_W13", "H2_highND_K8_M60_W10", "H3_highND_K10_M48_W8")
                            },
                            "h2_h3_pooled_rms_dex": float(math.sqrt(e23_sq_m)),
                            "min_h1_weight_for_0p35_rms": float(max(0.0, (e23_sq_m - 0.35 ** 2) / (e23_sq_m - e1_sq_m))),
                            "leave_one_seed_out_8h_rms": {
                                f"drop_seed_{ds_v}": float(math.sqrt(sum(
                                    (math.log10(np.mean([float(r_z["eps_test_refit_per_entry"]) for r_z in c_g["runs"] if int(r_z["seed"]) != ds_v]))
                                     - math.log10(c_g["pred1d"] * ((c_g["nd"] / ref_nd_s) ** (-alpha_lock_s)))) ** 2
                                    for c_g in cells_8h_s
                                ) / len(cells_8h_s)))
                                for ds_v in (401, 402, 403)
                            },
                            "i2_interior_sq_residual_share_pct": {
                                f"phi_{c_g['phi']:g}": 100.0 * (e_i2 * e_i2) / i2_sq_sum
                                for c_g, e_i2 in zip(cells_i2_s, errs_i2_lock)
                            },
                            "training_wallclock_rtx5090": {
                                "I1_phi3p2": rt_i1,
                                "H2_phi3p2": rt_h2,
                                "H3_phi3p2": rt_h3,
                                "i1_over_h3_train_time_ratio": rt_i1["mean_train_sec"] / rt_h3["mean_train_sec"],
                                "I2_phi5p04": _rt_mean(s8i_runs_all, "I2_offnode_K9_M54_W12", 5.04),
                                "I3b_phi5p04": _rt_mean(s8i_runs_all, "I3b_kmnist_offnode_K9_M54_W12", 5.04),
                            },
                        }

                        def _eval_screen(cells_sc: list[dict], thr_v: float) -> dict:
                            tp, tn, fp, fn = 0, 0, 0, 0
                            wrong = []
                            rows_sc = []
                            for cg_s in cells_sc:
                                pred_v = float(cg_s["pred1d"] * ((cg_s["nd"] / ref_nd_s) ** (-alpha_lock_s)))
                                obs_f = float(np.mean([float(rz["eps_test_frozen_train_gain_per_entry"]) for rz in cg_s["runs"]]))
                                p_pass = pred_v <= thr_v
                                o_pass = obs_f <= thr_v
                                if p_pass and o_pass:
                                    tp += 1
                                    outcome = "true_accept"
                                elif (not p_pass) and (not o_pass):
                                    tn += 1
                                    outcome = "true_reject"
                                elif p_pass and (not o_pass):
                                    fp += 1
                                    outcome = "false_accept"
                                    wrong.append({"cohort": cg_s["cohort"], "phi": cg_s["phi"], "pred_2d": pred_v, "obs_frozen": obs_f})
                                else:
                                    fn += 1
                                    outcome = "false_reject"
                                    wrong.append({"cohort": cg_s["cohort"], "phi": cg_s["phi"], "pred_2d": pred_v, "obs_frozen": obs_f})
                                rows_sc.append({
                                    "cohort": cg_s["cohort"],
                                    "phi": cg_s["phi"],
                                    "pred_2d": pred_v,
                                    "obs_frozen": obs_f,
                                    "pred_pass": p_pass,
                                    "obs_pass": o_pass,
                                    "outcome": outcome,
                                })
                            return {
                                "threshold": thr_v,
                                "n_cells": len(cells_sc),
                                "n_correct": tp + tn,
                                "true_accept": tp,
                                "true_reject": tn,
                                "false_accept": fp,
                                "false_reject": fn,
                                "misclassified": wrong,
                                "cells": rows_sc,
                            }

                        stats["step8_remediation"]["posthoc_screening_threshold_examples"] = {
                            "step8h_h1_h3_9cells_1e_4": _eval_screen(cells_8h_s, 1.0e-4),
                            "step8h_h1_h3_9cells_1e_3": _eval_screen(cells_8h_s, 1.0e-3),
                            "step8i_i2_3int_1e_4": _eval_screen(cells_i2_s, 1.0e-4),
                            "step8i_i2_3int_3e_4": _eval_screen(cells_i2_s, 3.0e-4),
                        }

                    if s8h_runs_all:
                        ch8_out = {}
                        n_triplets_checked = 0
                        for ph_c in (3.2, 4.48, 5.6):
                            i1_c = sorted([r for r in s8i_runs_all if r["cohort"] == "I1_paired_G1_K12_M60_W15" and abs(float(r["phi_spec_raw"]) - ph_c) < 1e-4], key=lambda x: int(x["seed"]))
                            h2_c = sorted([r for r in s8h_runs_all if r["cohort"] == "H2_highND_K8_M60_W10" and abs(float(r["phi_spec_raw"]) - ph_c) < 1e-4], key=lambda x: int(x["seed"]))
                            h3_c = sorted([r for r in s8h_runs_all if r["cohort"] == "H3_highND_K10_M48_W8" and abs(float(r["phi_spec_raw"]) - ph_c) < 1e-4], key=lambda x: int(x["seed"]))
                            if i1_c and h2_c and h3_c:
                                v_i1_8 = sum(_score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, False, max_ch=8) for r in i1_c) / len(i1_c)
                                v_h2_8 = sum(_score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, False, max_ch=8) for r in h2_c) / len(h2_c)
                                v_h3_8 = sum(_score_op_np(BASE / r["optics_npz_relpath"], sig_m_te, False, max_ch=8) for r in h3_c) / len(h3_c)
                                assert len(i1_c) == 3 and len(h2_c) == 3 and len(h3_c) == 3
                                tgt_eq = True
                                for r_i1, r_h2, r_h3 in zip(i1_c, h2_c, h3_c):
                                    assert int(r_i1["seed"]) == int(r_h2["seed"]) == int(r_h3["seed"])
                                    with np.load(BASE / r_i1["optics_npz_relpath"]) as z1, np.load(BASE / r_h2["optics_npz_relpath"]) as z2, np.load(BASE / r_h3["optics_npz_relpath"]) as z3:
                                        if not (np.array_equal(z1["A_target_c128"][:8], z2["A_target_c128"][:8]) and np.array_equal(z1["A_target_c128"][:8], z3["A_target_c128"][:8])):
                                            tgt_eq = False
                                    n_triplets_checked += 1
                                def _wl8_nm(r_w: dict) -> np.ndarray:
                                    bw_w = float(r_w["band_width"])
                                    return np.linspace(550.0 * (1.0 - bw_w / 2.0), 550.0 * (1.0 + bw_w / 2.0), int(r_w["W"]))[:8]
                                w1_8 = _wl8_nm(i1_c[0])
                                w2_8 = _wl8_nm(h2_c[0])
                                w3_8 = _wl8_nm(h3_c[0])
                                ch8_out[f"phi_{str(ph_c).replace('.', 'p')}"] = {
                                    "first_8_targets_identical": tgt_eq,
                                    "i1_ch8_mean": v_i1_8,
                                    "h2_ch8_mean": v_h2_8,
                                    "h3_ch8_mean": v_h3_8,
                                    "i1_over_h2_ch8": v_i1_8 / v_h2_8,
                                    "i1_over_h3_ch8": v_i1_8 / v_h3_8,
                                    "i1_wl8_nm_range": [float(w1_8[0]), float(w1_8[-1])],
                                    "h2_wl8_nm_range": [float(w2_8[0]), float(w2_8[-1])],
                                    "h3_wl8_nm_range": [float(w3_8[0]), float(w3_8[-1])],
                                    "max_abs_wl_diff_i1_vs_h3_nm": float(np.max(np.abs(w1_8 - w3_8))),
                                }
                        i1_h3_3p2 = float(stats["step8_remediation"]["step8i_generalization_summary"]["cross_stage_diagnostics"]["paired_ND2304_I1_H2_H3_G1"]["by_phi"]["phi_3p2"]["i1_over_h3"])
                        stats["step8_remediation"]["step8i_posthoc_first8_channels_nd2304"] = {
                            "cohorts_checked": ["I1", "H2", "H3"],
                            "seeds_checked": [401, 402, 403],
                            "n_triplets_checked": n_triplets_checked,
                            "by_phi": ch8_out,
                            "min_two_input_predictor_error_factor_at_3p2": math.sqrt(i1_h3_3p2),
                        }

                # Full 228-op OOD/refit range (#11)
                ood_ratios_all = []
                for tg_o, rs_o in (
                    ("8E", stats["step8_remediation"].get("image_bw_replayable_extension", {}).get("runs", [])),
                    ("8F", stats["step8_remediation"].get("image_bw_step8f_controls", {}).get("runs", [])),
                    ("8G", stats["step8_remediation"].get("image_bw_step8g_identifiability", {}).get("runs", [])),
                    ("8H", s8h_runs_all),
                    ("8I", s8i_runs_all),
                ):
                    for ro in rs_o:
                        ood_ratios_all.append((float(ro["eps_full_ood_per_entry"]) / float(ro["eps_test_refit_per_entry"]), tg_o, ro["run_id"]))
                if ood_ratios_all:
                    ood_ratios_all.sort(key=lambda x: x[0])
                    g2_phi5p6 = [r for r in stats["step8_remediation"].get("image_bw_step8g_identifiability", {}).get("runs", []) if r["cohort"] == "G2_geom_K8_M60_W8" and abs(float(r["phi_spec_raw"]) - 5.6) < 1e-4]
                    g2_mean_ratio = (
                        (sum(float(r["eps_full_ood_per_entry"]) for r in g2_phi5p6) / sum(float(r["eps_test_refit_per_entry"]) for r in g2_phi5p6))
                        if g2_phi5p6 else None
                    )
                    stats["step8_remediation"]["step8_all_228_ops_ood_over_refit_range"] = {
                        "n_operators": len(ood_ratios_all),
                        "min_ratio": ood_ratios_all[0][0],
                        "min_cohort": ood_ratios_all[0][1],
                        "min_run_id": ood_ratios_all[0][2],
                        "max_ratio": ood_ratios_all[-1][0],
                        "max_cohort": ood_ratios_all[-1][1],
                        "max_run_id": ood_ratios_all[-1][2],
                        "g2_phi5p6_group_mean_ratio": g2_mean_ratio,
                    }

                # #11/#12/#13 (39-page review): Joint-gain +/-0.10 nm detuning, float64 wavelength sensitivity, and endpoint-inclusive codebook PTQ
                m1_mask_p = BASE / "open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz"
                s6_mask_p = BASE / "open_suite/results_step6/archived_masks_q2/s6_M36_W4_B8_qtr2_s0.npz"
                if m1_mask_p.is_file() and s6_mask_p.is_file() and (BASE / "open_suite/step8_experiments/step8_common.py").is_file():
                    import torch  # noqa: E402
                    import importlib.util as _ilu_c  # noqa: E402
                    for _sp_c in (str(BASE / "open_suite/step8_experiments"), str(BASE / "open_suite/step5_experiments"), str(BASE / "experimental_agent/src")):
                        if _sp_c not in sys.path:
                            sys.path.insert(0, _sp_c)
                    import quantization as _q_mod  # noqa: E402
                    import step8_common as _s8c_mod  # noqa: E402
                    from step5_p1_grid_convergence import eval_frozen_on_grid as _eval_grid_c  # noqa: E402

                    dev_cpu = torch.device("cpu")
                    lam_c = 5.5e-7
                    dx_c = 0.5 * lam_c
                    h_base_c, h_max_c = 0.25 * lam_c, 1.25 * lam_c

                    _detune_ops_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]] = {}

                    def _run_ete_600(
                        At_np: np.ndarray,
                        Ap_p_np: np.ndarray,
                        Ap_n_np: np.ndarray,
                        noise_pows_pair: tuple[float, float] | None = None,
                    ) -> tuple[dict[str, Any], tuple[float, float]]:
                        Wm_e = At_np.shape[0]
                        pow_pos = float(np.mean(np.sum(np.abs(Ap_p_np) ** 2, axis=(1, 2)) / 625.0))
                        pow_neg = float(np.mean(np.sum(np.abs(Ap_n_np) ** 2, axis=(1, 2)) / 625.0))
                        eff_pows = noise_pows_pair if noise_pows_pair is not None else (pow_pos, pow_neg)
                        rng_ete = np.random.default_rng(2026)
                        ete_out: dict[str, Any] = {}
                        for n_ete in (1, 4, 16):
                            snr_lin_ete = 4000.0 / float(n_ete)
                            res_signs, deb_signs, rev_signs = [], [], []
                            m20_signs, p20_signs = [], []
                            s_maxwl, d_maxwl, r_maxwl = [], [], []
                            for sign_idx_e, Ash_np in enumerate((Ap_p_np, Ap_n_np)):
                                noise_var_ete = float(eff_pows[sign_idx_e]) / snr_lin_ete
                                sig_ete = math.sqrt(noise_var_ete)
                                s_vals, d_vals, r_vals, m20_v, p20_v = [], [], [], [], []
                                s_mw, d_mw, r_mw = [], [], []
                                for _ in range(600):
                                    X_pr = (rng_ete.standard_normal((n_ete, 25)) + 1j * rng_ete.standard_normal((n_ete, 25))).astype(np.complex128)
                                    X_pr /= np.linalg.norm(X_pr, axis=1, keepdims=True)
                                    Y_tgt = np.einsum("woi,pi->wpo", At_np, X_pr)
                                    Y_obs = np.einsum("woi,pi->wpo", Ash_np, X_pr) + sig_ete * (rng_ete.standard_normal((Wm_e, n_ete, 25)) + 1j * rng_ete.standard_normal((Wm_e, n_ete, 25))) / math.sqrt(2.0)
                                    num_et = np.sum(Y_tgt * np.conj(Y_obs), axis=(1, 2))
                                    pow_et = np.sum(np.abs(Y_obs) ** 2, axis=(1, 2))
                                    a_et = np.sum(np.abs(Y_tgt) ** 2, axis=(1, 2))
                                    deb_den = pow_et - float(n_ete) * 25.0 * noise_var_ete
                                    assert (deb_den > 0.0).all(), f"Non-positive debiased denominator at n={n_ete}"
                                    g_est = num_et / np.maximum(pow_et, 1e-30)
                                    g_deb = num_et / deb_den
                                    den_rev = np.conj(num_et)
                                    den_rev = np.where(np.abs(den_rev) > 1.0e-30, den_rev, 1.0e-30)
                                    g_rev = a_et / den_rev
                                    e_s_wl = np.mean(np.abs(At_np - g_est[:, None, None] * Ash_np) ** 2, axis=(1, 2))
                                    e_d_wl = np.mean(np.abs(At_np - g_deb[:, None, None] * Ash_np) ** 2, axis=(1, 2))
                                    e_r_wl = np.mean(np.abs(At_np - g_rev[:, None, None] * Ash_np) ** 2, axis=(1, 2))
                                    s_vals.append(float(np.mean(e_s_wl)))
                                    d_vals.append(float(np.mean(e_d_wl)))
                                    r_vals.append(float(np.mean(e_r_wl)))
                                    s_mw.append(float(np.max(e_s_wl)))
                                    d_mw.append(float(np.max(e_d_wl)))
                                    r_mw.append(float(np.max(e_r_wl)))
                                    if n_ete == 16:
                                        den_m20 = pow_et - 0.8 * float(n_ete) * 25.0 * noise_var_ete
                                        den_p20 = pow_et - 1.2 * float(n_ete) * 25.0 * noise_var_ete
                                        assert (den_p20 > 0.0).all(), "Non-positive +20% miscal denominator"
                                        m20_v.append(float(np.mean(np.abs(At_np - (num_et / den_m20)[:, None, None] * Ash_np) ** 2)))
                                        p20_v.append(float(np.mean(np.abs(At_np - (num_et / den_p20)[:, None, None] * Ash_np) ** 2)))
                                res_signs.append(np.asarray(s_vals, dtype=np.float64))
                                deb_signs.append(np.asarray(d_vals, dtype=np.float64))
                                rev_signs.append(np.asarray(r_vals, dtype=np.float64))
                                s_maxwl.append(np.asarray(s_mw, dtype=np.float64))
                                d_maxwl.append(np.asarray(d_mw, dtype=np.float64))
                                r_maxwl.append(np.asarray(r_mw, dtype=np.float64))
                                if n_ete == 16:
                                    m20_signs.append(np.asarray(m20_v, dtype=np.float64))
                                    p20_signs.append(np.asarray(p20_v, dtype=np.float64))
                            pos_a, neg_a = res_signs
                            pos_d, neg_d = deb_signs
                            pos_r, neg_r = rev_signs
                            all_s_mw = np.concatenate(s_maxwl)
                            all_d_mw = np.concatenate(d_maxwl)
                            all_r_mw = np.concatenate(r_maxwl)
                            entry_ete = {
                                "n_probes": n_ete,
                                "snr_linear_per_probe": snr_lin_ete,
                                "pos_mean_mse": float(np.mean(pos_a)),
                                "neg_mean_mse": float(np.mean(neg_a)),
                                "combined_mean_mse": float(0.5 * (np.mean(pos_a) + np.mean(neg_a))),
                                "pos_pass_1e4_pct": float(100.0 * np.mean(pos_a <= 1.0e-4)),
                                "neg_pass_1e4_pct": float(100.0 * np.mean(neg_a <= 1.0e-4)),
                                "combined_pass_1e4_pct": float(50.0 * (np.mean(pos_a <= 1.0e-4) + np.mean(neg_a <= 1.0e-4))),
                                "combined_pass_1e4_count": int(np.sum(pos_a <= 1.0e-4) + np.sum(neg_a <= 1.0e-4)),
                                "all_wl_max_pass_1e4_count": int(np.sum(all_s_mw <= 1.0e-4)),
                                "debiased_pos_mean_mse": float(np.mean(pos_d)),
                                "debiased_neg_mean_mse": float(np.mean(neg_d)),
                                "debiased_combined_mean_mse": float(0.5 * (np.mean(pos_d) + np.mean(neg_d))),
                                "debiased_pos_pass_1e4_pct": float(100.0 * np.mean(pos_d <= 1.0e-4)),
                                "debiased_neg_pass_1e4_pct": float(100.0 * np.mean(neg_d <= 1.0e-4)),
                                "debiased_combined_pass_1e4_pct": float(50.0 * (np.mean(pos_d <= 1.0e-4) + np.mean(neg_d <= 1.0e-4))),
                                "debiased_combined_pass_1e4_count": int(np.sum(pos_d <= 1.0e-4) + np.sum(neg_d <= 1.0e-4)),
                                "debiased_all_wl_max_pass_1e4_count": int(np.sum(all_d_mw <= 1.0e-4)),
                                "reverse_reg_pos_mean_mse": float(np.mean(pos_r)),
                                "reverse_reg_neg_mean_mse": float(np.mean(neg_r)),
                                "reverse_reg_combined_mean_mse": float(0.5 * (np.mean(pos_r) + np.mean(neg_r))),
                                "reverse_reg_combined_pass_1e4_pct": float(50.0 * (np.mean(pos_r <= 1.0e-4) + np.mean(neg_r <= 1.0e-4))),
                                "reverse_reg_combined_pass_1e4_count": int(np.sum(pos_r <= 1.0e-4) + np.sum(neg_r <= 1.0e-4)),
                                "reverse_reg_all_wl_max_pass_1e4_count": int(np.sum(all_r_mw <= 1.0e-4)),
                            }
                            if n_ete == 16:
                                p_deb_arr = np.concatenate([pos_d, neg_d]) <= 1.0e-4
                                p_rev_arr = np.concatenate([pos_r, neg_r]) <= 1.0e-4
                                b_rev_only = int(np.sum((~p_deb_arr) & p_rev_arr))
                                c_deb_only = int(np.sum(p_deb_arr & (~p_rev_arr)))
                                n_disc = b_rev_only + c_deb_only
                                if n_disc > 0:
                                    k_mc = min(b_rev_only, c_deb_only)
                                    mcnemar_p = min(1.0, 2.0 * sum(math.comb(n_disc, ki) for ki in range(k_mc + 1)) / (2.0 ** n_disc))
                                else:
                                    mcnemar_p = 1.0
                                entry_ete["mcnemar_rev_vs_debiased"] = {
                                    "rev_only_pass": b_rev_only,
                                    "debiased_only_pass": c_deb_only,
                                    "both_pass": int(np.sum(p_deb_arr & p_rev_arr)),
                                    "neither_pass": int(np.sum((~p_deb_arr) & (~p_rev_arr))),
                                    "exact_two_sided_p": float(mcnemar_p),
                                }
                                entry_ete["debiased_miscal_minus20pct_pass_1e4_pct"] = float(50.0 * (np.mean(m20_signs[0] <= 1.0e-4) + np.mean(m20_signs[1] <= 1.0e-4)))
                                entry_ete["debiased_miscal_plus20pct_pass_1e4_pct"] = float(50.0 * (np.mean(p20_signs[0] <= 1.0e-4) + np.mean(p20_signs[1] <= 1.0e-4)))
                            ete_out[f"n_{n_ete}"] = entry_ete
                        return ete_out, (pow_pos, pow_neg)

                    def _joint_detune_eval(mask_p: Path, q_eval: int) -> dict:
                        zm = np.load(mask_p)
                        Km, Mm, Wm = int(zm["K"]), int(zm["M_layer"]), int(zm["W"])
                        seed_m = int(zm["seed"]) if "seed" in zm else 0
                        ap_m = Mm * dx_c
                        h_list_m = [torch.from_numpy(zm["h_eff"].astype(np.float64)[i]).to(dev_cpu) for i in range(Km)]
                        wls_nom_m = _s8c_mod.make_wavelengths(Wm, band_width=0.175, lambda_m=lam_c, device=dev_cpu).to(torch.float64)
                        at_m = _s8c_mod.build_target_matrices(Wm, 25, 25, target_seed=seed_m, target_mode="polar").to(dev_cpu, dtype=torch.complex128).reshape(Wm, -1)
                        def _prop(wls_t: torch.Tensor) -> torch.Tensor:
                            return _eval_grid_c(
                                h_list=h_list_m, K=Km, M_layer=Mm, wavelengths_f64=wls_t, dx_phys=dx_c,
                                dil=1.5 * ap_m, dll=0.75 * ap_m, dlo=1.5 * ap_m, Ni_side=5, No_side=5,
                                q=q_eval, device=dev_cpu, n_material=1.72,
                            )["A_est"].reshape(Wm, -1)
                        a0_m = _prop(wls_nom_m)
                        ap_p = _prop(wls_nom_m + 0.10e-9)
                        ap_n = _prop(wls_nom_m - 0.10e-9)
                        def _fit_g(a_t_v: torch.Tensor, a_e_v: torch.Tensor) -> torch.Tensor:
                            return (a_t_v * a_e_v.conj()).sum(dim=-1) / (a_e_v.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
                        m0_m = _fit_g(at_m, a0_m)
                        mp_opt = _fit_g(at_m, ap_p)
                        mn_opt = _fit_g(at_m, ap_n)
                        m_joint = ((at_m * ap_p.conj()).sum(dim=-1) + (at_m * ap_n.conj()).sum(dim=-1)) / (
                            (ap_p.abs() ** 2).sum(dim=-1) + (ap_n.abs() ** 2).sum(dim=-1)
                        ).clamp(min=1e-30)
                        def _mse_g(a_e_v: torch.Tensor, g_v: torch.Tensor) -> float:
                            return float((((at_m - g_v[:, None] * a_e_v).abs() ** 2).sum(dim=-1).real / float(at_m.shape[-1])).mean().item())
                        fr_m = 0.5 * (_mse_g(ap_p, m0_m) + _mse_g(ap_n, m0_m))
                        jn_m = 0.5 * (_mse_g(ap_p, m_joint) + _mse_g(ap_n, m_joint))
                        or_m = 0.5 * (_mse_g(ap_p, mp_opt) + _mse_g(ap_n, mn_opt))
                        # Finite-probe per-channel response calibration without knowing drift sign (seed 1139, 160 draws/sign) (#4)
                        At_np = at_m.reshape(Wm, 25, 25).cpu().numpy().astype(np.complex128)
                        Ap_p_np = ap_p.reshape(Wm, 25, 25).cpu().numpy().astype(np.complex128)
                        Ap_n_np = ap_n.reshape(Wm, 25, 25).cpu().numpy().astype(np.complex128)
                        rng_pr = np.random.default_rng(1139)
                        def _finite_probe_stats(n_probes: int, snr_db: float | None, equal_noise_variance: bool = False, seed_val: int = 1139) -> tuple[float, float, float]:
                            rng_loc = rng_pr if (not equal_noise_variance and seed_val == 1139 and n_probes in (1, 4)) else np.random.default_rng(seed_val)
                            mses_fp = []
                            pw_ratio_max = 0.0
                            for Ash_np in (Ap_p_np, Ap_n_np):
                                ch_e_per_out = np.sum(np.abs(Ash_np) ** 2, axis=(1, 2)) / (25.0 * 25.0)
                                pw_ratio_max = max(pw_ratio_max, float(np.max(ch_e_per_out) / np.min(ch_e_per_out)))
                                for _ in range(160):
                                    X_pr = (rng_loc.standard_normal((n_probes, 25)) + 1j * rng_loc.standard_normal((n_probes, 25))).astype(np.complex128)
                                    X_pr /= np.linalg.norm(X_pr, axis=1, keepdims=True)
                                    Y_tgt = np.einsum("woi,pi->wpo", At_np, X_pr)
                                    Y_obs = np.einsum("woi,pi->wpo", Ash_np, X_pr)
                                    if snr_db is not None:
                                        base_p = np.full_like(ch_e_per_out, float(np.mean(ch_e_per_out))) if equal_noise_variance else ch_e_per_out
                                        sig_std = np.sqrt(base_p / (10.0 ** (snr_db / 10.0)))[:, None, None]
                                        n_pr = (rng_loc.standard_normal(Y_obs.shape) + 1j * rng_loc.standard_normal(Y_obs.shape)) / math.sqrt(2.0)
                                        Y_obs = Y_obs + sig_std * n_pr
                                    g_est = np.sum(Y_tgt * np.conj(Y_obs), axis=(1, 2)) / np.maximum(np.sum(np.abs(Y_obs) ** 2, axis=(1, 2)), 1e-30)
                                    E_fp = At_np - g_est[:, None, None] * Ash_np
                                    mses_fp.append(float(np.mean(np.abs(E_fp) ** 2)))
                            arr_fp = np.asarray(mses_fp, dtype=np.float64)
                            return float(np.mean(arr_fp)), float(np.percentile(arr_fp, 95)), pw_ratio_max

                        p1_mean, _, pw_minmax = _finite_probe_stats(1, None, equal_noise_variance=False, seed_val=1139)
                        p4_30_mean, _, _ = _finite_probe_stats(4, 30.0, equal_noise_variance=False, seed_val=1139)
                        p4_20_mean, p4_20_p95, _ = _finite_probe_stats(4, 20.0, equal_noise_variance=False, seed_val=1139)
                        eq_rng_30 = 1139
                        p4_eq30_mean, _, _ = _finite_probe_stats(4, 30.0, equal_noise_variance=True, seed_val=eq_rng_30 + 1)
                        p4_eq20_mean, p4_eq20_p95, _ = _finite_probe_stats(4, 20.0, equal_noise_variance=True, seed_val=eq_rng_30 + 2)

                        # Paired CRN (seed 1139, 160 draws/sign) comparing EqVar vs Per-WL at SNR=30 dB (#3)
                        rng_crn = np.random.default_rng(1139)
                        diffs_crn30 = []
                        for Ash_np in (Ap_p_np, Ap_n_np):
                            ch_e_per_out = np.sum(np.abs(Ash_np) ** 2, axis=(1, 2)) / (25.0 * 25.0)
                            sig_pw = np.sqrt(ch_e_per_out / (10.0 ** 3.0))[:, None, None]
                            sig_eq = np.sqrt(np.full_like(ch_e_per_out, float(np.mean(ch_e_per_out))) / (10.0 ** 3.0))[:, None, None]
                            for _ in range(160):
                                X_pr = (rng_crn.standard_normal((4, 25)) + 1j * rng_crn.standard_normal((4, 25))).astype(np.complex128)
                                X_pr /= np.linalg.norm(X_pr, axis=1, keepdims=True)
                                Y_tgt = np.einsum("woi,pi->wpo", At_np, X_pr)
                                Y_obs0 = np.einsum("woi,pi->wpo", Ash_np, X_pr)
                                z_u = (rng_crn.standard_normal(Y_obs0.shape) + 1j * rng_crn.standard_normal(Y_obs0.shape)) / math.sqrt(2.0)
                                Y_pw = Y_obs0 + sig_pw * z_u
                                Y_eq = Y_obs0 + sig_eq * z_u
                                g_pw = np.sum(Y_tgt * np.conj(Y_pw), axis=(1, 2)) / np.maximum(np.sum(np.abs(Y_pw) ** 2, axis=(1, 2)), 1e-30)
                                g_eq = np.sum(Y_tgt * np.conj(Y_eq), axis=(1, 2)) / np.maximum(np.sum(np.abs(Y_eq) ** 2, axis=(1, 2)), 1e-30)
                                mse_pw = float(np.mean(np.abs(At_np - g_pw[:, None, None] * Ash_np) ** 2))
                                mse_eq = float(np.mean(np.abs(At_np - g_eq[:, None, None] * Ash_np) ** 2))
                                diffs_crn30.append(mse_eq - mse_pw)
                        arr_crn30 = np.asarray(diffs_crn30, dtype=np.float64)
                        crn30_mean = float(np.mean(arr_crn30))
                        crn30_se = float(np.std(arr_crn30, ddof=1) / math.sqrt(len(arr_crn30)))

                        # Equal-total-exposure finite-probe calibration under EqVar noise (seed 2026, 600 draws/sign, total SNR=4000) (#9/#2)
                        ete_600, ete_pow_pair = _run_ete_600(At_np, Ap_p_np, Ap_n_np)
                        _detune_ops_cache[f"{mask_p.stem}_q{q_eval}"] = (At_np, Ap_p_np, Ap_n_np, ete_pow_pair)

                        return {
                            "tag": mask_p.stem,
                            "q_eval": q_eval,
                            "frozen_pm0p10nm_mean_mse": fr_m,
                            "joint_single_gain_pm0p10nm_mean_mse": jn_m,
                            "oracle_per_shift_pm0p10nm_mean_mse": or_m,
                            "joint_over_oracle_ratio": jn_m / or_m,
                            "channel_power_max_over_min": pw_minmax,
                            "rng_seeds_used": {"per_wl_stream": 1139, "eqvar_30db": eq_rng_30 + 1, "eqvar_20db": eq_rng_30 + 2},
                            "probe1_noiseless_mse": p1_mean,
                            "probe4_snr30db_mse": p4_30_mean,
                            "probe4_snr20db_mse": p4_20_mean,
                            "probe4_per_wl_snr20db_p95": p4_20_p95,
                            "probe4_eqvar_snr30db_mse": p4_eq30_mean,
                            "probe4_eqvar_snr20db_mse": p4_eq20_mean,
                            "probe4_eqvar_snr20db_p95": p4_eq20_p95,
                            "paired_crn_30db_eqvar_minus_perwl": {"mean_diff": crn30_mean, "ci95_halfwidth": 1.96 * crn30_se},
                            "equal_total_exposure_eqvar_600draws": ete_600,
                            "noise_model_note": "Per-WL SNR scales noise variance per channel by channel power P_w/10^(SNR/10); EqVar fixes total noise power equal across channels mean(P)/10^(SNR/10).",
                        }

                    # float64 wavelength vector comparison & endpoint-inclusive codebook PTQ on M48/W10
                    zm1 = np.load(m1_mask_p)
                    Km1, Mm1, Wm1 = int(zm1["K"]), int(zm1["M_layer"]), int(zm1["W"])
                    ap_m1 = Mm1 * dx_c
                    h_cont_m1 = [torch.from_numpy(zm1["h_eff"].astype(np.float64)[i]).to(dev_cpu) for i in range(Km1)]
                    hl_m1 = [h_c - h_base_c for h_c in h_cont_m1]
                    at_m1 = _s8c_mod.build_target_matrices(Wm1, 25, 25, target_seed=0, target_mode="polar").to(dev_cpu, dtype=torch.complex128).reshape(Wm1, -1)
                    wls_f32_m1 = _s8c_mod.make_wavelengths(Wm1, band_width=0.175, lambda_m=lam_c, device=dev_cpu).to(torch.float64)
                    wls_f64_m1 = torch.linspace(0.9125 * lam_c, 1.0875 * lam_c, Wm1, dtype=torch.float64, device=dev_cpu)

                    def _prop_m1(h_in: list[torch.Tensor], wls_t: torch.Tensor, q_v: int) -> torch.Tensor:
                        return _eval_grid_c(
                            h_list=h_in, K=Km1, M_layer=Mm1, wavelengths_f64=wls_t, dx_phys=dx_c,
                            dil=1.5 * ap_m1, dll=0.75 * ap_m1, dlo=1.5 * ap_m1, Ni_side=5, No_side=5,
                            q=q_v, device=dev_cpu, n_material=1.72,
                        )["A_est"].reshape(Wm1, -1)

                    def _fit_and_mse_m1(a_e: torch.Tensor, g_override: torch.Tensor | None = None) -> tuple[float, torch.Tensor]:
                        g_v = g_override if g_override is not None else ((at_m1 * a_e.conj()).sum(dim=-1) / (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30))
                        mse_v = float((((at_m1 - g_v[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(at_m1.shape[-1])).mean().item())
                        return mse_v, g_v

                    q1_f32_mse, g_f32_q1 = _fit_and_mse_m1(_prop_m1(h_cont_m1, wls_f32_m1, 1))
                    a_q1_f64 = _prop_m1(h_cont_m1, wls_f64_m1, 1)
                    q1_f64_refit_mse, _ = _fit_and_mse_m1(a_q1_f64)
                    q1_f64_frozen_mse, _ = _fit_and_mse_m1(a_q1_f64, g_override=g_f32_q1)
                    q2_f32_mse, _ = _fit_and_mse_m1(_prop_m1(h_cont_m1, wls_f32_m1, 2))
                    q2_f64_mse, _ = _fit_and_mse_m1(_prop_m1(h_cont_m1, wls_f64_m1, 2))

                    # Paired M36 (s6_M36_W4_B8_qtr2_s0, q=2) float64 wavelength control (#18)
                    zs6 = np.load(s6_mask_p)
                    Ks6, Ms6, Ws6 = int(zs6["K"]), int(zs6["M_layer"]), int(zs6["W"])
                    ap_s6 = Ms6 * dx_c
                    h_s6 = [torch.from_numpy(zs6["h_eff"].astype(np.float64)[i]).to(dev_cpu) for i in range(Ks6)]
                    at_s6 = _s8c_mod.build_target_matrices(Ws6, 25, 25, target_seed=int(zs6["seed"]) if "seed" in zs6 else 0, target_mode="polar").to(dev_cpu, dtype=torch.complex128).reshape(Ws6, -1)
                    wls_f32_s6 = _s8c_mod.make_wavelengths(Ws6, band_width=0.175, lambda_m=lam_c, device=dev_cpu).to(torch.float64)
                    wls_f64_s6 = torch.linspace(0.9125 * lam_c, 1.0875 * lam_c, Ws6, dtype=torch.float64, device=dev_cpu)
                    def _prop_s6(wls_t: torch.Tensor) -> torch.Tensor:
                        return _eval_grid_c(
                            h_list=h_s6, K=Ks6, M_layer=Ms6, wavelengths_f64=wls_t, dx_phys=dx_c,
                            dil=1.5 * ap_s6, dll=0.75 * ap_s6, dlo=1.5 * ap_s6, Ni_side=5, No_side=5,
                            q=2, device=dev_cpu, n_material=1.72,
                        )["A_est"].reshape(Ws6, -1)
                    a_s6_f32 = _prop_s6(wls_f32_s6)
                    a_s6_f64 = _prop_s6(wls_f64_s6)
                    g_s6_f32 = (at_s6 * a_s6_f32.conj()).sum(dim=-1) / (a_s6_f32.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
                    g_s6_f64 = (at_s6 * a_s6_f64.conj()).sum(dim=-1) / (a_s6_f64.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
                    s6_f32_mse = float((((at_s6 - g_s6_f32[:, None] * a_s6_f32).abs() ** 2).sum(dim=-1).real / float(at_s6.shape[-1])).mean().item())
                    s6_f64_refit_mse = float((((at_s6 - g_s6_f64[:, None] * a_s6_f64).abs() ** 2).sum(dim=-1).real / float(at_s6.shape[-1])).mean().item())
                    s6_f64_frozen_mse = float((((at_s6 - g_s6_f32[:, None] * a_s6_f64).abs() ** 2).sum(dim=-1).real / float(at_s6.shape[-1])).mean().item())

                    codebook_rows = {}
                    for B_cb in (2, 3, 4, 6, 8):
                        h_pap = [(_q_mod.Q_B(hl, B_cb, h_max_c) + h_base_c).to(torch.float64) for hl in hl_m1]
                        step_ep = h_max_c / float((2 ** B_cb) - 1)
                        h_end = [((torch.clamp(torch.round(torch.clamp(hl, 0.0, h_max_c) / step_ep), 0, (2 ** B_cb) - 1) * step_ep) + h_base_c).to(torch.float64) for hl in hl_m1]
                        mse_pap, _ = _fit_and_mse_m1(_prop_m1(h_pap, wls_f32_m1, 1))
                        mse_end, _ = _fit_and_mse_m1(_prop_m1(h_end, wls_f32_m1, 1))
                        codebook_rows[f"B{B_cb}"] = {
                            "B": B_cb,
                            "paper_codebook_ptq_mse": mse_pap,
                            "endpoint_inclusive_codebook_ptq_mse": mse_end,
                        }

                    # Oracle 1e-4 detuning margin check on m1 (q=1) and wider +/-0.25nm check on s6 (q=2) (+f64 nominal WL & common abs noise #9)
                    def _oracle_detune_m1_q1_pw(dlam_nm: float, wls_base: torch.Tensor = wls_f32_m1) -> tuple[float, list[float]]:
                        a_d = _prop_m1(h_cont_m1, wls_base + dlam_nm * 1.0e-9, 1)
                        g_d = (at_m1 * a_d.conj()).sum(dim=-1) / (a_d.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
                        pw_d = (((at_m1 - g_d[:, None] * a_d).abs() ** 2).sum(dim=-1).real / float(at_m1.shape[-1])).tolist()
                        return float(sum(pw_d) / len(pw_d)), [float(v) for v in pw_d]

                    def _oracle_detune_m1_q1(dlam_nm: float) -> float:
                        return _oracle_detune_m1_q1_pw(dlam_nm)[0]

                    def _find_dlam_1e4(sign_d: float, use_max_wl: bool = False, wls_base: torch.Tensor = wls_f32_m1) -> float:
                        lo_d, hi_d = (0.080, 0.110) if use_max_wl else (0.100, 0.110)
                        def _score_fn(d_val: float) -> float:
                            mean_v, pw_v = _oracle_detune_m1_q1_pw(sign_d * d_val, wls_base)
                            return float(max(pw_v)) if use_max_wl else mean_v
                        assert _score_fn(lo_d) < 1.0e-4 < _score_fn(hi_d)
                        for _ in range(30):
                            mid_d = 0.5 * (lo_d + hi_d)
                            if _score_fn(mid_d) <= 1.0e-4:
                                lo_d = mid_d
                            else:
                                hi_d = mid_d
                        return float(0.5 * (lo_d + hi_d))

                    def _oracle_detune_s6_q2_pw(dlam_nm: float, wls_base: torch.Tensor = wls_f32_s6) -> tuple[float, list[float]]:
                        a_d = _prop_s6(wls_base + dlam_nm * 1.0e-9)
                        g_d = (at_s6 * a_d.conj()).sum(dim=-1) / (a_d.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
                        pw_d = (((at_s6 - g_d[:, None] * a_d).abs() ** 2).sum(dim=-1).real / float(at_s6.shape[-1])).tolist()
                        return float(sum(pw_d) / len(pw_d)), [float(v) for v in pw_d]

                    def _oracle_detune_s6_q2(dlam_nm: float) -> float:
                        return _oracle_detune_s6_q2_pw(dlam_nm)[0]

                    def _find_dlam_1e4_s6_maxwl(sign_d: float, wls_base: torch.Tensor = wls_f32_s6) -> float:
                        lo_d, hi_d = 0.250, 0.500
                        assert max(_oracle_detune_s6_q2_pw(sign_d * lo_d, wls_base)[1]) < 1.0e-4 < max(_oracle_detune_s6_q2_pw(sign_d * hi_d, wls_base)[1])
                        for _ in range(30):
                            mid_d = 0.5 * (lo_d + hi_d)
                            if max(_oracle_detune_s6_q2_pw(sign_d * mid_d, wls_base)[1]) <= 1.0e-4:
                                lo_d = mid_d
                            else:
                                hi_d = mid_d
                        return float(0.5 * (lo_d + hi_d))

                    _m1_pos010_mean, _m1_pos010_pw = _oracle_detune_m1_q1_pw(0.100)
                    _m1_neg010_mean, _m1_neg010_pw = _oracle_detune_m1_q1_pw(-0.100)
                    _joint_m1_q1 = _joint_detune_eval(m1_mask_p, 1)
                    _joint_m1_q2 = _joint_detune_eval(m1_mask_p, 2)
                    _joint_s6_q2 = _joint_detune_eval(s6_mask_p, 2)
                    _At_m1, _App_m1, _Apn_m1, _pow_m1 = _detune_ops_cache[f"{m1_mask_p.stem}_q1"]
                    _At_s6, _App_s6, _Apn_s6, _pow_s6 = _detune_ops_cache[f"{s6_mask_p.stem}_q2"]
                    _common_m1_noise_s6 = _run_ete_600(_At_s6, _App_s6, _Apn_s6, noise_pows_pair=_pow_m1)[0]["n_16"]
                    _common_s6_noise_m1 = _run_ete_600(_At_m1, _App_m1, _Apn_m1, noise_pows_pair=_pow_s6)[0]["n_16"]

                    stats["step8_remediation"]["archived_mask_calibration_and_codebook_controls"] = {
                        "joint_pm0p10nm_detuning": {
                            "m1_M48_W10_q1": _joint_m1_q1,
                            "m1_M48_W10_q2": _joint_m1_q2,
                            "s6_M36_W4_q2": _joint_s6_q2,
                        },
                        "common_abs_noise_ete_n16_600draws": {
                            "m1_pos_neg_mean_ch_pow": list(_pow_m1),
                            "s6_pos_neg_mean_ch_pow": list(_pow_s6),
                            "noise_from_m1_pow": {
                                "m1": {
                                    "raw_pass": _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["combined_pass_1e4_count"],
                                    "debiased_pass": _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["debiased_combined_pass_1e4_count"],
                                    "reverse_pass": _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["reverse_reg_combined_pass_1e4_count"],
                                    "all_wl_max_pass": [
                                        _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["all_wl_max_pass_1e4_count"],
                                        _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["debiased_all_wl_max_pass_1e4_count"],
                                        _joint_m1_q1["equal_total_exposure_eqvar_600draws"]["n_16"]["reverse_reg_all_wl_max_pass_1e4_count"],
                                    ],
                                },
                                "s6": {
                                    "raw_pass": _common_m1_noise_s6["combined_pass_1e4_count"],
                                    "debiased_pass": _common_m1_noise_s6["debiased_combined_pass_1e4_count"],
                                    "reverse_pass": _common_m1_noise_s6["reverse_reg_combined_pass_1e4_count"],
                                    "all_wl_max_pass": [
                                        _common_m1_noise_s6["all_wl_max_pass_1e4_count"],
                                        _common_m1_noise_s6["debiased_all_wl_max_pass_1e4_count"],
                                        _common_m1_noise_s6["reverse_reg_all_wl_max_pass_1e4_count"],
                                    ],
                                },
                            },
                            "noise_from_s6_pow": {
                                "m1": {
                                    "raw_pass": _common_s6_noise_m1["combined_pass_1e4_count"],
                                    "debiased_pass": _common_s6_noise_m1["debiased_combined_pass_1e4_count"],
                                    "reverse_pass": _common_s6_noise_m1["reverse_reg_combined_pass_1e4_count"],
                                    "all_wl_max_pass": [
                                        _common_s6_noise_m1["all_wl_max_pass_1e4_count"],
                                        _common_s6_noise_m1["debiased_all_wl_max_pass_1e4_count"],
                                        _common_s6_noise_m1["reverse_reg_all_wl_max_pass_1e4_count"],
                                    ],
                                },
                                "s6": {
                                    "raw_pass": _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["combined_pass_1e4_count"],
                                    "debiased_pass": _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["debiased_combined_pass_1e4_count"],
                                    "reverse_pass": _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["reverse_reg_combined_pass_1e4_count"],
                                    "all_wl_max_pass": [
                                        _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["all_wl_max_pass_1e4_count"],
                                        _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["debiased_all_wl_max_pass_1e4_count"],
                                        _joint_s6_q2["equal_total_exposure_eqvar_600draws"]["n_16"]["reverse_reg_all_wl_max_pass_1e4_count"],
                                    ],
                                },
                            },
                        },
                        "detuning_1e4_oracle_margin": {
                            "m1_q1_pos_0p090nm": _oracle_detune_m1_q1(0.090),
                            "m1_q1_neg_0p090nm": _oracle_detune_m1_q1(-0.090),
                            "m1_q1_pos_0p100nm": _m1_pos010_mean,
                            "m1_q1_neg_0p100nm": _m1_neg010_mean,
                            "m1_q1_pos_0p100nm_max_wl_mse": float(max(_m1_pos010_pw)),
                            "m1_q1_neg_0p100nm_max_wl_mse": float(max(_m1_neg010_pw)),
                            "m1_q1_pos_0p100nm_n_wl_fail_1e4": int(sum(v > 1.0e-4 for v in _m1_pos010_pw)),
                            "m1_q1_neg_0p100nm_n_wl_fail_1e4": int(sum(v > 1.0e-4 for v in _m1_neg010_pw)),
                            "m1_q1_pos_0p110nm": _oracle_detune_m1_q1(0.110),
                            "m1_q1_neg_0p110nm": _oracle_detune_m1_q1(-0.110),
                            "m1_q1_pos_1e4_threshold_nm": _find_dlam_1e4(1.0, False),
                            "m1_q1_neg_1e4_threshold_nm": _find_dlam_1e4(-1.0, False),
                            "m1_q1_pos_max_wl_1e4_threshold_nm": _find_dlam_1e4(1.0, True),
                            "m1_q1_neg_max_wl_1e4_threshold_nm": _find_dlam_1e4(-1.0, True),
                            "m1_q1_pos_1e4_threshold_f64_nm": _find_dlam_1e4(1.0, False, wls_f64_m1),
                            "m1_q1_neg_1e4_threshold_f64_nm": _find_dlam_1e4(-1.0, False, wls_f64_m1),
                            "m1_q1_pos_max_wl_1e4_threshold_f64_nm": _find_dlam_1e4(1.0, True, wls_f64_m1),
                            "m1_q1_neg_max_wl_1e4_threshold_f64_nm": _find_dlam_1e4(-1.0, True, wls_f64_m1),
                            "s6_q2_pos_0p250nm": _oracle_detune_s6_q2(0.250),
                            "s6_q2_neg_0p250nm": _oracle_detune_s6_q2(-0.250),
                            "s6_q2_pos_max_wl_1e4_threshold_nm": _find_dlam_1e4_s6_maxwl(1.0),
                            "s6_q2_neg_max_wl_1e4_threshold_nm": _find_dlam_1e4_s6_maxwl(-1.0),
                            "s6_q2_pos_max_wl_1e4_threshold_f64_nm": _find_dlam_1e4_s6_maxwl(1.0, wls_f64_s6),
                            "s6_q2_neg_max_wl_1e4_threshold_f64_nm": _find_dlam_1e4_s6_maxwl(-1.0, wls_f64_s6),
                        },
                        "wavelength_float64_sensitivity_m1": {
                            "max_abs_wl_diff_nm": float(torch.max(torch.abs(wls_f64_m1 - wls_f32_m1)).item() * 1e9),
                            "q1_float32_refit_mse": q1_f32_mse,
                            "q1_float64_refit_mse": q1_f64_refit_mse,
                            "q1_float64_frozen_f32_gain_mse": q1_f64_frozen_mse,
                            "q2_float32_refit_mse": q2_f32_mse,
                            "q2_float64_refit_mse": q2_f64_mse,
                        },
                        "wavelength_float64_sensitivity_s6_q2": {
                            "max_abs_wl_diff_nm": float(torch.max(torch.abs(wls_f64_s6 - wls_f32_s6)).item() * 1e9),
                            "q2_float32_refit_mse": s6_f32_mse,
                            "q2_float64_refit_mse": s6_f64_refit_mse,
                            "q2_float64_frozen_f32_gain_mse": s6_f64_frozen_mse,
                        },
                        "codebook_ptq_m1_q1": codebook_rows,
                    }

    if isinstance(stats.get("step8_remediation"), dict):
        s8h_lk_p = s8_dir / "image_bw_step8h_2d_scaling_lock.json"
        if s8h_lk_p.is_file():
            lk8h_sr = json.loads(s8h_lk_p.read_text(encoding="utf-8"))
            ref8_pts = lk8h_sr["historical_test_refit_prior_M60_W15_seeds_0_1_2"]["mnist_spatial_8pt"]
            ref_phi_sr = np.asarray([float(p["phi_spec_raw"]) for p in ref8_pts], dtype=np.float64)
            ref_log_sr = np.asarray([math.log10(float(p["obs_mean_mse"])) for p in ref8_pts], dtype=np.float64)
            w_ref_sr = int(lk8h_sr["reference_curve_params"]["W_ref"])
            ref_phi_adj_sr = ref_phi_sr * (float(w_ref_sr) / float(w_ref_sr - 1))
            nd_ref_sr = float(lk8h_sr["reference_curve_params"]["N_over_D_ref"])
            aN_sr = float(lk8h_sr["reference_curve_params"]["alpha_N_frozen"])

            def _sr_eval_cohort(fname_sr: str, coh_prefix_tuple: tuple[str, ...], enc_sr: str, interior_only: bool = False) -> dict:
                fp_sr = s8_dir / fname_sr
                if not fp_sr.is_file():
                    return {}
                d_sr = json.loads(fp_sr.read_text(encoding="utf-8"))
                by_c: dict[tuple[str, int, int, int, float], list[dict]] = {}
                for r_sr in d_sr.get("runs", []):
                    if str(r_sr.get("input_dist", "")).lower() != enc_sr:
                        continue
                    if str(r_sr.get("loss_precision", "complex64")) != "complex64" or float(r_sr.get("loss_eps", 1e-10)) < 1e-20:
                        continue
                    c_sr = str(r_sr.get("cohort", ""))
                    if not c_sr.startswith(coh_prefix_tuple):
                        continue
                    by_c.setdefault((c_sr, int(r_sr["K"]), int(r_sr["M_layer"]), int(r_sr["W"]), round(float(r_sr["band_width"]), 6)), []).append(r_sr)
                e_raw, e_adj, items_sr = [], [], []
                for (c_sr, K_sr, M_sr, W_sr, bw_sr), grp_sr in sorted(by_c.items()):
                    phi_raw_v = bw_sr * K_sr * M_sr / float(W_sr)
                    if interior_only and phi_raw_v >= 10.0:
                        continue
                    mse_sr = float(np.mean([float(x["eps_test_refit_per_entry"]) for x in grp_sr]))
                    nd_sr = (K_sr * M_sr * M_sr) / (2.0 * W_sr * 625.0)
                    phi_adj_v = bw_sr * K_sr * M_sr / float(W_sr - 1)
                    p_raw_sr = float(np.interp(phi_raw_v, ref_phi_sr, ref_log_sr)) - aN_sr * math.log10(nd_sr / nd_ref_sr)
                    p_adj_sr = float(np.interp(phi_adj_v, ref_phi_adj_sr, ref_log_sr)) - aN_sr * math.log10(nd_sr / nd_ref_sr)
                    y_sr = math.log10(mse_sr)
                    r_r, r_a = y_sr - p_raw_sr, y_sr - p_adj_sr
                    e_raw.append(r_r)
                    e_adj.append(r_a)
                    items_sr.append(dict(cohort=c_sr, K=K_sr, M=M_sr, W=W_sr, nd=nd_sr, phi_raw=phi_raw_v, phi_adj=phi_adj_v, res_raw=r_r, res_adj=r_a))
                return {
                    "n_cells": len(items_sr),
                    "rms_2d_phi_raw_dex": float(np.sqrt(np.mean(np.square(e_raw)))),
                    "rms_2d_phi_adj_dex": float(np.sqrt(np.mean(np.square(e_adj)))),
                    "delta_rms_dex": float(np.sqrt(np.mean(np.square(e_adj))) - np.sqrt(np.mean(np.square(e_raw)))),
                    "_items": items_sr,
                }

            cohorts_sr = {
                "step8e_E2_matched_nd": _sr_eval_cohort("image_bw_replayable_extension.json", ("E2",), "mnist_spatial"),
                "step8f_F2_F3_matched_nd": _sr_eval_cohort("image_bw_step8f_controls.json", ("F2", "F3"), "mnist_spatial"),
                "step8g_G1_G3_mnist": _sr_eval_cohort("image_bw_step8g_identifiability.json", ("G1", "G2", "G3"), "mnist_spatial"),
                "step8g_G4_fmnist": _sr_eval_cohort("image_bw_step8g_identifiability.json", ("G4",), "fmnist_spatial"),
                "step8h_H1_H3_heldout": _sr_eval_cohort("image_bw_step8h_2d_scaling.json", ("H1", "H2", "H3"), "mnist_spatial"),
                "step8i_I1_paired": _sr_eval_cohort("image_bw_step8i_generalization.json", ("I1",), "mnist_spatial"),
                "step8i_I2_interior": _sr_eval_cohort("image_bw_step8i_generalization.json", ("I2",), "mnist_spatial", interior_only=True),
                "step8i_I3a_I3b_kmnist": _sr_eval_cohort("image_bw_step8i_generalization.json", ("I3a", "I3b"), "kmnist_spatial"),
            }
            h0_sr = _sr_eval_cohort("image_bw_step8h_2d_scaling.json", ("H0",), "mnist_spatial")
            pooled27_items = []
            for k_p27 in ("step8g_G1_G3_mnist", "step8h_H1_H3_heldout", "step8i_I1_paired", "step8i_I2_interior"):
                pooled27_items.extend(cohorts_sr[k_p27]["_items"])
            pooled27_items.extend(h0_sr.get("_items", []))
            res_raw_27 = np.asarray([it["res_raw"] for it in pooled27_items], dtype=np.float64)
            res_adj_27 = np.asarray([it["res_adj"] for it in pooled27_items], dtype=np.float64)
            logW_27 = np.asarray([math.log10(float(it["W"])) for it in pooled27_items], dtype=np.float64)
            logK_27 = np.asarray([math.log10(float(it["K"])) for it in pooled27_items], dtype=np.float64)
            logM_27 = np.asarray([math.log10(float(it["M"])) for it in pooled27_items], dtype=np.float64)
            logW_rel_27 = np.asarray([math.log10(float(it["W"]) / float(w_ref_sr)) for it in pooled27_items], dtype=np.float64)
            logND_rel_27 = np.asarray([math.log10(float(it["nd"]) / nd_ref_sr) for it in pooled27_items], dtype=np.float64)

            beta_W_27 = float(np.dot(logW_rel_27, res_adj_27) / np.dot(logW_rel_27, logW_rel_27))
            rms_adj_27 = float(np.sqrt(np.mean(np.square(res_adj_27))))
            rms_w_27 = float(np.sqrt(np.mean(np.square(res_adj_27 - beta_W_27 * logW_rel_27))))
            X27_2p = np.column_stack([logND_rel_27, logW_rel_27])
            b2_27, *_ = np.linalg.lstsq(X27_2p, res_adj_27, rcond=None)
            rms_2p_27 = float(np.sqrt(np.mean(np.square(res_adj_27 - X27_2p @ b2_27))))

            g8g_items = cohorts_sr["step8g_G1_G3_mnist"]["_items"]
            lw_8g = np.asarray([math.log10(float(it["W"]) / float(w_ref_sr)) for it in g8g_items], dtype=np.float64)
            ra_8g = np.asarray([it["res_adj"] for it in g8g_items], dtype=np.float64)
            beta_W_8g = float(np.dot(lw_8g, ra_8g) / np.dot(lw_8g, lw_8g))
            all_sr_groups = dict(cohorts_sr)
            all_sr_groups["step8h_H0_repeat"] = h0_sr
            transfer_w_8g = {}
            for k_tr, grp_tr in all_sr_groups.items():
                items_tr = grp_tr.get("_items", [])
                if not items_tr:
                    continue
                rr_tr = np.asarray([it["res_raw"] for it in items_tr], dtype=np.float64)
                ra_tr = np.asarray([it["res_adj"] for it in items_tr], dtype=np.float64)
                rw_tr = np.asarray([it["res_adj"] - beta_W_8g * math.log10(float(it["W"]) / float(w_ref_sr)) for it in items_tr], dtype=np.float64)
                transfer_w_8g[k_tr] = {
                    "n_cells": len(items_tr),
                    "rms_raw": float(np.sqrt(np.mean(np.square(rr_tr)))),
                    "rms_adj": float(np.sqrt(np.mean(np.square(ra_tr)))),
                    "rms_adj_plus_W_8G": float(np.sqrt(np.mean(np.square(rw_tr)))),
                }

            s2_cand = [p for p in stats["pillar1_physics_and_multiscale"]["multiscale_B8_points"] if float(p["N_over_D"]) >= 1.35]
            s2_sel_raw = [p["run_id"] for p in s2_cand if float(p["phi_spec"]) >= 5.0]
            s2_sel_adj = [p["run_id"] for p in s2_cand if float(p["phi_spec"]) * float(p["W"]) / float(int(p["W"]) - 1) >= 5.0]
            s2_exc_adj = [float(p["phi_spec"]) * float(p["W"]) / float(int(p["W"]) - 1) for p in s2_cand if p["run_id"] not in s2_sel_adj]
            s2_inc_adj = [float(p["phi_spec"]) * float(p["W"]) / float(int(p["W"]) - 1) for p in s2_cand if p["run_id"] in s2_sel_adj]

            rd_sr = stats["step8_remediation"].get("step8i_posthoc_cross_dataset_transfer", {}).get("matched_5p04_residual_decomposition", {})
            i2_o16 = float(((rd_sr.get("I2_phi5p04") or {}).get("mnist") or {}).get("outer16_mse", np.nan))
            i3b_mn_sr = (rd_sr.get("I3b_phi5p04") or {}).get("mnist") or {}
            i3b_o16 = float(i3b_mn_sr.get("outer16_mse", np.nan))

            # #5/#6/#8: Per-layout breakdown (H1, H2, H3, I1, I2, ...), 27-cell design identifiability + LOLO CV,
            # np.interp clamping vs linear tail extrapolation, and conditional W-exponent example.
            layout_groups_sr: dict[tuple[str, int, int, int], list[dict]] = {}
            all_sr_items: list[dict] = []
            for k_sr_g, grp_sr_g in sorted(all_sr_groups.items()):
                for it_g in grp_sr_g.get("_items", []):
                    short_tag = str(it_g["cohort"]).split("_", 1)[0]
                    layout_groups_sr.setdefault((short_tag, int(it_g["K"]), int(it_g["M"]), int(it_g["W"])), []).append(it_g)
                    all_sr_items.append({**it_g, "short_tag": short_tag, "group_key": k_sr_g})

            per_layout_bd = {}
            for (stag, Kl, Ml, Wl), l_items in sorted(layout_groups_sr.items()):
                rr_l = np.asarray([x["res_raw"] for x in l_items], dtype=np.float64)
                ra_l = np.asarray([x["res_adj"] for x in l_items], dtype=np.float64)
                rw_l = np.asarray([x["res_adj"] - beta_W_8g * math.log10(float(x["W"]) / float(w_ref_sr)) for x in l_items], dtype=np.float64)
                per_layout_bd[stag] = {
                    "K": Kl,
                    "M": Ml,
                    "W": Wl,
                    "n_cells": len(l_items),
                    "rms_raw": float(np.sqrt(np.mean(np.square(rr_l)))),
                    "rms_adj": float(np.sqrt(np.mean(np.square(ra_l)))),
                    "rms_adj_plus_W_8G": float(np.sqrt(np.mean(np.square(rw_l)))),
                    "signed_res_raw": [float(x["res_raw"]) for x in l_items],
                    "signed_res_adj": [float(x["res_adj"]) for x in l_items],
                    "signed_res_adj_plus_W_8G": [float(x["res_adj"] - beta_W_8g * math.log10(float(x["W"]) / float(w_ref_sr))) for x in l_items],
                }

            # Denominator shares in Step-8G beta_W_8G
            den_8g_total = float(np.sum(lw_8g ** 2))
            g1_3_shares = {}
            for g_tag_s in ("G1", "G2", "G3"):
                sub_s = [it for it in g8g_items if str(it["cohort"]).startswith(g_tag_s)]
                den_sub = float(sum(math.log10(float(it["W"]) / float(w_ref_sr)) ** 2 for it in sub_s))
                g1_3_shares[g_tag_s] = den_sub / den_8g_total if den_8g_total > 0.0 else 0.0

            # Leave-one-layout-out (LOLO) CV across the 8 distinct (K, M, W) layouts spanning the 27 fresh-seed MNIST cells
            lolo_by_layout = {}
            lolo_sq_errs = []
            lolo_sq_errs_excl_h0 = []
            lolo_adj_sq_errs_excl_h0 = []
            lolo_sq_errs_w15 = []
            kmw_layouts_27 = sorted({(int(it["K"]), int(it["M"]), int(it["W"])) for it in pooled27_items})
            settings_27 = {(int(it["K"]), int(it["M"]), int(it["W"]), round(float(it["phi_raw"]), 6)) for it in pooled27_items}
            n_w_eq_wref_27 = sum(1 for it in pooled27_items if int(it["W"]) == int(w_ref_sr))
            n_imp_lolo, n_unc_lolo, n_wor_lolo = 0, 0, 0
            for lay_t in kmw_layouts_27:
                held = [it for it in pooled27_items if (int(it["K"]), int(it["M"]), int(it["W"])) == lay_t]
                train = [it for it in pooled27_items if (int(it["K"]), int(it["M"]), int(it["W"])) != lay_t]
                lw_tr = np.asarray([math.log10(float(it["W"]) / float(w_ref_sr)) for it in train], dtype=np.float64)
                ra_tr_l = np.asarray([it["res_adj"] for it in train], dtype=np.float64)
                beta_lolo = float(np.dot(lw_tr, ra_tr_l) / np.dot(lw_tr, lw_tr))
                ra_h = np.asarray([it["res_adj"] for it in held], dtype=np.float64)
                e_lolo = np.asarray([it["res_adj"] - beta_lolo * math.log10(float(it["W"]) / float(w_ref_sr)) for it in held], dtype=np.float64)
                rms_h_adj = float(np.sqrt(np.mean(np.square(ra_h))))
                rms_h_lolo = float(np.sqrt(np.mean(np.square(e_lolo))))
                delta_h = rms_h_lolo - rms_h_adj
                if delta_h < -1e-12:
                    n_imp_lolo += 1
                elif delta_h > 1e-12:
                    n_wor_lolo += 1
                else:
                    n_unc_lolo += 1
                lolo_sq_errs.extend((e_lolo ** 2).tolist())
                tags_h = sorted({str(it["cohort"]).split("_", 1)[0] for it in held})
                lay_key_h = "+".join(tags_h)
                if lay_key_h != "H0":
                    lolo_sq_errs_excl_h0.extend((e_lolo ** 2).tolist())
                    lolo_adj_sq_errs_excl_h0.extend((ra_h ** 2).tolist())
                if lay_t[2] == int(w_ref_sr):
                    lolo_sq_errs_w15.extend((e_lolo ** 2).tolist())
                lolo_by_layout[lay_key_h] = {
                    "K": lay_t[0],
                    "M": lay_t[1],
                    "W": lay_t[2],
                    "n_cells": len(held),
                    "beta_W_lolo": beta_lolo,
                    "rms_adj": rms_h_adj,
                    "rms_lolo": rms_h_lolo,
                    "delta_lolo": delta_h,
                }
            lolo_pooled_rms = float(math.sqrt(sum(lolo_sq_errs) / len(lolo_sq_errs)))
            lolo_layout_weighted_rms = float(sum(v["rms_lolo"] for v in lolo_by_layout.values()) / len(lolo_by_layout))
            lolo_layout_equal_mse_rms = float(math.sqrt(sum((v["rms_lolo"] ** 2) for v in lolo_by_layout.values()) / len(lolo_by_layout)))
            lolo_excl_h0_adj_rms = float(math.sqrt(sum(lolo_adj_sq_errs_excl_h0) / len(lolo_adj_sq_errs_excl_h0)))
            lolo_excl_h0_rms = float(math.sqrt(sum(lolo_sq_errs_excl_h0) / len(lolo_sq_errs_excl_h0)))
            lolo_w15_sq_share_pct = float(100.0 * sum(lolo_sq_errs_w15) / sum(lolo_sq_errs))
            rms_w_8g_on_27 = float(np.sqrt(np.mean(np.square(res_adj_27 - beta_W_8g * logW_rel_27))))

            def _eval_8g_subset(sub_items: list[dict]) -> dict[str, Any]:
                rr_s = np.asarray([it["res_raw"] for it in sub_items], dtype=np.float64)
                ra_s = np.asarray([it["res_adj"] for it in sub_items], dtype=np.float64)
                rw_s = np.asarray([it["res_adj"] - beta_W_8g * math.log10(float(it["W"]) / float(w_ref_sr)) for it in sub_items], dtype=np.float64)
                return {
                    "n_cells": len(sub_items),
                    "rms_raw": float(np.sqrt(np.mean(np.square(rr_s)))),
                    "rms_adj": float(np.sqrt(np.mean(np.square(ra_s)))),
                    "rms_adj_plus_W_8G": float(np.sqrt(np.mean(np.square(rw_s)))),
                }

            step8g_out_of_8g_subsets = {
                "pooled_27_incl_8g": _eval_8g_subset(pooled27_items),
                "out_of_8g_18_cells": _eval_8g_subset([it for it in pooled27_items if str(it["cohort"]).split("_", 1)[0] not in ("G1", "G2", "G3")]),
                "out_of_8g_excl_h0_i1_12_cells": _eval_8g_subset([it for it in pooled27_items if str(it["cohort"]).split("_", 1)[0] in ("H1", "H2", "H3", "I2")]),
            }

            # 5-fold Leave-One-W-Out (LOWO) CV across unique W in {8, 10, 12, 13, 15} (#5)
            lowo_by_w = {}
            lowo_sq_errs = []
            for W_held in sorted({int(it["W"]) for it in pooled27_items}):
                h_w = [it for it in pooled27_items if int(it["W"]) == W_held]
                t_w = [it for it in pooled27_items if int(it["W"]) != W_held]
                lw_tw = np.asarray([math.log10(float(it["W"]) / float(w_ref_sr)) for it in t_w], dtype=np.float64)
                ra_tw = np.asarray([it["res_adj"] for it in t_w], dtype=np.float64)
                beta_lowo = float(np.dot(lw_tw, ra_tw) / np.dot(lw_tw, lw_tw))
                ra_hw = np.asarray([it["res_adj"] for it in h_w], dtype=np.float64)
                e_lowo = np.asarray([it["res_adj"] - beta_lowo * math.log10(float(it["W"]) / float(w_ref_sr)) for it in h_w], dtype=np.float64)
                lowo_sq_errs.extend((e_lowo ** 2).tolist())
                lowo_by_w[f"W{W_held}"] = {
                    "W": W_held,
                    "n_cells": len(h_w),
                    "beta_W_lowo": beta_lowo,
                    "rms_adj": float(np.sqrt(np.mean(np.square(ra_hw)))),
                    "rms_lowo": float(np.sqrt(np.mean(np.square(e_lowo)))),
                }
            lowo_pooled_rms = float(math.sqrt(sum(lowo_sq_errs) / len(lowo_sq_errs)))

            # Reference-node identity check for Phi_adj + W-load equation (#1)
            f_ref_4p48 = float(10.0 ** float(np.interp(4.48, ref_phi_sr, ref_log_sr)))
            wrong_factor_no_div_1p536 = float(nd_ref_sr ** (-aN_sr))
            phi_adj_ref_node_chk = {
                "nd_ref": nd_ref_sr,
                "w_ref": int(w_ref_sr),
                "phi_adj_scaled_ref": 4.48,
                "f_ref_at_4p48": f_ref_4p48,
                "nd_factor_at_ref_with_div_1p536": 1.0,
                "w_factor_at_ref": 1.0,
                "pred_at_ref_with_div_1p536": f_ref_4p48,
                "wrong_pred_at_ref_without_div_1p536": float(f_ref_4p48 * wrong_factor_no_div_1p536),
                "wrong_scale_factor_without_div_1p536": wrong_factor_no_div_1p536,
                "wrong_log10_shift_dex": float(-aN_sr * math.log10(nd_ref_sr)),
            }

            # Programmatic adjacent-channel vacuum frequency spacings for BW=0.30, W=15 (#3)
            wls_vac_15 = np.linspace(550e-9 * 0.85, 550e-9 * 1.15, 15, dtype=np.float64)
            dlam_vac_15 = float(wls_vac_15[1] - wls_vac_15[0])
            dnu_thz_14 = (299792458.0 * dlam_vac_15 / (wls_vac_15[:-1] * wls_vac_15[1:])) / 1.0e12
            vac_freq_spacing_bw0p30_w15 = {
                "n_gaps": int(len(dnu_thz_14)),
                "lambda_min_nm": float(wls_vac_15[0] * 1.0e9),
                "lambda_max_nm": float(wls_vac_15[-1] * 1.0e9),
                "min_thz": float(np.min(dnu_thz_14)),
                "max_thz": float(np.max(dnu_thz_14)),
                "mean_thz": float(np.mean(dnu_thz_14)),
                "span_ratio": float(np.max(dnu_thz_14) / np.min(dnu_thz_14)),
            }

            # 11/12 Step-8D/8E/8I-I3a broadband endpoint margin sensitivity vs locked d=25 model point prediction (#6)
            bw_sum_sr = stats["step8_remediation"].get("step8_bw_paired_endpoints_summary", {})
            d25_pt_pred = float(bw_sum_sr.get("ref_d25_M60_W15", 3.9313e-5))
            all_12_pairs = []
            for gk_12 in ("8D_mnist_spatial", "8D_fmnist_pca_complex", "8E_E1_fmnist_spatial", "8I_I3a_kmnist_spatial"):
                all_12_pairs.extend(bw_sum_sr.get("groups", {}).get(gk_12, {}).get("pairs", []))
            ratios_12 = [float(p["wide_mse"]) / d25_pt_pred for p in all_12_pairs]
            margin_12_chk = {
                "d25_model_point_prediction": d25_pt_pred,
                "n_pairs": len(ratios_12),
                "n_dataset_encoding_groups": 4,
                "n_distinct_seed_ids": len({int(p["seed"]) for p in all_12_pairs}),
                "count_le_0p90x": int(sum(1 for rv in ratios_12 if rv <= 0.90)),
                "count_lt_1p00x": int(sum(1 for rv in ratios_12 if rv < 1.00)),
                "count_le_1p05x": int(sum(1 for rv in ratios_12 if rv <= 1.05)),
                "wide_over_d25_ratios": ratios_12,
            }

            # np.interp upper-tail clamping identification & linear tail-extrapolation sensitivity
            slope_tail_sr = float((ref_log_sr[-1] - ref_log_sr[-2]) / (ref_phi_adj_sr[-1] - ref_phi_adj_sr[-2]))
            def _interp_or_extrap_log(phi_adj_v: float, extrap: bool) -> float:
                if not extrap or phi_adj_v <= float(ref_phi_adj_sr[-1]):
                    return float(np.interp(phi_adj_v, ref_phi_adj_sr, ref_log_sr))
                return float(ref_log_sr[-1] + slope_tail_sr * (phi_adj_v - float(ref_phi_adj_sr[-1])))

            clamped_rows_sr = []
            max_ref_phi_raw = float(ref_phi_sr[-1])
            for g_name_c in ("step8e_E2_matched_nd", "step8f_F2_F3_matched_nd", "step8g_G1_G3_mnist", "step8g_G4_fmnist", "step8h_H1_H3_heldout", "step8h_H0_repeat", "step8i_I1_paired", "step8i_I2_interior", "step8i_I3a_I3b_kmnist"):
                for it_c in all_sr_groups.get(g_name_c, {}).get("_items", []):
                    phi_scaled = float(it_c["phi_adj"]) * float(w_ref_sr - 1) / float(w_ref_sr)
                    if phi_scaled > max_ref_phi_raw + 1e-12:
                        clamped_rows_sr.append({
                            "group": g_name_c,
                            "cohort": it_c["cohort"],
                            "K": int(it_c["K"]),
                            "M": int(it_c["M"]),
                            "W": int(it_c["W"]),
                            "phi_raw_scaled": phi_scaled,
                        })

            def _lin_extrap_rms(fn_src: str, coh_tpl: tuple[str, ...]) -> tuple[float, float]:
                d_c = json.loads((s8_dir / fn_src).read_text(encoding="utf-8"))
                by_cc: dict[tuple[str, int, int, int, float], list[dict]] = {}
                for rc in d_c.get("runs", []):
                    if str(rc.get("input_dist", "")).lower() != "mnist_spatial":
                        continue
                    if str(rc.get("loss_precision", "complex64")) != "complex64" or float(rc.get("loss_eps", 1e-10)) < 1e-20:
                        continue
                    cc = str(rc.get("cohort", ""))
                    if not cc.startswith(coh_tpl):
                        continue
                    by_cc.setdefault((cc, int(rc["K"]), int(rc["M_layer"]), int(rc["W"]), round(float(rc["band_width"]), 6)), []).append(rc)
                ec_cl, ec_ex = [], []
                for (cc, Kc, Mc, Wc, bwc), grpc in sorted(by_cc.items()):
                    mc = float(np.mean([float(x["eps_test_refit_per_entry"]) for x in grpc]))
                    ndc = (Kc * Mc * Mc) / (2.0 * Wc * 625.0)
                    phc = bwc * Kc * Mc / float(Wc - 1)
                    ym = math.log10(mc)
                    ec_cl.append(ym - (_interp_or_extrap_log(phc, False) - aN_sr * math.log10(ndc / nd_ref_sr)))
                    ec_ex.append(ym - (_interp_or_extrap_log(phc, True) - aN_sr * math.log10(ndc / nd_ref_sr)))
                return float(np.sqrt(np.mean(np.square(ec_cl)))), float(np.sqrt(np.mean(np.square(ec_ex))))

            e2_cl, e2_ex = _lin_extrap_rms("image_bw_replayable_extension.json", ("E2",))
            f2_cl, f2_ex = _lin_extrap_rms("image_bw_step8f_controls.json", ("F2",))
            f3_cl, f3_ex = _lin_extrap_rms("image_bw_step8f_controls.json", ("F3",))
            f23_cl, f23_ex = _lin_extrap_rms("image_bw_step8f_controls.json", ("F2", "F3"))

            # Illustrative fixed-hardware (K=8, M=60, BW=0.14, W=10 -> 15) example contrasting conditional exponent vs full model
            ex_K, ex_M, ex_BW = 8, 60, 0.14
            ex_phi10 = ex_BW * ex_K * ex_M / 9.0
            ex_phi15 = ex_BW * ex_K * ex_M / 14.0
            ex_nd10 = (ex_K * ex_M * ex_M) / (2.0 * 10.0 * 625.0)
            ex_nd15 = (ex_K * ex_M * ex_M) / (2.0 * 15.0 * 625.0)
            ex_pow_only = (15.0 / 10.0) ** (aN_sr + beta_W_27)
            ex_full_pred10 = (10.0 ** float(np.interp(ex_phi10, ref_phi_adj_sr, ref_log_sr))) * ((ex_nd10 / nd_ref_sr) ** (-aN_sr)) * ((10.0 / float(w_ref_sr)) ** beta_W_27)
            ex_full_pred15 = (10.0 ** float(np.interp(ex_phi15, ref_phi_adj_sr, ref_log_sr))) * ((ex_nd15 / nd_ref_sr) ** (-aN_sr)) * ((15.0 / float(w_ref_sr)) ** beta_W_27)
            ex_full_ratio = ex_full_pred15 / ex_full_pred10

            # #12: Per-image 10,000 MNIST outer-16 / inner-9 interference counterfactual + win-margin asymmetry & phase sensitivity (#9) on archived 8I Phi=5.04 operators
            per_img_cf_block = None
            per_img_margin_phase_block = None
            if (s8_dir / "image_bw_step8i_generalization.json").is_file() and (s8_dir / "archived_image_optics" / "image_second_moments.npz").is_file():
                d_cf = json.loads((s8_dir / "image_bw_step8i_generalization.json").read_text(encoding="utf-8"))
                i2_cf_rs = sorted([r for r in d_cf.get("runs", []) if r.get("cohort") == "I2_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 5.04) < 1e-4], key=lambda x: int(x["seed"]))
                i3b_cf_rs = sorted([r for r in d_cf.get("runs", []) if r.get("cohort") == "I3b_kmnist_offnode_K9_M54_W12" and abs(float(r["phi_spec_raw"]) - 5.04) < 1e-4], key=lambda x: int(x["seed"]))
                if len(i2_cf_rs) == 3 and len(i3b_cf_rs) == 3:
                    if "mnist_spatial" in raw_te_arrays:
                        X_cf = raw_te_arrays["mnist_spatial"].astype(np.float64)
                        with np.load(s8_dir / "archived_image_optics" / "image_second_moments.npz") as mzc_cf:
                            tr_cf = float(np.real(np.trace(mzc_cf["sigma_test_mnist_spatial_c128"])))
                        in_idx = np.array([6, 7, 8, 11, 12, 13, 16, 17, 18], dtype=np.int64)
                        out_idx = np.array([i for i in range(25) if i not in {6, 7, 8, 11, 12, 13, 16, 17, 18}], dtype=np.int64)
                        X_out_cf = np.zeros_like(X_cf)
                        X_out_cf[:, out_idx] = X_cf[:, out_idx]
                        X_inn_cf = np.zeros_like(X_cf)
                        X_inn_cf[:, in_idx] = X_cf[:, in_idx]

                        def _mean_Q_complex_cf(rows_cf: list[dict]) -> np.ndarray:
                            qs_cf = []
                            for r_cf in rows_cf:
                                with np.load(BASE / r_cf["optics_npz_relpath"]) as z_cf:
                                    E_cf = z_cf["A_target_c128"].astype(np.complex128) - z_cf["m_train_c128"].astype(np.complex128)[:, None, None] * z_cf["A_hat_c128"].astype(np.complex128)
                                qs_cf.append(np.einsum("woi,woj->ij", E_cf.conj(), E_cf) / float(E_cf.shape[0] * E_cf.shape[1]))
                            return np.mean(np.asarray(qs_cf, dtype=np.complex128), axis=0)

                        Qc2_cf = _mean_Q_complex_cf(i2_cf_rs)
                        Qc3_cf = _mean_Q_complex_cf(i3b_cf_rs)
                        Q2_cf = Qc2_cf.real
                        Q3_cf = Qc3_cf.real
                        e2_full_cf = np.einsum("ni,ij,nj->n", X_cf, Q2_cf, X_cf) / tr_cf
                        e3_full_cf = np.einsum("ni,ij,nj->n", X_cf, Q3_cf, X_cf) / tr_cf
                        e2_out_cf = np.einsum("ni,ij,nj->n", X_out_cf, Q2_cf, X_out_cf) / tr_cf
                        e3_out_cf = np.einsum("ni,ij,nj->n", X_out_cf, Q3_cf, X_out_cf) / tr_cf
                        e2_inn_cf = np.einsum("ni,ij,nj->n", X_inn_cf, Q2_cf, X_inn_cf) / tr_cf
                        e3_inn_cf = np.einsum("ni,ij,nj->n", X_inn_cf, Q3_cf, X_inn_cf) / tr_cf
                        e2_cross0_cf = e2_out_cf + e2_inn_cf
                        e3_cross0_cf = e3_out_cf + e3_inn_cf

                        def _cf_summary(a2_c: np.ndarray, a3_c: np.ndarray) -> dict:
                            return {
                                "i2_mean": float(np.mean(a2_c)),
                                "i3b_mean": float(np.mean(a3_c)),
                                "i2_median": float(np.median(a2_c)),
                                "i3b_median": float(np.median(a3_c)),
                                "i2_wins_of_10000": int(np.sum(a2_c < a3_c)),
                                "i3b_wins_of_10000": int(np.sum(a3_c < a2_c)),
                            }

                        per_img_cf_block = {
                            "full": _cf_summary(e2_full_cf, e3_full_cf),
                            "cross_zero": _cf_summary(e2_cross0_cf, e3_cross0_cf),
                            "outer16_only": _cf_summary(e2_out_cf, e3_out_cf),
                            "inner9_only": _cf_summary(e2_inn_cf, e3_inn_cf),
                            "flips_adding_cross_term": {
                                "i3b_to_i2": int(np.sum((e3_cross0_cf < e2_cross0_cf) & (e2_full_cf < e3_full_cf))),
                                "i2_to_i3b": int(np.sum((e2_cross0_cf < e3_cross0_cf) & (e3_full_cf < e2_full_cf))),
                            },
                        }

                        # Win-margin asymmetry & outer-vs-inner relative phase-factor sensitivity (#9)
                        i2_win_mask_cf = e2_full_cf < e3_full_cf
                        i3b_win_mask_cf = e3_full_cf < e2_full_cf
                        i3b_win_margin_m = float(np.mean(e2_full_cf[i3b_win_mask_cf] - e3_full_cf[i3b_win_mask_cf]))
                        i2_win_margin_m = float(np.mean(e3_full_cf[i2_win_mask_cf] - e2_full_cf[i2_win_mask_cf]))
                        adv_i3b_cf = np.sort(e2_full_cf - e3_full_cf)[::-1]
                        net_mean_gap_sum = float(np.sum(e2_full_cf - e3_full_cf))
                        top100_share = float(100.0 * np.sum(adv_i3b_cf[:100]) / net_mean_gap_sum)
                        top500_share = float(100.0 * np.sum(adv_i3b_cf[:500]) / net_mean_gap_sum)

                        e2_cr_cf = e2_full_cf - e2_cross0_cf
                        e3_cr_cf = e3_full_cf - e3_cross0_cf
                        rho_grid_wins = {}
                        for rho_v in (1.0, 0.9, 0.8, 0.5, 0.0):
                            m2_rho = e2_cross0_cf + rho_v * e2_cr_cf
                            m3_rho = e3_cross0_cf + rho_v * e3_cr_cf
                            rho_grid_wins[f"rho_{rho_v:.1f}"] = int(np.sum(m2_rho < m3_rho))
                        def _rho_i2_wins(rho_x: float) -> int:
                            return int(np.sum((e2_cross0_cf + rho_x * e2_cr_cf) < (e3_cross0_cf + rho_x * e3_cr_cf)))
                        rl_p, rh_p = 0.8, 0.9
                        for _ in range(40):
                            rm_p = 0.5 * (rl_p + rh_p)
                            if _rho_i2_wins(rm_p) >= 5000:
                                rh_p = rm_p
                            else:
                                rl_p = rm_p
                        rho_half_cross = 0.5 * (rl_p + rh_p)
                        theta_half_deg = math.degrees(math.acos(rho_half_cross))

                        def _complex_outer_phase_mse(theta_rad: float, Qc_m: np.ndarray) -> np.ndarray:
                            Z_th = X_out_cf.astype(np.complex128) * np.exp(1j * theta_rad) + X_inn_cf.astype(np.complex128)
                            return np.real(np.einsum("ni,ij,nj->n", np.conj(Z_th), Qc_m, Z_th)) / tr_cf

                        th30_r = math.radians(30.0)
                        e2_p30 = _complex_outer_phase_mse(+th30_r, Qc2_cf)
                        e3_p30 = _complex_outer_phase_mse(+th30_r, Qc3_cf)
                        e2_m30 = _complex_outer_phase_mse(-th30_r, Qc2_cf)
                        e3_m30 = _complex_outer_phase_mse(-th30_r, Qc3_cf)
                        e2_exp30 = 0.5 * (e2_p30 + e2_m30)
                        e3_exp30 = 0.5 * (e3_p30 + e3_m30)

                        def _bisect_fixed_theta(sign_s: float) -> float:
                            lo_t, hi_t = 0.0, 45.0
                            for _ in range(40):
                                mid_t = 0.5 * (lo_t + hi_t)
                                r_t = sign_s * math.radians(mid_t)
                                w_t = int(np.sum(_complex_outer_phase_mse(r_t, Qc2_cf) < _complex_outer_phase_mse(r_t, Qc3_cf)))
                                if w_t >= 5000:
                                    lo_t = mid_t
                                else:
                                    hi_t = mid_t
                            return float(0.5 * (lo_t + hi_t))

                        n_p30_wins = int(np.sum(e2_p30 < e3_p30))
                        n_m30_wins = int(np.sum(e2_m30 < e3_m30))
                        n_avg30_wins = int(np.sum(e2_exp30 < e3_exp30))
                        per_img_margin_phase_block = {
                            "i3b_win_mean_margin": i3b_win_margin_m,
                            "i2_win_mean_margin": i2_win_margin_m,
                            "i3b_over_i2_win_margin_ratio": float(i3b_win_margin_m / i2_win_margin_m),
                            "top100_i3b_favored_gap_share_pct": top100_share,
                            "top500_i3b_favored_gap_share_pct": top500_share,
                            "outer_vs_inner_rho_i2_wins": rho_grid_wins,
                            "rho_at_5000_i2_wins": float(rho_half_cross),
                            "theta_deg_at_5000_i2_wins": float(theta_half_deg),
                            "fixed_plus_theta_deg_at_5000_i2_wins": _bisect_fixed_theta(+1.0),
                            "fixed_minus_theta_deg_at_5000_i2_wins": _bisect_fixed_theta(-1.0),
                            "fixed_plus30deg_i2_wins": n_p30_wins,
                            "fixed_minus30deg_i2_wins": n_m30_wins,
                            "random_sign_pm30deg_expected_i2_wins": float(0.5 * (n_p30_wins + n_m30_wins)),
                            "phase_avg_pm30deg_mse_i2_wins": n_avg30_wins,
                            "expected_pm30deg_i2_wins": n_avg30_wins,
                        }

            i2_i3b_decomp_obj = {
                "i3b_mnist_outer16_mse": i3b_o16,
                "i3b_mnist_inner9_mse": float(i3b_mn_sr.get("inner9_mse", np.nan)),
                "i3b_mnist_signed_cross_mse": float(i3b_mn_sr.get("signed_cross_mse", np.nan)),
                "i3b_mnist_total_mse": float(i3b_mn_sr.get("total_mse", np.nan)),
                "i2_over_i3b_mnist_outer16_ratio": float(i2_o16 / i3b_o16) if (math.isfinite(i2_o16) and math.isfinite(i3b_o16) and i3b_o16 > 0.0) else None,
            }
            if per_img_cf_block is not None:
                i2_i3b_decomp_obj["per_image_interference_counterfactual"] = per_img_cf_block
            if per_img_margin_phase_block is not None:
                i2_i3b_decomp_obj["per_image_win_margin_and_phase_sensitivity"] = per_img_margin_phase_block

            # Cross-Field Scaling-Law Model Selection & Bit-Depth LOO Diagnostics (CF-1, CF-2, CF-5)
            cf_pts10 = [
                p for p in stats["pillar1_physics_and_multiscale"]["multiscale_B8_points"]
                if float(p["N_over_D"]) >= 1.35 and float(p["phi_spec"]) >= 5.0
            ]
            cf_xs = np.asarray([float(p["N_over_D"]) for p in cf_pts10], dtype=np.float64)
            cf_Ms = np.asarray([int(p["M"]) for p in cf_pts10], dtype=np.int64)
            cf_Ws = np.asarray([int(p["W"]) for p in cf_pts10], dtype=np.int64)
            cf_es = np.asarray([float(p["eps_mean"]) for p in cf_pts10], dtype=np.float64)
            cf_ys = np.log10(cf_es)
            cf_gm = float(np.exp(np.mean(np.log(cf_xs))))

            def _fit_ppf_np(x_tr_c: np.ndarray, y_tr_c: np.ndarray) -> np.ndarray:
                z_tr_c = np.log10(x_tr_c / cf_gm)

                def _ppf_grad_cost(p: np.ndarray) -> tuple[np.ndarray, float]:
                    uv_g = p[0] + p[1] * z_tr_c
                    pu_g = 10.0 ** uv_g
                    totv_g = np.maximum(pu_g + p[2] ** 2, 1e-300)
                    rv_g = np.log10(totv_g) - y_tr_c
                    wv_g = pu_g / totv_g
                    J_g = np.column_stack([wv_g, wv_g * z_tr_c, (2.0 * p[2]) / (totv_g * math.log(10.0))])
                    return J_g.T @ rv_g, float(np.sum(rv_g ** 2))

                best_c = (1e99, None)
                for f0_c in (0.0, 1e-8, 1e-7, 3e-7, 5e-7, 1e-6):
                    p1_0, p0_0 = np.polyfit(z_tr_c, y_tr_c, 1)
                    pv = np.array([p0_0, p1_0, math.sqrt(f0_c)], dtype=np.float64)
                    lam_lm = 1e-3
                    for _ in range(150):
                        uv = pv[0] + pv[1] * z_tr_c
                        pu = 10.0 ** uv
                        totv = np.maximum(pu + pv[2] ** 2, 1e-300)
                        rv = np.log10(totv) - y_tr_c
                        costv = float(np.sum(rv ** 2))
                        wv = pu / totv
                        J_lm = np.column_stack([wv, wv * z_tr_c, (2.0 * pv[2]) / (totv * math.log(10.0))])
                        JTJ_lm = J_lm.T @ J_lm
                        diag_lm = np.maximum(np.diag(JTJ_lm), 1e-12)
                        step_lm = -np.linalg.solve(JTJ_lm + lam_lm * np.diag(diag_lm), J_lm.T @ rv)
                        pv_new = pv + step_lm
                        uv_n = pv_new[0] + pv_new[1] * z_tr_c
                        totv_n = np.maximum(10.0 ** uv_n + pv_new[2] ** 2, 1e-300)
                        costv_n = float(np.sum((np.log10(totv_n) - y_tr_c) ** 2))
                        if costv_n < costv:
                            pv = pv_new
                            lam_lm = max(lam_lm * 0.3, 1e-12)
                            if abs(costv - costv_n) < 1e-18 and float(np.linalg.norm(step_lm)) < 1e-12:
                                break
                        else:
                            lam_lm = min(lam_lm * 5.0, 1e10)
                    # First-order KKT (J^T r = 0) Newton polish avoids ~1e-8 quadratic cost-floor ties across BLAS backends.
                    if abs(pv[2]) > 1e-10:
                        for _ in range(25):
                            g_k, c_cur = _ppf_grad_cost(pv)
                            gn_k = float(np.linalg.norm(g_k))
                            if gn_k < 1e-15:
                                break
                            H_k = np.zeros((3, 3), dtype=np.float64)
                            for j_k in range(3):
                                ej_k = 1e-7 * max(abs(pv[j_k]), 1.0)
                                dp_k = np.zeros(3, dtype=np.float64)
                                dp_k[j_k] = ej_k
                                gp_k, _ = _ppf_grad_cost(pv + dp_k)
                                gm_k, _ = _ppf_grad_cost(pv - dp_k)
                                H_k[:, j_k] = (gp_k - gm_k) / (2.0 * ej_k)
                            try:
                                st_k = -np.linalg.solve(H_k, g_k)
                            except np.linalg.LinAlgError:
                                break
                            if float(np.linalg.norm(st_k)) > 0.5:
                                break
                            g2_k, c_new = _ppf_grad_cost(pv + st_k)
                            if float(np.linalg.norm(g2_k)) < gn_k and c_new <= c_cur + 1e-15:
                                pv = pv + st_k
                            else:
                                break
                    _, cf_fin = _ppf_grad_cost(pv)
                    if cf_fin < best_c[0]:
                        best_c = (cf_fin, pv)
                return best_c[1]

            def _fit_cf_mod(kind_c: str, x_tr_c: np.ndarray, y_tr_c: np.ndarray) -> np.ndarray:
                z_tr_c = np.log10(x_tr_c / cf_gm)
                if kind_c == "constant":
                    return np.array([float(np.mean(y_tr_c))], dtype=np.float64)
                if kind_c == "pure_power_law":
                    b_c, a_c = np.polyfit(z_tr_c, y_tr_c, 1)
                    return np.array([a_c, b_c], dtype=np.float64)
                if kind_c == "log_quadratic":
                    c_c, b_c, a_c = np.polyfit(z_tr_c, y_tr_c, 2)
                    return np.array([a_c, b_c, c_c], dtype=np.float64)
                if kind_c == "exponential_decay":
                    b_c, a_c = np.polyfit(x_tr_c, y_tr_c, 1)
                    return np.array([a_c, b_c], dtype=np.float64)
                return _fit_ppf_np(x_tr_c, y_tr_c)

            def _eval_cf_mod(kind_c: str, params_c: np.ndarray, x_ev_c: np.ndarray) -> np.ndarray:
                z_ev_c = np.log10(x_ev_c / cf_gm)
                if kind_c == "constant":
                    return np.full_like(x_ev_c, params_c[0], dtype=np.float64)
                if kind_c == "pure_power_law":
                    return params_c[0] + params_c[1] * z_ev_c
                if kind_c == "log_quadratic":
                    return params_c[0] + params_c[1] * z_ev_c + params_c[2] * (z_ev_c ** 2)
                if kind_c == "exponential_decay":
                    return params_c[0] + params_c[1] * x_ev_c
                return np.log10(np.maximum(10.0 ** (params_c[0] + params_c[1] * z_ev_c) + params_c[2] ** 2, 1e-300))

            s3_tight_cf = [
                c for c in stats["pillar6_preregistered_blind_test"]["cases"]
                if c["prediction"]["regime"] in ("overparam", "subspace_overparam")
            ]
            p4b_runs_cf = stats["step5_remediation"]["p4_substitution_and_coverage"]["part_4b_runs"]
            ab_fr_cf = float(stats["pillar6_preregistered_blind_test"]["locked_parameters"]["alpha_B"])
            tol_half_cf = float(stats["pillar6_preregistered_blind_test"]["locked_parameters"]["pi95_half_dex"])
            x17_s3_cf = np.asarray([float(c["N_over_D_eff"]) for c in s3_tight_cf], dtype=np.float64)
            b17_s3_cf = np.asarray([float(c["B"]) for c in s3_tight_cf], dtype=np.float64)
            y17_s3_cf = np.log10(np.asarray([float(c["eps_obs"]) for c in s3_tight_cf], dtype=np.float64))
            x17_p4b_cf = np.asarray([
                (int(r["config"]["K"]) * (int(r["config"]["M_layer"]) ** 2)) / (
                    2.0 * int(r["config"]["W"]) * (
                        int(r["config"]["input_dim"]) if r["config"]["input_dim"] else (int(r["config"]["Ni_side"]) ** 2)
                    ) * (int(r["config"]["No_side"]) ** 2)
                )
                for r in p4b_runs_cf
            ], dtype=np.float64)
            b17_p4b_cf = np.asarray([float(r["config"]["B"]) for r in p4b_runs_cf], dtype=np.float64)
            y17_p4b_cf = np.log10(np.asarray([float(r["eps_obs"]) for r in p4b_runs_cf], dtype=np.float64))

            cf_5models = {}
            for kind_c in ("constant", "pure_power_law", "log_quadratic", "exponential_decay", "power_plus_floor"):
                pf_c = _fit_cf_mod(kind_c, cf_xs, cf_ys)
                rms_10_c = float(np.sqrt(np.mean(np.square(_eval_cf_mod(kind_c, pf_c, cf_xs) - cf_ys))))
                e_loao_c = [_eval_cf_mod(kind_c, _fit_cf_mod(kind_c, cf_xs[cf_Ms != mv], cf_ys[cf_Ms != mv]), cf_xs[cf_Ms == mv]) - cf_ys[cf_Ms == mv] for mv in sorted(set(cf_Ms))]
                rms_loao_c = float(np.sqrt(np.mean(np.square(np.concatenate(e_loao_c)))))
                e_lowo_c = [_eval_cf_mod(kind_c, _fit_cf_mod(kind_c, cf_xs[cf_Ws != wv], cf_ys[cf_Ws != wv]), cf_xs[cf_Ws == wv]) - cf_ys[cf_Ws == wv] for wv in sorted(set(cf_Ws))]
                rms_lowo_c = float(np.sqrt(np.mean(np.square(np.concatenate(e_lowo_c)))))
                e_lawo_c = [
                    float(_eval_cf_mod(kind_c, _fit_cf_mod(kind_c, cf_xs[(cf_Ms != cf_Ms[ii]) & (cf_Ws != cf_Ws[ii])], cf_ys[(cf_Ms != cf_Ms[ii]) & (cf_Ws != cf_Ws[ii])]), cf_xs[ii:ii + 1])[0] - cf_ys[ii])
                    for ii in range(len(cf_xs))
                ]
                rms_lawo_c = float(np.sqrt(np.mean(np.square(e_lawo_c))))
                e_s3_c = _eval_cf_mod(kind_c, pf_c, x17_s3_cf) - ab_fr_cf * math.log10(2.0) * (b17_s3_cf - 8.0) - y17_s3_cf
                e_p4b_c = _eval_cf_mod(kind_c, pf_c, x17_p4b_cf) - ab_fr_cf * math.log10(2.0) * (b17_p4b_cf - 8.0) - y17_p4b_cf
                e_17_c = np.concatenate([e_s3_c, e_p4b_c])
                n_pass_c = int(np.sum(np.abs(e_17_c) <= tol_half_cf))
                params_dict_c = (
                    {"floor": float(pf_c[2] ** 2), "coef_z0": float(pf_c[0]), "slope_z": float(pf_c[1])}
                    if kind_c == "power_plus_floor"
                    else [float(vv) for vv in pf_c]
                )
                cf_5models[kind_c] = {
                    "params": params_dict_c,
                    "fit_10_rms_dex": rms_10_c,
                    "loao_rms_dex": rms_loao_c,
                    "lowo_rms_dex": rms_lowo_c,
                    "lawo_excl_M_and_W_rms_dex": rms_lawo_c,
                    "step3_tight8_rms_dex": float(np.sqrt(np.mean(np.square(e_s3_c)))),
                    "step5_p4b9_rms_dex": float(np.sqrt(np.mean(np.square(e_p4b_c)))),
                    "pooled_17_rms_dex": float(np.sqrt(np.mean(np.square(e_17_c)))),
                    "pass_orig_tol_of_17": n_pass_c,
                }

            ord_cf = np.argsort(cf_xs)
            cf_splits = {}
            for tr_n_c in (7, 8):
                itr_c, ite_c = ord_cf[:tr_n_c], ord_cf[tr_n_c:]
                cf_splits[f"min{tr_n_c}_to_max{10 - tr_n_c}"] = {
                    k_c: float(np.sqrt(np.mean(np.square(_eval_cf_mod(k_c, _fit_cf_mod(k_c, cf_xs[itr_c], cf_ys[itr_c]), cf_xs[ite_c]) - cf_ys[ite_c]))))
                    for k_c in ("pure_power_law", "log_quadratic", "power_plus_floor")
                }

            cf_prosp = {}
            for M_pr_c in (72, 96):
                x_pr_c = np.array([(8.0 * (M_pr_c ** 2)) / (2.0 * 4.0 * 625.0)], dtype=np.float64)
                p_ppl_c = float(10.0 ** _eval_cf_mod("pure_power_law", _fit_cf_mod("pure_power_law", cf_xs, cf_ys), x_pr_c)[0])
                p_lq_c = float(10.0 ** _eval_cf_mod("log_quadratic", _fit_cf_mod("log_quadratic", cf_xs, cf_ys), x_pr_c)[0])
                p_ppf_c = float(10.0 ** _eval_cf_mod("power_plus_floor", _fit_cf_mod("power_plus_floor", cf_xs, cf_ys), x_pr_c)[0])
                entry_pr = {
                    "executed": False,
                    "x_N_over_D": float(x_pr_c[0]),
                    "phi_raw_BW0p175": float(0.175 * 8.0 * M_pr_c / 4.0),
                    "pred_pure_power_law": p_ppl_c,
                    "pred_log_quadratic": p_lq_c,
                    "pred_power_plus_floor": p_ppf_c,
                }
                if M_pr_c == 96:
                    loao_rng_96 = {}
                    for k_m96 in ("pure_power_law", "log_quadratic", "power_plus_floor"):
                        preds_96 = [
                            float(10.0 ** _eval_cf_mod(k_m96, _fit_cf_mod(k_m96, cf_xs[cf_Ms != mv], cf_ys[cf_Ms != mv]), x_pr_c)[0])
                            for mv in sorted(set(cf_Ms))
                        ]
                        loao_rng_96[k_m96] = {"min": min(preds_96), "max": max(preds_96)}
                    entry_pr["pairwise_log10_gaps_dex"] = {
                        "power_vs_ppf": float(abs(math.log10(p_ppf_c) - math.log10(p_ppl_c))),
                        "power_vs_quad": float(abs(math.log10(p_lq_c) - math.log10(p_ppl_c))),
                        "quad_vs_ppf": float(abs(math.log10(p_ppf_c) - math.log10(p_lq_c))),
                        "two_band_nonoverlap_dex": float(2.0 * tol_half_cf),
                    }
                    entry_pr["leave_one_aperture_out_pred_ranges"] = loao_rng_96
                cf_prosp[f"M{M_pr_c}_W4_K8_B8"] = entry_pr

            # Weighting & filter sensitivity across the 17 archived tight checks (#5, #9, #10)
            x17_all_cf = np.concatenate([x17_s3_cf, x17_p4b_cf])
            b17_all_cf = np.concatenate([b17_s3_cf, b17_p4b_cf])
            y17_all_cf = np.concatenate([y17_s3_cf, y17_p4b_cf])
            raw_phi17_cf = np.asarray(
                [float(c["phi_spec"]) for c in s3_tight_cf]
                + [float(r.get("prediction", {}).get("phi_spec_raw", 0.175 * int(r["config"]["K"]) * int(r["config"]["M_layer"]) / int(r["config"]["W"]))) for r in p4b_runs_cf],
                dtype=np.float64,
            )
            seeds17_cf = np.asarray([100 for _ in s3_tight_cf] + [int(r["config"]["target_seed"]) for r in p4b_runs_cf], dtype=np.int64)
            xkeys17_cf = [round(float(xv), 6) for xv in x17_all_cf]
            msk_phi_ge5_cf = raw_phi17_cf >= 5.0

            pf_ppl_cf = _fit_cf_mod("pure_power_law", cf_xs, cf_ys)
            e17_ppl_cf = _eval_cf_mod("pure_power_law", pf_ppl_cf, x17_all_cf) - ab_fr_cf * math.log10(2.0) * (b17_all_cf - 8.0) - y17_all_cf
            raw_phi_ge5_sub16 = {
                "n_runs": int(np.sum(msk_phi_ge5_cf)),
                "pure_power_law_rms_dex": float(np.sqrt(np.mean(np.square(e17_ppl_cf[msk_phi_ge5_cf])))),
            }

            wt_sens_cf = {}
            for k_wc in ("pure_power_law", "log_quadratic", "power_plus_floor"):
                pf_wc = _fit_cf_mod(k_wc, cf_xs, cf_ys)
                e17_wc = _eval_cf_mod(k_wc, pf_wc, x17_all_cf) - ab_fr_cf * math.log10(2.0) * (b17_all_cf - 8.0) - y17_all_cf
                by_x_mse = [float(np.mean(np.square(e17_wc[[ii for ii, xk in enumerate(xkeys17_cf) if xk == ux]]))) for ux in sorted(set(xkeys17_cf))]
                by_s_mse = [float(np.mean(np.square(e17_wc[seeds17_cf == us]))) for us in sorted(set(seeds17_cf))]
                wt_sens_cf[k_wc] = {
                    "equal_distinct_x_6_rms_dex": float(math.sqrt(sum(by_x_mse) / len(by_x_mse))),
                    "equal_seed_id_4_rms_dex": float(math.sqrt(sum(by_s_mse) / len(by_s_mse))),
                }

            pf_ppf_cf = _fit_cf_mod("power_plus_floor", cf_xs, cf_ys)
            f_ppf_cf = float(pf_ppf_cf[2] ** 2)
            y17_b_indep_pred = np.log10(np.maximum(f_ppf_cf + (10.0 ** (pf_ppf_cf[0] + pf_ppf_cf[1] * np.log10(x17_all_cf / cf_gm))) * (2.0 ** (-ab_fr_cf * (b17_all_cf - 8.0))), 1e-300))
            e17_b_indep = y17_b_indep_pred - y17_all_cf
            ppf_b_indep_17 = {
                "rms_dex": float(np.sqrt(np.mean(np.square(e17_b_indep)))),
                "pass_orig_tol_of_17": int(np.sum(np.abs(e17_b_indep) <= tol_half_cf)),
            }

            ptq_lookup_cf = {(int(r["W"]), int(r["B"])): float(r["eps_ptq"]) for r in stats["pillar2_precision_and_ceilings"].get("qat_vs_ptq", [])}
            cf_bit_loo = {}
            for Wk_c in ("W4", "W10", "W14", "W19"):
                W_int_c = int(Wk_c[1:])
                pts_w_c = {int(pt["B"]): float(pt["eps_mean"]) for pt in stats["pillar2_precision_and_ceilings"]["precision_curves_by_W"][Wk_c] if int(pt["B"]) in (4, 6, 8, 10)}
                einf_c = float(stats["pillar2_precision_and_ceilings"]["precision_continuous_refs"][Wk_c]["eps_mean"])
                bs_c = np.array([4.0, 6.0, 8.0, 10.0], dtype=np.float64)
                exc_c = np.array([math.log2(pts_w_c[int(bv)] - einf_c) for bv in bs_c], dtype=np.float64)
                tot_c = np.array([math.log10(pts_w_c[int(bv)]) for bv in bs_c], dtype=np.float64)
                sl_4pt_c = float(-np.polyfit(bs_c, exc_c, 1)[0])
                err_f2_c, err_fr_c = [], []
                for ib in range(4):
                    msk_b = np.arange(4) != ib
                    a_fix_b = float(np.mean(exc_c[msk_b] + 2.0 * bs_c[msk_b]))
                    err_f2_c.append(math.log10(einf_c + 2.0 ** (a_fix_b - 2.0 * bs_c[ib])) - tot_c[ib])
                    sl_tr_b, a_tr_b = np.polyfit(bs_c[msk_b], exc_c[msk_b], 1)
                    err_fr_c.append(math.log10(einf_c + 2.0 ** (a_tr_b + sl_tr_b * bs_c[ib])) - tot_c[ib])
                b_entry_c: dict[str, Any] = {
                    "free_p_4pt": sl_4pt_c,
                    "loo_fixed_p2_rms_dex": float(math.sqrt(np.mean(np.square(err_f2_c)))),
                    "loo_free_p_rms_dex": float(math.sqrt(np.mean(np.square(err_fr_c)))),
                }
                if all((W_int_c, int(bv)) in ptq_lookup_cf for bv in bs_c):
                    exc_p_c = np.array([math.log2(ptq_lookup_cf[(W_int_c, int(bv))] - einf_c) for bv in bs_c], dtype=np.float64)
                    tot_p_c = np.array([math.log10(ptq_lookup_cf[(W_int_c, int(bv))]) for bv in bs_c], dtype=np.float64)
                    sl_p_4pt = float(-np.polyfit(bs_c, exc_p_c, 1)[0])
                    ep_f2, ep_fr = [], []
                    for ib in range(4):
                        msk_b = np.arange(4) != ib
                        a_fx = float(np.mean(exc_p_c[msk_b] + 2.0 * bs_c[msk_b]))
                        ep_f2.append(math.log10(einf_c + 2.0 ** (a_fx - 2.0 * bs_c[ib])) - tot_p_c[ib])
                        sl_tb, a_tb = np.polyfit(bs_c[msk_b], exc_p_c[msk_b], 1)
                        ep_fr.append(math.log10(einf_c + 2.0 ** (a_tb + sl_tb * bs_c[ib])) - tot_p_c[ib])
                    b_entry_c.update({
                        "ptq_available": True,
                        "ptq_free_p_4pt": sl_p_4pt,
                        "ptq_loo_fixed_p2_rms_dex": float(math.sqrt(np.mean(np.square(ep_f2)))),
                        "ptq_loo_free_p_rms_dex": float(math.sqrt(np.mean(np.square(ep_fr)))),
                    })
                else:
                    b_entry_c["ptq_available"] = False
                cf_bit_loo[Wk_c] = b_entry_c

            # Grouped 17-run held-out bias breakdown & worked example (#5)
            ids17_cf = [str(c["run_id"]) for c in s3_tight_cf] + [str(r["run_id"]) for r in p4b_runs_cf]
            is_s3_17 = np.asarray([True] * len(s3_tight_cf) + [False] * len(p4b_runs_cf), dtype=bool)
            fovs17_cf = np.asarray([5 if (c.get("input_dim") is not None) else 6 for c in s3_tight_cf] + [int(r["config"]["Ni_side"]) for r in p4b_runs_cf], dtype=int)
            subs17_cf = np.asarray([c.get("input_dim") is not None for c in s3_tight_cf] + [r["config"]["input_dim"] is not None for r in p4b_runs_cf], dtype=bool)
            pred_obs_log_err_17 = -e17_ppl_cf  # log10(obs / pred)
            tot_sq_err_17 = float(np.sum(np.square(pred_obs_log_err_17)))
            grp_masks_17 = {
                "s3_subspace10d": is_s3_17 & subs17_cf,
                "s3_fov6_full": is_s3_17 & (fovs17_cf == 6),
                "p4b_fov5_and_sub": (~is_s3_17) & (fovs17_cf == 5),
                "p4b_fov6_full": (~is_s3_17) & (fovs17_cf == 6),
                "fov5_subspace10d": (fovs17_cf == 5) & subs17_cf,
                "fov5_full": (fovs17_cf == 5) & (~subs17_cf),
                "all_fov5_and_sub": fovs17_cf == 5,
                "fov6_full": (fovs17_cf == 6) & (~subs17_cf),
                "all_17": np.ones(len(ids17_cf), dtype=bool),
            }
            grouped_17_bias_cf: dict[str, Any] = {}
            for gk_17, m_17 in grp_masks_17.items():
                le_g = pred_obs_log_err_17[m_17]
                rat_g = 10.0 ** le_g
                grouped_17_bias_cf[gk_17] = {
                    "n": int(np.sum(m_17)),
                    "geom_mean_obs_over_pred": float(10.0 ** float(np.mean(le_g))),
                    "obs_over_pred_min": float(np.min(rat_g)),
                    "obs_over_pred_max": float(np.max(rat_g)),
                    "mean_log10_obs_over_pred": float(np.mean(le_g)),
                    "rms_dex": float(np.sqrt(np.mean(np.square(le_g)))),
                    "sq_log_err_share_pct": float(100.0 * np.sum(np.square(le_g)) / max(tot_sq_err_17, 1e-300)),
                }
            ex_c3 = next(c for c in s3_tight_cf if c["run_id"] == "b3_fov6x6_K10_M60_W5_B6_s100")
            aN_lk_c = float(stats["pillar6_preregistered_blind_test"]["locked_parameters"]["a_N"])
            alN_lk_c = float(stats["pillar6_preregistered_blind_test"]["locked_parameters"]["alpha_N"])
            worked_ex_cf = {
                "run_id": ex_c3["run_id"],
                "K": 10,
                "M": 60,
                "W": 5,
                "B": 6,
                "fov_side": 6,
                "N_params": 10 * 60 * 60,
                "D_full": 2 * 5 * 36 * 36,
                "x_N_over_D": float(ex_c3["N_over_D_eff"]),
                "eps_pred_b8": float((10.0 ** aN_lk_c) * (float(ex_c3["N_over_D_eff"]) ** (-alN_lk_c))),
                "bit_factor_b6_vs_b8": float(2.0 ** (-ab_fr_cf * (6.0 - 8.0))),
                "pred_eps": float(ex_c3["prediction"]["eps_pred"]),
                "obs_eps": float(ex_c3["eps_obs"]),
                "obs_over_pred": float(ex_c3["obs_over_pred"]),
                "log10_err_dex": float(ex_c3["log10_err_dex"]),
            }
            cross_field_block = {
                "calibration_span": {
                    "n_rows": len(cf_pts10),
                    "x_min": float(np.min(cf_xs)),
                    "x_max": float(np.max(cf_xs)),
                    "x_span_factor": float(np.max(cf_xs) / np.min(cf_xs)),
                    "x_span_decades": float(math.log10(np.max(cf_xs) / np.min(cf_xs))),
                    "x_geom_mean": cf_gm,
                    "eps_span_factor": float(np.max(cf_es) / np.min(cf_es)),
                    "archived_17_distinct_x_count": len({round(float(vv), 6) for vv in np.concatenate([x17_s3_cf, x17_p4b_cf])}),
                    "archived_17_x_min": float(np.min(np.concatenate([x17_s3_cf, x17_p4b_cf]))),
                    "archived_17_x_max": float(np.max(np.concatenate([x17_s3_cf, x17_p4b_cf]))),
                },
                "frozen_synthetic_law_summary": {
                    "prefactor_at_B8_and_x1": float(10.0 ** aN_lk_c),
                    "x_doubling_multiplier": float(2.0 ** (-alN_lk_c)),
                    "plus_1bit_multiplier": float(2.0 ** (-ab_fr_cf)),
                },
                "grouped_17_bias_breakdown": grouped_17_bias_cf,
                "worked_example_K10_M60_W5_B6_fov6": worked_ex_cf,
                "spatial_5model_comparison": cf_5models,
                "raw_phi_ge_5_subset_16": raw_phi_ge5_sub16,
                "weighting_sensitivity_17": wt_sens_cf,
                "power_plus_floor_b_independent_17": ppf_b_indep_17,
                "high_x_split_sensitivity": cf_splits,
                "prospective_high_x_predictions_unexecuted": cf_prosp,
                "bit_depth_fixed_p2_vs_free_p_loo": cf_bit_loo,
            }

            stats["step8_remediation"]["self_review_9fe5807c_diagnostics"] = {
                "cross_field_scaling_diagnostics": cross_field_block,
                "phi_adj_fencepost_diagnostic": {
                    "definition": "Phi_adj = BW * K * M / (W - 1); zero free parameters, zero refitting using locked Step-8H M60 W15 curve and alpha_N = 2.754727",
                    "step2_10_configs_identical": bool(set(s2_sel_raw) == set(s2_sel_adj) and len(s2_sel_adj) == 10),
                    "step2_min_selected_phi_adj": float(min(s2_inc_adj)) if s2_inc_adj else None,
                    "step2_max_excluded_phi_adj": float(max(s2_exc_adj)) if s2_exc_adj else None,
                    "phi_adj_reference_node_check": phi_adj_ref_node_chk,
                    "vacuum_frequency_spacing_bw0p30_w15": vac_freq_spacing_bw0p30_w15,
                    "step8d_8e_12pair_d25_prediction_margin_sensitivity": margin_12_chk,
                    "cohorts": {k_sr: {fk: fv for fk, fv in v_sr.items() if fk != "_items"} for k_sr, v_sr in cohorts_sr.items()},
                    "per_layout_breakdown": per_layout_bd,
                    "interp_clamping_and_extrapolation_sensitivity": {
                        "clamped_rows_count": len(clamped_rows_sr),
                        "clamped_rows": clamped_rows_sr,
                        "E2_rms_adj_clamped": e2_cl,
                        "E2_rms_adj_linear_extrap": e2_ex,
                        "F2_rms_adj_clamped": f2_cl,
                        "F2_rms_adj_linear_extrap": f2_ex,
                        "F3_rms_adj_clamped": f3_cl,
                        "F3_rms_adj_linear_extrap": f3_ex,
                        "F2_F3_rms_adj_clamped": f23_cl,
                        "F2_F3_rms_adj_linear_extrap": f23_ex,
                    },
                    "pooled_27_fresh_mnist_cells": {
                        "n_cells": len(pooled27_items),
                        "n_distinct_layouts": len(kmw_layouts_27),
                        "n_distinct_KMW_BW_settings": len(settings_27),
                        "n_cells_at_W_eq_Wref": n_w_eq_wref_27,
                        "rms_2d_phi_raw_dex": float(np.sqrt(np.mean(np.square(res_raw_27)))),
                        "rms_2d_phi_adj_dex": rms_adj_27,
                        "delta_rms_dex": float(rms_adj_27 - np.sqrt(np.mean(np.square(res_raw_27)))),
                        "corr_res_raw_log10_W": float(np.corrcoef(res_raw_27, logW_27)[0, 1]),
                        "corr_res_adj_log10_W": float(np.corrcoef(res_adj_27, logW_27)[0, 1]),
                        "corr_res_adj_log10_K": float(np.corrcoef(res_adj_27, logK_27)[0, 1]),
                        "corr_res_adj_log10_M": float(np.corrcoef(res_adj_27, logM_27)[0, 1]),
                    },
                },
                "step8g_fitted_w_load_diagnostic": {
                    "pooled_27_beta_W_1param": beta_W_27,
                    "pooled_27_eff_W_exp_1param": float(aN_sr + beta_W_27),
                    "pooled_27_rms_adj_dex": rms_adj_27,
                    "pooled_27_rms_adj_plus_W_dex": rms_w_27,
                    "step8g_beta_W_on_pooled_27_rms_dex": rms_w_8g_on_27,
                    "pooled_27_2param_delta_alphaN": float(b2_27[0]),
                    "pooled_27_2param_eff_alphaN": float(aN_sr - b2_27[0]),
                    "pooled_27_2param_eff_W_exp": float(aN_sr - b2_27[0] + b2_27[1]),
                    "pooled_27_2param_rms_dex": rms_2p_27,
                    "step8g_only_beta_W": beta_W_8g,
                    "step8g_beta_W_denom_shares": g1_3_shares,
                    "step8g_out_of_8g_subsets": step8g_out_of_8g_subsets,
                    "zero_refit_transfer_with_beta_W_8G": transfer_w_8g,
                    "leave_one_layout_out_cv": {
                        "n_layouts": len(kmw_layouts_27),
                        "lolo_pooled_27_rms_dex": lolo_pooled_rms,
                        "layout_equal_mse_rms_dex": lolo_layout_equal_mse_rms,
                        "layout_weighted_lolo_rms_dex": lolo_layout_weighted_rms,
                        "lolo_excluding_h0_rms_adj_dex": lolo_excl_h0_adj_rms,
                        "lolo_excluding_h0_rms_lolo_dex": lolo_excl_h0_rms,
                        "w15_sq_err_share_pct": lolo_w15_sq_share_pct,
                        "n_improved": n_imp_lolo,
                        "n_unchanged": n_unc_lolo,
                        "n_worsened": n_wor_lolo,
                        "by_layout": lolo_by_layout,
                        "leave_one_w_out_cv": {
                            "n_w_folds": len(lowo_by_w),
                            "lowo_pooled_27_rms_dex": lowo_pooled_rms,
                            "by_w": lowo_by_w,
                        },
                    },
                    "conditional_w_exponent_example": {
                        "K": ex_K,
                        "M": ex_M,
                        "BW": ex_BW,
                        "W_from": 10,
                        "W_to": 15,
                        "power_only_ratio": float(ex_pow_only),
                        "full_model_with_ref_curve_ratio": float(ex_full_ratio),
                    },
                },
                "i2_vs_i3b_mnist_decomposition": i2_i3b_decomp_obj,
            }

    # Step-9 Prospective High-x, Fixed-Phi, Capacity-Bit Separability, and Matched-FOV Campaign
    s9_dir = OS_DIR / "results_step9"
    s9_lock_p = s9_dir / "step9_prospective_scaling_lock.json"
    s9_res_p = s9_dir / "step9_prospective_scaling.json"
    s9_c = 0
    if s9_lock_p.is_file() and s9_res_p.is_file():
        s9_lock = json.loads(s9_lock_p.read_text(encoding="utf-8"))
        s9_res = json.loads(s9_res_p.read_text(encoding="utf-8"))
        s9_lock_body = {k: v for k, v in s9_lock.items() if k != "lock_sha256"}
        s9_lock_sha_calc = hashlib.sha256(json.dumps(s9_lock_body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
        assert s9_lock.get("lock_sha256") == s9_lock_sha_calc, "Step-9 lock SHA-256 mismatch"
        assert s9_res.get("lock_sha256") == s9_lock_sha_calc, "Step-9 results lock SHA-256 mismatch"
        s9_runs = s9_res.get("runs", [])
        assert len(s9_runs) == int(s9_lock["n_cases"]) == 52, f"Expected 52 Step-9 runs, got {len(s9_runs)}"
        assert all(r.get("status") == "PASS" for r in s9_runs), "Not all Step-9 runs passed"
        s9_c = len(s9_runs)

        s9_case_map = {c["run_id"]: c for c in s9_lock["cases"]}
        s9_run_map = {r["run_id"]: r for r in s9_runs}

        def _log_ci_stats(vals: list[float]) -> dict[str, Any]:
            arr = np.asarray(vals, dtype=np.float64)
            le = np.log10(arr)
            n_val = int(len(arr))
            df_val = max(n_val - 1, 1)
            t_c = _student_t_975(df_val) if n_val > 1 else 0.0
            se_l = float(np.std(le, ddof=1) / math.sqrt(n_val)) if n_val > 1 else 0.0
            m_l = float(np.mean(le))
            return {
                "n": n_val,
                "df": df_val,
                "t_crit_95": t_c,
                "geom_mean": float(10.0 ** m_l),
                "geom_ci95": [float(10.0 ** (m_l - t_c * se_l)), float(10.0 ** (m_l + t_c * se_l))],
                "log10_half_width_dex": float(t_c * se_l),
                "paired_seed_values": [float(v) for v in arr.tolist()],
            }

        def _s9_cell_stats(rids: list[str]) -> dict[str, Any]:
            eps_v = np.asarray([float(s9_run_map[rid]["metrics"]["eps_c128_mean"]) for rid in rids], dtype=np.float64)
            eta_v = np.asarray([float(s9_run_map[rid]["metrics"]["eta_mean"]) for rid in rids], dtype=np.float64)
            sec_v = np.asarray([float(s9_run_map[rid]["timing"]["total_sec"]) for rid in rids], dtype=np.float64)
            le_v = np.log10(eps_v)
            n_v = len(rids)
            df_v = max(n_v - 1, 1)
            se_log = float(np.std(le_v, ddof=1) / math.sqrt(n_v)) if n_v > 1 else 0.0
            ci_t = _student_t_975(df_v) if n_v > 1 else 0.0
            mean_le = float(np.mean(le_v))
            c0 = s9_case_map[rids[0]]
            return {
                "n_seeds": n_v,
                "df": df_v,
                "t_crit_95": ci_t,
                "unit": "MSE (mean normalized squared operator error per output mode)",
                "log10_ci95_half_width_dex": float(ci_t * se_log),
                "run_ids": rids,
                "seeds": [int(s9_case_map[rid]["seed"]) for rid in rids],
                "K": int(c0["K"]),
                "M_layer": int(c0["M_layer"]),
                "W": int(c0["W"]),
                "B": int(c0["B"]),
                "fov_side": int(c0["Ni_side"]),
                "band_width": float(c0["band_width"]),
                "x_N_over_D": float(c0["N_over_D_full"]),
                "phi_spec_raw": float(c0["phi_spec_raw"]),
                "eps_seeds": eps_v.tolist(),
                "geom_mean_eps": float(10.0 ** mean_le),
                "arith_mean_eps": float(np.mean(eps_v)),
                "geom_ci95": [float(10.0 ** (mean_le - ci_t * se_log)), float(10.0 ** (mean_le + ci_t * se_log))],
                "mean_eta_fov": float(np.mean(eta_v)),
                "mean_total_sec": float(np.mean(sec_v)),
                "pred_pure_power_law": float(c0["pred_pure_power_law"]),
                "pred_log_quadratic": float(c0["pred_log_quadratic"]),
                "pred_power_plus_floor": float(c0["pred_power_plus_floor"]),
                "obs_over_pred_pure_power": float((10.0 ** mean_le) / float(c0["pred_pure_power_law"])),
                "obs_over_pred_log_quadratic": float((10.0 ** mean_le) / float(c0["pred_log_quadratic"])),
                "obs_over_pred_power_plus_floor": float((10.0 ** mean_le) / float(c0["pred_power_plus_floor"])),
                "rms_vs_pure_power_dex": float(np.sqrt(np.mean(np.square(le_v - math.log10(float(c0["pred_pure_power_law"])))))),
                "rms_vs_log_quadratic_dex": float(np.sqrt(np.mean(np.square(le_v - math.log10(float(c0["pred_log_quadratic"])))))),
                "rms_vs_power_plus_floor_dex": float(np.sqrt(np.mean(np.square(le_v - math.log10(float(c0["pred_power_plus_floor"])))))),
            }

        s9_seeds = [int(s) for s in s9_lock["seeds"]]

        # 9A: M in {48, 72, 96}, W=4, B=8, BW=0.175
        s9a_cells = {
            f"M{m_v}": _s9_cell_stats([f"s9a_M{m_v}_W4_B8_s{s}" for s in s9_seeds])
            for m_v in (48, 72, 96)
        }
        s9a_extrap_rids = [f"s9a_M{m_v}_W4_B8_s{s}" for m_v in (72, 96) for s in s9_seeds]
        s9a_model_scores = {}
        for mkey, pkey in (
            ("pure_power_law", "pred_pure_power_law"),
            ("log_quadratic", "pred_log_quadratic"),
            ("power_plus_floor", "pred_power_plus_floor"),
        ):
            errs_72_96 = [
                math.log10(float(s9_run_map[rid]["metrics"]["eps_c128_mean"]) / float(s9_case_map[rid][pkey]))
                for rid in s9a_extrap_rids
            ]
            errs_96 = [
                math.log10(float(s9_run_map[f"s9a_M96_W4_B8_s{s}"]["metrics"]["eps_c128_mean"]) / float(s9_case_map[f"s9a_M96_W4_B8_s{s}"][pkey]))
                for s in s9_seeds
            ]
            s9a_model_scores[mkey] = {
                "extrap_M72_M96_rms_dex": float(np.sqrt(np.mean(np.square(errs_72_96)))),
                "extrap_M72_M96_mean_log_bias_dex": float(np.mean(errs_72_96)),
                "M96_rms_dex": float(np.sqrt(np.mean(np.square(errs_96)))),
                "M96_mean_log_bias_dex": float(np.mean(errs_96)),
                "M96_seed_abs_err_dex": [abs(v) for v in errs_96],
            }
        # Pairwise M=96 seed comparisons
        s9a_pair_96 = {}
        for ma, mb in (("pure_power_law", "log_quadratic"), ("pure_power_law", "power_plus_floor"), ("log_quadratic", "power_plus_floor")):
            ea = s9a_model_scores[ma]["M96_seed_abs_err_dex"]
            eb = s9a_model_scores[mb]["M96_seed_abs_err_dex"]
            diffs_ab = [ea[i] - eb[i] for i in range(len(s9_seeds))]
            s9a_pair_96[f"{ma}_vs_{mb}"] = {
                "a_wins_of_4": int(sum(1 for d_v in diffs_ab if d_v < 0.0)),
                "mean_abs_err_diff_dex": float(np.mean([abs(d_v) for d_v in diffs_ab])),
                "signed_a_minus_b_abs_err_dex": diffs_ab,
            }
        # Explicit Step-9 M=96 hit-count & local-slope breakdown (#3/#4)
        pi95_dex = float(s9_lock["frozen_model_parameters"]["pi95_half_dex"])
        diffs_pwr_minus_quad = s9a_pair_96["pure_power_law_vs_log_quadratic"]["signed_a_minus_b_abs_err_dex"]
        pwr96_pred = float(s9a_cells["M96"]["pred_pure_power_law"])
        pwr96_band = [pwr96_pred * (10.0 ** (-pi95_dex)), pwr96_pred * (10.0 ** pi95_dex)]
        pwr_pi_hits = {}
        quad_pi_hits = {}
        pwr96_hitting_seeds = []
        for m_v in (48, 72, 96):
            p_p = float(s9a_cells[f"M{m_v}"]["pred_pure_power_law"])
            q_p = float(s9a_cells[f"M{m_v}"]["pred_log_quadratic"])
            h_p = 0
            h_q = 0
            for s in s9_seeds:
                ev = float(s9_run_map[f"s9a_M{m_v}_W4_B8_s{s}"]["metrics"]["eps_c128_mean"])
                if abs(math.log10(ev / p_p)) <= pi95_dex:
                    h_p += 1
                    if m_v == 96:
                        pwr96_hitting_seeds.append(int(s))
                if abs(math.log10(ev / q_p)) <= pi95_dex:
                    h_q += 1
            pwr_pi_hits[f"M{m_v}"] = int(h_p)
            quad_pi_hits[f"M{m_v}"] = int(h_q)
        s9a_m96_breakdown = {
            "runs_completed_of_4": int(len(s9_seeds)),
            "log_quad_beats_pure_power_of_4": int(sum(1 for dv in diffs_pwr_minus_quad if dv > 0.0)),
            "log_quad_beats_pure_power_gt_0p15_dex_of_4": int(sum(1 for dv in diffs_pwr_minus_quad if dv > 0.15)),
            "min_pure_minus_quad_abs_err_dex": float(min(diffs_pwr_minus_quad)),
            "mean_pure_minus_quad_abs_err_dex": float(np.mean(diffs_pwr_minus_quad)),
            "seed_diffs_pure_minus_quad_abs_err_dex": diffs_pwr_minus_quad,
            "pure_power_locked_pi95_band_M96": pwr96_band,
            "pure_power_locked_pi95_hits_M96_of_4": int(pwr_pi_hits["M96"]),
            "pure_power_locked_pi95_M96_hitting_seeds": pwr96_hitting_seeds,
            "pure_power_locked_pi95_hits_by_M": pwr_pi_hits,
            "log_quad_locked_pi95_hits_by_M": quad_pi_hits,
        }
        lq_p = s9_lock["frozen_model_parameters"]["log_quadratic_params"]
        x_gm10 = float(s9_lock["frozen_model_parameters"]["x_geom_mean_10"])
        s9a_upturn_x = float(x_gm10 * (10.0 ** (-float(lq_p[1]) / (2.0 * float(lq_p[2]))))) if float(lq_p[2]) > 0.0 else None
        s9a_local_slopes = {
            "M48_to_M72": float(-math.log10(s9a_cells["M72"]["geom_mean_eps"] / s9a_cells["M48"]["geom_mean_eps"]) / math.log10(s9a_cells["M72"]["x_N_over_D"] / s9a_cells["M48"]["x_N_over_D"])),
            "M72_to_M96": float(-math.log10(s9a_cells["M96"]["geom_mean_eps"] / s9a_cells["M72"]["geom_mean_eps"]) / math.log10(s9a_cells["M96"]["x_N_over_D"] / s9a_cells["M72"]["x_N_over_D"])),
        }
        s9a_xs_all = np.asarray([math.log10(float(s9_case_map[f"s9a_M{m_v}_W4_B8_s{s}"]["N_over_D_full"])) for m_v in (48, 72, 96) for s in s9_seeds])
        s9a_ys_all = np.asarray([math.log10(float(s9_run_map[f"s9a_M{m_v}_W4_B8_s{s}"]["metrics"]["eps_c128_mean"])) for m_v in (48, 72, 96) for s in s9_seeds])
        s9a_slope = float(-np.polyfit(s9a_xs_all, s9a_ys_all, 1)[0])

        # 9B: fixed Phi_raw=16.8 at M in {48 (shared 9A), 72, 96}
        s9b_cells = {
            "M48_anchor": s9a_cells["M48"],
            "M72_phi16p8": _s9_cell_stats([f"s9b_M72_W4_B8_phi16p8_s{s}" for s in s9_seeds]),
            "M96_phi16p8": _s9_cell_stats([f"s9b_M96_W4_B8_phi16p8_s{s}" for s in s9_seeds]),
        }
        s9b_xs_all = np.asarray(
            [math.log10(float(s9_case_map[f"s9a_M48_W4_B8_s{s}"]["N_over_D_full"])) for s in s9_seeds]
            + [math.log10(float(s9_case_map[f"s9b_M{m_v}_W4_B8_phi16p8_s{s}"]["N_over_D_full"])) for m_v in (72, 96) for s in s9_seeds]
        )
        s9b_ys_all = np.asarray(
            [math.log10(float(s9_run_map[f"s9a_M48_W4_B8_s{s}"]["metrics"]["eps_c128_mean"])) for s in s9_seeds]
            + [math.log10(float(s9_run_map[f"s9b_M{m_v}_W4_B8_phi16p8_s{s}"]["metrics"]["eps_c128_mean"])) for m_v in (72, 96) for s in s9_seeds]
        )
        s9b_slope = float(-np.polyfit(s9b_xs_all, s9b_ys_all, 1)[0])
        s9b_local_slopes = {
            "M48_to_M72": float(-math.log10(s9b_cells["M72_phi16p8"]["geom_mean_eps"] / s9b_cells["M48_anchor"]["geom_mean_eps"]) / math.log10(s9b_cells["M72_phi16p8"]["x_N_over_D"] / s9b_cells["M48_anchor"]["x_N_over_D"])),
            "M72_to_M96": float(-math.log10(s9b_cells["M96_phi16p8"]["geom_mean_eps"] / s9b_cells["M72_phi16p8"]["geom_mean_eps"]) / math.log10(s9b_cells["M96_phi16p8"]["x_N_over_D"] / s9b_cells["M72_phi16p8"]["x_N_over_D"])),
        }
        s9b_over_9a = {}
        for m_v in (72, 96):
            pr = [
                float(s9_run_map[f"s9b_M{m_v}_W4_B8_phi16p8_s{s}"]["metrics"]["eps_c128_mean"])
                / float(s9_run_map[f"s9a_M{m_v}_W4_B8_s{s}"]["metrics"]["eps_c128_mean"])
                for s in s9_seeds
            ]
            er_eta = [
                float(s9_run_map[f"s9b_M{m_v}_W4_B8_phi16p8_s{s}"]["metrics"]["eta_mean"])
                / float(s9_run_map[f"s9a_M{m_v}_W4_B8_s{s}"]["metrics"]["eta_mean"])
                for s in s9_seeds
            ]
            ci_pr = _log_ci_stats(pr)
            ci_et = _log_ci_stats(er_eta)
            s9b_over_9a[f"M{m_v}"] = {
                "geom_mean_ratio": ci_pr["geom_mean"],
                "geom_ci95": ci_pr["geom_ci95"],
                "df": ci_pr["df"],
                "t_crit_95": ci_pr["t_crit_95"],
                "paired_seed_ratios": pr,
                "paired_eta_fov_ratio_geom_mean": ci_et["geom_mean"],
                "paired_eta_fov_ratio_arith_mean": float(np.mean(er_eta)),
                "paired_eta_fov_ratios": er_eta,
            }

        # 9C: 2x3x4 capacity x bit factorial at fixed Phi_raw=8.4
        s9c_cells = {}
        for m_v in (48, 60):
            for b_v in (6, 7, 8):
                s9c_cells[f"M{m_v}_B{b_v}"] = _s9_cell_stats([f"s9c_M{m_v}_W8_B{b_v}_phi8p4_s{s}" for s in s9_seeds])
        s9c_alpha_b_by_m = {}
        s9c_alpha_b_per_seed: dict[int, list[float]] = {}
        for m_v in (48, 60):
            bs_9c = np.asarray([float(b_v) * math.log10(2.0) for b_v in (6, 7, 8) for _ in s9_seeds])
            ys_9c = np.asarray([math.log10(float(s9_run_map[f"s9c_M{m_v}_W8_B{b_v}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])) for b_v in (6, 7, 8) for s in s9_seeds])
            s9c_alpha_b_by_m[f"M{m_v}"] = float(-np.polyfit(bs_9c, ys_9c, 1)[0])
            bs_1s = np.asarray([float(b_v) * math.log10(2.0) for b_v in (6, 7, 8)])
            s9c_alpha_b_per_seed[m_v] = [
                float(-np.polyfit(bs_1s, np.asarray([math.log10(float(s9_run_map[f"s9c_M{m_v}_W8_B{b_v}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])) for b_v in (6, 7, 8)]), 1)[0])
                for s in s9_seeds
            ]
        alpha_b_diffs = [s9c_alpha_b_per_seed[60][i] - s9c_alpha_b_per_seed[48][i] for i in range(len(s9_seeds))]
        ab_df = max(len(alpha_b_diffs) - 1, 1)
        ab_t = _student_t_975(ab_df)
        ab_se = float(np.std(alpha_b_diffs, ddof=1) / math.sqrt(len(alpha_b_diffs)))
        ab_mean = float(np.mean(alpha_b_diffs))
        s9c_paired_ab_diff = {
            "mean": ab_mean,
            "ci95": [float(ab_mean - ab_t * ab_se), float(ab_mean + ab_t * ab_se)],
            "df": ab_df,
            "t_crit_95": ab_t,
            "positive_of_4": int(sum(1 for d_a in alpha_b_diffs if d_a > 0.0)),
            "per_seed_diffs": alpha_b_diffs,
        }
        s9c_cap_ratios = {}
        log10_cap_rats = []
        cap_gms = []
        for b_v in (6, 7, 8):
            r_b = [
                float(s9_run_map[f"s9c_M60_W8_B{b_v}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])
                / float(s9_run_map[f"s9c_M48_W8_B{b_v}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])
                for s in s9_seeds
            ]
            ci_rb = _log_ci_stats(r_b)
            gm_rb = ci_rb["geom_mean"]
            cap_gms.append(gm_rb)
            log10_cap_rats.append(math.log10(gm_rb))
            s9c_cap_ratios[f"B{b_v}"] = {"geom_mean_M60_over_M48": gm_rb, "geom_ci95": ci_rb["geom_ci95"], "df": ci_rb["df"], "paired_seed_ratios": r_b}
        s9c_swap = {}
        for b_hi, b_lo in ((8, 7), (7, 6)):
            pr_sw = [
                float(s9_run_map[f"s9c_M60_W8_B{b_lo}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])
                / float(s9_run_map[f"s9c_M48_W8_B{b_hi}_phi8p4_s{s}"]["metrics"]["eps_c128_mean"])
                for s in s9_seeds
            ]
            ci_sw = _log_ci_stats(pr_sw)
            s9c_swap[f"M60_B{b_lo}_over_M48_B{b_hi}"] = {
                "geom_mean_ratio": ci_sw["geom_mean"],
                "geom_ci95": ci_sw["geom_ci95"],
                "df": ci_sw["df"],
                "t_crit_95": ci_sw["t_crit_95"],
                "worse_of_4": int(sum(1 for v in pr_sw if v > 1.0)),
                "paired_seed_ratios": pr_sw,
            }

        # 9D: matched 5x5 (M=50, BW=0.175) vs 6x6 (M=72, BW=0.1215278) at x=2.0, Phi=8.75
        s9d_fov5 = _s9_cell_stats([f"s9d_fov5_M50_W8_B8_s{s}" for s in s9_seeds])
        s9d_fov6 = _s9_cell_stats([f"s9d_fov6_M72_W8_B8_s{s}" for s in s9_seeds])
        s9d_paired = [
            float(s9_run_map[f"s9d_fov6_M72_W8_B8_s{s}"]["metrics"]["eps_c128_mean"])
            / float(s9_run_map[f"s9d_fov5_M50_W8_B8_s{s}"]["metrics"]["eps_c128_mean"])
            for s in s9_seeds
        ]
        s9d_eta_paired = [
            float(s9_run_map[f"s9d_fov6_M72_W8_B8_s{s}"]["metrics"]["eta_mean"])
            / float(s9_run_map[f"s9d_fov5_M50_W8_B8_s{s}"]["metrics"]["eta_mean"])
            for s in s9_seeds
        ]
        s9d_ci = _log_ci_stats(s9d_paired)
        s9d_eta_ci = _log_ci_stats(s9d_eta_paired)

        s9_mask_audit_p = s9_dir / "step9_archived_masks_audit.json"
        s9_mask_audit_obj = json.loads(s9_mask_audit_p.read_text(encoding="utf-8")) if s9_mask_audit_p.is_file() else None

        stats["step9_prospective_scaling"] = {
            "lock_sha256": s9_lock_sha_calc,
            "n_runs": s9_c,
            "hardware_devices": sorted({str(r["provenance"].get("device_name", "")) for r in s9_runs}),
            "9A_high_x_extrapolation": {
                "cells": s9a_cells,
                "model_scores": s9a_model_scores,
                "M96_pairwise_seed_diffs": s9a_pair_96,
                "M96_hit_breakdown": s9a_m96_breakdown,
                "local_slopes_alpha_N": s9a_local_slopes,
                "log_quadratic_upturn_x": s9a_upturn_x,
                "empirical_slope_alpha_N_9A": s9a_slope,
            },
            "9B_fixed_phi_16p8": {
                "cells": s9b_cells,
                "paired_9B_over_9A": s9b_over_9a,
                "local_slopes_alpha_N": s9b_local_slopes,
                "empirical_slope_alpha_N_9B_fixed_phi": s9b_slope,
                "delta_slope_9A_minus_9B": float(s9a_slope - s9b_slope),
            },
            "9C_capacity_bit_separability_phi8p4": {
                "cells": s9c_cells,
                "empirical_alpha_B_by_M": s9c_alpha_b_by_m,
                "paired_alpha_B_diff_M60_minus_M48": s9c_paired_ab_diff,
                "locked_alpha_B": float(s9_lock["frozen_model_parameters"]["alpha_B"]),
                "capacity_ratios_M60_over_M48": s9c_cap_ratios,
                "capacity_ratio_endpoint_swing_pct": float((max(cap_gms) / min(cap_gms) - 1.0) * 100.0),
                "separability_interaction_range_dex": float(max(log10_cap_rats) - min(log10_cap_rats)),
                "fixed_phi_neuron_bit_swap": s9c_swap,
            },
            "9D_matched_fov5_vs_fov6": {
                "fov5_M50": s9d_fov5,
                "fov6_M72": s9d_fov6,
                "paired_fov6_over_fov5_geom_mean": s9d_ci["geom_mean"],
                "paired_fov6_over_fov5_ci95": s9d_ci["geom_ci95"],
                "df": s9d_ci["df"],
                "t_crit_95": s9d_ci["t_crit_95"],
                "paired_fov6_over_fov5_seeds": s9d_paired,
                "paired_eta_fov6_over_fov5_geom_mean": s9d_eta_ci["geom_mean"],
                "obs_over_pred_fov5": float(s9d_fov5["obs_over_pred_pure_power"]),
                "obs_over_pred_fov6": float(s9d_fov6["obs_over_pred_pure_power"]),
                "historical_fov6_17run_geom_mean_obs_over_pred": float(grouped_17_bias_cf["fov6_full"]["geom_mean_obs_over_pred"]),
            },
            "archived_masks_audit": s9_mask_audit_obj,
        }

    # Step-10 Pre-Locked Multi-Aperture Fine-Grid (q_train=1,2) Scaling Campaign (#1)
    s10_dir = OS_DIR / "results_step10"
    s10_lock_p = s10_dir / "step10_fine_grid_scaling_lock.json"
    s10_res_p = s10_dir / "step10_fine_grid_scaling.json"
    s10_c = 0
    if s10_lock_p.is_file() and s10_res_p.is_file():
        s10_lock = json.loads(s10_lock_p.read_text(encoding="utf-8"))
        s10_res = json.loads(s10_res_p.read_text(encoding="utf-8"))
        s10_lock_body = {k: v for k, v in s10_lock.items() if k != "lock_sha256"}
        s10_lock_sha_calc = hashlib.sha256(json.dumps(s10_lock_body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
        assert s10_lock.get("lock_sha256") == s10_lock_sha_calc, "Step-10 lock SHA-256 mismatch"
        assert s10_res.get("lock_sha256") == s10_lock_sha_calc, "Step-10 results lock SHA-256 mismatch"
        s10_runs = s10_res.get("runs", [])
        assert len(s10_runs) == int(s10_lock["n_cases"]) == 18, f"Expected 18 Step-10 runs, got {len(s10_runs)}"
        assert all(r.get("status") == "PASS" for r in s10_runs), "Not all Step-10 runs passed"
        s10_c = len(s10_runs)
        s10_run_map = {r["run_id"]: r for r in s10_runs}
        s10_seeds = [int(s) for s in s10_lock["seeds"]]
        s10_qevals = [int(q) for q in s10_lock["q_eval_levels"]]

        def _s10_cell_stats(M_val: int, q_tr_val: int) -> dict[str, Any]:
            rids = [f"s10_M{M_val}_W4_B8_qtr{q_tr_val}_s{s}" for s in s10_seeds]
            by_q_out = {}
            for qe in s10_qevals:
                refit_v = np.asarray([float([x for x in s10_run_map[rid]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_opt_mean"]) for rid in rids], dtype=np.float64)
                froz_v = np.asarray([float([x for x in s10_run_map[rid]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_train_mean"]) for rid in rids], dtype=np.float64)
                eta_v = np.asarray([float([x for x in s10_run_map[rid]["q_levels"] if int(x["q_eval"]) == qe][0]["eta_fov_mean"]) for rid in rids], dtype=np.float64)
                df_10 = max(len(rids) - 1, 1)
                t_10 = _student_t_975(df_10)
                le_ref = np.log10(refit_v)
                se_ref = float(np.std(le_ref, ddof=1) / math.sqrt(len(rids))) if len(rids) > 1 else 0.0
                m_ref = float(np.mean(le_ref))
                le_fr = np.log10(froz_v)
                se_fr = float(np.std(le_fr, ddof=1) / math.sqrt(len(rids))) if len(rids) > 1 else 0.0
                m_fr = float(np.mean(le_fr))
                by_q_out[str(qe)] = {
                    "q_eval": qe,
                    "n_seeds": len(rids),
                    "df": df_10,
                    "t_crit_95": t_10,
                    "refit_geom_mean": float(10.0 ** m_ref),
                    "refit_geom_ci95": [float(10.0 ** (m_ref - t_10 * se_ref)), float(10.0 ** (m_ref + t_10 * se_ref))],
                    "refit_seeds": refit_v.tolist(),
                    "frozen_geom_mean": float(10.0 ** m_fr),
                    "frozen_geom_ci95": [float(10.0 ** (m_fr - t_10 * se_fr)), float(10.0 ** (m_fr + t_10 * se_fr))],
                    "frozen_seeds": froz_v.tolist(),
                    "mean_eta_fov": float(np.mean(eta_v)),
                }
            drifts_mean = {}
            for dk in s10_run_map[rids[0]]["consecutive_op_drifts"].keys():
                vals_pw = [float(s10_run_map[rid]["consecutive_op_drifts"][dk]["rel_op_diff_per_wl_gain"]) for rid in rids]
                vals_gl = [float(s10_run_map[rid]["consecutive_op_drifts"][dk]["rel_op_diff_global_gain"]) for rid in rids]
                drifts_mean[dk] = {"mean_per_wl_gain": float(np.mean(vals_pw)), "mean_global_gain": float(np.mean(vals_gl))}
            r0 = s10_run_map[rids[0]]
            return {
                "M_layer": M_val,
                "q_train": q_tr_val,
                "x_N_over_D": float(r0["derived"]["N_over_D_full"]),
                "phi_spec_raw": float(r0["derived"]["phi_spec_raw"]),
                "band_width": float(r0["config"]["band_width"]),
                "by_q": by_q_out,
                "consecutive_drifts_mean": drifts_mean,
                "mean_total_sec": float(np.mean([float(s10_run_map[rid]["timing"]["total_sec"]) for rid in rids])),
            }

        s10_cells = {
            f"M{m_v}_qtr{q_tr}": _s10_cell_stats(m_v, q_tr)
            for q_tr in (1, 2)
            for m_v in (48, 72, 96)
        }
        s10_slopes = {}
        for q_tr in (1, 2):
            s10_slopes[f"qtr{q_tr}"] = {}
            for qe in s10_qevals:
                xs_10 = np.asarray([math.log10(float(s10_cells[f"M{m_v}_qtr{q_tr}"]["x_N_over_D"])) for m_v in (48, 72, 96) for _ in s10_seeds])
                ys_10_ref = np.asarray([math.log10(float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr{q_tr}_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_opt_mean"])) for m_v in (48, 72, 96) for s in s10_seeds])
                ys_10_frz = np.asarray([math.log10(float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr{q_tr}_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_train_mean"])) for m_v in (48, 72, 96) for s in s10_seeds])
                g48 = s10_cells[f"M48_qtr{q_tr}"]["by_q"][str(qe)]["refit_geom_mean"]
                g72 = s10_cells[f"M72_qtr{q_tr}"]["by_q"][str(qe)]["refit_geom_mean"]
                g96 = s10_cells[f"M96_qtr{q_tr}"]["by_q"][str(qe)]["refit_geom_mean"]
                x48, x72, x96 = s10_cells[f"M48_qtr{q_tr}"]["x_N_over_D"], s10_cells[f"M72_qtr{q_tr}"]["x_N_over_D"], s10_cells[f"M96_qtr{q_tr}"]["x_N_over_D"]
                s10_slopes[f"qtr{q_tr}"][f"q_eval_{qe}"] = {
                    "refit_alpha_N": float(-np.polyfit(xs_10, ys_10_ref, 1)[0]),
                    "frozen_alpha_N": float(-np.polyfit(xs_10, ys_10_frz, 1)[0]),
                    "local_refit_M48_to_M72": float(-math.log10(g72 / g48) / math.log10(x72 / x48)),
                    "local_refit_M72_to_M96": float(-math.log10(g96 / g72) / math.log10(x96 / x72)),
                    "monotone_48_72_96_refit": bool(g48 > g72 > g96),
                }
        s10_qtr_gains = {}
        for m_v in (48, 72, 96):
            s10_qtr_gains[f"M{m_v}"] = {}
            for qe in (1, 2, 3, 4, 6):
                r_ref = [
                    float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr1_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_opt_mean"])
                    / float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr2_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_opt_mean"])
                    for s in s10_seeds
                ]
                r_frz = [
                    float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr1_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_train_mean"])
                    / float([x for x in s10_run_map[f"s10_M{m_v}_W4_B8_qtr2_s{s}"]["q_levels"] if int(x["q_eval"]) == qe][0]["eps_m_train_mean"])
                    for s in s10_seeds
                ]
                s10_qtr_gains[f"M{m_v}"][f"q_eval_{qe}"] = {
                    "qtr1_over_qtr2_refit_geom_mean": float(np.exp(np.mean(np.log(r_ref)))),
                    "qtr1_over_qtr2_frozen_geom_mean": float(np.exp(np.mean(np.log(r_frz)))),
                    "qtr1_over_qtr2_refit_seeds": r_ref,
                }
        stats["step10_fine_grid_scaling"] = {
            "lock_sha256": s10_lock_sha_calc,
            "n_runs": s10_c,
            "hardware_devices": sorted({str(r["provenance"].get("device_name", "")) for r in s10_runs}),
            "cells": s10_cells,
            "slopes": s10_slopes,
            "qtr2_gain_over_qtr1": s10_qtr_gains,
        }

    s5_c = stats.get("step5_remediation", {}).get("trained_run_counts", {}).get("total_trained", 0)
    s6_c = stats.get("step6_remediation", {}).get("trained_run_counts", {}).get("total_trained", 0)
    s7_c = stats.get("step7_remediation", {}).get("trained_run_counts", {}).get("total_trained", 0)
    s8_c = stats.get("step8_remediation", {}).get("trained_run_counts", {}).get("total_trained", 0)
    stats["counts"]["step5_remediation_pass"] = s5_c
    stats["counts"]["step6_remediation_pass"] = s6_c
    stats["counts"]["step7_remediation_pass"] = s7_c
    stats["counts"]["step8_remediation_pass"] = s8_c
    stats["counts"]["step9_prospective_pass"] = s9_c
    stats["counts"]["step10_fine_grid_pass"] = s10_c
    stats["counts"]["historical_step1_to_8_open"] = stats["counts"]["total_open_runs_pass"] + s5_c + s6_c + s7_c + s8_c
    stats["counts"]["total_all_open"] = stats["counts"]["historical_step1_to_8_open"] + s9_c + s10_c
    stats["counts"]["diagnostic_retrainings_outside_inventory"] = {
        "set4g_nominal_M48_W10": 1,
        "set4h_jacobian_trained_checkpoints": 6,
        "total": 7,
        "init_only_jacobian_checks": 8,
    }

    out_target = (args.out_json or OUT_PATH).resolve()
    out_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_target.with_suffix(".json.tmp")
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as f_out:
        f_out.write(json.dumps(strip_private(stats), indent=2))
        f_out.write("\n")
    os.replace(tmp_out, out_target)

    # Print concise executive dashboard
    print(f"=== FINAL MASTER STATS WRITTEN: {out_target} ===")
    s5_tot = s5_c
    s6_tot = s6_c
    s7_tot = s7_c
    s8_tot = s8_c
    s8_den = (
        266 if (s8_dir / "image_bw_step8i_generalization.json").is_file()
        else (218 if (s8_dir / "image_bw_step8h_2d_scaling.json").is_file()
              else (158 if (s8_dir / "image_bw_step8g_identifiability.json").is_file()
                    else (113 if (s8_dir / "image_bw_step8f_controls.json").is_file()
                          else (74 if (s8_dir / "image_bw_replayable_extension.json").is_file()
                                else (38 if (s8_dir / "image_bw_fixed_gain_control.json").is_file()
                                      else (14 if (s8_dir / "p3_same_gpu_n28.json").is_file() else 8))))))
    )
    print(f"Loaded: Step1={len(s1)}/14 | Step2={len(s2)}/177 | Step3={len(s3)}/24 | Step4={len(s4)}/46 | Step5={s5_tot}/91 | Step6={s6_tot}/43 | Step7={s7_tot}/44 | Step8={s8_tot}/{s8_den} | Primary={len(s1)+len(s2)+len(s3)+len(s4)} | Total={len(s1)+len(s2)+len(s3)+len(s4)+s5_tot+s6_tot+s7_tot+s8_tot} | Jac5x5={'YES' if JAC_PATH.is_file() else 'NO'} (TotalSVDs={jac_total_svds})")
    print(f"\n[Pillar 1] Multi-scale B=8 spatial fit (phi_spec>=5.0, n={fit_spatial['n_points']}):")
    print(f"  slope = {fit_spatial['slope']:.3f} CI95={fit_spatial['slope_ci95']} | R2={fit_spatial['r2_log']:.4f} | rms={fit_spatial['rms_dex']:.3f} dex")
    print(f"  far-overparam (N/D>=2, n={fit_far['n_points']}): slope = {fit_far['slope']:.3f} | R2={fit_far['r2_log']:.4f} | rms={fit_far['rms_dex']:.3f} dex")
    print(f"  naive unfiltered (n={fit_naive_no_phi['n_points']}): R2={fit_naive_no_phi['r2_log']:.4f} | rms={fit_naive_no_phi['rms_dex']:.3f} dex")
    print(f"\n[Pillar 2] Precision & Exchange Rate:")
    for wk, pf in prec_fits.items():
        print(f"  {wk} (N/D={pf['N_over_D']:.2f}, n={pf['n_points']}): slope={pf['slope']:.3f} CI95={pf['slope_ci95']} | R2={pf['r2_log']:.4f}")
    er = stats["pillar2_precision_and_ceilings"]["exchange_rate_nominal"]
    print(f"  Exchange rate (nominal): +{er['extra_N_pct_per_lost_bit']:.1f}% N per lost bit (95% CI: +{er['extra_N_pct_ci95'][0]:.1f}%..+{er['extra_N_pct_ci95'][1]:.1f}%)")
    er2 = stats["pillar2_precision_and_ceilings"]["exchange_rate_far_overparam"]
    print(f"  Exchange rate (far-over): +{er2['extra_N_pct_per_lost_bit']:.1f}% N per lost bit")
    for cname, cdata in ceilings.items():
        sf = cdata["small_noise_power_fit"]
        s_str = f"slope={sf['slope']:.2f} (R2={sf['r2_log']:.4f})" if sf else "n/a"
        p0 = cdata["points"][0]
        print(f"  Ceiling {cname:<17}: {s_str} | smallest pt -> B_eff={p0['B_eff_qat_equiv']:.2f} bits")
    print(f"\n[Pillar 3] Iso-N fixed spacing ({len(isoN_fixed_spacing)} runs) vs fixed AR ({len(isoN_fixed_ar)} runs)")
    for g in ("23k", "20k"):
        rows = [r for r in isoN_fixed_spacing if r["group"] == g and r["W"] in (11, 15)]
        if rows:
            print(f"  Fixed-spacing isoN-{g}: " + ", ".join(f"K{r['K']}M{r['M']}W{r['W']}={r['eps_mean']:.2e}" for r in rows))
    if isoN_fixed_ar:
        print("  Fixed-AR isoN-20k: " + ", ".join(f"K{r['K']}M{r['M']}W{r['W']}={r['eps_mean']:.2e}" for r in isoN_fixed_ar))
    print(f"\n[Pillar 4] Compute & Data:")
    if "W15" in opt_fits:
        print(f"  Cliff W15 epochs: slope={opt_fits['W15']['slope']:.3f} | R2={opt_fits['W15']['r2_log']:.4f}")
    print(f"  N_data B=None ({len(ndata_bnone)} pts): " + ", ".join(f"{r['N_data']}:{r['eps_mean']:.1e}" for r in ndata_bnone))
    print(f"  Seed CV%: " + ", ".join(f"{k}={v['cv_pct']:.2f}%" for k, v in seed_cv.items()))
    print(f"\n[Pillar 5] Covariance & Real Images:")
    print(f"  Subspace runs={len(subspace_rows)} | cal_check range=[{min(r['calibration_check_eps_over_rel_div3'] for r in subspace_rows):.3f}, {max(r['calibration_check_eps_over_rel_div3'] for r in subspace_rows):.3f}]")
    if sub_fit:
        print(f"  Subspace spatial fit (n={sub_fit['n_points']}): slope={sub_fit['slope']:.3f} | R2={sub_fit['r2_log']:.4f} | rms={sub_fit['rms_dex']:.3f} dex")
    print(f"  Real image runs={len(real_img_rows)} | Smooth spectral runs={len(smooth_rows)}")
    print(f"\n[Pillar 6] Pre-registered Blind Test: {stats['pillar6_preregistered_blind_test']['n_completed']}/{len(blind_eval)} done | SHA256_LOCK_OK={sha_ok}")
    sb = stats["pillar6_preregistered_blind_test"]["subset_breakdown"]
    print(f"  6x6 strict overparam (n={sb['fov6x6_strict_overparam_W5_W8']['n']}): bias={sb['fov6x6_strict_overparam_W5_W8']['mean_bias_dex']:+.4f} dex | all 6x6 pts={sb['fov6x6_all_point_predictions_incl_W11']['mean_bias_dex']:+.4f} dex | sub10={sb['subspace_d10_M54_K6']['mean_bias_dex']:+.4f} dex")
    s4r = stats["step4_remediation"]
    print(f"\n[Step 4 Remediation ({len(s4)}/46)]:")
    print(f"  4A ep400 6pt slope={s4r['set4a_ep400_spatial_fit']['fit_ep400_6pt']['slope']:.3f} CI95={s4r['set4a_ep400_spatial_fit']['fit_ep400_6pt']['slope_ci95']} R2={s4r['set4a_ep400_spatial_fit']['fit_ep400_6pt']['r2_log']:.4f} | matched ep50 slope={s4r['set4a_ep400_spatial_fit']['fit_ep50_matched_6pt']['slope']:.3f}")
    print(f"  4B B=6 multi-scale 5pt slope={s4r['set4b_B6_multiscale_fit']['fit_B6_5pt']['slope']:.3f} CI95={s4r['set4b_B6_multiscale_fit']['fit_B6_5pt']['slope_ci95']} R2={s4r['set4b_B6_multiscale_fit']['fit_B6_5pt']['r2_log']:.4f}")
    c4 = s4r["set4c_near_cliff_and_boundary_controls"]
    print(f"  4C W13_Bnone 3seeds mean={c4['W13_Bnone_3seeds']['mean_eps']:.2e} (ep200={c4['W13_Bnone_3seeds']['ep200_run']['eps_mean']:.2e}) | W16 mean={c4['W16_Bnone_3seeds']['mean_eps']:.2e} (CV={c4['W16_Bnone_3seeds']['cv_pct']:.2f}%) | asm2M_ao0={c4['W16_4way_boundary_audit']['asm_2M_ao0']['eps_mean']:.2e} | asm2M_ao1={c4['W16_4way_boundary_audit']['asm_2M_ao1']['eps_mean']:.2e}")
    d4 = s4r["set4d_like_for_like_Bnone_isoN"]["like_for_like_Bnone_gains"]
    print(f"  4D B=None like-for-like isoN: K9 fixed->AR ratio={d4['K9_fixed_over_aspect_ratio']:.2e} ({d4['K9_fixed_over_aspect_log10']:.2f} orders) | K16 ratio={d4['K16_fixed_over_aspect_ratio']:.2e} ({d4['K16_fixed_over_aspect_log10']:.2f} orders)")
    e4 = s4r["set4e_unconfounded_W6_bw_sweep"]
    print(f"  4E W6 BW[0.01..0.30] range={e4['bw0p01_over_bw0p30_ratio']:.1f}x: " + ", ".join(f"{p['bw_rel']:.3g}(Phi={p['phi_spec']:.2f}):{p['eps_mean']:.2e}" for p in e4["points"]))


if __name__ == "__main__":
    main()
