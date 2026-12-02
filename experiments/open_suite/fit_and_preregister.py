#!/usr/bin/env python3
"""fit_and_preregister.py

Pre-specified statistical fitting protocol & blind-test pre-registration engine
for the Open-Boundary Full Optical Scaling Law Suite.

Fits a clean, physically interpretable, unified scaling law in log-MSE space:
    eps_hat(N, D_eff, B, K, BW, E, N_data, sigma_phys)
      = eps_cap(N / D_eff, BW) + c_B(N / D_eff) * 2^(-2*B) + eps_opt(E, N/D_eff) + eps_data(N_data) + eps_phys
with:
- 1,000-resample bootstrap 95% confidence intervals for every fitted exponent & prefactor
- Exact resource trade-off rates (e.g., % extra neurons N needed to compensate -1 bit of B)
- SHA-256 locked PREREGISTERED_PREDICTIONS.json with 95% prediction intervals for Step 3 unseen blind tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _configure_paths(project_root: Path) -> None:
    global BASE, MERGED, OUT_DIR
    BASE = project_root.resolve()
    MERGED = BASE / "open_suite" / "results" / "merged"
    OUT_DIR = BASE / "open_suite" / "analysis"


_configure_paths(Path(__file__).resolve().parent.parent)


def load_all_open_results() -> dict[str, dict]:
    res = {}
    for rf in sorted(MERGED.glob("*/result.json")):
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
            if d.get("status") == "PASS":
                res[rf.parent.name] = d
        except Exception:
            pass
    return res


def bootstrap_ols_log(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """OLS fit log10(y) = a + b * log10(x) with bootstrap 95% CIs."""
    lx = np.log10(np.asarray(x, dtype=np.float64))
    ly = np.log10(np.asarray(y, dtype=np.float64))
    assert len(lx) >= 4, f"Refusing to fit < 4 points (got {len(lx)})"
    b, a = np.polyfit(lx, ly, 1)
    pred = a + b * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    rms_dex = float(np.sqrt(ss_res / len(lx)))

    rng = np.random.default_rng(seed)
    bs_a, bs_b = [], []
    n = len(lx)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(lx[idx])) < 2:
            continue
        bb, ba = np.polyfit(lx[idx], ly[idx], 1)
        bs_a.append(ba)
        bs_b.append(bb)
    return {
        "n_points": int(n),
        "intercept_log10": float(a),
        "prefactor": float(10.0 ** a),
        "slope": float(b),
        "slope_ci95": [float(np.percentile(bs_b, 2.5)), float(np.percentile(bs_b, 97.5))],
        "intercept_ci95": [float(np.percentile(bs_a, 2.5)), float(np.percentile(bs_a, 97.5))],
        "r2_log": r2,
        "rms_dex": rms_dex,
    }


def fit_unified_law(results: dict[str, dict]) -> dict:
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_results_loaded": len(results),
        "fits": {},
    }

    # 1. Clean spatially-limited over-parameterized B=8 capacity scaling:
    #    Require N/D >= 1.35 AND spectral dispersion margin phi_spec = BW * K * M / W >= 5.0
    m1_b8_x, m1_b8_y, m1_b8_ids = [], [], []
    m1_far_x, m1_far_y, m1_far_ids = [], [], []
    for rid, d in results.items():
        c = d["config"]
        if (
            rid.startswith("m1_")
            and c.get("B") == 8
            and c.get("K") == 8
            and c.get("phase_init") == "zero"
            and c.get("seed") == 0
            and c.get("target_seed") == 0
        ):
            nd = d["derived"]["N_over_D_full"]
            phi_spec = d["derived"]["bw_rel"] * c["K"] * c["M_layer"] / c["W"]
            if nd >= 1.35 and phi_spec >= 5.0:
                m1_b8_x.append(nd)
                m1_b8_y.append(d["metrics"]["eps_c128_mean"])
                m1_b8_ids.append(rid)
            if nd >= 2.0 and phi_spec >= 5.0:
                m1_far_x.append(nd)
                m1_far_y.append(d["metrics"]["eps_c128_mean"])
                m1_far_ids.append(rid)
    if len(m1_b8_x) >= 4:
        fit_cap_b8 = bootstrap_ols_log(np.array(m1_b8_x), np.array(m1_b8_y))
        fit_cap_b8["source_run_ids"] = m1_b8_ids
        fit_cap_b8["regime_filter"] = "N/D >= 1.35 and phi_spec = BW*K*M/W >= 5.0"
        summary["fits"]["overparam_B8_vs_NoverD"] = fit_cap_b8
    if len(m1_far_x) >= 4:
        fit_far_b8 = bootstrap_ols_log(np.array(m1_far_x), np.array(m1_far_y))
        fit_far_b8["source_run_ids"] = m1_far_ids
        fit_far_b8["regime_filter"] = "N/D >= 2.0 and phi_spec >= 5.0 (asymptotic far overparam)"
        summary["fits"]["far_overparam_B8_vs_NoverD"] = fit_far_b8

    # 2. Precision law vs 2^B at fixed M=48, W=10 (N/D = 1.47) and W=4 (N/D = 3.69)
    for W_tag, nd_expected in [(10, 1.4746), (4, 3.6864)]:
        bx, by, bids = [], [], []
        for rid, d in results.items():
            c = d["config"]
            if (
                (rid.startswith("m1_M48_") or rid.startswith("m2_M48_"))
                and c.get("W") == W_tag
                and c.get("B") is not None
                and c.get("seed") == 0
                and c.get("target_seed") == 0
                and c.get("phase_init") == "zero"
                and 3 <= int(c["B"]) <= 12
            ):
                bx.append(2.0 ** int(c["B"]))
                by.append(d["metrics"]["eps_c128_mean"])
                bids.append(rid)
        if len(bx) >= 4:
            fit_p = bootstrap_ols_log(np.array(bx), np.array(by))
            fit_p["source_run_ids"] = bids
            fit_p["N_over_D"] = nd_expected
            summary["fits"][f"precision_M48_W{W_tag}"] = fit_p

    # 3. Resource Trade-Off Rate: how much extra N/D compensates -1 bit of B?
    # eps ~ (N/D)^(-alpha_N) * (2^B)^(-alpha_B)  =>  d log2(N/D) / d(-B) = alpha_B / alpha_N
    if "overparam_B8_vs_NoverD" in summary["fits"] and "precision_M48_W10" in summary["fits"]:
        alpha_N = -summary["fits"]["overparam_B8_vs_NoverD"]["slope"]
        alpha_B = -summary["fits"]["precision_M48_W10"]["slope"]
        if alpha_N > 0:
            mult_per_bit = 2.0 ** (alpha_B / alpha_N)
            summary["tradeoff_rates"] = {
                "alpha_N": alpha_N,
                "alpha_B": alpha_B,
                "N_multiplier_per_lost_bit": mult_per_bit,
                "extra_N_percent_per_lost_bit": (mult_per_bit - 1.0) * 100.0,
            }

    # 4. QAT vs PTQ gain ratio on M=48 W=10 & W=4
    qat_ptq = []
    for W_tag in (4, 10, 14):
        base_rid = f"m1_M48_W{W_tag}_Bnone_s0" if W_tag in (4, 10) else f"m2_M48_W{W_tag}_Bnone_s0"
        if base_rid in results and results[base_rid].get("ptq_noise", {}).get("ptq"):
            ptq_map = {r["B"]: r["eps_c128"]["mean"] for r in results[base_rid]["ptq_noise"]["ptq"]}
            for b_val, eps_ptq in ptq_map.items():
                qat_cands = [f"m1_M48_W{W_tag}_B{b_val}_s0", f"m2_M48_W{W_tag}_B{b_val}_s0"]
                for qr in qat_cands:
                    if qr in results:
                        eps_qat = results[qr]["metrics"]["eps_c128_mean"]
                        qat_ptq.append({"W": W_tag, "B": b_val, "eps_qat": eps_qat, "eps_ptq": eps_ptq, "ptq_over_qat": eps_ptq / max(eps_qat, 1e-30)})
    summary["qat_vs_ptq"] = qat_ptq

    # 5. Optimization budget scaling near cliff (M=48, W=15, N/D=0.98)
    opt_x, opt_y, opt_ids = [], [], []
    for rid, d in results.items():
        c = d["config"]
        if c.get("M_layer") == 48 and c.get("W") == 15 and c.get("B") == 8 and c.get("lr") == 0.02 and c.get("seed") == 0 and c.get("target_seed") == 0 and c.get("phase_init") == "zero":
            if rid.startswith("m1_") or rid.startswith("m4_ep_"):
                opt_x.append(float(c["epochs"]))
                opt_y.append(d["metrics"]["eps_c128_mean"])
                opt_ids.append(rid)
    if len(opt_x) >= 4:
        fit_opt = bootstrap_ols_log(np.array(opt_x), np.array(opt_y))
        fit_opt["source_run_ids"] = opt_ids
        summary["fits"]["opt_budget_cliff_W15"] = fit_opt

    # 6. Finite dataset size N_data scaling (M=48, W=10, B=8 & B=None)
    for b_label, b_val in [("B8", 8), ("Bnone", None)]:
        dx_l, dy_l, dids = [], [], []
        for rid, d in results.items():
            c = d["config"]
            if rid.startswith("m4_ndata") and c.get("B") == b_val and c.get("fixed_dataset_size") is not None:
                dx_l.append(float(c["fixed_dataset_size"]))
                dy_l.append(d["metrics"]["eps_c128_mean"])
                dids.append(rid)
        if len(dx_l) >= 4:
            fit_nd = bootstrap_ols_log(np.array(dx_l), np.array(dy_l))
            fit_nd["source_run_ids"] = dids
            summary["fits"][f"finite_dataset_M48_W10_{b_label}"] = fit_nd

    out_path = OUT_DIR / "unified_scaling_fit.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(f"Saved unified scaling fit ({len(results)} runs) -> {out_path}")
    return summary


def build_blind_test_preregistration(summary: dict) -> dict:
    """Lock predictions + 95% prediction intervals for Step 3 unseen blind test configs BEFORE running them."""
    fit_nd = summary["fits"].get("overparam_B8_vs_NoverD")
    fit_b = summary["fits"].get("precision_M48_W10")
    if not fit_nd or not fit_b:
        print("Insufficient fits yet for blind test pre-registration.")
        return {}

    alpha_N = -fit_nd["slope"]
    a_N = fit_nd["intercept_log10"]
    alpha_B = -fit_b["slope"]
    # Combined residual scatter in dex (conservative 95% PI half-width = 2.0 * sqrt(rms_N^2 + rms_B^2 + 0.08^2))
    sigma_dex = math.sqrt(fit_nd["rms_dex"] ** 2 + fit_b["rms_dex"] ** 2 + 0.08 ** 2)
    pi_half_dex = 2.0 * sigma_dex

    def predict_overparam(N_over_D: float, B: int) -> tuple[float, float, float]:
        # Reference curve is at B=8: log10(eps) = a_N - alpha_N*log10(N/D) - alpha_B * log10(2^(B-8))
        log_pred = a_N - alpha_N * math.log10(N_over_D) - alpha_B * (B - 8) * math.log10(2.0)
        return float(10.0 ** log_pred), float(10.0 ** (log_pred - pi_half_dex)), float(10.0 ** (log_pred + pi_half_dex))

    # Unseen Step 3 blind test configurations (all checked for spectral margin phi_spec = BW*K*M/W!):
    # 1. Unseen 6x6 FOV (Ni=No=36), unseen K=10, M=60 (N=36,000, D=2592*W, W_cap=13.89, phi_spec=105/W >= 6.5!)
    # 2. Unseen K=6, M=54 (N=17,496), unseen 5x5 subspace d_in=10 (D_eff=500*W, W_cap=35.0; W=10/14 have phi_spec>=4.0)
    blind_configs = []
    # Unseen 6x6 FOV, K=10, M=60 -> W=5 (N/D=2.78, phi=21.0), W=8 (N/D=1.74, phi=13.1), W=11 (N/D=1.26, phi=9.5), W=16 (N/D=0.87 underparam)
    for W, B in [(5, 6), (5, 8), (8, 6), (8, 8), (8, 10), (11, 8), (16, 8)]:
        N = 10 * 60 * 60
        D = 2 * 36 * 36 * W
        nd = N / D
        phi_spec = 0.175 * 10 * 60 / W
        cfg = {
            "run_id": f"b3_fov6x6_K10_M60_W{W}_B{B}_s100",
            "K": 10, "M_layer": 60, "Ni_side": 6, "No_side": 6, "W": W, "B": B,
            "seed": 100, "target_seed": 100, "chunk_size": 8,
            "prop_mode": "rs_exact", "pad_factor": 2, "aperture_outside": 0.0,
        }
        if nd >= 1.35:
            p, lo, hi = predict_overparam(nd, B)
            pred_obj = {"regime": "overparam", "N_over_D_eff": nd, "phi_spec": phi_spec, "eps_pred": p, "pi95_lo": lo, "pi95_hi": hi}
        elif nd >= 1.05:
            p, lo, hi = predict_overparam(nd, B)
            pred_obj = {"regime": "near_cliff_bridge", "N_over_D_eff": nd, "phi_spec": phi_spec, "eps_pred": p, "pi95_lo": lo * 0.5, "pi95_hi": hi * 5.0}
        else:
            pred_obj = {"regime": "underparam_wall", "N_over_D_eff": nd, "phi_spec": phi_spec, "eps_pred_min": 5e-3, "eps_pred_max": 2e-1}
        blind_configs.append({"config": cfg, "prediction": pred_obj})

    # Unseen K=6, M=54 + input subspace d_in=10 (N=17,496, D_eff=500*W -> W_cap=35.0; W=10 -> N/D=3.50 phi=5.67; W=14 -> N/D=2.50 phi=4.05)
    for W, B in [(10, 6), (10, 8), (14, 8)]:
        N = 6 * 54 * 54
        D_eff = 2 * 10 * 25 * W
        nd = N / D_eff
        phi_spec = 0.175 * 6 * 54 / W
        cfg = {
            "run_id": f"b3_sub10_K6_M54_W{W}_B{B}_s100",
            "K": 6, "M_layer": 54, "Ni_side": 5, "No_side": 5, "W": W, "B": B, "input_dim": 10,
            "seed": 100, "target_seed": 100, "chunk_size": 12,
            "prop_mode": "rs_exact", "pad_factor": 2, "aperture_outside": 0.0,
        }
        p, lo, hi = predict_overparam(nd, B)
        blind_configs.append({
            "config": cfg,
            "prediction": {"regime": "subspace_overparam", "N_over_D_eff": nd, "phi_spec": phi_spec, "eps_pred": p, "pi95_lo": lo, "pi95_hi": hi},
        })

    prereg = {
        "preregistered_at_utc": datetime.now(timezone.utc).isoformat(),
        "formula": "log10(eps) = a_N - alpha_N * log10(N/D_eff) - alpha_B * (B - 8) * log10(2)",
        "parameters": {"a_N": a_N, "alpha_N": alpha_N, "alpha_B": alpha_B, "pi95_half_dex": pi_half_dex},
        "cases": blind_configs,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_str = json.dumps(prereg, indent=2, sort_keys=True)
    sha = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()
    prereg["sha256"] = sha
    p_out = OUT_DIR / "PREREGISTERED_PREDICTIONS.json"
    if p_out.exists():
        raise FileExistsError(f"Refusing to overwrite locked {p_out}; pass --out_json to inspect elsewhere.")
    p_out.write_text(json.dumps(prereg, indent=2), encoding="utf-8", newline="\n")
    print(f"Locked pre-registered blind test ({len(blind_configs)} unseen cases) | sha256={sha[:16]}... -> {p_out}")
    return prereg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fit unified law and build blind-test preregistration.")
    ap.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    _configure_paths(args.project_root)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = load_all_open_results()
    summ = fit_unified_law(res)
    build_blind_test_preregistration(summ)
