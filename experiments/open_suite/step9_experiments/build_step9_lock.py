#!/usr/bin/env python3
"""Create the immutable O_EXCL pre-registration lock for Step-9 prospective experiments."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

OPEN_DIR = Path(__file__).resolve().parent.parent
RES_STEP9_DIR = OPEN_DIR / "results_step9"
LOCK_PATH = RES_STEP9_DIR / "step9_prospective_scaling_lock.json"
FMS_PATH = OPEN_DIR / "analysis" / "FINAL_MASTER_STATS.json"

SEEDS = (601, 602, 603, 604)


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def _build_cases_and_preds(fms: dict) -> tuple[list[dict], dict]:
    p6_locked = fms["pillar6_preregistered_blind_test"]["locked_parameters"]
    cf_diag = fms["step8_remediation"]["self_review_9fe5807c_diagnostics"]["cross_field_scaling_diagnostics"]
    m5 = cf_diag["spatial_5model_comparison"]

    pts10 = [
        p for p in fms["pillar1_physics_and_multiscale"]["multiscale_B8_points"]
        if float(p["N_over_D"]) >= 1.35 and float(p["phi_spec"]) >= 5.0
    ]
    xs10 = [float(p["N_over_D"]) for p in pts10]
    x_gm = math.exp(sum(math.log(v) for v in xs10) / float(len(xs10)))

    a_N = float(p6_locked["a_N"])
    alpha_N = float(p6_locked["alpha_N"])
    alpha_B = float(p6_locked["alpha_B"])
    tol_half_dex = float(p6_locked["pi95_half_dex"])

    lq_params = [float(v) for v in m5["log_quadratic"]["params"]]
    ppf_params = m5["power_plus_floor"]["params"]
    ppf_floor = float(ppf_params["floor"])
    ppf_coef = float(ppf_params["coef_z0"])
    ppf_slope = float(ppf_params["slope_z"])

    def pred_3models(x: float, B: int) -> dict[str, float]:
        z = math.log10(x / x_gm)
        bit_shift = -alpha_B * math.log10(2.0) * float(B - 8)
        log10_ppl = a_N - alpha_N * math.log10(x) + bit_shift
        log10_lq = lq_params[0] + lq_params[1] * z + lq_params[2] * (z ** 2) + bit_shift
        ppf_8 = max(10.0 ** (ppf_coef + ppf_slope * z) + ppf_floor, 1e-300)
        log10_ppf = math.log10(ppf_8) + bit_shift
        return {
            "pure_power_law": float(10.0 ** log10_ppl),
            "log_quadratic": float(10.0 ** log10_lq),
            "power_plus_floor": float(10.0 ** log10_ppf),
        }

    cases: list[dict] = []

    def add_case(
        *,
        group: str,
        shard: str,
        run_id: str,
        K: int,
        M_layer: int,
        W: int,
        B: int,
        Ni_side: int,
        No_side: int,
        band_width: float,
        seed: int,
        archive_mask: bool = False,
    ) -> None:
        Ni = Ni_side * Ni_side
        No = No_side * No_side
        N_params = K * M_layer * M_layer
        D_full = 2 * W * Ni * No
        x = N_params / float(D_full)
        phi_raw = band_width * float(K) * float(M_layer) / float(W)
        preds = pred_3models(x, B)
        cases.append(
            {
                "case_key": run_id,
                "group": group,
                "shard": shard,
                "run_id": run_id,
                "K": int(K),
                "M_layer": int(M_layer),
                "W": int(W),
                "B": int(B),
                "Ni_side": int(Ni_side),
                "No_side": int(No_side),
                "epochs": 50,
                "batch_size": 64,
                "train_samples": 30000,
                "lr": 0.02,
                "weight_decay": 1e-4,
                "prop_mode": "rs_exact",
                "pad_factor": 2,
                "aperture_outside": 0.0,
                "phase_init": "zero",
                "target_mode": "polar",
                "loss_precision": "complex64",
                "loss_eps": 1e-10,
                "band_width": float(band_width),
                "phi_spec_raw": float(phi_raw),
                "N_params": int(N_params),
                "D_full": int(D_full),
                "N_over_D_full": float(x),
                "seed": int(seed),
                "target_seed": int(seed),
                "archive_mask": bool(archive_mask),
                "pred_pure_power_law": preds["pure_power_law"],
                "pred_log_quadratic": preds["log_quadratic"],
                "pred_power_plus_floor": preds["power_plus_floor"],
                "tol_band_pure_power_law": [
                    preds["pure_power_law"] * (10.0 ** (-tol_half_dex)),
                    preds["pure_power_law"] * (10.0 ** (+tol_half_dex)),
                ],
            }
        )

    # Group 9A (12 runs): M in {48, 72, 96}, K=8, W=4, B=8, BW=0.175, 5x5 FOV, seeds 601-604
    for M in (48, 72, 96):
        shard = "rtx5090_shard" if M == 96 else "rtx4090_shard"
        for s in SEEDS:
            add_case(
                group="9A_high_x_extrapolation",
                shard=shard,
                run_id=f"s9a_M{M}_W4_B8_s{s}",
                K=8,
                M_layer=M,
                W=4,
                B=8,
                Ni_side=5,
                No_side=5,
                band_width=0.175,
                seed=s,
                archive_mask=(M == 96 and s == 601),
            )

    # Group 9B (+8 runs): fixed Phi_raw=16.8 at M in {72, 96}, K=8, W=4, B=8, 5x5 FOV, seeds 601-604
    # (M=48 BW=0.175 is shared from 9A as the common Phi_raw=16.8 anchor)
    for M, bw in ((72, 16.8 * 4.0 / (8.0 * 72.0)), (96, 16.8 * 4.0 / (8.0 * 96.0))):
        shard = "rtx5090_shard" if M == 96 else "rtx4090_shard"
        for s in SEEDS:
            add_case(
                group="9B_fixed_phi_16p8",
                shard=shard,
                run_id=f"s9b_M{M}_W4_B8_phi16p8_s{s}",
                K=8,
                M_layer=M,
                W=4,
                B=8,
                Ni_side=5,
                No_side=5,
                band_width=bw,
                seed=s,
            )

    # Group 9C (+24 runs): 2x3x4 capacity x bit factorial at fixed Phi_raw=8.4, K=8, W=8, 5x5 FOV, seeds 601-604
    # Balanced split: all 12 M=48 + 3 M=60 (B=6,7,8 s604) on rtx4090_shard; 9 M=60 (s601-603) on rtx5090_shard
    for M, bw in ((48, 0.175), (60, 0.140)):
        for B in (6, 7, 8):
            for s in SEEDS:
                shard = "rtx5090_shard" if (M == 60 and s in (601, 602, 603)) else "rtx4090_shard"
                add_case(
                    group="9C_capacity_bit_separability_phi8p4",
                    shard=shard,
                    run_id=f"s9c_M{M}_W8_B{B}_phi8p4_s{s}",
                    K=8,
                    M_layer=M,
                    W=8,
                    B=B,
                    Ni_side=5,
                    No_side=5,
                    band_width=bw,
                    seed=s,
                )

    # Group 9D (+8 runs): matched 5x5 vs 6x6 FOV at identical x=2.0, Phi_raw=8.75, K=8, W=8, B=8, seeds 601-604
    for fov_side, M, bw in ((5, 50, 0.175), (6, 72, 8.75 * 8.0 / (8.0 * 72.0))):
        for s in SEEDS:
            add_case(
                group="9D_matched_fov5_vs_fov6",
                shard="rtx5090_shard",
                run_id=f"s9d_fov{fov_side}_M{M}_W8_B8_s{s}",
                K=8,
                M_layer=M,
                W=8,
                B=B,
                Ni_side=fov_side,
                No_side=fov_side,
                band_width=bw,
                seed=s,
                archive_mask=(fov_side == 6 and s == 601),
            )

    assert len(cases) == 52, f"Expected 52 cases, got {len(cases)}"

    summary_preds = {
        "9A_M48_W4_B8": pred_3models((8 * 48 * 48) / (2 * 4 * 625), 8),
        "9A_M72_W4_B8": pred_3models((8 * 72 * 72) / (2 * 4 * 625), 8),
        "9A_M96_W4_B8": pred_3models((8 * 96 * 96) / (2 * 4 * 625), 8),
        "9C_M48_W8_B6_7_8": {str(b): pred_3models((8 * 48 * 48) / (2 * 8 * 625), b) for b in (6, 7, 8)},
        "9C_M60_W8_B6_7_8": {str(b): pred_3models((8 * 60 * 60) / (2 * 8 * 625), b) for b in (6, 7, 8)},
        "9D_matched_x2_B8": pred_3models(2.0, 8),
    }
    meta = {
        "a_N": a_N,
        "alpha_N": alpha_N,
        "alpha_B": alpha_B,
        "pi95_half_dex": tol_half_dex,
        "x_geom_mean_10": x_gm,
        "log_quadratic_params": lq_params,
        "power_plus_floor_params": {
            "floor": ppf_floor,
            "coef_z0": ppf_coef,
            "slope_z": ppf_slope,
        },
        "summary_predictions": summary_preds,
    }
    return cases, meta


def create_lock() -> Path:
    RES_STEP9_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")
    fms = json.loads(FMS_PATH.read_text(encoding="utf-8"))
    cases, meta = _build_cases_and_preds(fms)
    n5090 = sum(1 for c in cases if c["shard"] == "rtx5090_shard")
    n4090 = sum(1 for c in cases if c["shard"] == "rtx4090_shard")
    payload = {
        "schema_version": "step9_prospective_scaling_lock_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_cases": len(cases),
        "shard_counts": {"rtx5090_shard": n5090, "rtx4090_shard": n4090},
        "seeds": list(SEEDS),
        "frozen_model_parameters": meta,
        "predeclared_decision_rules": {
            "9A_model_discrimination": (
                "Evaluate pure_power_law vs log_quadratic vs power_plus_floor on M={72,96} via paired-seed log10 RMS "
                "and M=96 paired log10 error difference; declare separation when |Delta log10 MSE| > 0.15 dex and 4/4 paired seeds agree in sign, "
                "otherwise declare empirical indistinguishability within seed noise."
            ),
            "9B_collinearity_check": (
                "Compare fixed Phi_raw=16.8 high-x slope alpha_N(9B) across M={48,72,96} against rising-Phi slope alpha_N(9A) "
                "and paired 9B/9A MSE ratios at M=72 and M=96."
            ),
            "9C_separability_check": (
                "At fixed Phi_raw=8.4 across M={48,60} x B={6,7,8}, test interaction range |max_B log10(MSE_60/MSE_48) - min_B log10(MSE_60/MSE_48)| "
                "and compare empirical alpha_B at M=48 and M=60 against locked 1.8289."
            ),
            "9D_fov_offset_check": (
                "At strictly matched x=2.0, Phi_raw=8.75, K=8, W=8, B=8, compare 6x6 (M=72) vs 5x5 (M=50) paired-seed MSE ratio "
                "against the historical 0.7515x 6x6 held-out ratio."
            ),
        },
        "cases": cases,
    }
    payload["lock_sha256"] = _canon_hash(payload)
    raw = json.dumps(payload, indent=2) + "\n"
    fd = os.open(str(LOCK_PATH), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw.encode("utf-8"))
    finally:
        os.close(fd)
    return LOCK_PATH


def main() -> None:
    p = create_lock()
    doc = json.loads(p.read_text(encoding="utf-8"))
    print(f"[STEP9 LOCK] Created {p} | n_cases={doc['n_cases']} | shards={doc['shard_counts']} | lock_sha256={doc['lock_sha256']}")


if __name__ == "__main__":
    main()
