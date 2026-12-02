#!/usr/bin/env python3
"""Additional zero-training axial mounting control on the archived M=48, W=10, K=8, seed=0 mask.

Compares three disturbance readouts using the exact P6A axial RNG sequence (seed 4000, n=20 MC draws):
1. independent_free_span: independent Gaussian per-gap shifts across all K+1=9 propagation gaps.
2. independent_carrier_removed: exact same independent gap errors with known total-path carrier phase
   exp(-2*pi*i * sum(dz) / lambda_w) removed prior to frozen-gain scoring (without refitting m0).
3. fixed_total_span: constrained zero-sum gap shifts (dz - mean(dz)) * sqrt(9/8), preserving
   marginal gap variance while holding end-to-end total span fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step8_common import (  # noqa: E402
    OPEN_DIR,
    RES_STEP8_DIR,
    STEP5_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    oor,
    timestamp_utc,
)

if str(STEP5_DIR) not in sys.path:
    sys.path.insert(0, str(STEP5_DIR))

from step5_p6_frozen_gain_and_jacobian_v2 import (  # noqa: E402
    eval_frozen_and_refit,
    mse_to_beff,
)


def bootstrap_ratio_ci(
    er_draws: list[float],
    ef_draws: list[float],
    n_boot: int = 4000,
    seed: int = 20261121,
) -> list[float]:
    """Paired 95% bootstrap CI on ratio mean(eps_frozen) / mean(eps_refit)."""
    er = np.asarray(er_draws, dtype=np.float64)
    ef = np.asarray(ef_draws, dtype=np.float64)
    n = er.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = ef[idx].mean(axis=1) / np.maximum(er[idx].mean(axis=1), 1e-30)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize_condition(
    er_draws: list[float],
    ef_draws: list[float],
    level: float,
    boot_seed: int,
) -> dict:
    """Compute mean/std MSE, frozen/refit ratio, B_eff, and 95% MC bootstrap CI."""
    er_m = float(np.mean(er_draws))
    ef_m = float(np.mean(ef_draws))
    ratio = ef_m / max(er_m, 1e-30)
    return {
        "level": float(level),
        "n_mc": len(er_draws),
        "eps_refit": er_m,
        "eps_refit_std": float(np.std(er_draws, ddof=1)) if len(er_draws) > 1 else 0.0,
        "eps_frozen": ef_m,
        "eps_frozen_std": float(np.std(ef_draws, ddof=1)) if len(ef_draws) > 1 else 0.0,
        "ratio_frozen_over_refit": float(ratio),
        "ratio_ci95_bootstrap": bootstrap_ratio_ci(er_draws, ef_draws, n_boot=4000, seed=boot_seed),
        "B_eff_refit": float(mse_to_beff(er_m)),
        "B_eff_frozen": float(mse_to_beff(ef_m)),
        "refit_draws": [float(v) for v in er_draws],
        "frozen_draws": [float(v) for v in ef_draws],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--out_path",
        type=Path,
        default=RES_STEP8_DIR / "axial_span_control.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    mask_rel = "open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz"
    mask_path = OPEN_DIR.parent / mask_rel
    npz = np.load(mask_path)

    K = int(npz["K"])
    M_layer = int(npz["M_layer"])
    W = int(npz["W"])
    B_val = int(npz["B"])
    B = None if B_val < 0 else B_val
    seed = int(npz["seed"]) if "seed" in npz else 0
    assert (K, M_layer, W, B, seed) == (8, 48, 10, None, 0), f"Unexpected mask dims {(K, M_layer, W, B, seed)}"

    Ni = No = 25
    lam_m = 5.5e-7
    net = build_network(K=K, M_layer=M_layer, W=W, B=B, device=device, phase_init="zero")
    with torch.no_grad():
        hv_saved = torch.from_numpy(npz["hv"]).to(dtype=torch.float32, device=device)
        for i, layer in enumerate(net.layers):
            layer.hv.copy_(hv_saved[i])
            hl = (layer.h_max / 2.0) * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
            h_rec = (hl + layer.h_base).cpu().numpy()
            assert np.max(np.abs(h_rec - npz["h_eff"][i])) < 1e-12, f"Layer {i} h_eff parity mismatch"
    net.eval()

    h_eff = [torch.from_numpy(npz["h_eff"][i]).to(dtype=torch.float64, device=device) for i in range(K)]
    h_eff_sha = hashlib.sha256(npz["h_eff"].astype(np.float64).tobytes()).hexdigest()
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(
        device=device, dtype=torch.complex128
    )

    A0, eta0_ch = oor.probe_matrix_c128(net, W, Ni, No, 16, device, custom_thicknesses=h_eff)
    a_t = targets_A.reshape(W, -1)
    a_0 = A0.reshape(W, -1)
    m0 = (a_t * a_0.conj()).sum(dim=-1) / (a_0.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    base_refit, base_frozen = eval_frozen_and_refit(targets_A, A0, m0)

    p6_path = OPEN_DIR / "results_step5" / "p6_frozen_gain_and_jacobian_v2.json"
    p6_doc = __import__("json").loads(p6_path.read_text(encoding="utf-8"))
    p6a = p6_doc["part_6a_frozen_vs_refit"]
    assert abs(base_refit - float(p6a["baseline_refit"])) <= max(1e-14, 1e-9 * abs(float(p6a["baseline_refit"]))), (
        f"Baseline parity failed: {base_refit} vs {p6a['baseline_refit']}"
    )

    wl_f64 = net.wavelengths.to(device=device, dtype=torch.float64)
    levels = [0.005, 0.01, 0.02, 0.05, 0.1]
    n_mc = 20
    rng_z = torch.Generator(device="cpu").manual_seed(4000)

    free_rows, carrier_rows, fixed_rows = [], [], []
    span_scale = math.sqrt(float(K + 1) / float(K))  # sqrt(9/8)

    for lvl_idx, sz in enumerate(levels):
        er_free, ef_free = [], []
        er_car, ef_car = [], []
        er_fix, ef_fix = [], []

        for _ in range(n_mc):
            dz_l = [float(torch.randn(1, generator=rng_z).item() * sz * lam_m) for _ in range(K + 1)]
            dz_arr = np.asarray(dz_l, dtype=np.float64)
            dz_sum = float(dz_arr.sum())
            dz_fixed = ((dz_arr - dz_arr.mean()) * span_scale).tolist()
            assert abs(sum(dz_fixed)) < 1e-22, f"Fixed span sum non-zero: {sum(dz_fixed)}"

            Ap_free, _ = oor.probe_matrix_c128(
                net, W, Ni, No, 16, device, custom_thicknesses=h_eff, layer_dz_list=dz_l
            )
            er, ef = eval_frozen_and_refit(targets_A, Ap_free, m0)
            er_free.append(er)
            ef_free.append(ef)

            # Remove known total-path carrier phase exp(-2*pi*i * sum(dz) / lambda_w) without refitting m0
            carrier_corr = torch.polar(
                torch.ones_like(wl_f64),
                -TWO_PI * dz_sum / wl_f64,
            )[:, None, None]
            Ap_car = Ap_free * carrier_corr
            er_c, ef_c = eval_frozen_and_refit(targets_A, Ap_car, m0)
            er_car.append(er_c)
            ef_car.append(ef_c)

            Ap_fix, _ = oor.probe_matrix_c128(
                net, W, Ni, No, 16, device, custom_thicknesses=h_eff, layer_dz_list=dz_fixed
            )
            er_f, ef_f = eval_frozen_and_refit(targets_A, Ap_fix, m0)
            er_fix.append(er_f)
            ef_fix.append(ef_f)

        base_seed = 20261121 + lvl_idx * 100
        row_free = summarize_condition(er_free, ef_free, sz, base_seed + 1)
        row_car = summarize_condition(er_car, ef_car, sz, base_seed + 2)
        row_fix = summarize_condition(er_fix, ef_fix, sz, base_seed + 3)

        # Cross-check exact parity against published Step-5 P6A independent-gap results
        p6_row = p6a["axial_sigma_lam"][lvl_idx]
        assert abs(float(p6_row["level"]) - sz) < 1e-12
        rel_er = abs(row_free["eps_refit"] - float(p6_row["eps_refit"])) / max(float(p6_row["eps_refit"]), 1e-30)
        rel_ef = abs(row_free["eps_frozen"] - float(p6_row["eps_frozen"])) / max(float(p6_row["eps_frozen"]), 1e-30)
        assert rel_er < 1e-9 and rel_ef < 1e-9, (
            f"P6A parity failed at sz={sz}: rel_er={rel_er:.3e}, rel_ef={rel_ef:.3e}"
        )
        row_free["p6a_parity_rel_diff"] = float(max(rel_er, rel_ef))

        # Verify carrier-removed sign correctness: at 0.02 lam_m, frozen carrier-removed << free-span
        if abs(sz - 0.02) < 1e-12:
            assert row_car["eps_frozen"] < 0.1 * row_free["eps_frozen"], (
                f"Carrier phase sign mismatch at sz=0.02: {row_car['eps_frozen']} vs {row_free['eps_frozen']}"
            )
            assert abs(row_car["eps_refit"] - row_free["eps_refit"]) <= 1e-15 * max(1.0, row_free["eps_refit"])

        free_rows.append(row_free)
        carrier_rows.append(row_car)
        fixed_rows.append(row_fix)

        print(
            f"[AXIAL sz={sz:5.3f}] free={row_free['ratio_frozen_over_refit']:6.2f}x "
            f"CI=[{row_free['ratio_ci95_bootstrap'][0]:.2f},{row_free['ratio_ci95_bootstrap'][1]:.2f}] "
            f"(p6a_rel={row_free['p6a_parity_rel_diff']:.2e}) | "
            f"carrier_removed={row_car['ratio_frozen_over_refit']:5.2f}x | "
            f"fixed_span={row_fix['ratio_frozen_over_refit']:5.2f}x "
            f"CI=[{row_fix['ratio_ci95_bootstrap'][0]:.2f},{row_fix['ratio_ci95_bootstrap'][1]:.2f}]",
            flush=True,
        )

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "control_type": "additional_forward_evaluation_archived_mask",
        "n_trained_runs": 0,
        "mask_source": mask_rel,
        "h_eff_sha256": h_eff_sha,
        "config": {
            "K": K,
            "M_layer": M_layer,
            "W": W,
            "B": B,
            "seed": seed,
            "lambda_m": lam_m,
            "rng_seed": 4000,
            "rng_device": "cpu",
            "n_mc": n_mc,
            "levels_sigma_z_lam": levels,
            "fixed_span_transform": "(dz - mean(dz)) * sqrt(9/8)",
            "carrier_correction": "exp(-2*pi*i * sum(dz) / lambda_w)",
        },
        "baseline": {
            "eps_refit": float(base_refit),
            "eps_frozen": float(base_frozen),
            "eta_fov_mean": float(eta0_ch.mean().item()),
            "p6a_baseline_abs_diff": float(abs(base_refit - float(p6a["baseline_refit"]))),
        },
        "independent_free_span": free_rows,
        "independent_carrier_removed": carrier_rows,
        "fixed_total_span": fixed_rows,
        "device_used": str(device),
        "total_sec": float(time.time() - t0),
    }

    atomic_write_json(args.out_path, out)
    print(f"[S8-AXIAL] PASS in {out['total_sec']:.2f}s -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
