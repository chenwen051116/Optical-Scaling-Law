#!/usr/bin/env python3
"""Step-8C: Official q=8 Subpixel Quadrature Extension on Archived M=36, K=8, q_train=2 Masks.

Supports --W 4 (released W=4 extension) and --W 8 (extended W=8 masks from Step-6).
Evaluates all 4 archived q_train=2 masks (B=None/B=8 x seeds 0/1) at q in {2, 4, 6, 8}
under complex128, recording refitted MSE, frozen m_train (calibrated at q=2) MSE,
gain-aligned operator drift q=2->6, 4->6, 6->8, and diffraction efficiency eta.
Zero training executions required (~1-5s on GPU).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
STEP6_DIR = OPEN_DIR / "step6_experiments"
for p in (str(HERE), str(STEP6_DIR), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step5_p1_grid_convergence import compute_op_diff, eval_frozen_on_grid  # noqa: E402
from step6_refinement_aware_training import eval_with_fixed_and_refit  # noqa: E402
from step8_common import (  # noqa: E402
    RES_STEP8_DIR,
    atomic_write_json,
    build_target_matrices,
    ensure_step8_dir,
    make_wavelengths,
    polite_wait,
    timestamp_utc,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, choices=[4, 8], default=4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step8_dir()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        polite_wait(args.gpu, args.min_free_gb)

    q2_dir = OPEN_DIR / "results_step6" / "archived_masks_q2"
    ref6_path = OPEN_DIR / "results_step6" / "refinement_aware_training.json"
    ref6_cases = {c["tag"]: c for c in json.loads(ref6_path.read_text(encoding="utf-8"))["runs"]} if ref6_path.is_file() else {}

    W_req = int(args.W)
    tags = [
        f"s6_M36_W{W_req}_Bnone_qtr2_s0",
        f"s6_M36_W{W_req}_B8_qtr2_s0",
        f"s6_M36_W{W_req}_Bnone_qtr2_s1",
        f"s6_M36_W{W_req}_B8_qtr2_s1",
    ]

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    Ni_side, No_side = 5, 5

    t0 = time.time()
    out_cases = []
    for tag in tags:
        npz = np.load(q2_dir / f"{tag}.npz")
        B_raw = int(npz["B"])
        B = None if B_raw < 0 else B_raw
        seed = int(npz["seed"])
        K = int(npz["K"]) if "K" in npz.files else 8
        M_layer = int(npz["M_layer"]) if "M_layer" in npz.files else 36
        W = int(npz["W"]) if "W" in npz.files else W_req
        assert W == W_req, f"{tag} expected W={W_req}, got {W}"
        ap_w = M_layer * dx
        dil, dll, dlo = 1.5 * ap_w, 0.75 * ap_w, 1.5 * ap_w
        wls_f64 = make_wavelengths(W, band_width=0.175, lambda_m=lam_m, device=device).to(torch.float64)
        h_list = [torch.from_numpy(npz["h_eff"][i]).to(dtype=torch.float64, device=device) for i in range(K)]
        targets_128 = build_target_matrices(W, Ni_side * Ni_side, No_side * No_side, target_seed=seed, target_mode="polar").to(
            device=device, dtype=torch.complex128
        )

        by_q = {}
        for q_eval in (2, 4, 6, 8):
            tq0 = time.time()
            # Evaluate channel-by-channel for q=8 so VRAM stays tiny (~1 GB)
            A_parts, fov_list, coh_list = [], [], []
            for w_idx in range(W):
                rq = eval_frozen_on_grid(
                    h_list=h_list,
                    K=K,
                    M_layer=M_layer,
                    wavelengths_f64=wls_f64[w_idx : w_idx + 1],
                    dx_phys=dx,
                    dil=dil,
                    dll=dll,
                    dlo=dlo,
                    Ni_side=5,
                    No_side=5,
                    q=q_eval,
                    device=device,
                )
                A_parts.append(rq["A_est"])
                fov_list.append(float(rq["eta_fov_mean"]))
                coh_list.append(float(rq["eta_coh_mean"]))
            by_q[q_eval] = {
                "A_est": torch.cat(A_parts, dim=0),
                "eta_fov_mean": float(np.mean(fov_list)),
                "eta_coh_mean": float(np.mean(coh_list)),
                "eval_sec": time.time() - tq0,
            }

        m_train = eval_with_fixed_and_refit(targets_128, by_q[2]["A_est"], torch.ones(W, dtype=torch.complex128, device=device))["m_opt"]
        A_ref6 = by_q[6]["A_est"]
        A_ref8 = by_q[8]["A_est"]

        q_levels = []
        for q_eval in (2, 4, 6, 8):
            scores = eval_with_fixed_and_refit(targets_128, by_q[q_eval]["A_est"], m_train)
            diff6 = compute_op_diff(A_ref6, by_q[q_eval]["A_est"])
            diff8 = compute_op_diff(A_ref8, by_q[q_eval]["A_est"])
            q_levels.append({
                "q_eval": q_eval,
                "eps_m_opt_mean": scores["eps_m_opt_mean"],
                "eps_m_train_mean": scores["eps_m_train_mean"],
                "eta_fov_mean": by_q[q_eval]["eta_fov_mean"],
                "eta_coh_mean": by_q[q_eval]["eta_coh_mean"],
                "eval_sec": by_q[q_eval]["eval_sec"],
                "rel_op_diff_per_wl_vs_q6": diff6["rel_op_diff_per_wl_gain"],
                "rel_op_diff_global_vs_q6": diff6["rel_op_diff_global_gain"],
                "rel_op_diff_per_wl_vs_q8": diff8["rel_op_diff_per_wl_gain"],
                "rel_op_diff_global_vs_q8": diff8["rel_op_diff_global_gain"],
            })

        # Verify q=6 parity against archived Step-6 JSON when present
        cur_q6 = [q for q in q_levels if q["q_eval"] == 6][0]
        q6_parity_diff = None
        if tag in ref6_cases:
            ref_q6 = [q for q in ref6_cases[tag]["q_levels"] if q["q_eval"] == 6][0]
            q6_parity_diff = abs(cur_q6["eps_m_opt_mean"] - ref_q6["eps_m_opt_mean"])
            assert q6_parity_diff < 1e-10, f"{tag} q=6 parity mismatch: {q6_parity_diff}"

        cur_q8 = [q for q in q_levels if q["q_eval"] == 8][0]
        rel_rise_q6_q8 = (cur_q8["eps_m_opt_mean"] - cur_q6["eps_m_opt_mean"]) / cur_q6["eps_m_opt_mean"]
        out_cases.append({
            "tag": tag,
            "K": K,
            "M_layer": M_layer,
            "W": W,
            "B": B,
            "q_train": 2,
            "seed": seed,
            "q6_step6_parity_abs_diff": q6_parity_diff,
            "q6_to_q8_refit_mse_rel_rise": rel_rise_q6_q8,
            "q6_to_q8_frozen_mse_rel_rise": (cur_q8["eps_m_train_mean"] - cur_q6["eps_m_train_mean"]) / cur_q6["eps_m_train_mean"],
            "q6_to_q8_op_drift_per_wl": cur_q6["rel_op_diff_per_wl_vs_q8"],
            "q_levels": q_levels,
        })
        print(
            f"[S8C] {tag}: q6={cur_q6['eps_m_opt_mean']:.6f} -> q8={cur_q8['eps_m_opt_mean']:.6f} "
            f"(+{rel_rise_q6_q8*100:.2f}%, drift={cur_q6['rel_op_diff_per_wl_vs_q8']*100:.3f}%)",
            flush=True,
        )

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "n_trained_runs": 0,
        "n_evaluated_masks": len(out_cases),
        "total_sec": time.time() - t0,
        "cases": out_cases,
    }
    out_name = "q8_quadrature_extension.json" if W_req == 4 else f"q8_quadrature_extension_w{W_req}.json"
    out_path = RES_STEP8_DIR / out_name
    atomic_write_json(out_path, out)
    print(f"[S8C] PASS -> {out_path.name} ({out['total_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
