#!/usr/bin/env python3
"""run_jacobian_trained_and_seeds.py

Set 4H control: Computes exact real-imag 5x5 FOV Jacobian SVDs (torch.func.jacrev,
Frobenius-per-wavelength normalized, float32 linalg.svdvals) for:
  1. Seed-1 random initialization across W in {4, 6, 8, 12} (Broadband 0.175 & Narrowband 0.0227) -> 8 spectra.
  2. Trained continuous-phase (B=None, E=50) optima across W in {6, 8, 12} (Broadband & Narrowband) -> 6 spectra.
     Each trained run uses a temporary checkpoint in /tmp that is immediately deleted after SVD extraction.

No .pt files persist anywhere. Outputs atomically to results_step4/jacobian_5x5_trained_and_seed1.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from run_jacobian_5x5 import compute_exact_jacobian_svd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=str, default="results_step4/jacobian_5x5_trained_and_seed1.json")
    ap.add_argument("--M_layer", type=int, default=36)
    ap.add_argument("--K", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    script_dir = Path(__file__).resolve().parent
    runner_py = script_dir / "open_optical_runner.py"

    out = {
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "M_layer": args.M_layer,
        "K": args.K,
        "Ni_side": 5,
        "No_side": 5,
        "prop_mode": "rs_exact_2M_pad0",
        "seed1_init_runs": [],
        "trained_optimum_runs": [],
        "provenance": {"hostname": socket.gethostname()},
    }

    # 1. Seed-1 random initialization (8 runs)
    print("=== Set 4H Part 1: Seed-1 Random-Init 5x5 Jacobian SVDs ===", flush=True)
    for bw_label, bw in [("broadband", 0.175), ("narrowband", 0.0227)]:
        for W in [4, 6, 8, 12]:
            rec = compute_exact_jacobian_svd(args.K, args.M_layer, W, bw, seed=1)
            rec["bw_label"] = bw_label
            rec["seed"] = 1
            rec["state"] = "random_init_seed1"
            out["seed1_init_runs"].append(rec)
            print(
                f"[init s1 | {bw_label:<10}] W={W:>2} N/D={rec['N_over_D']:.2f} | "
                f"rank1e-3={rec['num_rank_1e3']} ({100.0*rec['num_rank_1e3']/rec['N_params']:.1f}%) | "
                f"eff_pr={rec['eff_rank_pr']:.1f} | cond={rec['cond_number']:.2e}",
                flush=True,
            )

    # 2. Trained-optimum 5x5 Jacobian SVDs (6 runs, temp checkpoint deleted immediately)
    print("\n=== Set 4H Part 2: Trained-Optimum (B=None, E=50) 5x5 Jacobian SVDs ===", flush=True)
    for bw_label, bw in [("broadband", 0.175), ("narrowband", 0.0227)]:
        for W in [6, 8, 12]:
            with tempfile.TemporaryDirectory(prefix=f"set4h_jac_{bw_label}_W{W}_") as td_str:
                tmp_dir = Path(td_str)
                rid = f"tmp_jac_{bw_label}_W{W}"
                cmd = [
                    sys.executable,
                    "-u",
                    str(runner_py),
                    "--run_id", rid,
                    "--out_dir", str(tmp_dir),
                    "--prop_mode", "rs_exact",
                    "--pad_factor", "2",
                    "--aperture_outside", "0.0",
                    "--K", str(args.K),
                    "--M_layer", str(args.M_layer),
                    "--W", str(W),
                    "--B", "None",
                    "--band_width", str(bw),
                    "--epochs", "50",
                    "--chunk_size", "16",
                    "--seed", "0",
                    "--target_seed", "0",
                    "--phase_init", "zero",
                    "--save_checkpoint",
                ]
                subprocess.run(cmd, check=True)
                res_json = json.loads((tmp_dir / "result.json").read_text(encoding="utf-8"))
                ckpt = tmp_dir / "last.pt"
                rec = compute_exact_jacobian_svd(args.K, args.M_layer, W, bw, seed=0, ckpt_path=str(ckpt))
            rec["bw_label"] = bw_label
            rec["seed"] = 0
            rec["state"] = "trained_optimum_E50_Bnone"
            rec["trained_eps_c128_mean"] = float(res_json["metrics"]["eps_c128_mean"])
            rec["trained_eta_mean"] = float(res_json["metrics"]["eta_mean"])
            out["trained_optimum_runs"].append(rec)
            print(
                f"[trained | {bw_label:<10}] W={W:>2} N/D={rec['N_over_D']:.2f} | "
                f"eps={rec['trained_eps_c128_mean']:.2e} | "
                f"rank1e-3={rec['num_rank_1e3']} ({100.0*rec['num_rank_1e3']/rec['N_params']:.1f}%) | "
                f"eff_pr={rec['eff_rank_pr']:.1f} | cond={rec['cond_number']:.2e}",
                flush=True,
            )

    out["total_sec"] = time.time() - t0
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    print(f"\nSaved Set 4H Jacobian SVDs -> {out_path} ({out['total_sec']:.1f}s)")


if __name__ == "__main__":
    main()
