#!/usr/bin/env python3
"""Same-GPU N_data=28 matched-complex128, unclamped (eps=1e-30) gain-sharing control (6 runs).

Runs all 3 seeds x both modes {per_sample_gain_c128, shared_output_gain_only_c128} at N_data=28
sequentially on a single GPU device so hardware assignment is completely invariant across arms.
"""

from __future__ import annotations

import argparse
import socket
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step8_common import (  # noqa: E402
    RES_STEP8_DIR,
    STEP7_DIR,
    atomic_write_json,
    polite_wait as step8_polite_wait,
    timestamp_utc,
)

if str(STEP7_DIR) not in sys.path:
    sys.path.insert(0, str(STEP7_DIR))

import polite_queue_worker as pqw  # noqa: E402
import step7_p3_matched_arithmetic as s7p3  # noqa: E402

pqw.WHITELIST_SUBSTRS = tuple(
    dict.fromkeys(tuple(pqw.WHITELIST_SUBSTRS) + ("step8_", "step8_experiments", "step8_p3_same_gpu_control"))
)
s7p3.polite_wait = step8_polite_wait
run_one = s7p3.run_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=16.0)
    ap.add_argument(
        "--out_path",
        type=Path,
        default=RES_STEP8_DIR / "p3_same_gpu_n28.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for step8_p3_same_gpu_control.py")
    device = torch.device(f"cuda:{args.gpu}")
    device_name = torch.cuda.get_device_name(device)
    hostname = socket.gethostname()

    modes = ("per_sample_gain_c128", "shared_output_gain_only_c128")
    seeds = (0, 1, 2)
    N_data = 28

    runs = []
    for seed in seeds:
        for mode in modes:
            rec = run_one(mode, seed, N_data, device, args.min_free_gb, args.gpu)
            rec["hostname"] = hostname
            rec["device_name"] = device_name
            runs.append(rec)
            print(
                f"[S8-P3-SAMEGPU] {mode:28s} s={seed} N={N_data} -> "
                f"MSE={rec['eps_c128_mean']:.6e} clamp1e30={rec['clamp_telemetry']['den_clamped_1e30_frac']:.3g} "
                f"({rec['total_sec']:.1f}s) on {device_name}",
                flush=True,
            )

    by_mode_seed = {(r["mode"], int(r["seed"])): r for r in runs}
    seed_ratios = {}
    for seed in seeds:
        ps = float(by_mode_seed[("per_sample_gain_c128", seed)]["eps_c128_mean"])
        sh = float(by_mode_seed[("shared_output_gain_only_c128", seed)]["eps_c128_mean"])
        seed_ratios[str(seed)] = ps / max(sh, 1e-30)

    ps_vals = [float(by_mode_seed[("per_sample_gain_c128", s)]["eps_c128_mean"]) for s in seeds]
    sh_vals = [float(by_mode_seed[("shared_output_gain_only_c128", s)]["eps_c128_mean"]) for s in seeds]

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "n_runs": len(runs),
        "N_data": N_data,
        "hostname": hostname,
        "device_name": device_name,
        "gpu_index": int(args.gpu),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "summary": {
            "per_sample_median": float(statistics.median(ps_vals)),
            "shared_median": float(statistics.median(sh_vals)),
            "ratio_of_medians": float(statistics.median(ps_vals) / max(statistics.median(sh_vals), 1e-30)),
            "per_sample_mean": float(statistics.mean(ps_vals)),
            "shared_mean": float(statistics.mean(sh_vals)),
            "ratio_of_means": float(statistics.mean(ps_vals) / max(statistics.mean(sh_vals), 1e-30)),
            "paired_seed_ratios": seed_ratios,
            "all_zero_clamps": all(
                int(r["clamp_telemetry"]["den_clamped_1e30_frac"] > 0) == 0
                and int(r["clamp_telemetry"]["tgt_clamped_1e30_frac"] > 0) == 0
                for r in runs
            ),
        },
        "runs": runs,
        "total_sec": time.time() - t0,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_path, out)
    print(
        f"Wrote {args.out_path}: median_ratio={out['summary']['ratio_of_medians']:.2f}x, "
        f"mean_ratio={out['summary']['ratio_of_means']:.2f}x, seeds={seed_ratios}"
    )


if __name__ == "__main__":
    main()
