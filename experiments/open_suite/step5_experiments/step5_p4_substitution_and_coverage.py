#!/usr/bin/env python3
"""Priority 4: Fixed-workload neuron-bit substitution (4A) & pre-specified multi-seed coverage (4B)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
for _p in (str(HERE), str(OPEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metric_reader import read_per_entry_metrics  # noqa: E402
from step5_common import atomic_write_json, polite_wait, timestamp_utc  # noqa: E402


def score_p4b_case(cfg: dict, res: dict, pred: dict) -> dict:
    """Pure side-effect-free P4B case scorer backed by shared metric_reader."""
    pm = read_per_entry_metrics(res)
    eps_obs = float(pm["eps_dist_mean"])
    eps_pred = float(pred["eps_pred"])
    lo = float(pred["tol_band_lo"])
    hi = float(pred["tol_band_hi"])
    log_res = math.log10(eps_obs / eps_pred)
    return {
        "run_id": cfg["run_id"],
        "config": cfg,
        "score_rule": pm["score_rule"],
        "eps_pred": eps_pred,
        "eps_obs": eps_obs,
        "tol_band_lo": lo,
        "tol_band_hi": hi,
        "in_band": bool(lo <= eps_obs <= hi),
        "log10_residual_dex": log_res,
        "obs_over_pred": eps_obs / eps_pred,
        "eta_mean": res["metrics"]["eta_mean"],
        "total_sec": res["timing"]["total_sec"],
    }


def run_runner(cfg: dict, min_free_gb: float = 24.0) -> dict:
    polite_wait(0, min_free_gb)
    runner_py = OPEN_DIR / "open_optical_runner.py"
    with tempfile.TemporaryDirectory(prefix=f"s5p4_{cfg['run_id']}_", dir="/tmp") as tmpdir:
        cmd = [
            sys.executable,
            str(runner_py),
            "--run_id", cfg["run_id"],
            "--out_dir", tmpdir,
            "--K", str(cfg["K"]),
            "--M_layer", str(cfg["M_layer"]),
            "--Ni_side", str(cfg.get("Ni_side", 5)),
            "--No_side", str(cfg.get("No_side", 5)),
            "--W", str(cfg["W"]),
            "--B", str(cfg["B"]) if cfg.get("B") is not None else "None",
            "--seed", str(cfg["seed"]),
            "--target_seed", str(cfg["target_seed"]),
            "--chunk_size", str(cfg.get("chunk_size", 16)),
            "--epochs", "50",
        ]
        if cfg.get("input_dim") is not None:
            cmd.extend(["--input_dim", str(cfg["input_dim"])])
        subprocess.run(cmd, check=True)
        return json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))


def main() -> None:
    manifest_path = OPEN_DIR / "analysis" / "MANIFEST_STEP5_V2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    no_sha = {k: v for k, v in manifest.items() if k != "sha256"}
    got_sha = hashlib.sha256(json.dumps(no_sha, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    assert got_sha == manifest["sha256"], f"MANIFEST_STEP5_V2 SHA-256 mismatch: {got_sha} != {manifest['sha256']}"

    out_json = OPEN_DIR / "results_step5" / "p4_substitution_and_coverage.json"
    output = {
        "status": "RUNNING",
        "manifest_sha256": got_sha,
        "generated_at_utc": timestamp_utc(),
        "part_4a_substitution": [],
        "part_4b_coverage": [],
        "summary": {},
    }

    # Part 4A: Fixed workload W=8 (5x5, K=8), seeds {101, 102, 103}, +56.25% neurons per -1 bit
    pairs_4a = [(48, 8), (60, 7), (48, 7), (60, 6)]
    for s in (101, 102, 103):
        for M_layer, B in pairs_4a:
            rid = f"s5_p4a_M{M_layer}_W8_B{B}_s{s}"
            cfg = {
                "run_id": rid,
                "K": 8,
                "M_layer": M_layer,
                "W": 8,
                "B": B,
                "seed": s,
                "target_seed": s,
                "chunk_size": 16,
            }
            res = run_runner(cfg, min_free_gb=24.0)
            rec = {
                "run_id": rid,
                "seed": s,
                "M_layer": M_layer,
                "K": 8,
                "W": 8,
                "B": B,
                "N_params": res["derived"]["N_params"],
                "N_over_D": res["derived"]["N_over_D_full"],
                "eps_c128_mean": res["metrics"]["eps_c128_mean"],
                "eta_mean": res["metrics"]["eta_mean"],
                "total_sec": res["timing"]["total_sec"],
            }
            output["part_4a_substitution"].append(rec)
            atomic_write_json(out_json, output)
            print(f"[P4A] {rid}: MSE={rec['eps_c128_mean']:.3e} (N/D={rec['N_over_D']:.3f})", flush=True)

    # Part 4B: 9 pre-specified held-out cases
    for case in manifest["cases"]:
        cfg = case["config"]
        pred = case["prediction"]
        res = run_runner(cfg, min_free_gb=24.0)
        rec = score_p4b_case(cfg, res, pred)
        output["part_4b_coverage"].append(rec)
        atomic_write_json(out_json, output)
        print(
            f"[P4B] {cfg['run_id']}: pred={rec['eps_pred']:.3e} obs={rec['eps_obs']:.3e} "
            f"ratio={rec['obs_over_pred']:.3f}x in_band={rec['in_band']}",
            flush=True,
        )

    resids = [r["log10_residual_dex"] for r in output["part_4b_coverage"]]
    in_cnt = sum(1 for r in output["part_4b_coverage"] if r["in_band"])
    output["summary"] = {
        "p4b_in_band_count": in_cnt,
        "p4b_total": len(output["part_4b_coverage"]),
        "p4b_rms_dex": math.sqrt(sum(v * v for v in resids) / len(resids)),
        "p4b_mean_bias_dex": sum(resids) / len(resids),
    }
    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P4] PASS | 4B in_band={in_cnt}/9, RMS={output['summary']['p4b_rms_dex']:.4f} dex", flush=True)


if __name__ == "__main__":
    main()
