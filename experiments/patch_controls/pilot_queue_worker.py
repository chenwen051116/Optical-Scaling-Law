#!/usr/bin/env python3
"""pilot_queue_worker.py

Lightweight sequential queue runner for patch_controls/open_boundary_runner.py.
Skips any run_id that already has status == PASS in out_root/<run_id>/result.json.
Writes atomic worker_status.json after every step.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def build_cli(runner_path: Path, run_cfg: dict, out_dir: Path) -> list[str]:
    cmd = [sys.executable, str(runner_path), "--out_dir", str(out_dir)]
    bool_flags = {"eval_ptq_noise", "eval_cross_checks", "save_checkpoint"}
    for k, v in run_cfg.items():
        if k in bool_flags:
            if v:
                cmd.append(f"--{k}")
        elif v is None:
            cmd.extend([f"--{k}", "None"])
        else:
            cmd.extend([f"--{k}", str(v)])
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=str, required=True)
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    queue_path = Path(args.queue).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    runner_path = Path(__file__).resolve().parent / "open_boundary_runner.py"
    status_path = out_root / f"worker_status_gpu{args.gpu}.json"

    with open(queue_path, "r", encoding="utf-8") as f:
        runs = json.load(f)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    passed = 0
    failed = 0
    for idx, cfg in enumerate(runs):
        rid = cfg["run_id"]
        run_dir = out_root / rid
        res_file = run_dir / "result.json"
        if res_file.is_file():
            try:
                if json.loads(res_file.read_text(encoding="utf-8")).get("status") == "PASS":
                    passed += 1
                    continue
            except Exception:
                pass

        write_status(
            status_path,
            {
                "state": "RUNNING",
                "gpu": args.gpu,
                "pid": os.getpid(),
                "index": idx,
                "total": len(runs),
                "passed": passed,
                "failed": failed,
                "current_run_id": rid,
                "updated_at": now_iso(),
            },
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_cli(runner_path, cfg, run_dir)
        log_file = run_dir / "run.log"
        t0 = time.time()
        with open(log_file, "w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        dt = time.time() - t0
        if rc == 0 and res_file.is_file():
            passed += 1
            print(f"[GPU{args.gpu}] ({idx+1}/{len(runs)}) PASS {rid} ({dt:.1f}s)", flush=True)
        else:
            failed += 1
            print(f"[GPU{args.gpu}] ({idx+1}/{len(runs)}) FAIL(rc={rc}) {rid} ({dt:.1f}s)", flush=True)

    write_status(
        status_path,
        {
            "state": "COMPLETED",
            "gpu": args.gpu,
            "pid": os.getpid(),
            "index": len(runs),
            "total": len(runs),
            "passed": passed,
            "failed": failed,
            "current_run_id": None,
            "updated_at": now_iso(),
        },
    )
    print(f"[GPU{args.gpu}] Queue finished: {passed}/{len(runs)} PASS, {failed} FAIL", flush=True)


if __name__ == "__main__":
    main()
