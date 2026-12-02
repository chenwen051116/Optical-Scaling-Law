#!/usr/bin/env python3
"""polite_queue_worker.py

Resilient, polite GPU queue worker for open_suite/open_optical_runner.py.
- Skips any run_id whose result.json already exists with status == PASS.
- If --polite_guard is enabled (for shared machines like alex or cagatay), checks
  before every run that no foreign GPU/python training job (e.g. alexa, optllm)
  is running and free VRAM >= --min_free_gb; otherwise sleeps 60s and yields cleanly.
- Writes atomic worker_status.json.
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

WHITELIST_SUBSTRS = (
    "ucla-enrollment/monitor.py",
    "networkd-dispatcher",
    "unattended-upgrade",
    "open_suite",
    "patch_controls",
    "polite_queue_worker.py",
    "open_optical_runner.py",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def query_gpu_free_gb(gpu: int) -> tuple[float | None, float | None]:
    for nvsmi in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
        try:
            out = subprocess.check_output(
                [nvsmi, f"--id={gpu}", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return float(parts[0]) / 1024.0, float(parts[1])
        except Exception:
            continue
    return None, None


def detect_foreign_busy(gpu: int, min_free_gb: float, check_foreign_py: bool) -> str | None:
    free_gb, util = query_gpu_free_gb(gpu)
    if free_gb is not None and free_gb < min_free_gb:
        return f"low_vram({free_gb:.1f}GiB < {min_free_gb:.1f}GiB)"
    if util is not None and util > 30.0:
        return f"gpu_util_busy({util:.0f}%)"
    if check_foreign_py:
        try:
            ps = subprocess.check_output(["ps", "-eo", "user,pid,pcpu,args"], text=True, timeout=8)
            for line in ps.splitlines()[1:]:
                low = line.lower()
                if any(w in low for w in ("python", "optllm", "train", "torchrun")):
                    if any(wl in line for wl in WHITELIST_SUBSTRS):
                        continue
                    parts = line.split(None, 3)
                    if len(parts) >= 4:
                        user, _pid, pcpu, args = parts
                        if user != "root" and (float(pcpu) > 5.0 or "optllm" in low or "train" in low or "cuda" in low):
                            return f"foreign_proc({user}: {args[:60]})"
        except Exception:
            pass
    return None


def build_cli(runner_path: Path, run_cfg: dict, out_dir: Path) -> list[str]:
    cmd = [sys.executable, str(runner_path), "--out_dir", str(out_dir)]
    bool_flags = {"eval_ptq_noise", "eval_misalignment", "eval_cross_checks", "save_checkpoint"}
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
    ap.add_argument("--worker_name", type=str, default="worker")
    ap.add_argument("--polite_guard", action="store_true")
    ap.add_argument("--min_free_gb", type=float, default=16.0)
    args = ap.parse_args()

    queue_path = Path(args.queue).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    runner_path = Path(__file__).resolve().parent / "open_optical_runner.py"
    status_path = out_root / f"worker_status_{args.worker_name}.json"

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

        # Polite yield loop before starting next run
        if args.polite_guard:
            while True:
                reason = detect_foreign_busy(args.gpu, args.min_free_gb, check_foreign_py=True)
                if reason is None:
                    break
                write_status(
                    status_path,
                    {
                        "state": "YIELDING",
                        "reason": reason,
                        "worker": args.worker_name,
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
                time.sleep(60.0)

        write_status(
            status_path,
            {
                "state": "RUNNING",
                "worker": args.worker_name,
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
            print(f"[{args.worker_name}] ({idx+1}/{len(runs)}) PASS {rid} ({dt:.1f}s)", flush=True)
        else:
            failed += 1
            print(f"[{args.worker_name}] ({idx+1}/{len(runs)}) FAIL(rc={rc}) {rid} ({dt:.1f}s)", flush=True)

    write_status(
        status_path,
        {
            "state": "COMPLETED",
            "worker": args.worker_name,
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
    print(f"[{args.worker_name}] Finished: {passed}/{len(runs)} PASS, {failed} FAIL", flush=True)


if __name__ == "__main__":
    main()
