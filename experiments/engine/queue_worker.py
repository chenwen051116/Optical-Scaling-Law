#!/usr/bin/env python3
"""queue_worker.py

Worker that executes an experiment queue JSON generated for paper_suite_20261116.
Features:
- Resume capability: skips runs where <results_dir>/<run_id>/result.json has status: 'PASS'
- VRAM protection: pauses and exits cleanly with code 2 if free VRAM is below threshold
- Atomic worker_status.json tracking (completed, skipped, failed, total, current_run_id, avg_sec, eta, pid)
- Subprocess isolation per run with stdout/stderr piped to <results_dir>/<run_id>/run.log
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Queue Worker for D2NN Experiment Suite")
    parser.add_argument("--queue", type=str, required=True, help="Path to JSON queue file")
    parser.add_argument("--results_dir", type=str, required=True, help="Base directory for experiment results")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index to use (-1 for CPU)")
    parser.add_argument("--min_free_gb", type=float, default=2.0, help="Minimum free GPU memory in GB required to start a run")
    parser.add_argument("--runner", type=str, default=None, help="Path to optical_runner.py")
    return parser.parse_args()


def write_status_atomic(status_path: Path, status_dict: dict) -> None:
    """Write worker_status.json atomically via a temporary file."""
    tmp_path = status_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(status_dict, f, indent=2)
    os.replace(tmp_path, status_path)


def check_gpu_memory(gpu_id: int, min_free_gb: float) -> tuple[bool, float, float]:
    """Check free GPU memory. Returns (is_ok, free_gb, total_gb)."""
    if gpu_id < 0 or not torch.cuda.is_available():
        return True, 0.0, 0.0
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
        free_gb = free_bytes / (1024.0**3)
        total_gb = total_bytes / (1024.0**3)
        return (free_gb >= min_free_gb), free_gb, total_gb
    except Exception as e:
        print(f"[WARN] Failed to query GPU memory info: {e}")
        return True, 0.0, 0.0


def main():
    args = parse_args()
    queue_path = Path(args.queue).resolve()
    if not queue_path.is_file():
        raise FileNotFoundError(f"Queue file not found: {queue_path}")

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    status_path = results_dir / "worker_status.json"

    runner_path = Path(args.runner).resolve() if args.runner else (Path(__file__).parent / "optical_runner.py").resolve()
    if not runner_path.is_file():
        raise FileNotFoundError(f"Runner script not found: {runner_path}")

    with open(queue_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    if not isinstance(tasks, list):
        raise ValueError("Queue file must contain a JSON list of task configurations")

    total_tasks = len(tasks)
    completed = 0
    skipped = 0
    failed = 0
    durations: list[float] = []
    last_completed = None
    pid = os.getpid()

    print(f"[{datetime.datetime.now().isoformat()}] Starting queue_worker (PID {pid}) on {queue_path.name}")
    print(f"Total tasks: {total_tasks}, Results directory: {results_dir}")

    for idx, task in enumerate(tasks):
        run_id = task.get("run_id")
        if not run_id:
            print(f"[ERROR] Task at index {idx} has no run_id. Skipping.")
            failed += 1
            continue

        run_dir = results_dir / run_id
        result_file = run_dir / "result.json"

        # Check if already completed
        if result_file.is_file():
            try:
                with open(result_file, "r", encoding="utf-8") as rf:
                    res_json = json.load(rf)
                if res_json.get("status") == "PASS":
                    skipped += 1
                    continue
            except Exception:
                pass  # Re-run if corrupted or incomplete

        # GPU VRAM safety check before launching run
        if args.gpu >= 0 and torch.cuda.is_available():
            vram_ok, free_gb, total_gb = check_gpu_memory(args.gpu, args.min_free_gb)
            attempts = 0
            while not vram_ok:
                attempts += 1
                avg_sec = sum(durations) / len(durations) if durations else 0.0
                rem_tasks = max(0, total_tasks - completed - skipped)
                eta_rem = rem_tasks * avg_sec

                status_record = {
                    "status": "PAUSED_LOW_VRAM",
                    "completed": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "total": total_tasks,
                    "current_run_id": run_id,
                    "avg_sec": avg_sec,
                    "eta_remaining_sec": eta_rem,
                    "last_completed": last_completed,
                    "pid": pid,
                    "gpu": args.gpu,
                    "free_gb": free_gb,
                    "min_free_gb": args.min_free_gb,
                    "vram_pause_attempt": attempts,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                write_status_atomic(status_path, status_record)
                print(
                    f"[{datetime.datetime.now().isoformat()}] Low VRAM on GPU {args.gpu}: "
                    f"{free_gb:.2f} GB < {args.min_free_gb} GB required. Pause attempt {attempts}/5. Waiting 120s..."
                )

                if attempts >= 5:
                    print(f"[{datetime.datetime.now().isoformat()}] VRAM remains low after 5 attempts (10 minutes). Exiting cleanly with code 2.")
                    status_record["status"] = "EXITED_LOW_VRAM"
                    write_status_atomic(status_path, status_record)
                    sys.exit(2)

                time.sleep(120)
                vram_ok, free_gb, total_gb = check_gpu_memory(args.gpu, args.min_free_gb)

        # Build command
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = run_dir / "run.log"

        cmd = [sys.executable, str(runner_path), "--run_id", run_id, "--out_dir", str(run_dir)]
        for k, v in task.items():
            if k in ("run_id", "out_dir"):
                continue
            if isinstance(v, bool):
                if v:
                    cmd.append(f"--{k}")
            elif v is not None:
                cmd.extend([f"--{k}", str(v)])

        avg_sec = sum(durations) / len(durations) if durations else 0.0
        rem_tasks = max(0, total_tasks - completed - skipped)
        eta_rem = rem_tasks * avg_sec

        status_record = {
            "status": "RUNNING",
            "completed": completed,
            "skipped": skipped,
            "failed": failed,
            "total": total_tasks,
            "current_run_id": run_id,
            "avg_sec": avg_sec,
            "eta_remaining_sec": eta_rem,
            "last_completed": last_completed,
            "pid": pid,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        write_status_atomic(status_path, status_record)

        print(f"[{idx+1}/{total_tasks}] Launching {run_id}...")
        env = os.environ.copy()
        if args.gpu >= 0:
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        t_start = time.time()
        with open(log_file, "w", encoding="utf-8", newline="\n") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        elapsed = time.time() - t_start

        # Check outcome
        run_passed = False
        if proc.returncode == 0 and result_file.is_file():
            try:
                with open(result_file, "r", encoding="utf-8") as rf:
                    res_json = json.load(rf)
                if res_json.get("status") == "PASS":
                    run_passed = True
            except Exception:
                run_passed = False

        if run_passed:
            completed += 1
            durations.append(elapsed)
            last_completed = run_id
            print(f"[{idx+1}/{total_tasks}] PASS: {run_id} ({elapsed:.1f}s)")
        else:
            failed += 1
            print(f"[{idx+1}/{total_tasks}] FAIL: {run_id} (code {proc.returncode}, {elapsed:.1f}s)")

        avg_sec = sum(durations) / len(durations) if durations else 0.0
        rem_tasks = max(0, total_tasks - completed - skipped)
        eta_rem = rem_tasks * avg_sec
        status_record = {
            "status": "RUNNING",
            "completed": completed,
            "skipped": skipped,
            "failed": failed,
            "total": total_tasks,
            "current_run_id": None,
            "avg_sec": avg_sec,
            "eta_remaining_sec": eta_rem,
            "last_completed": last_completed,
            "pid": pid,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        write_status_atomic(status_path, status_record)

    final_status = "COMPLETED" if failed == 0 else "COMPLETED_WITH_FAILURES"
    avg_sec = sum(durations) / len(durations) if durations else 0.0
    status_record = {
        "status": final_status,
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "total": total_tasks,
        "current_run_id": None,
        "avg_sec": avg_sec,
        "eta_remaining_sec": 0.0,
        "last_completed": last_completed,
        "pid": pid,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_status_atomic(status_path, status_record)
    print(f"Queue finished. completed={completed}, skipped={skipped}, failed={failed}, total={total_tasks}")


if __name__ == "__main__":
    main()
