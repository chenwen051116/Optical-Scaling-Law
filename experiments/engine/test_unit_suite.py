#!/usr/bin/env python3
"""test_unit_suite.py

Runs unit test suite covering optical_runner.py configurations:
1. target_mode='polar', B=None, eval_ptq_noise=True
2. target_mode='gaussian', B=4
3. target_mode='lowrank' (target_rank=5), B=None
4. target_mode='smooth_spectral', B=8
5. input_dim=10 (subspace restriction d_in < Ni), B=None
6. queue_worker dry-run with a minimal 2-task queue

Validates:
- Return code 0 (zero crashes)
- result.json status == 'PASS'
- All metrics (eps_c128_mean, rel_eps_c128_mean, val_mse_c128_mean, eta_mean) finite and strictly positive
- Subspace metrics present when input_dim < Ni
- ptq_noise present when requested
- Atomic JSON schema validity
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path


def run_test(name: str, extra_args: list[str], test_dir: Path) -> dict:
    run_dir = test_dir / name
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "optical_runner.py"),
        "--run_id",
        name,
        "--out_dir",
        str(run_dir),
        "--M_layer",
        "16",
        "--K",
        "2",
        "--W",
        "4",
        "--epochs",
        "2",
        "--train_samples",
        "128",
        "--eval_samples",
        "32",
    ] + extra_args

    print(f"--> Running test: {name} ...")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"FAILED {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        raise RuntimeError(f"Test {name} failed with code {proc.returncode}")

    res_file = run_dir / "result.json"
    assert res_file.is_file(), f"result.json not found for {name}"
    with open(res_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Verification of schema and finite values
    assert data.get("status") == "PASS", f"{name} status not PASS"
    metrics = data["metrics"]
    for k in ["eps_c128_mean", "rel_eps_c128_mean", "eps_c64_mean", "val_mse_c128_mean", "eta_mean"]:
        val = metrics[k]
        assert math.isfinite(val), f"{k} is not finite: {val}"
        assert val > 0.0, f"{k} must be positive, got {val}"

    # Check per_channel
    pc = data["per_channel"]
    assert len(pc["wavelengths"]) == 4
    for k in ["eps_c128", "rel_eps_c128", "eps_c64", "val_mse_c128", "eta"]:
        for item in pc[k]:
            assert math.isfinite(item) and item > 0.0

    print(f"    PASS: {name} | eps_c128: {metrics['eps_c128_mean']:.5e} | rel_eps: {metrics['rel_eps_c128_mean']:.5f} | eta: {metrics['eta_mean']:.4f}")
    return data


def test_queue_worker(test_dir: Path):
    print("--> Testing queue_worker.py ...")
    queue_tasks = [
        {
            "run_id": "qw_task_1",
            "M_layer": 16,
            "K": 2,
            "W": 4,
            "epochs": 2,
            "train_samples": 128,
            "eval_samples": 32,
            "target_mode": "polar",
        },
        {
            "run_id": "qw_task_2",
            "M_layer": 16,
            "K": 2,
            "W": 4,
            "epochs": 2,
            "train_samples": 128,
            "eval_samples": 32,
            "target_mode": "gaussian",
            "B": 4,
        },
    ]
    q_file = test_dir / "test_mini_queue.json"
    with open(q_file, "w", encoding="utf-8") as f:
        json.dump(queue_tasks, f, indent=2)

    qw_results_dir = test_dir / "qw_results"
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "queue_worker.py"),
        "--queue",
        str(q_file),
        "--results_dir",
        str(qw_results_dir),
        "--gpu",
        "-1",  # Test on CPU
        "--min_free_gb",
        "0.1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"FAILED queue_worker:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        raise RuntimeError(f"queue_worker failed with code {proc.returncode}")

    status_file = qw_results_dir / "worker_status.json"
    assert status_file.is_file(), "worker_status.json not found"
    with open(status_file, "r", encoding="utf-8") as f:
        st = json.load(f)
    assert st.get("status") == "COMPLETED"
    assert st.get("completed") == 2
    assert st.get("failed") == 0
    print(f"    PASS: queue_worker completed {st['completed']}/{st['total']} tasks successfully.")


def main():
    test_dir = Path(__file__).parent / "test_out" / "suite"
    test_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================")
    print("STARTING COMPREHENSIVE CPU/GPU UNIT TEST SUITE")
    print("==================================================")

    # 1. polar, B=None, eval_ptq_noise=True
    d1 = run_test(
        "test_polar_bNone_ptq",
        ["--target_mode", "polar", "--eval_ptq_noise", "--save_checkpoint"],
        test_dir,
    )
    assert "ptq_noise" in d1
    assert len(d1["ptq_noise"]["ptq"]) == 10
    assert len(d1["ptq_noise"]["noise"]) == 7

    # 2. gaussian, B=4
    d2 = run_test(
        "test_gaussian_B4",
        ["--target_mode", "gaussian", "--B", "4"],
        test_dir,
    )
    assert d2["config"]["B"] == 4

    # 3. lowrank (target_rank=5), B=None
    d3 = run_test(
        "test_lowrank_r5",
        ["--target_mode", "lowrank", "--target_rank", "5"],
        test_dir,
    )
    assert d3["config"]["target_mode"] == "lowrank"

    # 4. smooth_spectral, B=8
    d4 = run_test(
        "test_smooth_spectral_B8",
        ["--target_mode", "smooth_spectral", "--B", "8", "--band_width", "0.0227"],
        test_dir,
    )
    assert d4["config"]["target_mode"] == "smooth_spectral"

    # 5. input_dim=10 (subspace restriction d_in < Ni = 25)
    d5 = run_test(
        "test_subspace_d10",
        ["--input_dim", "10", "--target_mode", "polar"],
        test_dir,
    )
    assert "eps_subspace_c128_mean" in d5["metrics"]
    assert "rel_eps_subspace_c128_mean" in d5["metrics"]
    assert math.isfinite(d5["metrics"]["eps_subspace_c128_mean"])
    assert math.isfinite(d5["metrics"]["rel_eps_subspace_c128_mean"])

    # 6. queue_worker end-to-end
    test_queue_worker(test_dir)

    print("==================================================")
    print("ALL 6 UNIT TESTS PASSED WITH 100% SUCCESS!")
    print("==================================================")


if __name__ == "__main__":
    main()
