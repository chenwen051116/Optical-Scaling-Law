#!/usr/bin/env python3
"""Shared utilities for Step-8 mechanism & deconfounding experiments."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
STEP6_DIR = OPEN_DIR / "step6_experiments"
STEP7_DIR = OPEN_DIR / "step7_experiments"
for p in (str(HERE), str(STEP7_DIR), str(STEP6_DIR), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import open_optical_runner as oor  # noqa: E402
import polite_queue_worker as pqw  # noqa: E402
from step5_common import (  # noqa: E402
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    extract_physical_thicknesses_c64,
    make_wavelengths,
    probe_eta_fov_and_coh,
    timestamp_utc,
)

RES_STEP8_DIR = OPEN_DIR / "results_step8"


def polite_wait(gpu: int, min_free_gb: float, verbose: bool = True) -> None:
    """Wait politely if a foreign GPU or Python training job is active."""
    extra = (
        "step5_",
        "step5_experiments",
        "step6_",
        "step6_experiments",
        "step7_",
        "step7_experiments",
        "step8_",
        "step8_experiments",
    )
    pqw.WHITELIST_SUBSTRS = tuple(dict.fromkeys(tuple(pqw.WHITELIST_SUBSTRS) + extra))
    waited = False
    while True:
        reason = pqw.detect_foreign_busy(gpu, min_free_gb, check_foreign_py=True)
        if reason is None:
            if waited and verbose:
                print(f"[POLITE] GPU {gpu} clear; resuming.", flush=True)
            return
        if verbose:
            print(f"[POLITE] GPU {gpu} yielding ({reason}); sleeping 30s...", flush=True)
        waited = True
        time.sleep(30)


def ensure_step8_dir() -> Path:
    RES_STEP8_DIR.mkdir(parents=True, exist_ok=True)
    return RES_STEP8_DIR
