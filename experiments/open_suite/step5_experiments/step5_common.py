#!/usr/bin/env python3
"""Shared utilities for Step-5 remediation experiments."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_OPEN = Path(__file__).resolve().parent.parent
if str(ROOT_OPEN) not in sys.path:
    sys.path.insert(0, str(ROOT_OPEN))

import open_optical_runner as oor  # noqa: E402
import polite_queue_worker as pqw  # noqa: E402

TWO_PI = oor.TWO_PI


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def polite_wait(gpu: int, min_free_gb: float, verbose: bool = True) -> None:
    """Wait politely if a foreign GPU or Python training job is active."""
    pqw.WHITELIST_SUBSTRS = tuple(pqw.WHITELIST_SUBSTRS) + (
        "step5_",
        "step5_experiments",
    )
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


def make_wavelengths(W: int, band_width: float = 0.175, lambda_m: float = 5.5e-7, device: torch.device | str = "cpu") -> torch.Tensor:
    lam_min = (1.0 - band_width / 2.0) * lambda_m
    lam_max = (1.0 + band_width / 2.0) * lambda_m
    return torch.linspace(lam_min, lam_max, W, dtype=torch.float32, device=device)


def build_target_matrices(
    W: int,
    Ni: int,
    No: int,
    target_seed: int,
    target_mode: str = "polar",
) -> torch.Tensor:
    mats = []
    for w in range(W):
        rng = torch.Generator(device="cpu").manual_seed(1_000_000 + target_seed * 10_000 + w)
        if target_mode == "polar":
            m = torch.polar(torch.rand(No, Ni, generator=rng), torch.rand(No, Ni, generator=rng) * TWO_PI)
        elif target_mode == "gaussian":
            m = (torch.randn(No, Ni, generator=rng) + 1j * torch.randn(No, Ni, generator=rng)) / math.sqrt(6.0)
        else:
            raise ValueError(f"Unsupported target_mode={target_mode}")
        mats.append(m)
    return torch.stack(mats, dim=0)


def build_network(
    *,
    K: int,
    M_layer: int,
    W: int,
    B: int | None,
    device: torch.device,
    Ni_side: int = 5,
    No_side: int = 5,
    band_width: float = 0.175,
    lambda_m: float = 5.5e-7,
    phase_init: str = "zero",
    dil_lam: float | None = None,
    dlo_lam: float | None = None,
    dll_lam: float | None = None,
    dil_factor: float = 1.5,
    dlo_factor: float = 1.5,
    dll_factor: float = 0.75,
    prop_mode: str = "rs_exact",
    pad_factor: int = 2,
    aperture_outside: float = 0.0,
) -> oor.OpenBoundaryDiffractiveNetwork:
    dx = 0.5 * lambda_m
    ap = M_layer * dx
    dil = dil_lam * lambda_m if dil_lam is not None else dil_factor * ap
    dlo = dlo_lam * lambda_m if dlo_lam is not None else dlo_factor * ap
    dll = dll_lam * lambda_m if dll_lam is not None else dll_factor * ap
    wls = make_wavelengths(W, band_width=band_width, lambda_m=lambda_m, device=device)
    return oor.OpenBoundaryDiffractiveNetwork(
        K=K,
        M_layer=M_layer,
        Ni_side=Ni_side,
        No_side=No_side,
        wavelengths=wls,
        dx=dx,
        n_material=1.72,
        kappa=0.0,
        h_base=0.25 * lambda_m,
        h_max=1.25 * lambda_m,
        phase_init=phase_init,
        B=B,
        dil=dil,
        dlo=dlo,
        dll=dll,
        prop_mode=prop_mode,
        pad_factor=pad_factor,
        aperture_outside=aperture_outside,
    ).to(device)


def extract_physical_thicknesses_c64(net: oor.OpenBoundaryDiffractiveNetwork, quantized: bool | None = None) -> list[torch.Tensor]:
    """Return frozen physical thickness tensors (K x (M, M) float64)."""
    if quantized is None:
        quantized = net.B is not None
    out = []
    with torch.no_grad():
        for layer in net.layers:
            hv64 = layer.hv.detach().to(torch.float64)
            hl = layer.h_max / 2.0 * (torch.sin(hv64) + 1.0)
            if quantized and net.B is not None:
                hl = oor.Q_B(hl, int(net.B), layer.h_max)
            out.append((hl + layer.h_base).clone())
    return out


def probe_eta_fov_and_coh(
    net: oor.OpenBoundaryDiffractiveNetwork,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (A_est_c128 [W, No, Ni], eta_fov_ch [W], eta_coh_ch [W])."""
    Ni = net.Ni_side * net.Ni_side
    No = net.No_side * net.No_side
    W = int(net.wavelengths.shape[0])
    A_est, eta_fov = oor.probe_matrix_c128(net, W, Ni, No, chunk_size, net.wavelengths.device)
    eta_coh = (A_est.abs() ** 2).sum(dim=(-2, -1)).cpu() / float(Ni)
    return A_est, eta_fov, eta_coh


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
