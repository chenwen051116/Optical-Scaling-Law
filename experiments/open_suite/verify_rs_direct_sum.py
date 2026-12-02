#!/usr/bin/env python3
"""verify_rs_direct_sum.py

Exact O(M^4) direct real-space Rayleigh-Sommerfeld matrix summation check against
2M Toeplitz circular FFT convolution in strict complex128 precision.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def compute_rs_transfer_c128(lam: float, d: float, dx: float, M: int) -> np.ndarray:
    S = 2 * M
    idx = np.arange(S, dtype=np.float64)
    shift = np.where(idx <= S // 2, idx, idx - S)
    valid_1d = np.abs(shift) < M
    sx, sy = np.meshgrid(shift * dx, shift * dx, indexing="ij")
    valid_2d = valid_1d[:, None] & valid_1d[None, :]

    r2 = sx * sx + sy * sy + d * d
    r = np.sqrt(r2)
    h = (d / r2) * (1.0 / (2.0 * math.pi * r) - 1j / lam) * np.exp(1j * 2.0 * math.pi * r / lam) * (dx * dx)
    h = np.where(valid_2d, h, 0.0)
    return np.fft.fft2(h)


def check_case(M: int, d_lam: float, seed: int = 0) -> dict:
    lam = 550e-9
    dx = 0.5 * lam
    d = d_lam * lam
    S = 2 * M
    s0 = (S - M) // 2

    rng = np.random.default_rng(seed)
    u = rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))

    # 1. 2M Toeplitz FFT convolution
    H = compute_rs_transfer_c128(lam, d, dx, M)
    u_pad = np.zeros((S, S), dtype=np.complex128)
    u_pad[s0 : s0 + M, s0 : s0 + M] = u
    y_fft = np.fft.ifft2(np.fft.fft2(u_pad) * H)[s0 : s0 + M, s0 : s0 + M]

    # 2. Direct O(M^4) spatial matrix summation
    coords = np.arange(M, dtype=np.float64) * dx
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    px, py = gx.reshape(-1), gy.reshape(-1)
    dxm = px[:, None] - px[None, :]
    dym = py[:, None] - py[None, :]
    r2d = dxm * dxm + dym * dym + d * d
    rd = np.sqrt(r2d)
    h_mat = (d / r2d) * (1.0 / (2.0 * math.pi * rd) - 1j / lam) * np.exp(1j * 2.0 * math.pi * rd / lam) * (dx * dx)
    y_dir = (h_mat @ u.reshape(-1)).reshape(M, M)

    max_abs_err = float(np.max(np.abs(y_fft - y_dir)))
    max_rel_err = float(max_abs_err / np.max(np.abs(y_dir)))
    l2_rel_err = float(np.linalg.norm(y_fft - y_dir) / np.linalg.norm(y_dir))
    return {
        "M": M,
        "dx_lam": 0.5,
        "d_lam": d_lam,
        "wavelength_m": lam,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "frobenius_rel_err": l2_rel_err,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct O(M^4) vs. 2M FFT Rayleigh-Sommerfeld verification.")
    ap.add_argument(
        "--out_json",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis" / "rs_direct_sum_check.json",
        help="Destination JSON path (defaults to open_suite/analysis/rs_direct_sum_check.json).",
    )
    args = ap.parse_args()

    cases = [
        check_case(16, 0.75 * 16 * 0.5, seed=0),
        check_case(16, 18.0, seed=1),
        check_case(32, 0.75 * 32 * 0.5, seed=2),
        check_case(32, 18.0, seed=3),
    ]
    out = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "precision": "complex128",
        "cases": cases,
        "overall_max_rel_err": max(c["max_rel_err"] for c in cases),
    }
    out_path = args.out_json.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} | overall_max_rel_err={out['overall_max_rel_err']:.3e}")
    for c in cases:
        print(f"  M={c['M']:2d}, d={c['d_lam']:5.1f}lam -> max_rel={c['max_rel_err']:.3e}, fro_rel={c['frobenius_rel_err']:.3e}")


if __name__ == "__main__":
    main()
