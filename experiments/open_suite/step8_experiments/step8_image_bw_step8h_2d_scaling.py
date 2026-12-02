#!/usr/bin/env python3
"""Step-8H: Prospective fresh-seed 2D (N/D, Phi_raw) scaling law & multi-width floor x precision control.

Cohorts (60 total runs across alex RTX 5090 [36] & cagatay RTX 4090 [24], fresh unseen seeds {401,402,403}, B=8, E=50):
  - H0 ( 9 runs on alex):    mnist_spatial, K= 8, M=60, W=15 (N/D=1.5360), c64, 1e-10, Phi_raw in {3.20, 4.48, 5.60}
  - H1 ( 9 runs on alex):    mnist_spatial, K= 6, M=60, W=13 (N/D=1.3292), c64, 1e-10, Phi_raw in {3.20, 4.48, 5.60}
  - H2 ( 9 runs on alex):    mnist_spatial, K= 8, M=60, W=10 (N/D=2.3040), c64, 1e-10, Phi_raw in {3.20, 4.48, 5.60}
  - H3 ( 9 runs on alex):    mnist_spatial, K=10, M=48, W= 8 (N/D=2.3040), c64, 1e-10, Phi_raw in {3.20, 4.48, 5.60}
  - H4 (24 runs on cagatay): mnist_spatial, K=10, M=48, W=12 (N/D=1.5360), BW in {0.04 (Phi=1.60), 0.08 (Phi=3.20)} x 2x2 floor x loss_precision
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
for p in (str(HERE), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import open_optical_runner as oor  # noqa: E402
from step5_p5_covariance_transfer import predict_tail_aware  # noqa: E402
from step8_common import RES_STEP8_DIR, atomic_write_json, ensure_step8_dir, polite_wait, timestamp_utc  # noqa: E402

LOCK_PATH = RES_STEP8_DIR / "image_bw_step8h_2d_scaling_lock.json"
ARCHIVE_DIR = RES_STEP8_DIR / "archived_image_optics_step8h"
MOMENTS_NPZ = ARCHIVE_DIR / "step8h_second_moments.npz"

A_N = -3.892009231496852
ALPHA_N = 2.754727322807301
N_OVER_D_REF = (8 * 60 * 60) / float(2 * 625 * 15)  # 1.536 exact
B_BIT = 8
FRESH_SEEDS = (401, 402, 403)
TIE_TOL_DEX = 1e-6


def _bw_tag(bw: float) -> str:
    s = f"{bw:.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def _phi_tag(phi: float) -> str:
    s = f"{phi:.4f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def _rel_or_abs(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _build_cases_spec() -> list[dict]:
    cases: list[dict] = []

    def add_case(
        cohort: str,
        node: str,
        rid: str,
        enc: str,
        K_val: int,
        M_layer: int,
        W: int,
        bw: float,
        loss_eps: float,
        loss_precision: str,
        seed: int,
    ) -> None:
        Ni_side, No_side = 5, 5
        Ni, No = Ni_side**2, No_side**2
        N_params = int(K_val) * int(M_layer) * int(M_layer)
        D_full = 2 * int(W) * Ni * No
        cases.append(
            {
                "case_key": rid,
                "cohort": cohort,
                "node": node,
                "run_id": rid,
                "input_dist": enc,
                "K": int(K_val),
                "M_layer": int(M_layer),
                "W": int(W),
                "B": B_BIT,
                "Ni_side": Ni_side,
                "No_side": No_side,
                "prop_mode": "rs_exact",
                "pad_factor": 2,
                "aperture_outside": 0.0,
                "epochs": 50,
                "batch_size": 64,
                "lr": 0.02,
                "weight_decay": 1e-4,
                "loss_eps": float(loss_eps),
                "loss_precision": str(loss_precision),
                "band_width": float(bw),
                "phi_spec_raw": float(bw * float(K_val) * float(M_layer) / float(W)),
                "bw_over_m": float(bw / float(M_layer)),
                "adjacent_bw_spacing": float(bw / float(W - 1)),
                "N_params": N_params,
                "D_full": D_full,
                "N_over_D_full": float(N_params / float(D_full)),
                "seed": int(seed),
                "target_seed": int(seed),
            }
        )

    # H0 (9 runs on alex): paired fresh-seed reference K=8, M=60, W=15 (N/D=1.5360)
    for phi in (3.2, 4.48, 5.6):
        bw = phi * 15.0 / float(8 * 60)
        for s in FRESH_SEEDS:
            add_case(
                "H0_ref_K8_M60_W15",
                "alex",
                f"s8h_H0_K8_M60_W15_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                8, 60, 15, bw, 1e-10, "complex64", s,
            )

    # H1 (9 runs on alex): strictly below reference capacity K=6, M=60, W=13 (N/D=1.3292)
    for phi in (3.2, 4.48, 5.6):
        bw = phi * 13.0 / float(6 * 60)
        for s in FRESH_SEEDS:
            add_case(
                "H1_lowND_K6_M60_W13",
                "alex",
                f"s8h_H1_K6_M60_W13_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                6, 60, 13, bw, 1e-10, "complex64", s,
            )

    # H2 (9 runs on alex): above reference capacity K=8, M=60, W=10 (N/D=2.3040)
    for phi in (3.2, 4.48, 5.6):
        bw = phi * 10.0 / float(8 * 60)
        for s in FRESH_SEEDS:
            add_case(
                "H2_highND_K8_M60_W10",
                "alex",
                f"s8h_H2_K8_M60_W10_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                8, 60, 10, bw, 1e-10, "complex64", s,
            )

    # H3 (9 runs on alex): matched N/D=2.3040 with different (K,M,W) = (10,48,8)
    for phi in (3.2, 4.48, 5.6):
        bw = phi * 8.0 / float(10 * 48)
        for s in FRESH_SEEDS:
            add_case(
                "H3_highND_K10_M48_W8",
                "alex",
                f"s8h_H3_K10_M48_W8_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                10, 48, 8, bw, 1e-10, "complex64", s,
            )

    # H4 (24 runs on cagatay): single-GPU 2x2x2 multi-width floor x precision control at K=10, M=48, W=12
    for phi in (1.6, 3.2):
        bw_h4 = phi * 12.0 / float(10 * 48)  # 0.04 and 0.08
        for arm_tag, eps_val, lp_val in (
            ("c64_e10", 1e-10, "complex64"),
            ("c128_e10", 1e-10, "complex128"),
            ("c64_e30", 1e-30, "complex64"),
            ("c128_e30", 1e-30, "complex128"),
        ):
            for s in FRESH_SEEDS:
                add_case(
                    "H4_floor_bw_K10_M48_W12",
                    "cagatay",
                    f"s8h_H4_{arm_tag}_K10_M48_W12_bw{_bw_tag(bw_h4)}_s{s}",
                    "mnist_spatial",
                    10, 48, 12, bw_h4, eps_val, lp_val, s,
                )

    assert len(cases) == 60
    return cases


def _interp_linearx_logy(xs_ref: list[float], ys_ref: list[float], x_q: float) -> tuple[float, bool]:
    pairs = sorted(zip(xs_ref, ys_ref), key=lambda kv: kv[0])
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ly = np.log10(np.array([p[1] for p in pairs], dtype=np.float64))
    clamped = bool(float(x_q) < float(xs[0]) - 1e-12 or float(x_q) > float(xs[-1]) + 1e-12)
    return float(10.0 ** float(np.interp(float(x_q), xs, ly))), clamped


def _interp_logx_logy(xs_ref: list[float], ys_ref: list[float], x_q: float) -> float:
    pairs = sorted(zip(xs_ref, ys_ref), key=lambda kv: kv[0])
    lx = [math.log10(p[0]) for p in pairs]
    ly = [math.log10(p[1]) for p in pairs]
    lq = math.log10(float(x_q))
    if lq <= lx[0]:
        t = (lq - lx[0]) / (lx[1] - lx[0])
        return float(10.0 ** (ly[0] + t * (ly[1] - ly[0])))
    if lq >= lx[-1]:
        t = (lq - lx[-2]) / (lx[-1] - lx[-2])
        return float(10.0 ** (ly[-2] + t * (ly[-1] - ly[-2])))
    for ii in range(len(lx) - 1):
        if lx[ii] <= lq <= lx[ii + 1]:
            t = (lq - lx[ii]) / (lx[ii + 1] - lx[ii])
            return float(10.0 ** (ly[ii] + t * (ly[ii + 1] - ly[ii])))
    raise RuntimeError("unreachable")


def _extract_prior_points() -> dict[str, list[dict] | str]:
    s8d_doc = json.loads((RES_STEP8_DIR / "image_bw_fixed_gain_control.json").read_text(encoding="utf-8"))
    s8d_fc = s8d_doc["fixed_config"]
    s8e_doc = json.loads((RES_STEP8_DIR / "image_bw_replayable_extension.json").read_text(encoding="utf-8"))
    s8f_doc = json.loads((RES_STEP8_DIR / "image_bw_step8f_controls.json").read_text(encoding="utf-8"))

    ref_8d = [
        dict(r, cohort="8D", M_layer=s8d_fc["M_layer"], W=s8d_fc["W"], loss_eps=s8d_fc["loss_eps"])
        for r in s8d_doc["runs"]
    ]
    all_prior_runs = ref_8d + s8e_doc["runs"] + [r for r in s8f_doc["runs"] if r["cohort"] == "F4_dense_crossover_M60_W15"]

    by_bw: dict[float, list[float]] = {}
    for r in all_prior_runs:
        if (
            r["input_dist"] == "mnist_spatial"
            and int(r.get("K", 8)) == 8
            and int(r["M_layer"]) == 60
            and int(r["W"]) == 15
            and abs(float(r["loss_eps"]) - 1e-10) <= 1e-40
            and r.get("loss_precision", "complex64") == "complex64"
        ):
            bw_r = round(float(r["band_width"]), 6)
            by_bw.setdefault(bw_r, []).append(float(r["eps_test_refit_per_entry"]))
    mn_8pt = []
    for bw_val, vals in sorted(by_bw.items()):
        assert len(vals) == 3, f"Expected 3 seeds for mnist_spatial BW={bw_val}, got {len(vals)}"
        mn_8pt.append({
            "band_width": float(bw_val),
            "phi_spec_raw": float(bw_val * 8.0 * 60.0 / 15.0),
            "bw_over_m": float(bw_val / 60.0),
            "adjacent_bw_spacing": float(bw_val / 14.0),
            "obs_mean_mse": float(sum(vals) / len(vals)),
        })
    assert len(mn_8pt) == 8
    return {
        "lineage_note": (
            "Historical test-refitted K=8, M=60, W=15 (N/D = 1.536 exact) cell means across seeds 0,1,2 from Step-8D/8E/8F. "
            "Step-8H introduces fresh unseen seeds 401,402,403 across H0-H4 and pre-freezes exact separable 2D equations with N/D_ref=1.536."
        ),
        "step8g_lock_erratum": (
            "Step-8G lock text inaccurately referred to 'ref 1.475' (the N/D of E2 K=8,M=48,W=10); the actual Step-8G and Step-8H "
            "(K=8,M=60,W=15) numerical reference curve has N_over_D_full = 1.536 exact. The deposited Step-8G lock file remains immutable."
        ),
        "mnist_spatial_8pt": mn_8pt,
    }


def create_lock(dataset_cache_dir: Path | None = None) -> Path:
    ensure_step8_dir()
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")

    cases = _build_cases_spec()
    train_spectra = {}
    for enc in ("mnist_spatial", "fmnist_spatial"):
        _tr_fields, tr_stats = oor.build_image_train_pool_only(enc, 5, cache_dir=dataset_cache_dir)
        train_spectra[enc] = {
            "n_train_pool": int(tr_stats["n_pool"]),
            "train_effective_rank_pr": float(tr_stats["effective_rank_pr"]),
            "train_effective_rank_95": int(tr_stats["effective_rank_95"]),
            "train_effective_rank_99": int(tr_stats["effective_rank_99"]),
            "train_eigenvalues": [float(v) for v in tr_stats["eigenvalues"]],
            "idx_train_gz_sha256": str(tr_stats["idx_train_gz_sha256"]),
            "scale": float(tr_stats["scale"]),
            "pairing_rule": str(tr_stats["pairing_rule"]),
        }

    forecasts = {}
    for coh_k, enc, K_g, M_g, W_g in (
        ("H0_ref_K8_M60_W15", "mnist_spatial", 8, 60, 15),
        ("H1_lowND_K6_M60_W13", "mnist_spatial", 6, 60, 13),
        ("H2_highND_K8_M60_W10", "mnist_spatial", 8, 60, 10),
        ("H3_highND_K10_M48_W8", "mnist_spatial", 10, 48, 8),
        ("H4_floor_bw_K10_M48_W12", "mnist_spatial", 10, 48, 12),
    ):
        N_g = K_g * M_g * M_g
        D_g = 2 * W_g * 25 * 25
        nd_g = N_g / float(D_g)
        pred_full_d25 = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_g)))
        ts = train_spectra[enc]
        tail_fc = predict_tail_aware(N_g, W_g, 25, B_BIT, ts["train_eigenvalues"])
        pred_naive = min(
            1.0 / 3.0,
            10.0 ** (A_N - ALPHA_N * math.log10(N_g / (2.0 * ts["train_effective_rank_pr"] * 25.0 * W_g))),
        )
        forecasts[coh_k] = {
            "cohort": coh_k,
            "input_dist": enc,
            "K": K_g,
            "M_layer": M_g,
            "W": W_g,
            "N_params": N_g,
            "D_full": D_g,
            "N_over_D_full": nd_g,
            "pred_full_d25": float(pred_full_d25),
            "pred_tail_aware": float(tail_fc["pred_tail_aware"]),
            "optimal_d_tail": int(tail_fc["optimal_d"]),
            "pred_naive_dpr": float(pred_naive),
        }

    prior_bundle = _extract_prior_points()
    pts = prior_bundle["mnist_spatial_8pt"]
    assert isinstance(pts, list)
    xs_phi = [p["phi_spec_raw"] for p in pts]
    xs_bwm = [p["bw_over_m"] for p in pts]
    xs_bw = [p["band_width"] for p in pts]
    xs_adj = [p["adjacent_bw_spacing"] for p in pts]
    ys_ref = [p["obs_mean_mse"] for p in pts]

    predeclared_preds = {}
    for coh_k, phis, K_g, M_g, W_g in (
        ("H0_ref_K8_M60_W15", [3.2, 4.48, 5.6], 8, 60, 15),
        ("H1_lowND_K6_M60_W13", [3.2, 4.48, 5.6], 6, 60, 13),
        ("H2_highND_K8_M60_W10", [3.2, 4.48, 5.6], 8, 60, 10),
        ("H3_highND_K10_M48_W8", [3.2, 4.48, 5.6], 10, 48, 8),
    ):
        nd_g = (K_g * M_g * M_g) / float(2 * W_g * 625)
        nd_factor = float((nd_g / N_OVER_D_REF) ** (-ALPHA_N))
        rows = []
        for ph in phis:
            bw_g = ph * W_g / float(K_g * M_g)
            bwm_g = bw_g / float(M_g)
            adj_g = bw_g / float(W_g - 1)

            p1_phi, c_phi = _interp_linearx_logy(xs_phi, ys_ref, ph)
            p1_bwm, c_bwm = _interp_linearx_logy(xs_bwm, ys_ref, bwm_g)
            p1_bw, c_bw = _interp_linearx_logy(xs_bw, ys_ref, bw_g)
            p1_adj, c_adj = _interp_linearx_logy(xs_adj, ys_ref, adj_g)

            l1_phi = _interp_logx_logy(xs_phi, ys_ref, ph)
            l1_bwm = _interp_logx_logy(xs_bwm, ys_ref, bwm_g)
            l1_bw = _interp_logx_logy(xs_bw, ys_ref, bw_g)
            l1_adj = _interp_logx_logy(xs_adj, ys_ref, adj_g)

            rows.append({
                "prior_used": "mnist_spatial_8pt",
                "phi_spec_raw": float(ph),
                "band_width": float(bw_g),
                "bw_over_m": float(bwm_g),
                "adjacent_bw_spacing": float(adj_g),
                "N_over_D_full": float(nd_g),
                "nd_scaling_factor": float(nd_factor),
                "pred_1d_phi_raw": p1_phi,
                "pred_1d_bw_over_m": p1_bwm,
                "pred_1d_bw": p1_bw,
                "pred_1d_adj_spacing": p1_adj,
                "pred_2d_phi_raw": float(p1_phi * nd_factor),
                "pred_2d_bw_over_m": float(p1_bwm * nd_factor),
                "pred_2d_bw": float(p1_bw * nd_factor),
                "pred_2d_adj_spacing": float(p1_adj * nd_factor),
                "clamped_flags": {
                    "phi": c_phi,
                    "bw_over_m": c_bwm,
                    "bw": c_bw,
                    "adj": c_adj,
                },
                "sensitivity_log_log_extrapolation": {
                    "pred_1d_phi_raw": l1_phi,
                    "pred_1d_bw_over_m": l1_bwm,
                    "pred_1d_bw": l1_bw,
                    "pred_1d_adj_spacing": l1_adj,
                    "pred_2d_phi_raw": float(l1_phi * nd_factor),
                    "pred_2d_bw_over_m": float(l1_bwm * nd_factor),
                    "pred_2d_bw": float(l1_bw * nd_factor),
                    "pred_2d_adj_spacing": float(l1_adj * nd_factor),
                },
            })
        predeclared_preds[coh_k] = rows

    payload = {
        "schema_version": "step8h_image_bw_2d_scaling_lock_v1",
        "created_at_utc": timestamp_utc(),
        "n_cases": len(cases),
        "cases": cases,
        "train_only_calibration_spectra": train_spectra,
        "forecasts_by_cohort_geometry": forecasts,
        "reference_curve_params": {
            "cohort": "K8_M60_W15_ref",
            "K_ref": 8,
            "M_ref": 60,
            "W_ref": 15,
            "N_over_D_ref": N_OVER_D_REF,
            "alpha_N_frozen": ALPHA_N,
            "a_N_frozen": A_N,
            "equation_2d": "pred_2d_X(geom, phi) = pred_1d_X_ref(X(geom, phi)) * (N_over_D_full / 1.536)^(-2.754727322807301)",
        },
        "historical_test_refit_prior_M60_W15_seeds_0_1_2": prior_bundle,
        "predeclared_geometry_interpolations": predeclared_preds,
        "predeclared_criteria": {
            "primary_interpolation_rule": "linear-x vs log10(MSE) with constant endpoint clamping (zero refitted parameters); sensitivity_log_log_extrapolation stored separately.",
            "H_H_abs_target": {
                "statement": "Across the 9 held-out MNIST geometry settings (H1+H2+H3, fresh seeds 401-403 on single RTX 5090), frozen separable 2D model pred_2d_phi_raw achieves pooled RMS log10 error <= 0.35 dex.",
                "max_rms_dex_2d_phi_raw": 0.35,
            },
            "H_H_margins": {
                "statement": "Across H1+H2+H3 (9 settings), pred_2d_phi_raw beats pred_1d_phi_raw by >= 0.15 dex, beats each of (1d_bw_over_m, 1d_bw, 1d_adj) by >= 0.25 dex, and beats each of (2d_bw_over_m, 2d_bw, 2d_adj) by >= 0.10 dex.",
                "min_adv_over_1d_phi_dex": 0.15,
                "min_adv_over_1d_others_dex": 0.25,
                "min_adv_over_2d_others_dex": 0.10,
            },
            "H_H_bidirectional_sign": {
                "statement": "Relative to paired same-seed H0 (N/D=1.536), all 3 cells of H1 (N/D=1.3292 < 1.536) have positive log10(H1/H0) > 0, and all 6 cells of H2 and H3 (N/D=2.304 > 1.536) have negative log10(H/H0) < 0.",
            },
            "H_H_matched_ND_parity": {
                "statement": "Matched-capacity designs H2 (K=8,M=60,W=10) and H3 (K=10,M=48,W=8), both at N/D=2.304 on RTX 5090 with fresh seeds 401-403, agree within <= 0.25 dex RMS across Phi_raw in {3.20, 4.48, 5.60}.",
                "max_rms_diff_dex": 0.25,
            },
            "H_H_ref_repeat": {
                "statement": "Fresh-seed H0 (seeds 401-403) reproduces the historical M=60,W=15 reference curve within <= 0.15 dex RMS.",
                "max_rms_dex": 0.15,
            },
            "H_H4_multiwidth_floor": "Single-GPU (cagatay RTX 4090) 2x2x2 control at (K=10,M=48,W=12, BW in {0.04, 0.08} = Phi in {1.60, 3.20}) quantifies multi-width floor x loss_precision effects on fresh seeds 401-403.",
        },
    }
    payload["lock_sha256"] = _canon_hash(payload)
    raw = json.dumps(payload, indent=2) + "\n"
    fd = os.open(str(LOCK_PATH), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw.encode("utf-8"))
    finally:
        os.close(fd)
    return LOCK_PATH


def verify_lock() -> dict:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing pre-created lock file: {LOCK_PATH}")
    doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    expected = _canon_hash(doc)
    if doc.get("lock_sha256") != expected:
        raise RuntimeError(f"Lock hash mismatch: {doc.get('lock_sha256')} != {expected}")
    forbidden = [line for line in json.dumps(doc).splitlines() if "eval_" in line]
    if forbidden:
        raise RuntimeError(f"Lock contains forbidden eval_* keys: {forbidden[:3]}")
    return doc


def _fit_channel_gains(A_true: torch.Tensor, A_est: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    W = A_true.shape[0]
    sig = sigma.to(A_true.device)
    if sig.ndim == 2:
        sig = sig[None].expand(W, -1, -1)
    AS_t = torch.matmul(A_true, sig)
    AS_e = torch.matmul(A_est, sig)
    num = (AS_t * A_est.conj()).sum(dim=(-2, -1))
    den = (AS_e * A_est.conj()).sum(dim=(-2, -1)).real.clamp(min=1e-30)
    return num / den


def _eval_with_gain_per_entry(
    A_true: torch.Tensor,
    A_est: torch.Tensor,
    sigma: torch.Tensor,
    m: torch.Tensor,
) -> tuple[float, list[float]]:
    W, No, _Ni = A_true.shape
    sig = sigma.to(A_true.device)
    if sig.ndim == 2:
        sig = sig[None].expand(W, -1, -1)
    D = A_true - m[:, None, None] * A_est
    err_tr = (torch.matmul(D, sig) * D.conj()).sum(dim=(-2, -1)).real
    tr_sig = torch.diagonal(sig, dim1=-2, dim2=-1).sum(dim=-1).real.clamp(min=1e-30)
    per_ch = err_tr / (float(No) * tr_sig)
    return float(per_ch.mean().item()), [float(v) for v in per_ch.detach().cpu().tolist()]


def _ensure_moments_archive(
    dataset_cache_dir: Path | None = None,
    archive_dir: Path = ARCHIVE_DIR,
    moments_npz: Path = MOMENTS_NPZ,
) -> tuple[dict, dict, str]:
    archive_dir.mkdir(parents=True, exist_ok=True)
    moments_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {}
    sigmas = {}
    for enc in ("mnist_spatial", "fmnist_spatial"):
        _tr, _te, cov_stats = oor.build_image_field_pools(enc, 5, cache_dir=dataset_cache_dir)
        s_tr = cov_stats.pop("sigma_train_c128").detach().cpu().numpy()
        s_te = cov_stats.pop("sigma_test_c128").detach().cpu().numpy()
        arrays[f"sigma_train_{enc}_c128"] = s_tr
        arrays[f"sigma_test_{enc}_c128"] = s_te
        sigmas[enc] = (torch.from_numpy(s_tr), torch.from_numpy(s_te))
        meta[enc] = {
            "idx_train_gz_sha256": cov_stats["idx_train_gz_sha256"],
            "idx_test_gz_sha256": cov_stats["idx_test_gz_sha256"],
            "scale": cov_stats["scale"],
            "pairing_rule": cov_stats["pairing_rule"],
            "n_train_pool": cov_stats["n_train_pool"],
            "n_test_pool": cov_stats["n_test_pool"],
            "effective_rank_pr": cov_stats["effective_rank_pr"],
            "train_effective_rank_pr": cov_stats["train_effective_rank_pr"],
        }
    tmp = moments_npz.with_name(f"{moments_npz.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, moments_npz)
    return sigmas, meta, _sha256_file(moments_npz)


def _case_matches(r: dict, spec: dict) -> bool:
    return (
        r.get("status") == "PASS"
        and r.get("run_id") == spec["run_id"]
        and r.get("cohort") == spec["cohort"]
        and r.get("input_dist") == spec["input_dist"]
        and int(r.get("K", -1)) == spec["K"]
        and int(r.get("M_layer", -1)) == spec["M_layer"]
        and int(r.get("W", -1)) == spec["W"]
        and int(r.get("B", -1)) == spec["B"]
        and abs(float(r.get("loss_eps", -1.0)) - spec["loss_eps"]) <= 1e-40
        and r.get("loss_precision") == spec["loss_precision"]
        and abs(float(r.get("band_width", -1.0)) - spec["band_width"]) <= 1e-9
        and int(r.get("seed", -1)) == spec["seed"]
        and int(r.get("target_seed", -1)) == spec["target_seed"]
    )


def _verify_cached_run_against_moments(rec: dict, op_path: Path, sig_tr: torch.Tensor, sig_te: torch.Tensor) -> None:
    with np.load(op_path) as zd:
        A_hat = torch.from_numpy(zd["A_hat_c128"]).to(dtype=torch.complex128)
        A_tgt = torch.from_numpy(zd["A_target_c128"]).to(dtype=torch.complex128)
        m_tr_arch = torch.from_numpy(zd["m_train_c128"]).to(dtype=torch.complex128)
        m_te_arch = torch.from_numpy(zd["m_test_c128"]).to(dtype=torch.complex128)
    m_tr_rec = _fit_channel_gains(A_tgt, A_hat, sig_tr)
    m_te_rec = _fit_channel_gains(A_tgt, A_hat, sig_te)
    rel_tr = float(((m_tr_rec - m_tr_arch).abs() / m_tr_arch.abs().clamp(min=1e-30)).max().item())
    rel_te = float(((m_te_rec - m_te_arch).abs() / m_te_arch.abs().clamp(min=1e-30)).max().item())
    assert rel_tr <= 1e-12 and rel_te <= 1e-12, f"{rec['run_id']} cached gain mismatch vs active moments: {rel_tr}, {rel_te}"
    e_tr, _ = _eval_with_gain_per_entry(A_tgt, A_hat, sig_tr, m_tr_rec)
    e_te, _ = _eval_with_gain_per_entry(A_tgt, A_hat, sig_te, m_te_rec)
    assert abs(e_tr - float(rec["eps_train_refit_per_entry"])) <= 1e-12
    assert abs(e_te - float(rec["eps_test_refit_per_entry"])) <= 1e-12


def run_shard(
    shard: str,
    gpu: int,
    min_free_gb: float,
    out_json: Path,
    dataset_cache_dir: Path | None = None,
    archive_dir: Path | None = None,
    moments_npz: Path | None = None,
) -> None:
    lock = verify_lock()
    assigned = [c for c in lock["cases"] if shard == "all" or c["node"] == shard]
    if not assigned:
        raise ValueError(f"No cases assigned to shard '{shard}'")

    existing = {}
    if out_json.is_file():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        if old.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(f"Refusing to resume {out_json}: lock_sha256 mismatch")
        for r in old.get("runs", []):
            if r.get("status") == "PASS":
                existing[r["run_id"]] = r

    proj_root = OPEN_DIR.parent.resolve()
    out_resolved = out_json.resolve()
    if archive_dir is not None:
        eff_archive_dir = archive_dir.resolve()
    elif out_resolved.parent != RES_STEP8_DIR.resolve():
        eff_archive_dir = out_resolved.parent / f"{out_resolved.stem}_archived_optics"
    else:
        eff_archive_dir = ARCHIVE_DIR.resolve()
    eff_moments_npz = moments_npz.resolve() if moments_npz is not None else (eff_archive_dir / "step8h_second_moments.npz")
    moments_rel = _rel_or_abs(eff_moments_npz, proj_root)

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    sigmas = None
    image_meta = None
    moments_sha = _sha256_file(eff_moments_npz) if eff_moments_npz.is_file() else ""

    runner_py = OPEN_DIR / "open_optical_runner.py"
    runs_out = []
    t0 = time.time()

    for idx, spec in enumerate(assigned, 1):
        rid = spec["run_id"]
        op_npz_path = eff_archive_dir / f"{rid}.npz"
        op_npz_rel = _rel_or_abs(op_npz_path, proj_root)
        prev = existing.get(rid)
        if prev is not None and _case_matches(prev, spec) and op_npz_path.is_file() and _sha256_file(op_npz_path) == prev.get("optics_npz_sha256"):
            print(f"[SKIP-PASS {idx}/{len(assigned)}] {rid}", flush=True)
            runs_out.append(prev)
            continue

        polite_wait(gpu, min_free_gb)
        with tempfile.TemporaryDirectory(prefix=f"tmp_{rid}_") as tmpdir:
            tmp_op = Path(tmpdir) / "raw_ops.npz"
            cmd = [
                sys.executable,
                str(runner_py),
                "--run_id", rid,
                "--out_dir", tmpdir,
                "--prop_mode", spec["prop_mode"],
                "--pad_factor", str(spec["pad_factor"]),
                "--aperture_outside", str(spec["aperture_outside"]),
                "--K", str(spec["K"]),
                "--M_layer", str(spec["M_layer"]),
                "--W", str(spec["W"]),
                "--B", str(spec["B"]),
                "--band_width", repr(spec["band_width"]),
                "--input_dist", spec["input_dist"],
                "--seed", str(spec["seed"]),
                "--target_seed", str(spec["target_seed"]),
                "--epochs", str(spec["epochs"]),
                "--batch_size", str(spec["batch_size"]),
                "--lr", str(spec["lr"]),
                "--weight_decay", str(spec["weight_decay"]),
                "--loss_eps", repr(spec["loss_eps"]),
                "--loss_precision", spec["loss_precision"],
                "--chunk_size", "16",
                "--val_from_train_only",
                "--track_clamp_hits",
                "--save_operator_npz", str(tmp_op),
            ]
            if dataset_cache_dir is not None:
                cmd.extend(["--dataset_cache_dir", str(dataset_cache_dir)])
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            subprocess.run(cmd, env=env, check=True)

            if sigmas is None or image_meta is None:
                sigmas, image_meta, moments_sha = _ensure_moments_archive(
                    dataset_cache_dir=dataset_cache_dir,
                    archive_dir=eff_archive_dir,
                    moments_npz=eff_moments_npz,
                )

            res = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
            with np.load(tmp_op) as raw_npz_f:
                raw_npz = {k: raw_npz_f[k] for k in raw_npz_f.files}
            A_est = torch.from_numpy(raw_npz["A_hat_c128"]).to(device=device, dtype=torch.complex128)
            targets_c128 = torch.from_numpy(raw_npz["A_target_c128"]).to(device=device, dtype=torch.complex128)
            eta_fov_ch = raw_npz["eta_fov_ch_f64"].astype(np.float64)
            eta_coh_ch = raw_npz["eta_coh_ch_f64"].astype(np.float64)

            sig_tr_dev = sigmas[spec["input_dist"]][0].to(device)
            sig_te_dev = sigmas[spec["input_dist"]][1].to(device)

            m_train = _fit_channel_gains(targets_c128, A_est, sig_tr_dev)
            m_test = _fit_channel_gains(targets_c128, A_est, sig_te_dev)

            eps_train_refit, eps_train_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_tr_dev, m_train)
            eps_test_frozen, eps_test_frozen_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_te_dev, m_train)
            eps_test_refit, eps_test_refit_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_te_dev, m_test)

            eps_full_vec, _ = oor.compute_transform_errors(targets_c128, A_est)
            eps_full_ood = float(eps_full_vec.mean().item())
            diff_full_froz = targets_c128 - m_train[:, None, None] * A_est
            eps_full_ood_frozen = float((diff_full_froz.abs() ** 2).mean().item())

            eta_fov_mean = float(np.mean(eta_fov_ch))
            eta_coh_mean = float(np.mean(eta_coh_ch))

            ref_test_refit = float(res["metrics"]["eps_dist_per_entry_c128_mean"])
            ref_full_ood = float(res["metrics"]["eps_c128_mean"])
            ref_eta = float(res["metrics"]["eta_mean"])
            p_refit = abs(eps_test_refit - ref_test_refit)
            p_full = abs(eps_full_ood - ref_full_ood)
            p_eta = abs(eta_fov_mean - ref_eta)
            assert p_refit <= 1e-12 and p_full <= 1e-12 and p_eta <= 1e-12, (
                f"{rid} parity failure: refit={p_refit}, full={p_full}, eta={p_eta}"
            )

            tmp_arch = op_npz_path.with_name(f"{op_npz_path.stem}.tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp_arch,
                A_hat_c128=raw_npz["A_hat_c128"],
                A_target_c128=raw_npz["A_target_c128"],
                m_train_c128=m_train.detach().cpu().numpy(),
                m_test_c128=m_test.detach().cpu().numpy(),
                eta_fov_ch_f64=eta_fov_ch,
                eta_coh_ch_f64=eta_coh_ch,
            )
            os.replace(tmp_arch, op_npz_path)
            op_sha = _sha256_file(op_npz_path)

            ch_ratios = [float(a / b) for a, b in zip(eps_test_frozen_ch, eps_test_refit_ch)]
            ct = res.get("clamp_telemetry", {})
            by_ep = ct.get("by_epoch", []) if isinstance(ct, dict) else []
            max_ep_frac = max((float(e["hits"]) / max(int(e["elems"]), 1) for e in by_ep), default=0.0)
            rec = {
                "status": "PASS",
                **{k: spec[k] for k in (
                    "cohort", "run_id", "input_dist", "K", "M_layer", "W", "B",
                    "loss_eps", "loss_precision", "band_width", "phi_spec_raw",
                    "bw_over_m", "adjacent_bw_spacing", "N_over_D_full", "seed", "target_seed",
                )},
                "loss_precision_resolved": res["provenance"].get("loss_precision_resolved", spec["loss_precision"]),
                "eps_test_refit_per_entry": eps_test_refit,
                "eps_test_frozen_train_gain_per_entry": eps_test_frozen,
                "eps_train_refit_per_entry": eps_train_refit,
                "frozen_over_refit_ratio": float(eps_test_frozen / max(eps_test_refit, 1e-30)),
                "max_per_channel_frozen_over_refit_ratio": max(ch_ratios),
                "max_per_channel_frozen_idx": int(ch_ratios.index(max(ch_ratios))),
                "eps_full_ood_per_entry": eps_full_ood,
                "eps_full_ood_frozen_train_gain_per_entry": eps_full_ood_frozen,
                "full_ood_frozen_over_refit_ratio": float(eps_full_ood_frozen / max(eps_full_ood, 1e-30)),
                "eta_fov_mean": eta_fov_mean,
                "eta_coh_mean": eta_coh_mean,
                "per_channel_test_refit": eps_test_refit_ch,
                "per_channel_test_frozen": eps_test_frozen_ch,
                "per_channel_train_refit": eps_train_ch,
                "clamp_telemetry": ct,
                "clamp_max_epoch_fraction": max_ep_frac,
                "parity_diffs": {
                    "test_refit_abs_diff": p_refit,
                    "full_ood_abs_diff": p_full,
                    "eta_abs_diff": p_eta,
                },
                "optics_npz_relpath": op_npz_rel,
                "optics_npz_sha256": op_sha,
                "timing": res["timing"],
                "device_name": res["provenance"]["device_name"],
                "hostname": res["provenance"]["hostname"],
            }
            runs_out.append(rec)
            out_doc = {
                "status": "PASS" if len(runs_out) == len(assigned) else "IN_PROGRESS",
                "generated_at_utc": timestamp_utc(),
                "lock_sha256": lock["lock_sha256"],
                "shard": shard,
                "second_moments_npz_relpath": moments_rel,
                "second_moments_npz_sha256": moments_sha,
                "image_inputs_metadata": image_meta,
                "n_runs": len(runs_out),
                "runs": runs_out,
            }
            atomic_write_json(out_json, out_doc)
            print(
                f"[S8H {idx}/{len(assigned)}] {rid}: refit={eps_test_refit:.4e} | full={eps_full_ood:.4e} | "
                f"eta={eta_fov_mean:.3e} | clamps={ct.get('total_clamp_events', 0)}/{ct.get('total_sample_channels', 0)}",
                flush=True,
            )

    if image_meta is None:
        old_doc = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
        if (
            eff_moments_npz.is_file()
            and moments_sha
            and old_doc.get("second_moments_npz_sha256") == moments_sha
            and old_doc.get("image_inputs_metadata")
        ):
            image_meta = old_doc["image_inputs_metadata"]
        else:
            sigmas, image_meta, moments_sha = _ensure_moments_archive(
                dataset_cache_dir=dataset_cache_dir,
                archive_dir=eff_archive_dir,
                moments_npz=eff_moments_npz,
            )
    assert eff_moments_npz.is_file() and moments_sha and _sha256_file(eff_moments_npz) == moments_sha, (
        f"Refusing to publish PASS without verified moments archive: {eff_moments_npz}"
    )
    # Verify every archived operator against active moments before emitting PASS
    with np.load(eff_moments_npz) as mzd:
        s_tr_cpu = torch.from_numpy(mzd["sigma_train_mnist_spatial_c128"]).to(dtype=torch.complex128)
        s_te_cpu = torch.from_numpy(mzd["sigma_test_mnist_spatial_c128"]).to(dtype=torch.complex128)
    for rec in runs_out:
        _verify_cached_run_against_moments(rec, eff_archive_dir / f"{rec['run_id']}.npz", s_tr_cpu, s_te_cpu)

    summary = summarize_runs(runs_out, lock)
    final_doc = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": lock["lock_sha256"],
        "shard": shard,
        "second_moments_npz_relpath": moments_rel,
        "second_moments_npz_sha256": moments_sha,
        "image_inputs_metadata": image_meta,
        "n_runs": len(runs_out),
        "total_wall_sec": time.time() - t0,
        "summary": summary,
        "runs": runs_out,
    }
    atomic_write_json(out_json, final_doc)
    print(f"[S8H] COMPLETE shard={shard} ({len(runs_out)} runs) -> {out_json.name}", flush=True)


def summarize_runs(runs: list[dict], lock: dict) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in runs:
        gkey = f"{r['cohort']}__K{r['K']}_M{r['M_layer']}_W{r['W']}__bw{_bw_tag(r['band_width'])}__{r['loss_precision']}__eps{r['loss_eps']:.0e}"
        groups.setdefault(gkey, []).append(r)

    cells = {}
    fc_map = lock["forecasts_by_cohort_geometry"]
    for gk, rs in sorted(groups.items()):
        r0 = rs[0]
        d25 = float(fc_map[r0["cohort"]]["pred_full_d25"])
        refits = [float(r["eps_test_refit_per_entry"]) for r in rs]
        frozens = [float(r["eps_test_frozen_train_gain_per_entry"]) for r in rs]
        fulls = [float(r["eps_full_ood_per_entry"]) for r in rs]
        full_frozs = [float(r["eps_full_ood_frozen_train_gain_per_entry"]) for r in rs]
        ratios = [float(r["frozen_over_refit_ratio"]) for r in rs]
        per_ch_max = [float(r["max_per_channel_frozen_over_refit_ratio"]) for r in rs]
        etas = [float(r["eta_fov_mean"]) for r in rs]
        clamps = [int(r.get("clamp_telemetry", {}).get("total_clamp_events", 0)) for r in rs]
        denoms = [int(r.get("clamp_telemetry", {}).get("total_sample_channels", 0)) for r in rs]
        clamp_fracs = [float(r.get("clamp_telemetry", {}).get("clamp_hit_fraction", 0.0)) for r in rs]
        cells[gk] = {
            "cohort": r0["cohort"],
            "input_dist": r0["input_dist"],
            "K": int(r0["K"]),
            "M_layer": int(r0["M_layer"]),
            "W": int(r0["W"]),
            "band_width": float(r0["band_width"]),
            "phi_spec_raw": float(r0["phi_spec_raw"]),
            "bw_over_m": float(r0["bw_over_m"]),
            "adjacent_bw_spacing": float(r0["adjacent_bw_spacing"]),
            "loss_eps": float(r0["loss_eps"]),
            "loss_precision": str(r0["loss_precision"]),
            "N_over_D_full": float(r0["N_over_D_full"]),
            "n_seeds": len(rs),
            "refit_mean": sum(refits) / len(refits),
            "refit_min": min(refits),
            "refit_max": max(refits),
            "frozen_mean": sum(frozens) / len(frozens),
            "full_ood_mean": sum(fulls) / len(fulls),
            "full_ood_frozen_mean": sum(full_frozs) / len(full_frozs),
            "frozen_over_refit_max": max(ratios),
            "per_channel_frozen_over_refit_max": max(per_ch_max),
            "eta_fov_mean": sum(etas) / len(etas),
            "refit_mean_over_full_d25": (sum(refits) / len(refits)) / d25,
            "total_clamp_events_list": clamps,
            "total_sample_channels_list": denoms,
            "clamp_hit_fraction_mean": sum(clamp_fracs) / len(clamp_fracs),
        }

    # H4 single-GPU multi-width 2x2x2 factorial summary
    h4 = [r for r in runs if r["cohort"] == "H4_floor_bw_K10_M48_W12"]
    h4_by_bw: dict[str, dict] = {}
    for bw_val, bw_lbl in ((0.04, "bw0p04_phi1p60"), (0.08, "bw0p08_phi3p20")):
        sub_bw = [r for r in h4 if abs(float(r["band_width"]) - bw_val) <= 1e-6]
        if not sub_bw:
            continue
        arms = {}
        for eps_val, lp_val, tag in (
            (1e-10, "complex64", "c64_e10"),
            (1e-10, "complex128", "c128_e10"),
            (1e-30, "complex64", "c64_e30"),
            (1e-30, "complex128", "c128_e30"),
        ):
            sub = [r for r in sub_bw if abs(r["loss_eps"] - eps_val) <= 1e-40 and r["loss_precision"] == lp_val]
            if sub:
                arms[tag] = {
                    "n_runs": len(sub),
                    "mse_mean": sum(r["eps_test_refit_per_entry"] for r in sub) / len(sub),
                    "mse_by_seed": {str(r["seed"]): r["eps_test_refit_per_entry"] for r in sorted(sub, key=lambda x: x["seed"])},
                    "eta_fov_mean": sum(r["eta_fov_mean"] for r in sub) / len(sub),
                    "eta_by_seed": {str(r["seed"]): r["eta_fov_mean"] for r in sorted(sub, key=lambda x: x["seed"])},
                    "clamp_events_by_seed": {
                        str(r["seed"]): f"{r['clamp_telemetry']['total_clamp_events']}/{r['clamp_telemetry']['total_sample_channels']}"
                        for r in sorted(sub, key=lambda x: x["seed"])
                    },
                }
        contrasts = {}
        if len(arms) == 4:
            for tag_a, tag_b, cname in (
                ("c64_e30", "c64_e10", "floor_drop_within_c64"),
                ("c128_e30", "c128_e10", "floor_drop_within_c128"),
                ("c128_e10", "c64_e10", "prec_shift_at_1e10"),
                ("c128_e30", "c64_e30", "prec_shift_at_1e30"),
            ):
                skeys = sorted(arms[tag_a]["mse_by_seed"])
                per_seed_pct = {
                    s: 100.0 * (arms[tag_a]["mse_by_seed"][s] / arms[tag_b]["mse_by_seed"][s] - 1.0)
                    for s in skeys
                }
                mean_pct = 100.0 * (arms[tag_a]["mse_mean"] / arms[tag_b]["mse_mean"] - 1.0)
                eta_ratio = arms[tag_a]["eta_fov_mean"] / max(arms[tag_b]["eta_fov_mean"], 1e-30)
                contrasts[cname] = {
                    "per_seed_pct": per_seed_pct,
                    "mean_ratio_pct": mean_pct,
                    "eta_fov_ratio_a_over_b": eta_ratio,
                }
        h4_by_bw[bw_lbl] = {"arms": arms, "contrasts": contrasts}

    # 8-predictor evaluation across H0-H3 + predeclared hypothesis verification
    pred_keys = (
        "pred_1d_phi_raw",
        "pred_1d_bw_over_m",
        "pred_1d_bw",
        "pred_1d_adj_spacing",
        "pred_2d_phi_raw",
        "pred_2d_bw_over_m",
        "pred_2d_bw",
        "pred_2d_adj_spacing",
    )
    geom_eval = {}
    h0_obs_by_phi_seed: dict[float, dict[int, float]] = {}
    h0_rows = [r for r in runs if r["cohort"] == "H0_ref_K8_M60_W15"]
    for r in h0_rows:
        h0_obs_by_phi_seed.setdefault(round(float(r["phi_spec_raw"]), 6), {})[int(r["seed"])] = float(r["eps_test_refit_per_entry"])

    held_out_rows = []
    h2_by_phi: dict[float, dict] = {}
    h3_by_phi: dict[float, dict] = {}

    for coh_k in ("H0_ref_K8_M60_W15", "H1_lowND_K6_M60_W13", "H2_highND_K8_M60_W10", "H3_highND_K10_M48_W8"):
        pred_rows = lock["predeclared_geometry_interpolations"][coh_k]
        sub = [r for r in runs if r["cohort"] == coh_k]
        if len(sub) != 3 * len(pred_rows):
            continue
        row_eval = []
        for pr in pred_rows:
            ph = float(pr["phi_spec_raw"])
            ph_r = round(ph, 6)
            rs_ph = sorted([r for r in sub if abs(float(r["phi_spec_raw"]) - ph) < 1e-6], key=lambda x: int(x["seed"]))
            obs = sum(float(r["eps_test_refit_per_entry"]) for r in rs_ph) / len(rs_ph)
            errs = {pk: math.log10(obs / float(pr[pk])) for pk in pred_keys}
            sens = pr["sensitivity_log_log_extrapolation"]
            errs_loglog = {pk: math.log10(obs / float(sens[pk])) for pk in pred_keys}
            paired_vs_h0 = {}
            mean_vs_h0 = None
            if coh_k != "H0_ref_K8_M60_W15" and ph_r in h0_obs_by_phi_seed and len(h0_obs_by_phi_seed[ph_r]) == 3:
                h0_mean = sum(h0_obs_by_phi_seed[ph_r].values()) / 3.0
                mean_vs_h0 = math.log10(obs / h0_mean)
                paired_vs_h0 = {
                    str(r["seed"]): math.log10(float(r["eps_test_refit_per_entry"]) / h0_obs_by_phi_seed[ph_r][int(r["seed"])])
                    for r in rs_ph
                }
            rd = {
                "cohort": coh_k,
                "phi_spec_raw": ph,
                "N_over_D_full": float(pr["N_over_D_full"]),
                "obs_mean": obs,
                "seed_obs": {str(r["seed"]): float(r["eps_test_refit_per_entry"]) for r in rs_ph},
                "preds": {pk: float(pr[pk]) for pk in pred_keys},
                "log10_errs": errs,
                "log10_errs_sensitivity_loglog": errs_loglog,
                "seed_log10_err_2d_phi": {
                    str(r["seed"]): math.log10(float(r["eps_test_refit_per_entry"]) / float(pr["pred_2d_phi_raw"]))
                    for r in rs_ph
                },
                "log10_obs_over_H0_mean": mean_vs_h0,
                "paired_seed_log10_obs_over_H0": paired_vs_h0,
                "clamped_flags": pr["clamped_flags"],
            }
            row_eval.append(rd)
            if coh_k != "H0_ref_K8_M60_W15":
                held_out_rows.append(rd)
            if coh_k == "H2_highND_K8_M60_W10":
                h2_by_phi[ph_r] = rd
            elif coh_k == "H3_highND_K10_M48_W8":
                h3_by_phi[ph_r] = rd
        geom_eval[coh_k] = {
            "rows": row_eval,
            "mean_signed_err": {pk: sum(r["log10_errs"][pk] for r in row_eval) / len(row_eval) for pk in pred_keys},
            "rms_dex": {pk: math.sqrt(sum(r["log10_errs"][pk] ** 2 for r in row_eval) / len(row_eval)) for pk in pred_keys},
        }

    if len(held_out_rows) == 9:
        pool_rms = {pk: math.sqrt(sum(r["log10_errs"][pk] ** 2 for r in held_out_rows) / 9.0) for pk in pred_keys}
        pool_rms_loglog = {
            pk: math.sqrt(sum(r["log10_errs_sensitivity_loglog"][pk] ** 2 for r in held_out_rows) / 9.0)
            for pk in pred_keys
        }
        pool_mean_signed = {pk: sum(r["log10_errs"][pk] for r in held_out_rows) / 9.0 for pk in pred_keys}
        adv_vs_other = {pk: pool_rms[pk] - pool_rms["pred_2d_phi_raw"] for pk in pred_keys if pk != "pred_2d_phi_raw"}

        # Bidirectional sign test vs paired H0
        h1_diffs = [r["log10_obs_over_H0_mean"] for r in geom_eval["H1_lowND_K6_M60_W13"]["rows"]]
        h2_diffs = [r["log10_obs_over_H0_mean"] for r in geom_eval["H2_highND_K8_M60_W10"]["rows"]]
        h3_diffs = [r["log10_obs_over_H0_mean"] for r in geom_eval["H3_highND_K10_M48_W8"]["rows"]]
        h1_all_pos = all(d is not None and d > 0.0 for d in h1_diffs)
        h23_all_neg = all(d is not None and d < 0.0 for d in (h2_diffs + h3_diffs))

        # Matched N/D=2.304 parity H2 vs H3
        h23_cell_diffs = [math.log10(h2_by_phi[ph]["obs_mean"] / h3_by_phi[ph]["obs_mean"]) for ph in sorted(h2_by_phi)]
        h23_cell_rms = math.sqrt(sum(x * x for x in h23_cell_diffs) / len(h23_cell_diffs))

        h0_rms = geom_eval["H0_ref_K8_M60_W15"]["rms_dex"]["pred_2d_phi_raw"]

        crit = lock["predeclared_criteria"]
        pass_abs = pool_rms["pred_2d_phi_raw"] <= float(crit["H_H_abs_target"]["max_rms_dex_2d_phi_raw"])
        pass_margins = (
            adv_vs_other["pred_1d_phi_raw"] >= float(crit["H_H_margins"]["min_adv_over_1d_phi_dex"])
            and all(adv_vs_other[k] >= float(crit["H_H_margins"]["min_adv_over_1d_others_dex"]) for k in ("pred_1d_bw_over_m", "pred_1d_bw", "pred_1d_adj_spacing"))
            and all(adv_vs_other[k] >= float(crit["H_H_margins"]["min_adv_over_2d_others_dex"]) for k in ("pred_2d_bw_over_m", "pred_2d_bw", "pred_2d_adj_spacing"))
        )
        pass_bidir = h1_all_pos and h23_all_neg
        pass_h23 = h23_cell_rms <= float(crit["H_H_matched_ND_parity"]["max_rms_diff_dex"])
        pass_h0 = h0_rms <= float(crit["H_H_ref_repeat"]["max_rms_dex"])

        geom_eval["H1_H2_H3_heldout_9pt"] = {
            "n_cells": 9,
            "rms_dex": pool_rms,
            "rms_dex_sensitivity_loglog": pool_rms_loglog,
            "mean_signed_err": pool_mean_signed,
            "adv_2d_phi_over_others_dex": adv_vs_other,
            "bidirectional_sign_vs_H0": {
                "h1_log10_obs_over_H0": h1_diffs,
                "h2_log10_obs_over_H0": h2_diffs,
                "h3_log10_obs_over_H0": h3_diffs,
                "h1_all_positive": h1_all_pos,
                "h23_all_negative": h23_all_neg,
            },
            "matched_ND_H2_vs_H3": {
                "cell_log10_H2_over_H3": h23_cell_diffs,
                "rms_diff_dex": h23_cell_rms,
            },
            "ref_repeat_H0_rms_dex": h0_rms,
            "criteria_evaluation": {
                "H_H_abs_target": bool(pass_abs),
                "H_H_margins": bool(pass_margins),
                "H_H_bidirectional_sign": bool(pass_bidir),
                "H_H_matched_ND_parity": bool(pass_h23),
                "H_H_ref_repeat": bool(pass_h0),
                "all_criteria_passed": bool(pass_abs and pass_margins and pass_bidir and pass_h23 and pass_h0),
            },
        }

    wtl_total = {"n_runs": 0, "wins": 0, "ties": 0, "losses": 0, "tie_tol_dex": TIE_TOL_DEX}
    wtl_by_coh: dict[str, dict] = {}
    for r in runs:
        fc = fc_map[r["cohort"]]
        pf = float(fc["pred_full_d25"])
        pt = float(fc["pred_tail_aware"])
        obs = float(r["eps_test_refit_per_entry"])
        ef = abs(math.log10(obs / pf))
        et = abs(math.log10(obs / pt))
        b = wtl_by_coh.setdefault(r["cohort"], {"n_runs": 0, "wins": 0, "ties": 0, "losses": 0})
        wtl_total["n_runs"] += 1
        b["n_runs"] += 1
        if abs(et - ef) <= TIE_TOL_DEX:
            wtl_total["ties"] += 1
            b["ties"] += 1
        elif et < ef:
            wtl_total["wins"] += 1
            b["wins"] += 1
        else:
            wtl_total["losses"] += 1
            b["losses"] += 1
    wtl_total["by_cohort"] = {k: wtl_by_coh[k] for k in sorted(wtl_by_coh)}

    max_parity = max(
        max(r["parity_diffs"]["test_refit_abs_diff"], r["parity_diffs"]["full_ood_abs_diff"], r["parity_diffs"]["eta_abs_diff"])
        for r in runs
    ) if runs else 0.0
    return {
        "cells": cells,
        "h4_factorial_2x2x2": h4_by_bw,
        "geometry_predictor_comparison": geom_eval,
        "tail_vs_d25_scorecard": wtl_total,
        "max_parity_diff": float(max_parity),
        "max_run_frozen_over_refit_ratio": float(max((float(r["frozen_over_refit_ratio"]) for r in runs), default=1.0)),
        "max_per_channel_frozen_over_refit_ratio": float(max((float(r["max_per_channel_frozen_over_refit_ratio"]) for r in runs), default=1.0)),
        "full_ood_frozen_over_refit_min": float(min((float(r["full_ood_frozen_over_refit_ratio"]) for r in runs), default=1.0)),
        "full_ood_frozen_over_refit_max": float(max((float(r["full_ood_frozen_over_refit_ratio"]) for r in runs), default=1.0)),
    }


def merge_shards(paths: list[Path], out_path: Path, project_root: Path | None = None, moments_npz: Path | None = None) -> None:
    lock = verify_lock()
    proj = (project_root or OPEN_DIR.parent).resolve()
    spec_by_id = {c["run_id"]: c for c in lock["cases"]}
    all_runs = []
    seen_ids = set()
    meta_candidates: dict[str, dict[str, dict]] = {}
    host_moments_prov: dict[str, dict] = {}
    shard_moments_shas: set[str] = set()

    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(f"Lock hash mismatch in {p}")
        if doc.get("status") != "PASS":
            raise RuntimeError(f"Shard {p} status={doc.get('status')}")
        sh_mom_sha = str(doc.get("second_moments_npz_sha256") or "")
        if sh_mom_sha:
            shard_moments_shas.add(sh_mom_sha)
        sh_img_meta = doc.get("image_inputs_metadata", {})
        host_tag = str(doc.get("shard") or p.stem)
        if sh_mom_sha:
            host_moments_prov[host_tag] = {
                "shard_file": p.name,
                "second_moments_npz_sha256": sh_mom_sha,
                "mnist_spatial_scale": sh_img_meta.get("mnist_spatial", {}).get("scale"),
                "fmnist_spatial_scale": sh_img_meta.get("fmnist_spatial", {}).get("scale"),
            }
            meta_candidates[sh_mom_sha] = {k: dict(v) for k, v in sh_img_meta.items()}
        for enc, em in sh_img_meta.items():
            for existing_sha, prev_map in meta_candidates.items():
                if enc in prev_map and existing_sha != sh_mom_sha:
                    prev = prev_map[enc]
                    for ek in ("idx_train_gz_sha256", "idx_test_gz_sha256", "n_train_pool", "n_test_pool", "pairing_rule"):
                        if em.get(ek) != prev.get(ek):
                            raise RuntimeError(f"Metadata mismatch {enc}.{ek}: {em.get(ek)} != {prev.get(ek)}")
        for r in doc["runs"]:
            rid = r["run_id"]
            if rid in seen_ids:
                raise RuntimeError(f"Duplicate run_id {rid}")
            if rid not in spec_by_id:
                raise RuntimeError(f"Unexpected run_id {rid}")
            if not _case_matches(r, spec_by_id[rid]):
                raise RuntimeError(f"Config mismatch on {rid}")
            npz_p = proj / r["optics_npz_relpath"]
            if not npz_p.is_file():
                raise FileNotFoundError(f"Missing archived optics file {npz_p}")
            if _sha256_file(npz_p) != r["optics_npz_sha256"]:
                raise RuntimeError(f"SHA mismatch on {npz_p}")
            seen_ids.add(rid)
            all_runs.append(r)

    missing = sorted(set(spec_by_id) - seen_ids)
    if missing or len(all_runs) != len(spec_by_id):
        raise RuntimeError(f"Incomplete merge: {len(all_runs)}/{len(spec_by_id)}; missing={missing[:5]}")

    moments_local = (moments_npz or MOMENTS_NPZ).resolve()
    assert moments_local.is_file(), f"Missing {moments_local}"
    ref_moments_sha = _sha256_file(moments_local)
    if shard_moments_shas and ref_moments_sha not in shard_moments_shas:
        raise RuntimeError(f"Step-8H moments SHA {ref_moments_sha} not in {sorted(shard_moments_shas)}")
    if ref_moments_sha not in meta_candidates:
        raise RuntimeError(f"Canonical Step-8H moments SHA {ref_moments_sha} has no matching shard metadata")
    merged_img_meta = meta_candidates[ref_moments_sha]
    canonical_hosts = [h for h, hv in host_moments_prov.items() if hv["second_moments_npz_sha256"] == ref_moments_sha]

    merged = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": lock["lock_sha256"],
        "n_runs": len(all_runs),
        "second_moments_npz_relpath": _rel_or_abs(moments_local, proj),
        "second_moments_npz_sha256": ref_moments_sha,
        "canonical_moments_host": canonical_hosts[0] if canonical_hosts else None,
        "host_moments_provenance": host_moments_prov,
        "image_inputs_metadata": merged_img_meta,
        "summary": summarize_runs(all_runs, lock),
        "runs": sorted(all_runs, key=lambda r: (r["cohort"], r["K"], r["M_layer"], r["W"], r["loss_precision"], r["loss_eps"], r["band_width"], r["seed"])),
    }
    atomic_write_json(out_path, merged)
    print(f"[S8H] Merged all {len(all_runs)}/{len(spec_by_id)} runs -> {out_path}", flush=True)


def score_only(json_path: Path) -> None:
    lock = verify_lock()
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if doc.get("lock_sha256") != lock["lock_sha256"]:
        raise RuntimeError("Lock hash mismatch in score_only")
    summ = summarize_runs(doc["runs"], lock)
    print(json.dumps(summ.get("geometry_predictor_comparison", {}), indent=2))
    print(json.dumps(summ.get("h4_factorial_2x2x2", {}), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create_lock", "--build_lock", dest="create_lock", action="store_true")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--shard", choices=("alex", "cagatay", "all"), default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--archive_dir", type=Path, default=None)
    ap.add_argument("--moments_npz", type=Path, default=None)
    ap.add_argument("--dataset_cache_dir", type=Path, default=None)
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--merge_out", type=Path, default=RES_STEP8_DIR / "image_bw_step8h_2d_scaling.json")
    args = ap.parse_args()

    if args.create_lock:
        lp = create_lock(dataset_cache_dir=args.dataset_cache_dir)
        doc = verify_lock()
        print(f"LOCK CREATED: {lp} | n_cases={doc['n_cases']} | lock_sha256={doc['lock_sha256']}", flush=True)
        return
    if args.score_only:
        score_only(args.out_json or args.merge_out)
        return
    if args.merge:
        merge_shards(args.merge, args.merge_out, moments_npz=args.moments_npz)
        return
    if args.shard is None:
        raise SystemExit("Pass --create_lock, --score_only, --merge ..., or --shard {alex,cagatay,all}")
    out_p = args.out_json or (RES_STEP8_DIR / f"image_bw_step8h_2d_scaling_{args.shard}.json")
    run_shard(
        args.shard,
        args.gpu,
        args.min_free_gb,
        out_p,
        dataset_cache_dir=args.dataset_cache_dir,
        archive_dir=args.archive_dir,
        moments_npz=args.moments_npz,
    )


if __name__ == "__main__":
    main()
