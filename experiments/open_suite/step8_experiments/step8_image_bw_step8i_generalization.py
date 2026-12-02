#!/usr/bin/env python3
"""Step-8I: Prospective cross-seed, off-node 2D, unseen-corpus (KMNIST), and causal floor generalization.

Cohorts (48 runs across rtx5090_shard [36] & rtx4090_shard [12], B=8, E=50):
  - I1 ( 9 runs, rtx5090_shard): mnist_spatial, K=12, M=60, W=15 (N/D=2.3040), seeds 401-403 (paired with Step-8H H2/H3)
  - I2 (12 runs, rtx5090_shard): mnist_spatial, K= 9, M=54, W=12 (N/D=1.7496), unseen seeds 501-503, off-node Phi {2.40,5.04,8.32,12.00}
  - I3a(12 runs, rtx5090_shard): kmnist_spatial, K= 8, M=60, W=15 (N/D=1.5360), unseen seeds 501-503, BW {0.05,0.10,0.175,0.30}
  - I3b( 3 runs, rtx5090_shard): kmnist_spatial, K= 9, M=54, W=12 (N/D=1.7496), unseen seeds 501-503, off-node Phi 5.04
  - I4 (12 runs, rtx4090_shard): mnist_spatial, K= 8, M=60, W=15 (N/D=1.5360), seeds 401-403 (paired with Step-8H H4), BW {0.04,0.08} x {1e-10,1e-30}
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

LOCK_PATH = RES_STEP8_DIR / "image_bw_step8i_generalization_lock.json"
ARCHIVE_DIR = RES_STEP8_DIR / "archived_image_optics_step8i"
MOMENTS_NPZ = ARCHIVE_DIR / "step8i_second_moments.npz"

A_N = -3.892009231496852
ALPHA_N = 2.754727322807301
N_OVER_D_REF = (8 * 60 * 60) / float(2 * 625 * 15)  # 1.536 exact
B_BIT = 8
SEEDS_H_PAIRED = (401, 402, 403)
SEEDS_I_NEW = (501, 502, 503)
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
        shard_name: str,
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
                "shard": shard_name,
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

    # I1 (9 runs, rtx5090_shard): G1 geometry (K=12, M=60, W=15, N/D=2.3040) on exact same seeds 401-403 as H2/H3
    for phi in (3.2, 4.48, 5.6):
        bw = phi * 15.0 / float(12 * 60)
        for s in SEEDS_H_PAIRED:
            add_case(
                "I1_paired_G1_K12_M60_W15",
                "rtx5090_shard",
                f"s8i_I1_K12_M60_W15_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                12, 60, 15, bw, 1e-10, "complex64", s,
            )

    # I2 (12 runs, rtx5090_shard): off-node 2D capacity/Phi test at K=9, M=54, W=12 (N/D=1.7496), unseen seeds 501-503
    for phi in (2.40, 5.04, 8.32, 12.00):
        bw = phi * 12.0 / float(9 * 54)
        for s in SEEDS_I_NEW:
            add_case(
                "I2_offnode_K9_M54_W12",
                "rtx5090_shard",
                f"s8i_I2_K9_M54_W12_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                9, 54, 12, bw, 1e-10, "complex64", s,
            )

    # I3a (12 runs, rtx5090_shard): completely unseen KMNIST corpus on ref K=8, M=60, W=15, seeds 501-503
    for bw in (0.05, 0.10, 0.175, 0.30):
        for s in SEEDS_I_NEW:
            add_case(
                "I3a_kmnist_bw_K8_M60_W15",
                "rtx5090_shard",
                f"s8i_I3a_kmnist_M60_W15_bw{_bw_tag(bw)}_s{s}",
                "kmnist_spatial",
                8, 60, 15, bw, 1e-10, "complex64", s,
            )

    # I3b (3 runs, rtx5090_shard): unseen KMNIST corpus at off-node K=9, M=54, W=12, Phi=5.04, seeds 501-503
    bw_i3b = 5.04 * 12.0 / float(9 * 54)
    for s in SEEDS_I_NEW:
        add_case(
            "I3b_kmnist_offnode_K9_M54_W12",
            "rtx5090_shard",
            f"s8i_I3b_kmnist_K9_M54_W12_phi5p04_s{s}",
            "kmnist_spatial",
            9, 54, 12, bw_i3b, 1e-10, "complex64", s,
        )

    # I4 (12 runs, rtx4090_shard): paired GPU/seed/BW/c64 causal floor control K=8, M=60, W=15 vs H4 K=10, M=48, W=12
    for bw in (0.04, 0.08):
        for arm_tag, eps_val in (("c64_e10", 1e-10), ("c64_e30", 1e-30)):
            for s in SEEDS_H_PAIRED:
                add_case(
                    "I4_floor_geom_ctrl_K8_M60_W15",
                    "rtx4090_shard",
                    f"s8i_I4_{arm_tag}_K8_M60_W15_bw{_bw_tag(bw)}_s{s}",
                    "mnist_spatial",
                    8, 60, 15, bw, eps_val, "complex64", s,
                )

    assert len(cases) == 48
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
    s8h_lock = json.loads((RES_STEP8_DIR / "image_bw_step8h_2d_scaling_lock.json").read_text(encoding="utf-8"))
    hist = s8h_lock["historical_test_refit_prior_M60_W15_seeds_0_1_2"]
    return {
        "lineage_note": (
            "Same historical K=8, M=60, W=15 (N/D=1.5360 exact) seeds 0,1,2 reference curve as Step-8H. "
            "Step-8I tests paired same-seed (401-403) G1 vs H2/H3, unseen-seed (501-503) off-node 2D Phi={2.40,5.04,8.32,12.00} at K=9,M=54,W=12, "
            "unseen KMNIST image corpus (zero prior reuse), and paired RTX 4090 K=8,M=60,W=15 vs H4 causal floor controls."
        ),
        "mnist_spatial_8pt": hist["mnist_spatial_8pt"],
    }


def create_lock(dataset_cache_dir: Path | None = None) -> Path:
    ensure_step8_dir()
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")

    cases = _build_cases_spec()
    train_spectra = {}
    for enc in ("mnist_spatial", "kmnist_spatial"):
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
        ("I1_paired_G1_K12_M60_W15", "mnist_spatial", 12, 60, 15),
        ("I2_offnode_K9_M54_W12", "mnist_spatial", 9, 54, 12),
        ("I3a_kmnist_bw_K8_M60_W15", "kmnist_spatial", 8, 60, 15),
        ("I3b_kmnist_offnode_K9_M54_W12", "kmnist_spatial", 9, 54, 12),
        ("I4_floor_geom_ctrl_K8_M60_W15", "mnist_spatial", 8, 60, 15),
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
        ("I1_paired_G1_K12_M60_W15", [3.2, 4.48, 5.6], 12, 60, 15),
        ("I2_offnode_K9_M54_W12", [2.40, 5.04, 8.32, 12.00], 9, 54, 12),
        ("I3a_kmnist_bw_K8_M60_W15", [1.60, 3.20, 5.60, 9.60], 8, 60, 15),
        ("I3b_kmnist_offnode_K9_M54_W12", [5.04], 9, 54, 12),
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
                "is_interior_offnode": bool(min(xs_phi) < ph < max(xs_phi) and all(abs(ph - xr) > 1e-6 for xr in xs_phi)),
                "is_upper_extrapolated": bool(ph > max(xs_phi) + 1e-6),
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
        "schema_version": "step8i_image_bw_generalization_lock_v1",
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
            "primary_interpolation_rule": "linear-x vs log10(MSE) with constant endpoint clamping (zero refitted parameters on Step-8I); sensitivity_log_log_extrapolation stored separately.",
            "H_I_offnode_2d_interp": {
                "statement": "On I2_offnode_K9_M54_W12 (unseen seeds 501-503, new N/D=1.7496), across the 3 interior off-node Phi_raw values {2.40, 5.04, 8.32} not equal to any 8-pt reference node, frozen pred_2d_phi_raw achieves RMS <= 0.35 dex and beats pred_1d_phi_raw; Phi=12.00 (>9.60) is separately recorded under constant-clamped vs pred_full_d25 comparison.",
                "interior_phis": [2.40, 5.04, 8.32],
                "max_rms_dex_2d_phi_raw": 0.35,
            },
            "H_I_kmnist_bw_sweep": {
                "statement": "On previously unseen KMNIST spatial (I3a_kmnist_bw_K8_M60_W15, seeds 501-503), widening BW from 0.05 to 0.30 reduces test MSE by >= 100x on all 3 seeds, BW=0.30 mean MSE satisfies <= 1.5 * pred_full_d25 (5.897e-5), and max same-encoding frozen_over_refit_ratio across all 15 KMNIST runs is < 1.005 (+0.5%).",
                "min_seed_drop_ratio": 100.0,
                "max_bw030_over_d25_ratio": 1.5,
                "max_frozen_shift_pct": 0.5,
            },
            "H_I_diagnostics_recorded": {
                "statement": "Quantitatively record without post-hoc threshold tuning: (1) I1 paired G1 vs H2/H3 on exact shared seeds 401-403 & cross-seed G1 (301-303) repeatability; (2) zero-refit MNIST->KMNIST cross-corpus RMS across I3a+I3b; (3) I4 (K=8,M=60,W=15) vs H4 (K=10,M=48,W=12) matched-GPU/seed/BW/c64 causal floor MSE & eta_FOV effects.",
            },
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
    for enc in ("mnist_spatial", "kmnist_spatial"):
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
    assigned = [c for c in lock["cases"] if shard == "all" or c["shard"] == shard]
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
    eff_moments_npz = moments_npz.resolve() if moments_npz is not None else (eff_archive_dir / "step8i_second_moments.npz")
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
                    "cohort", "shard", "run_id", "input_dist", "K", "M_layer", "W", "B",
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
                f"[S8I {idx}/{len(assigned)}] {rid}: refit={eps_test_refit:.4e} | full={eps_full_ood:.4e} | "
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
    with np.load(eff_moments_npz) as mzd:
        s_map = {
            enc: (
                torch.from_numpy(mzd[f"sigma_train_{enc}_c128"]).to(dtype=torch.complex128),
                torch.from_numpy(mzd[f"sigma_test_{enc}_c128"]).to(dtype=torch.complex128),
            )
            for enc in ("mnist_spatial", "kmnist_spatial")
        }
    for rec in runs_out:
        s_tr_cpu, s_te_cpu = s_map[rec["input_dist"]]
        _verify_cached_run_against_moments(rec, eff_archive_dir / f"{rec['run_id']}.npz", s_tr_cpu, s_te_cpu)

    summary = summarize_runs(runs_out, lock, is_shard=(shard != "all"))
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
    print(f"[S8I] COMPLETE shard={shard} ({len(runs_out)} runs) -> {out_json.name}", flush=True)


def summarize_runs(runs: list[dict], lock: dict, res_dir: Path = RES_STEP8_DIR, is_shard: bool = False) -> dict:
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

    pred_keys = (
        "pred_1d_phi_raw", "pred_1d_bw_over_m", "pred_1d_bw", "pred_1d_adj_spacing",
        "pred_2d_phi_raw", "pred_2d_bw_over_m", "pred_2d_bw", "pred_2d_adj_spacing",
    )
    geom_eval = {}
    for coh_k in ("I1_paired_G1_K12_M60_W15", "I2_offnode_K9_M54_W12", "I3a_kmnist_bw_K8_M60_W15", "I3b_kmnist_offnode_K9_M54_W12"):
        pred_rows = lock["predeclared_geometry_interpolations"][coh_k]
        sub = [r for r in runs if r["cohort"] == coh_k]
        if len(sub) != 3 * len(pred_rows):
            continue
        row_eval = []
        for pr in pred_rows:
            ph = float(pr["phi_spec_raw"])
            rs_ph = sorted([r for r in sub if abs(float(r["phi_spec_raw"]) - ph) < 1e-6], key=lambda x: int(x["seed"]))
            obs = sum(float(r["eps_test_refit_per_entry"]) for r in rs_ph) / len(rs_ph)
            errs = {pk: math.log10(obs / float(pr[pk])) for pk in pred_keys}
            sens = pr["sensitivity_log_log_extrapolation"]
            errs_ll = {pk: math.log10(obs / float(sens[pk])) for pk in pred_keys}
            row_eval.append({
                "cohort": coh_k,
                "phi_spec_raw": ph,
                "is_interior_offnode": bool(pr["is_interior_offnode"]),
                "is_upper_extrapolated": bool(pr["is_upper_extrapolated"]),
                "obs_mean": obs,
                "eta_fov_mean": sum(float(r["eta_fov_mean"]) for r in rs_ph) / len(rs_ph),
                "seed_obs": {str(r["seed"]): float(r["eps_test_refit_per_entry"]) for r in rs_ph},
                "preds": {pk: float(pr[pk]) for pk in pred_keys},
                "log10_errs": errs,
                "log10_errs_sensitivity_loglog": errs_ll,
                "clamped_flags": pr["clamped_flags"],
            })
        rms_all = {pk: math.sqrt(sum(r["log10_errs"][pk] ** 2 for r in row_eval) / len(row_eval)) for pk in pred_keys}
        rms_ll = {pk: math.sqrt(sum(r["log10_errs_sensitivity_loglog"][pk] ** 2 for r in row_eval) / len(row_eval)) for pk in pred_keys}
        blk = {
            "rows": row_eval,
            "rms_dex": rms_all,
            "rms_dex_sensitivity_loglog": rms_ll,
            "mean_signed_err": {pk: sum(r["log10_errs"][pk] for r in row_eval) / len(row_eval) for pk in pred_keys},
        }
        if coh_k == "I2_offnode_K9_M54_W12":
            int_rows = [r for r in row_eval if r["is_interior_offnode"]]
            if int_rows:
                blk["interior_3pt_rms_dex"] = {
                    pk: math.sqrt(sum(r["log10_errs"][pk] ** 2 for r in int_rows) / len(int_rows))
                    for pk in pred_keys
                }
                blk["interior_3pt_rms_loglog"] = {
                    pk: math.sqrt(sum(r["log10_errs_sensitivity_loglog"][pk] ** 2 for r in int_rows) / len(int_rows))
                    for pk in pred_keys
                }
        geom_eval[coh_k] = blk

    # KMNIST (I3a + I3b) combined transfer + BW sweep criterion
    kmnist_eval = {}
    if "I3a_kmnist_bw_K8_M60_W15" in geom_eval:
        sub_3a = [r for r in runs if r["cohort"] == "I3a_kmnist_bw_K8_M60_W15"]
        sub_3 = [r for r in runs if r["cohort"] in ("I3a_kmnist_bw_K8_M60_W15", "I3b_kmnist_offnode_K9_M54_W12")]
        by_seed_bw: dict[int, dict[float, float]] = {}
        for r in sub_3a:
            by_seed_bw.setdefault(int(r["seed"]), {})[round(float(r["band_width"]), 4)] = float(r["eps_test_refit_per_entry"])
        seed_drops = {str(s): by_seed_bw[s][0.05] / by_seed_bw[s][0.3] for s in sorted(by_seed_bw)}
        bw030_vals = [by_seed_bw[s][0.3] for s in sorted(by_seed_bw)]
        bw030_mean = sum(bw030_vals) / len(bw030_vals)
        d25_kmnist = float(fc_map["I3a_kmnist_bw_K8_M60_W15"]["pred_full_d25"])
        max_froz_k_pct = (max(float(r["frozen_over_refit_ratio"]) for r in sub_3) - 1.0) * 100.0
        k_rows = geom_eval["I3a_kmnist_bw_K8_M60_W15"]["rows"] + geom_eval.get("I3b_kmnist_offnode_K9_M54_W12", {}).get("rows", [])
        k_5pt_rms = {pk: math.sqrt(sum(r["log10_errs"][pk] ** 2 for r in k_rows) / len(k_rows)) for pk in pred_keys}
        crit_k = lock["predeclared_criteria"]["H_I_kmnist_bw_sweep"]
        kmnist_eval = {
            "bw_005_to_030_seed_drop_ratios": seed_drops,
            "min_seed_drop_ratio": min(seed_drops.values()),
            "bw_030_mean": bw030_mean,
            "bw_030_over_d25": bw030_mean / d25_kmnist,
            "max_frozen_shift_pct": max_froz_k_pct,
            "zero_refit_5pt_rms_dex": k_5pt_rms,
            "pass_kmnist_bw_sweep": bool(
                min(seed_drops.values()) >= float(crit_k["min_seed_drop_ratio"])
                and (bw030_mean / d25_kmnist) <= float(crit_k["max_bw030_over_d25_ratio"])
                and max_froz_k_pct < float(crit_k["max_frozen_shift_pct"])
            ),
        }

    # I4 RTX 4090 floor control summary + causal contrast vs Step-8H H4 if merged JSON present
    i4_runs = [r for r in runs if r["cohort"] == "I4_floor_geom_ctrl_K8_M60_W15"]
    i4_by_bw = {}
    for bw_val, bw_lbl in ((0.04, "bw0p04_phi1p28"), (0.08, "bw0p08_phi2p56")):
        sub_bw = [r for r in i4_runs if abs(float(r["band_width"]) - bw_val) <= 1e-6]
        if not sub_bw:
            continue
        arms = {}
        for eps_val, tag in ((1e-10, "c64_e10"), (1e-30, "c64_e30")):
            sub = [r for r in sub_bw if abs(float(r["loss_eps"]) - eps_val) <= 1e-40]
            if sub:
                arms[tag] = {
                    "n_runs": len(sub),
                    "mse_mean": sum(float(r["eps_test_refit_per_entry"]) for r in sub) / len(sub),
                    "mse_by_seed": {str(r["seed"]): float(r["eps_test_refit_per_entry"]) for r in sorted(sub, key=lambda x: x["seed"])},
                    "eta_fov_mean": sum(float(r["eta_fov_mean"]) for r in sub) / len(sub),
                    "eta_by_seed": {str(r["seed"]): float(r["eta_fov_mean"]) for r in sorted(sub, key=lambda x: x["seed"])},
                    "clamp_events_by_seed": {
                        str(r["seed"]): f"{r['clamp_telemetry']['total_clamp_events']}/{r['clamp_telemetry']['total_sample_channels']}"
                        for r in sorted(sub, key=lambda x: x["seed"])
                    },
                }
        contrast = {}
        if "c64_e10" in arms and "c64_e30" in arms:
            a10, a30 = arms["c64_e10"], arms["c64_e30"]
            per_seed = {s: 100.0 * (a30["mse_by_seed"][s] / a10["mse_by_seed"][s] - 1.0) for s in sorted(a10["mse_by_seed"])}
            contrast = {
                "mean_ratio_pct": 100.0 * (a30["mse_mean"] / a10["mse_mean"] - 1.0),
                "per_seed_pct": per_seed,
                "eta_drop_e10_over_e30": a10["eta_fov_mean"] / max(a30["eta_fov_mean"], 1e-30),
            }
        i4_by_bw[bw_lbl] = {"arms": arms, "floor_contrast_c64": contrast}

    # Cross-stage diagnostics when Step-8G & Step-8H merged files exist locally
    cross_stage = {}
    s8g_p = res_dir / "image_bw_step8g_identifiability.json"
    s8h_p = res_dir / "image_bw_step8h_2d_scaling.json"
    if "I1_paired_G1_K12_M60_W15" in geom_eval and s8h_p.is_file():
        s8h_doc = json.loads(s8h_p.read_text(encoding="utf-8"))
        i1_by_ps = {(round(float(r["phi_spec_raw"]), 4), int(r["seed"])): r for r in runs if r["cohort"] == "I1_paired_G1_K12_M60_W15"}
        h2_by_ps = {(round(float(r["phi_spec_raw"]), 4), int(r["seed"])): r for r in s8h_doc["runs"] if r["cohort"] == "H2_highND_K8_M60_W10"}
        h3_by_ps = {(round(float(r["phi_spec_raw"]), 4), int(r["seed"])): r for r in s8h_doc["runs"] if r["cohort"] == "H3_highND_K10_M48_W8"}
        g1_mean_by_p = {}
        if s8g_p.is_file():
            s8g_doc = json.loads(s8g_p.read_text(encoding="utf-8"))
            for r in s8g_doc["runs"]:
                if r["cohort"] == "G1_geom_K12_M60_W15":
                    g1_mean_by_p.setdefault(round(float(r["phi_spec_raw"]), 4), []).append(float(r["eps_test_refit_per_entry"]))
        paired_nd2304 = {}
        for ph in (3.2, 4.48, 5.6):
            ph_k = round(ph, 4)
            i1_m = sum(float(i1_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) for s in SEEDS_H_PAIRED) / 3.0
            h2_m = sum(float(h2_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) for s in SEEDS_H_PAIRED) / 3.0
            h3_m = sum(float(h3_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) for s in SEEDS_H_PAIRED) / 3.0
            i1_eta = sum(float(i1_by_ps[(ph_k, s)]["eta_fov_mean"]) for s in SEEDS_H_PAIRED) / 3.0
            h2_eta = sum(float(h2_by_ps[(ph_k, s)]["eta_fov_mean"]) for s in SEEDS_H_PAIRED) / 3.0
            h3_eta = sum(float(h3_by_ps[(ph_k, s)]["eta_fov_mean"]) for s in SEEDS_H_PAIRED) / 3.0
            paired_nd2304[f"phi_{_phi_tag(ph)}"] = {
                "i1_mean": i1_m,
                "h2_mean": h2_m,
                "h3_mean": h3_m,
                "g1_hist_mean": (sum(g1_mean_by_p[ph_k]) / len(g1_mean_by_p[ph_k])) if ph_k in g1_mean_by_p else None,
                "i1_over_h2": i1_m / h2_m,
                "i1_over_h3": i1_m / h3_m,
                "i1_over_g1_hist": (i1_m / (sum(g1_mean_by_p[ph_k]) / len(g1_mean_by_p[ph_k]))) if ph_k in g1_mean_by_p else None,
                "paired_seed_i1_over_h2": {str(s): float(i1_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) / float(h2_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) for s in SEEDS_H_PAIRED},
                "paired_seed_i1_over_h3": {str(s): float(i1_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) / float(h3_by_ps[(ph_k, s)]["eps_test_refit_per_entry"]) for s in SEEDS_H_PAIRED},
                "i1_eta_fov_mean": i1_eta,
                "h2_eta_fov_mean": h2_eta,
                "h3_eta_fov_mean": h3_eta,
            }
        rms_i1_h2 = math.sqrt(sum(math.log10(v["i1_over_h2"]) ** 2 for v in paired_nd2304.values()) / 3.0)
        rms_i1_h3 = math.sqrt(sum(math.log10(v["i1_over_h3"]) ** 2 for v in paired_nd2304.values()) / 3.0)
        rms_i1_g1 = (
            math.sqrt(sum(math.log10(v["i1_over_g1_hist"]) ** 2 for v in paired_nd2304.values()) / 3.0)
            if all(v["i1_over_g1_hist"] is not None for v in paired_nd2304.values())
            else None
        )
        cross_stage["paired_ND2304_I1_H2_H3_G1"] = {
            "by_phi": paired_nd2304,
            "rms_diff_i1_vs_h2_dex": rms_i1_h2,
            "rms_diff_i1_vs_h3_dex": rms_i1_h3,
            "rms_diff_i1_vs_g1_hist_dex": rms_i1_g1,
        }
    if i4_by_bw and s8h_p.is_file():
        s8h_doc = json.loads(s8h_p.read_text(encoding="utf-8"))
        h4_runs = [r for r in s8h_doc.get("runs", []) if r.get("cohort") == "H4_floor_bw_K10_M48_W12"]
        h4_raw_c64 = {}
        for bw_val, bw_lbl in ((0.04, "bw0p04"), (0.08, "bw0p08")):
            sub_h4 = [r for r in h4_runs if abs(float(r["band_width"]) - bw_val) <= 1e-6 and str(r.get("loss_precision")) == "complex64"]
            r10 = {str(r["seed"]): r for r in sub_h4 if abs(float(r["loss_eps"]) - 1e-10) <= 1e-15}
            r30 = {str(r["seed"]): r for r in sub_h4 if abs(float(r["loss_eps"]) - 1e-30) <= 1e-40}
            if r10 and r30 and set(r10) == set(r30):
                skeys = sorted(r10)
                m10 = sum(float(r10[s]["eps_test_refit_per_entry"]) for s in skeys) / len(skeys)
                m30 = sum(float(r30[s]["eps_test_refit_per_entry"]) for s in skeys) / len(skeys)
                e10 = sum(float(r10[s]["eta_fov_mean"]) for s in skeys) / len(skeys)
                e30 = sum(float(r30[s]["eta_fov_mean"]) for s in skeys) / len(skeys)
                h4_raw_c64[bw_lbl] = {
                    "per_seed_pct": {
                        s: 100.0 * (float(r30[s]["eps_test_refit_per_entry"]) / float(r10[s]["eps_test_refit_per_entry"]) - 1.0)
                        for s in skeys
                    },
                    "mean_ratio_pct": 100.0 * (m30 / m10 - 1.0),
                    "eta_fov_ratio_a_over_b": e30 / max(e10, 1e-30),
                }
        if "bw0p04" in h4_raw_c64 and "bw0p08" in h4_raw_c64:
            cross_stage["causal_floor_I4_vs_H4_rtx4090_c64"] = {
                "bw0p04": {
                    "I4_K8M60W15": i4_by_bw.get("bw0p04_phi1p28", {}).get("floor_contrast_c64", {}),
                    "H4_K10M48W12": h4_raw_c64["bw0p04"],
                },
                "bw0p08": {
                    "I4_K8M60W15": i4_by_bw.get("bw0p08_phi2p56", {}).get("floor_contrast_c64", {}),
                    "H4_K10M48W12": h4_raw_c64["bw0p08"],
                },
            }

    pass_i2 = None
    if "I2_offnode_K9_M54_W12" in geom_eval:
        crit_i2 = lock["predeclared_criteria"]["H_I_offnode_2d_interp"]
        i2_int = geom_eval["I2_offnode_K9_M54_W12"]["interior_3pt_rms_dex"]
        pass_i2 = bool(
            i2_int["pred_2d_phi_raw"] <= float(crit_i2["max_rms_dex_2d_phi_raw"])
            and i2_int["pred_2d_phi_raw"] < i2_int["pred_1d_phi_raw"]
        )
    pass_k = bool(kmnist_eval["pass_kmnist_bw_sweep"]) if kmnist_eval else None
    has_diag_i1 = bool(cross_stage.get("paired_ND2304_I1_H2_H3_G1"))
    has_diag_i4 = bool(
        i4_by_bw.get("bw0p04_phi1p28", {}).get("floor_contrast_c64")
        and i4_by_bw.get("bw0p08_phi2p56", {}).get("floor_contrast_c64")
    )
    has_diag_i4_h4 = bool(
        cross_stage.get("causal_floor_I4_vs_H4_rtx4090_c64", {}).get("bw0p04", {}).get("H4_K10M48W12")
        and cross_stage.get("causal_floor_I4_vs_H4_rtx4090_c64", {}).get("bw0p08", {}).get("H4_K10M48W12")
    )
    pass_diag = bool(has_diag_i1 and has_diag_i4 and has_diag_i4_h4)
    is_complete = (not is_shard) and (len(runs) == int(lock["n_cases"]))
    if is_complete and (pass_i2 is not None) and (pass_k is not None):
        criteria_eval = {
            "evaluation_scope": "COMPLETE_MERGED",
            "H_I_offnode_2d_interp": pass_i2,
            "H_I_kmnist_bw_sweep": pass_k,
            "H_I_diagnostics_recorded": pass_diag,
            "quantitative_gates_passed": bool(pass_i2 and pass_k),
            "all_predeclared_gates_passed": bool(pass_i2 and pass_k and pass_diag),
        }
    else:
        q_pass = bool(pass_i2 and pass_k) if (pass_i2 is not None and pass_k is not None) else None
        criteria_eval = {
            "evaluation_scope": "PARTIAL_SHARD_PENDING_MERGE",
            "H_I_offnode_2d_interp": pass_i2,
            "H_I_kmnist_bw_sweep": pass_k,
            "H_I_diagnostics_recorded": pass_diag,
            "quantitative_gates_passed": q_pass,
            "all_predeclared_gates_passed": None,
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
        "geometry_predictor_comparison": geom_eval,
        "kmnist_evaluation": kmnist_eval,
        "i4_floor_control": i4_by_bw,
        "cross_stage_diagnostics": cross_stage,
        "criteria_evaluation": criteria_eval,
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
    shard_moments_prov: dict[str, dict] = {}
    shard_moments_shas: set[str] = set()
    shard_completed_times: list[str] = []

    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("completed_at_utc"):
            shard_completed_times.append(str(doc["completed_at_utc"]))
        if doc.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(f"Lock hash mismatch in {p}")
        if doc.get("status") != "PASS":
            raise RuntimeError(f"Shard {p} status={doc.get('status')}")
        sh_mom_sha = str(doc.get("second_moments_npz_sha256") or "")
        if sh_mom_sha:
            shard_moments_shas.add(sh_mom_sha)
        sh_img_meta = doc.get("image_inputs_metadata", {})
        shard_tag = str(doc.get("shard") or p.stem)
        if sh_mom_sha:
            shard_moments_prov[shard_tag] = {
                "shard_file": p.name,
                "second_moments_npz_sha256": sh_mom_sha,
                "mnist_spatial_scale": sh_img_meta.get("mnist_spatial", {}).get("scale"),
                "kmnist_spatial_scale": sh_img_meta.get("kmnist_spatial", {}).get("scale"),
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
        raise RuntimeError(f"Step-8I moments SHA {ref_moments_sha} not in {sorted(shard_moments_shas)}")
    if ref_moments_sha not in meta_candidates:
        raise RuntimeError(f"Canonical Step-8I moments SHA {ref_moments_sha} has no matching shard metadata")
    merged_img_meta = meta_candidates[ref_moments_sha]
    canonical_shards = [h for h, hv in shard_moments_prov.items() if hv["second_moments_npz_sha256"] == ref_moments_sha]

    res_dir = out_path.resolve().parent
    resum_ts = timestamp_utc()
    orig_completed_ts = max(shard_completed_times) if shard_completed_times else resum_ts
    merged = {
        "status": "PASS",
        "generated_at_utc": resum_ts,
        "last_resummarized_at_utc": resum_ts,
        "completed_at_utc": orig_completed_ts,
        "shard_completed_at_utc": sorted(shard_completed_times),
        "lock_sha256": lock["lock_sha256"],
        "n_runs": len(all_runs),
        "second_moments_npz_relpath": _rel_or_abs(moments_local, proj),
        "second_moments_npz_sha256": ref_moments_sha,
        "canonical_moments_shard": canonical_shards[0] if canonical_shards else None,
        "shard_moments_provenance": shard_moments_prov,
        "image_inputs_metadata": merged_img_meta,
        "summary": summarize_runs(all_runs, lock, res_dir=res_dir, is_shard=False),
        "runs": sorted(all_runs, key=lambda r: (r["cohort"], r["K"], r["M_layer"], r["W"], r["loss_precision"], r["loss_eps"], r["band_width"], r["seed"])),
    }
    atomic_write_json(out_path, merged)
    print(f"[S8I] Merged all {len(all_runs)}/{len(spec_by_id)} runs -> {out_path}", flush=True)


def score_only(json_path: Path) -> None:
    lock = verify_lock()
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if doc.get("lock_sha256") != lock["lock_sha256"]:
        raise RuntimeError("Lock hash mismatch in score_only")
    summ = summarize_runs(
        doc["runs"],
        lock,
        res_dir=json_path.resolve().parent,
        is_shard=(len(doc.get("runs", [])) != int(lock["n_cases"])),
    )
    print(json.dumps({
        "criteria_evaluation": summ.get("criteria_evaluation", {}),
        "I2_offnode_3pt": summ.get("geometry_predictor_comparison", {}).get("I2_offnode_K9_M54_W12", {}).get("interior_3pt_rms_dex", {}),
        "kmnist_evaluation": summ.get("kmnist_evaluation", {}),
        "cross_stage_diagnostics": summ.get("cross_stage_diagnostics", {}),
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create_lock", "--build_lock", "--make_lock", dest="create_lock", action="store_true")
    ap.add_argument("--run_shard", action="store_true")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--shard", choices=("rtx5090_shard", "rtx4090_shard", "all"), default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--archive_dir", type=Path, default=None)
    ap.add_argument("--moments_npz", type=Path, default=None)
    ap.add_argument("--dataset_cache_dir", type=Path, default=None)
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--merge_out", type=Path, default=RES_STEP8_DIR / "image_bw_step8i_generalization.json")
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
        raise SystemExit("Pass --create_lock, --score_only, --merge ..., or --shard {rtx5090_shard,rtx4090_shard,all}")
    out_p = args.out_json or (RES_STEP8_DIR / f"image_bw_step8i_generalization_{args.shard}.json")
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
