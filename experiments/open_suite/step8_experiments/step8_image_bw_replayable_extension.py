#!/usr/bin/env python3
"""Step-8E: Pre-locked, CPU-replayable real-image bandwidth, cross-geometry, and clamp-telemetry extension.

Cohorts (36 total trained runs across alex RTX 5090 & cagatay RTX 4090):
  - E1 (12 runs): fmnist_spatial at (K=8, M=60, W=15, B=8, loss_eps=1e-10), BW in {0.05, 0.10, 0.175, 0.30}, seeds {0,1,2}
  - E2 ( 9 runs): mnist_spatial cross-geometry (K=8, M=48, W=10, B=8, N/D=1.47456), matched Phi_raw in {3.20, 5.60, 9.60}, seeds {0,1,2}
  - E3 ( 6 runs): mnist_spatial at (K=8, M=60, W=15, B=8, loss_eps=1e-10), BW in {0.14, 0.22} (Phi_raw in {4.48, 7.04}), seeds {0,1,2}
  - E4 ( 6 runs): mnist_spatial low-clamp control at (K=8, M=60, W=15, B=8, loss_eps=1e-30), BW in {0.05, 0.175}, seeds {0,1,2}
  - E5 ( 3 runs): fmnist_pca_complex replayable optics anchors at (K=8, M=60, W=15, B=8, loss_eps=1e-10), BW in {0.05, 0.175, 0.30}, seed 0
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

LOCK_PATH = RES_STEP8_DIR / "image_bw_replayable_extension_lock.json"
ARCHIVE_DIR = RES_STEP8_DIR / "archived_image_optics"
MOMENTS_NPZ = ARCHIVE_DIR / "image_second_moments.npz"
CANONICAL_PCA_NPZ = ARCHIVE_DIR / "fmnist_pca_transform_canonical.npz"
CANONICAL_PCA_FILE_SHA256 = "b892da6eab71e450abb1e6e6daa5ab51ef62c5fcdc78cd1ca5a61614a64e523d"

A_N = -3.892009231496852
ALPHA_N = 2.754727322807301
B_BIT = 8
K_DEFAULT = 8


def _bw_tag(bw: float) -> str:
    s = f"{bw:.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def _phi_tag(phi: float) -> str:
    s = f"{phi:.4f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _build_cases_spec() -> list[dict]:
    cases: list[dict] = []

    def add_case(
        cohort: str,
        node: str,
        rid: str,
        enc: str,
        M_layer: int,
        W: int,
        bw: float,
        loss_eps: float,
        seed: int,
    ) -> None:
        Ni_side, No_side = 5, 5
        Ni, No = Ni_side**2, No_side**2
        N_params = K_DEFAULT * M_layer * M_layer
        D_full = 2 * W * Ni * No
        cases.append(
            {
                "case_key": rid,
                "cohort": cohort,
                "node": node,
                "run_id": rid,
                "input_dist": enc,
                "K": K_DEFAULT,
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
                "band_width": float(bw),
                "phi_spec_raw": float(bw * K_DEFAULT * M_layer / float(W)),
                "adjacent_bw_spacing": float(bw / float(W - 1)),
                "N_params": N_params,
                "D_full": D_full,
                "N_over_D_full": float(N_params / float(D_full)),
                "seed": int(seed),
                "target_seed": int(seed),
            }
        )

    # E1 (12 runs on alex): fmnist_spatial M=60 W=15 BW in {0.05,0.10,0.175,0.30} x s{0,1,2}
    for bw in (0.05, 0.10, 0.175, 0.30):
        for s in (0, 1, 2):
            add_case(
                "E1_fmnist_spatial_M60_W15",
                "alex",
                f"s8e_E1_fmnist_spatial_M60_W15_bw{_bw_tag(bw)}_s{s}",
                "fmnist_spatial",
                60,
                15,
                bw,
                1e-10,
                s,
            )

    # E2 (9 runs on cagatay): mnist_spatial M=48 W=10 at matched Phi_raw in {3.20, 5.60, 9.60}
    for phi in (3.2, 5.6, 9.6):
        bw = phi * 10.0 / float(K_DEFAULT * 48)
        for s in (0, 1, 2):
            add_case(
                "E2_mnist_spatial_M48_W10",
                "cagatay",
                f"s8e_E2_mnist_spatial_M48_W10_phi{_phi_tag(phi)}_s{s}",
                "mnist_spatial",
                48,
                10,
                bw,
                1e-10,
                s,
            )

    # E3 (6 runs on alex): mnist_spatial M=60 W=15 BW in {0.14, 0.22} (Phi=4.48, 7.04)
    for bw in (0.14, 0.22):
        for s in (0, 1, 2):
            add_case(
                "E3_mnist_spatial_M60_W15_transition",
                "alex",
                f"s8e_E3_mnist_spatial_M60_W15_bw{_bw_tag(bw)}_s{s}",
                "mnist_spatial",
                60,
                15,
                bw,
                1e-10,
                s,
            )

    # E4 (6 runs on cagatay): mnist_spatial M=60 W=15 low-clamp loss_eps=1e-30 at BW in {0.05, 0.175}
    for bw in (0.05, 0.175):
        for s in (0, 1, 2):
            add_case(
                "E4_mnist_spatial_M60_W15_lowclamp",
                "cagatay",
                f"s8e_E4_mnist_spatial_M60_W15_eps1e30_bw{_bw_tag(bw)}_s{s}",
                "mnist_spatial",
                60,
                15,
                bw,
                1e-30,
                s,
            )

    # E5 (3 runs on cagatay): fmnist_pca_complex replayable optics anchors BW in {0.05, 0.175, 0.30}, seed 0
    for bw in (0.05, 0.175, 0.30):
        add_case(
            "E5_fmnist_pca_M60_W15_replay",
            "cagatay",
            f"s8e_E5_fmnist_pca_complex_M60_W15_bw{_bw_tag(bw)}_s0",
            "fmnist_pca_complex",
            60,
            15,
            bw,
            1e-10,
            0,
        )

    assert len(cases) == 36
    return cases


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def create_lock(dataset_cache_dir: Path | None = None) -> Path:
    ensure_step8_dir()
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")

    cases = _build_cases_spec()
    train_spectra = {}
    for enc in ("mnist_spatial", "fmnist_spatial", "fmnist_pca_complex"):
        _tr_fields, tr_stats = oor.build_image_train_pool_only(enc, 5, cache_dir=dataset_cache_dir)
        entry = {
            "n_train_pool": int(tr_stats["n_pool"]),
            "train_effective_rank_pr": float(tr_stats["effective_rank_pr"]),
            "train_effective_rank_95": int(tr_stats["effective_rank_95"]),
            "train_effective_rank_99": int(tr_stats["effective_rank_99"]),
            "train_eigenvalues": [float(v) for v in tr_stats["eigenvalues"]],
            "idx_train_gz_sha256": str(tr_stats["idx_train_gz_sha256"]),
            "scale": float(tr_stats["scale"]),
            "pairing_rule": str(tr_stats["pairing_rule"]),
        }
        if "pca_mean_sha256" in tr_stats:
            entry["pca_mean_sha256"] = str(tr_stats["pca_mean_sha256"])
            entry["pca_topV_sha256"] = str(tr_stats["pca_topV_sha256"])
        train_spectra[enc] = entry

    forecasts = {}
    for geom_key, (M_g, W_g) in (("M60_W15", (60, 15)), ("M48_W10", (48, 10))):
        N_g = K_DEFAULT * M_g * M_g
        D_g = 2 * W_g * 25 * 25
        nd_g = N_g / float(D_g)
        pred_full_d25 = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_g)))
        forecasts[geom_key] = {}
        for enc, spec in train_spectra.items():
            eigs = spec["train_eigenvalues"]
            tail_fc = predict_tail_aware(N_g, W_g, 25, B_BIT, eigs)
            pred_naive = min(
                1.0 / 3.0,
                10.0 ** (A_N - ALPHA_N * math.log10(N_g / (2.0 * spec["train_effective_rank_pr"] * 25.0 * W_g))),
            )
            forecasts[geom_key][enc] = {
                "N_params": N_g,
                "D_full": D_g,
                "N_over_D_full": nd_g,
                "pred_full_d25": float(pred_full_d25),
                "pred_tail_aware": float(tail_fc["pred_tail_aware"]),
                "optimal_d_tail": int(tail_fc["optimal_d"]),
                "pred_naive_dpr": float(pred_naive),
            }

    payload = {
        "schema_version": "step8e_image_bw_replayable_extension_lock_v1",
        "created_at_utc": timestamp_utc(),
        "n_cases": len(cases),
        "cases": cases,
        "train_only_calibration_spectra": train_spectra,
        "forecasts_by_geometry_encoding": forecasts,
        "predeclared_hypotheses": {
            "E1_fmnist_spatial": "Widening BW from 0.05 to 0.30 on spatial Fashion-MNIST at fixed (M=60,K=8,W=15) closes the BW=0.175 gap (>=10x drop, reaching <=1.5x of pred_full_d25=3.9313e-5) with frozen/refit < 1.005x.",
            "E2_cross_geometry_phi": "Compare (M=48,W=10) vs (M=60,W=15) on mnist_spatial at matched Phi_raw in {3.20, 5.60, 9.60} where BW/(W-1) and BW differ explicitly.",
            "E3_transition_density": "Resolve steepness across Phi_raw in {1.60, 3.20, 4.48, 5.60, 7.04, 9.60} on mnist_spatial.",
            "E4_lowclamp_control": "Quantify training denominator-clamp frequency (--track_clamp_hits) at BW in {0.05, 0.175} and verify whether lifting clamp to loss_eps=1e-30 alters crowding or M=60 W=15 MSE.",
            "E5_replayable_optics": "Archive compact complex128 probed operators, gains, and image second moments across all 36 runs for exact offline CPU replay.",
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
    pca_transform_npz: Path | None = None,
) -> tuple[dict, dict, str]:
    archive_dir.mkdir(parents=True, exist_ok=True)
    moments_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {}
    sigmas = {}
    for enc in ("mnist_spatial", "fmnist_spatial", "fmnist_pca_complex"):
        eff_pca = pca_transform_npz if enc == "fmnist_pca_complex" else None
        _tr, _te, cov_stats = oor.build_image_field_pools(
            enc, 5, cache_dir=dataset_cache_dir, pca_transform_npz=eff_pca
        )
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
        if "pca_mean_sha256" in cov_stats:
            meta[enc]["pca_mean_sha256"] = cov_stats["pca_mean_sha256"]
            meta[enc]["pca_topV_sha256"] = cov_stats["pca_topV_sha256"]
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
        and abs(float(r.get("band_width", -1.0)) - spec["band_width"]) <= 1e-9
        and int(r.get("seed", -1)) == spec["seed"]
        and int(r.get("target_seed", -1)) == spec["target_seed"]
    )


def _rel_or_abs(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _verify_cached_run_against_moments(
    rec: dict,
    op_npz_path: Path,
    moments_npz: Path,
) -> None:
    enc = rec["input_dist"]
    with np.load(moments_npz) as mzd:
        s_tr = torch.from_numpy(mzd[f"sigma_train_{enc}_c128"]).to(dtype=torch.complex128)
        s_te = torch.from_numpy(mzd[f"sigma_test_{enc}_c128"]).to(dtype=torch.complex128)
    with np.load(op_npz_path) as zd:
        A_hat = torch.from_numpy(zd["A_hat_c128"]).to(dtype=torch.complex128)
        A_tgt = torch.from_numpy(zd["A_target_c128"]).to(dtype=torch.complex128)
        m_tr_arch = torch.from_numpy(zd["m_train_c128"]).to(dtype=torch.complex128)
        m_te_arch = torch.from_numpy(zd["m_test_c128"]).to(dtype=torch.complex128)
    m_tr_rec = _fit_channel_gains(A_tgt, A_hat, s_tr)
    m_te_rec = _fit_channel_gains(A_tgt, A_hat, s_te)
    rel_tr = float(((m_tr_rec - m_tr_arch).abs() / m_tr_arch.abs().clamp(min=1.0)).max().item())
    rel_te = float(((m_te_rec - m_te_arch).abs() / m_te_arch.abs().clamp(min=1.0)).max().item())
    assert rel_tr <= 1e-12 and rel_te <= 1e-12, f"{rec['run_id']} cached gain mismatch vs moments: {rel_tr}, {rel_te}"
    e_tr, _ = _eval_with_gain_per_entry(A_tgt, A_hat, s_tr, m_tr_rec)
    e_fr, _ = _eval_with_gain_per_entry(A_tgt, A_hat, s_te, m_tr_rec)
    e_te, _ = _eval_with_gain_per_entry(A_tgt, A_hat, s_te, m_te_rec)
    assert abs(e_tr - float(rec["eps_train_refit_per_entry"])) <= 1e-12, f"{rec['run_id']} cached train MSE mismatch"
    assert abs(e_fr - float(rec["eps_test_frozen_train_gain_per_entry"])) <= 1e-12, f"{rec['run_id']} cached frozen MSE mismatch"
    assert abs(e_te - float(rec["eps_test_refit_per_entry"])) <= 1e-12, f"{rec['run_id']} cached test MSE mismatch"


def run_shard(
    shard: str,
    gpu: int,
    min_free_gb: float,
    out_json: Path,
    dataset_cache_dir: Path | None = None,
    archive_dir: Path | None = None,
    moments_npz: Path | None = None,
    pca_transform_npz: Path | None = None,
    refit_pca: bool = False,
) -> None:
    lock = verify_lock()
    assigned = [c for c in lock["cases"] if shard == "all" or c["node"] == shard]
    if not assigned:
        raise ValueError(f"No cases assigned to shard '{shard}'")

    if refit_pca:
        eff_pca: Path | None = None
    elif pca_transform_npz is not None:
        eff_pca = pca_transform_npz.resolve()
        if not eff_pca.is_file():
            raise FileNotFoundError(f"Missing --pca_transform_npz: {eff_pca}")
    elif CANONICAL_PCA_NPZ.is_file():
        eff_pca = CANONICAL_PCA_NPZ.resolve()
    else:
        raise FileNotFoundError(
            f"Missing canonical PCA transform {CANONICAL_PCA_NPZ}; pass --pca_transform_npz or --refit_pca explicitly."
        )

    if not refit_pca:
        pca_lock = lock["train_only_calibration_spectra"]["fmnist_pca_complex"]
        with np.load(eff_pca) as cpz:
            pca_scale = float(cpz["scale_f64"])
            assert abs(pca_scale - float(pca_lock["scale"])) <= 1e-8, (
                f"PCA scale lock mismatch in {eff_pca}: {pca_scale} != {pca_lock['scale']}"
            )
            mu_sha = hashlib.sha256(np.asarray(cpz["mu_f32"], dtype=np.float32).tobytes()).hexdigest()
            topv_sha = hashlib.sha256(np.asarray(cpz["top_V_f32"], dtype=np.float32).tobytes()).hexdigest()
            assert mu_sha == pca_lock["pca_mean_sha256"], f"PCA mu lock mismatch in {eff_pca}"
            assert topv_sha == pca_lock["pca_topV_sha256"], f"PCA topV lock mismatch in {eff_pca}"
        if eff_pca.resolve() == CANONICAL_PCA_NPZ.resolve():
            assert _sha256_file(eff_pca) == CANONICAL_PCA_FILE_SHA256, "Canonical PCA file SHA-256 mismatch"

    # Check resume compatibility BEFORE writing any directory or archive file (#14).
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
    eff_moments_npz = moments_npz.resolve() if moments_npz is not None else (eff_archive_dir / "image_second_moments.npz")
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
                "--chunk_size", "16",
                "--val_from_train_only",
                "--track_clamp_hits",
                "--save_operator_npz", str(tmp_op),
            ]
            if spec["input_dist"] == "fmnist_pca_complex" and eff_pca is not None:
                cmd.extend(["--pca_transform_npz", str(eff_pca)])
            if dataset_cache_dir is not None:
                cmd.extend(["--dataset_cache_dir", str(dataset_cache_dir)])
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            subprocess.run(cmd, env=env, check=True)

            # Defer opening test-split moments until Stage A training finishes (#12).
            if sigmas is None or image_meta is None:
                sigmas, image_meta, moments_sha = _ensure_moments_archive(
                    dataset_cache_dir=dataset_cache_dir,
                    archive_dir=eff_archive_dir,
                    moments_npz=eff_moments_npz,
                    pca_transform_npz=eff_pca,
                )
                if not refit_pca:
                    pca_lock = lock["train_only_calibration_spectra"]["fmnist_pca_complex"]
                    pca_m = image_meta["fmnist_pca_complex"]
                    for pk in ("pca_mean_sha256", "pca_topV_sha256"):
                        assert pca_m.get(pk) == pca_lock.get(pk), (
                            f"PCA lock mismatch on {pk}: {pca_m.get(pk)} != {pca_lock.get(pk)}"
                        )
                    assert abs(float(pca_m.get("scale", -1.0)) - float(pca_lock["scale"])) <= 1e-6, (
                        f"PCA lock mismatch on scale: {pca_m.get('scale')} != {pca_lock['scale']}"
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
            rec = {
                "status": "PASS",
                **{k: spec[k] for k in ("cohort", "run_id", "input_dist", "K", "M_layer", "W", "B", "loss_eps", "band_width", "phi_spec_raw", "adjacent_bw_spacing", "N_over_D_full", "seed", "target_seed")},
                "eps_test_refit_per_entry": eps_test_refit,
                "eps_test_frozen_train_gain_per_entry": eps_test_frozen,
                "eps_train_refit_per_entry": eps_train_refit,
                "frozen_over_refit_ratio": float(eps_test_frozen / max(eps_test_refit, 1e-30)),
                "max_per_channel_frozen_over_refit_ratio": max(ch_ratios),
                "max_per_channel_frozen_idx": int(ch_ratios.index(max(ch_ratios))),
                "eps_full_ood_per_entry": eps_full_ood,
                "eta_fov_mean": eta_fov_mean,
                "eta_coh_mean": eta_coh_mean,
                "per_channel_test_refit": eps_test_refit_ch,
                "per_channel_test_frozen": eps_test_frozen_ch,
                "per_channel_train_refit": eps_train_ch,
                "clamp_telemetry": res.get("clamp_telemetry", {}),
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
            ct = rec["clamp_telemetry"]
            print(
                f"[S8E {idx}/{len(assigned)}] {rid}: refit={eps_test_refit:.4e} | full={eps_full_ood:.4e} | "
                f"froz={rec['frozen_over_refit_ratio']:.4f}x | clamps={ct.get('total_clamp_events', 0)}/{ct.get('total_sample_channels', 0)}",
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
            _s, image_meta, moments_sha = _ensure_moments_archive(
                dataset_cache_dir=dataset_cache_dir,
                archive_dir=eff_archive_dir,
                moments_npz=eff_moments_npz,
                pca_transform_npz=eff_pca,
            )
    assert eff_moments_npz.is_file() and moments_sha and _sha256_file(eff_moments_npz) == moments_sha, (
        f"Refusing to publish PASS without verified moments archive: {eff_moments_npz}"
    )
    if not refit_pca:
        pca_lock = lock["train_only_calibration_spectra"]["fmnist_pca_complex"]
        pca_m = image_meta["fmnist_pca_complex"]
        for pk in ("pca_mean_sha256", "pca_topV_sha256"):
            assert pca_m.get(pk) == pca_lock.get(pk), (
                f"PCA lock mismatch on {pk}: {pca_m.get(pk)} != {pca_lock.get(pk)}"
            )
        assert abs(float(pca_m.get("scale", -1.0)) - float(pca_lock["scale"])) <= 1e-6, (
            f"PCA lock mismatch on scale: {pca_m.get('scale')} != {pca_lock['scale']}"
        )
    for rec in runs_out:
        _verify_cached_run_against_moments(rec, eff_archive_dir / f"{rec['run_id']}.npz", eff_moments_npz)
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
    print(f"[S8E] COMPLETE shard={shard} ({len(runs_out)} runs) -> {out_json.name}", flush=True)


def summarize_runs(runs: list[dict], lock: dict) -> dict:
    groups = {}
    for r in runs:
        gkey = f"{r['cohort']}__{r['input_dist']}__M{r['M_layer']}_W{r['W']}__bw{_bw_tag(r['band_width'])}__eps{r['loss_eps']:.0e}"
        groups.setdefault(gkey, []).append(r)

    cells = {}
    fc_map = lock["forecasts_by_geometry_encoding"]
    for gk, rs in sorted(groups.items()):
        r0 = rs[0]
        geom_k = f"M{r0['M_layer']}_W{r0['W']}"
        d25 = float(fc_map[geom_k][r0["input_dist"]]["pred_full_d25"])
        refits = [float(r["eps_test_refit_per_entry"]) for r in rs]
        frozens = [float(r["eps_test_frozen_train_gain_per_entry"]) for r in rs]
        fulls = [float(r["eps_full_ood_per_entry"]) for r in rs]
        ratios = [float(r["frozen_over_refit_ratio"]) for r in rs]
        per_ch_max = [float(r["max_per_channel_frozen_over_refit_ratio"]) for r in rs]
        etas = [float(r["eta_fov_mean"]) for r in rs]
        clamps = [int(r.get("clamp_telemetry", {}).get("total_clamp_events", 0)) for r in rs]
        clamp_fracs = [float(r.get("clamp_telemetry", {}).get("clamp_hit_fraction", 0.0)) for r in rs]
        cells[gk] = {
            "cohort": r0["cohort"],
            "input_dist": r0["input_dist"],
            "M_layer": int(r0["M_layer"]),
            "W": int(r0["W"]),
            "band_width": float(r0["band_width"]),
            "phi_spec_raw": float(r0["phi_spec_raw"]),
            "adjacent_bw_spacing": float(r0["adjacent_bw_spacing"]),
            "loss_eps": float(r0["loss_eps"]),
            "N_over_D_full": float(r0["N_over_D_full"]),
            "n_seeds": len(rs),
            "refit_mean": sum(refits) / len(refits),
            "refit_min": min(refits),
            "refit_max": max(refits),
            "frozen_mean": sum(frozens) / len(frozens),
            "full_ood_mean": sum(fulls) / len(fulls),
            "frozen_over_refit_max": max(ratios),
            "per_channel_frozen_over_refit_max": max(per_ch_max),
            "eta_fov_mean": sum(etas) / len(etas),
            "refit_mean_over_full_d25": (sum(refits) / len(refits)) / d25,
            "total_clamp_events_list": clamps,
            "clamp_hit_fraction_mean": sum(clamp_fracs) / len(clamp_fracs),
        }

    # Secondary locked-forecast scorecards by cohort
    scorecards = {}
    for cohort in sorted({r["cohort"] for r in runs}):
        sub = [r for r in runs if r["cohort"] == cohort]
        w = t = lo = 0
        for r in sub:
            geom_k = f"M{r['M_layer']}_W{r['W']}"
            fc = fc_map[geom_k][r["input_dist"]]
            pf = float(fc["pred_full_d25"])
            pt = float(fc["pred_tail_aware"])
            obs = float(r["eps_test_refit_per_entry"])
            ef = abs(math.log10(obs / pf))
            et = abs(math.log10(obs / pt))
            if abs(et - ef) < 1e-12:
                t += 1
            elif et < ef:
                w += 1
            else:
                lo += 1
        scorecards[cohort] = {"n_runs": len(sub), "wins": w, "ties": t, "losses": lo}

    # E1 paired fmnist_spatial improvements
    e1_paired = {}
    e1_runs = [r for r in runs if r["cohort"] == "E1_fmnist_spatial_M60_W15"]
    for s in (0, 1, 2):
        rm = {round(r["band_width"], 6): r for r in e1_runs if int(r["seed"]) == s}
        if {0.05, 0.175, 0.30}.issubset(rm):
            e1_paired[f"seed_{s}"] = {
                "refit_bw005_over_bw0175": rm[0.05]["eps_test_refit_per_entry"] / rm[0.175]["eps_test_refit_per_entry"],
                "refit_bw005_over_bw030": rm[0.05]["eps_test_refit_per_entry"] / rm[0.30]["eps_test_refit_per_entry"],
                "refit_bw0175_over_bw030": rm[0.175]["eps_test_refit_per_entry"] / rm[0.30]["eps_test_refit_per_entry"],
                "frozen_bw005_over_bw030": rm[0.05]["eps_test_frozen_train_gain_per_entry"] / rm[0.30]["eps_test_frozen_train_gain_per_entry"],
            }

    max_parity = max(
        max(r["parity_diffs"]["test_refit_abs_diff"], r["parity_diffs"]["full_ood_abs_diff"], r["parity_diffs"]["eta_abs_diff"])
        for r in runs
    ) if runs else 0.0
    max_frozen_run = max((float(r["frozen_over_refit_ratio"]) for r in runs), default=1.0)
    max_frozen_ch = max((float(r["max_per_channel_frozen_over_refit_ratio"]) for r in runs), default=1.0)
    return {
        "cells": cells,
        "scorecards_by_cohort": scorecards,
        "e1_fmnist_spatial_paired_drop": e1_paired,
        "max_parity_diff": float(max_parity),
        "max_run_frozen_over_refit_ratio": float(max_frozen_run),
        "max_per_channel_frozen_over_refit_ratio": float(max_frozen_ch),
    }


def merge_shards(paths: list[Path], out_path: Path, project_root: Path | None = None, moments_npz: Path | None = None) -> None:
    lock = verify_lock()
    proj = (project_root or OPEN_DIR.parent).resolve()
    spec_by_id = {c["run_id"]: c for c in lock["cases"]}
    all_runs = []
    seen_ids = set()
    ref_moments_sha = None
    merged_img_meta: dict[str, dict] = {}
    pca_executed_topv: dict[str, str] = {}
    shard_moments_shas: set[str] = set()

    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(f"Lock hash mismatch in {p}")
        if doc.get("status") != "PASS":
            raise RuntimeError(f"Shard {p} status={doc.get('status')}")
        if doc.get("second_moments_npz_sha256"):
            shard_moments_shas.add(str(doc["second_moments_npz_sha256"]))
        sh_meta = doc.get("image_inputs_metadata", {})
        sh_encs = {r["input_dist"] for r in doc["runs"]}
        for enc, em in sh_meta.items():
            if enc not in merged_img_meta:
                merged_img_meta[enc] = dict(em)
            else:
                prev_em = merged_img_meta[enc]
                for exact_k in ("idx_train_gz_sha256", "idx_test_gz_sha256", "pca_mean_sha256", "n_train_pool", "n_test_pool", "pairing_rule"):
                    if em.get(exact_k) != prev_em.get(exact_k):
                        raise RuntimeError(f"Dataset metadata mismatch for {enc}.{exact_k} in {p}: {em.get(exact_k)} != {prev_em.get(exact_k)}")
                for flt_k in ("scale", "effective_rank_pr", "train_effective_rank_pr"):
                    if abs(float(em[flt_k]) - float(prev_em[flt_k])) > 1e-5:
                        raise RuntimeError(f"Float reduction mismatch for {enc}.{flt_k} in {p}: {em[flt_k]} vs {prev_em[flt_k]}")
            if enc in sh_encs and "pca_topV_sha256" in em:
                topv = em["pca_topV_sha256"]
                if enc in pca_executed_topv and pca_executed_topv[enc] != topv:
                    raise RuntimeError(f"Executed PCA basis mismatch for {enc} in {p}: {topv} != {pca_executed_topv[enc]}")
                pca_executed_topv[enc] = topv
                merged_img_meta[enc] = dict(em)
        for r in doc["runs"]:
            rid = r["run_id"]
            if rid in seen_ids:
                raise RuntimeError(f"Duplicate run_id {rid}")
            if rid not in spec_by_id:
                raise RuntimeError(f"Unexpected run_id {rid} not in lock")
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

    moments_local = (moments_npz or (proj / "open_suite" / "results_step8" / "archived_image_optics" / "image_second_moments.npz")).resolve()
    assert moments_local.is_file(), f"Missing {moments_local}"
    ref_moments_sha = _sha256_file(moments_local)
    if shard_moments_shas and ref_moments_sha not in shard_moments_shas:
        raise RuntimeError(f"Canonical moments SHA {ref_moments_sha} not present in shard moments SHAs {sorted(shard_moments_shas)}")

    merged = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": lock["lock_sha256"],
        "n_runs": len(all_runs),
        "second_moments_npz_relpath": _rel_or_abs(moments_local, proj),
        "second_moments_npz_sha256": ref_moments_sha,
        "image_inputs_metadata": merged_img_meta,
        "summary": summarize_runs(all_runs, lock),
        "runs": sorted(all_runs, key=lambda r: (r["cohort"], r["input_dist"], r["M_layer"], r["W"], r["loss_eps"], r["band_width"], r["seed"])),
    }
    atomic_write_json(out_path, merged)
    print(f"[S8E] Merged all {len(all_runs)}/{len(spec_by_id)} replayable runs -> {out_path}", flush=True)


def score_only(json_path: Path) -> None:
    lock = verify_lock()
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if doc.get("lock_sha256") != lock["lock_sha256"]:
        raise RuntimeError("Lock hash mismatch in score_only")
    print(json.dumps(summarize_runs(doc["runs"], lock), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create_lock", action="store_true")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--shard", choices=("alex", "cagatay", "all"), default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--archive_dir", type=Path, default=None)
    ap.add_argument("--moments_npz", type=Path, default=None)
    ap.add_argument("--dataset_cache_dir", type=Path, default=None)
    ap.add_argument("--pca_transform_npz", type=Path, default=None)
    ap.add_argument("--refit_pca", action="store_true")
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--merge_out", type=Path, default=RES_STEP8_DIR / "image_bw_replayable_extension.json")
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
        raise SystemExit("Pass --create_lock, --merge ..., or --shard {alex,cagatay,all}")
    out_p = args.out_json or (RES_STEP8_DIR / f"image_bw_replayable_extension_{args.shard}.json")
    run_shard(
        args.shard,
        args.gpu,
        args.min_free_gb,
        out_p,
        dataset_cache_dir=args.dataset_cache_dir,
        archive_dir=args.archive_dir,
        moments_npz=args.moments_npz,
        pca_transform_npz=args.pca_transform_npz,
        refit_pca=args.refit_pca,
    )


if __name__ == "__main__":
    main()
