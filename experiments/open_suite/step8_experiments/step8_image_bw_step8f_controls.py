#!/usr/bin/env python3
"""Step-8F: Controlled single-GPU factorial, multi-geometry K in {6,8,10}, and dense crossover runs.

Cohorts (39 total trained runs across alex RTX 5090 & cagatay RTX 4090, mnist_spatial, B=8, E=50):
  - F1 (12 runs on alex RTX 5090): 2x2 factorial at (K=8, M=60, W=15, BW=0.05), seeds {0,1,2}:
      loss_eps in {1e-10, 1e-30} x loss_precision in {complex64, complex128}
  - F2 (12 runs on cagatay RTX 4090): 3rd geometry (K=10, M=48, W=12, N/D_full=1.5360, c64, eps=1e-10)
      at matched Phi_raw in {3.20, 4.48, 5.60, 9.60} (BW in {0.080, 0.112, 0.140, 0.240}), seeds {0,1,2}
  - F3 ( 9 runs on cagatay RTX 4090): 4th geometry (K=6, M=60, W=11, N/D_full=1.5709, c64, eps=1e-10)
      at matched Phi_raw in {3.20, 5.60, 9.60} (BW in {0.097778, 0.171111, 0.293333}), seeds {0,1,2}
  - F4 ( 6 runs on alex RTX 5090): Dense crossover widths on (K=8, M=60, W=15, c64, eps=1e-10)
      at BW in {0.12, 0.20} (Phi_raw in {3.84, 6.40}), seeds {0,1,2}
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

LOCK_PATH = RES_STEP8_DIR / "image_bw_step8f_controls_lock.json"
ARCHIVE_DIR = RES_STEP8_DIR / "archived_image_optics_step8f"
MOMENTS_NPZ = ARCHIVE_DIR / "step8f_second_moments.npz"

A_N = -3.892009231496852
ALPHA_N = 2.754727322807301
B_BIT = 8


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
                "input_dist": "mnist_spatial",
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
                "adjacent_bw_spacing": float(bw / float(W - 1)),
                "N_params": N_params,
                "D_full": D_full,
                "N_over_D_full": float(N_params / float(D_full)),
                "seed": int(seed),
                "target_seed": int(seed),
            }
        )

    # F1 (12 runs on alex): Single-GPU 2x2 factorial (floor x loss_precision) at K=8, M=60, W=15, BW=0.05
    arms = [
        ("c64_e10", 1e-10, "complex64"),
        ("c128_e10", 1e-10, "complex128"),
        ("c64_e30", 1e-30, "complex64"),
        ("c128_e30", 1e-30, "complex128"),
    ]
    for arm_tag, eps_val, lp_val in arms:
        for s in (0, 1, 2):
            add_case(
                "F1_clamp_precision_2x2",
                "alex",
                f"s8f_F1_{arm_tag}_K8_M60_W15_bw0p05_s{s}",
                8,
                60,
                15,
                0.05,
                eps_val,
                lp_val,
                s,
            )

    # F2 (12 runs on cagatay): K=10, M=48, W=12 (exact N/D=1.5360) at matched Phi_raw in {3.20, 4.48, 5.60, 9.60}
    for phi in (3.2, 4.48, 5.6, 9.6):
        bw = phi * 12.0 / float(10 * 48)
        for s in (0, 1, 2):
            add_case(
                "F2_geom_K10_M48_W12",
                "cagatay",
                f"s8f_F2_K10_M48_W12_phi{_phi_tag(phi)}_s{s}",
                10,
                48,
                12,
                bw,
                1e-10,
                "complex64",
                s,
            )

    # F3 (9 runs on cagatay): K=6, M=60, W=11 (N/D=1.5709) at matched Phi_raw in {3.20, 5.60, 9.60}
    for phi in (3.2, 5.6, 9.6):
        bw = phi * 11.0 / float(6 * 60)
        for s in (0, 1, 2):
            add_case(
                "F3_geom_K6_M60_W11",
                "cagatay",
                f"s8f_F3_K6_M60_W11_phi{_phi_tag(phi)}_s{s}",
                6,
                60,
                11,
                bw,
                1e-10,
                "complex64",
                s,
            )

    # F4 (6 runs on alex): Dense crossover points at BW in {0.12, 0.20} on K=8, M=60, W=15
    for bw in (0.12, 0.20):
        for s in (0, 1, 2):
            add_case(
                "F4_dense_crossover_M60_W15",
                "alex",
                f"s8f_F4_K8_M60_W15_bw{_bw_tag(bw)}_s{s}",
                8,
                60,
                15,
                bw,
                1e-10,
                "complex64",
                s,
            )

    assert len(cases) == 39
    return cases


def _interp_log10(xs_ref: list[float], ys_ref: list[float], x_q: float) -> float:
    pairs = sorted(zip(xs_ref, ys_ref), key=lambda kv: kv[0])
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ly = np.log10(np.array([p[1] for p in pairs], dtype=np.float64))
    return float(10.0 ** float(np.interp(float(x_q), xs, ly)))


def create_lock(dataset_cache_dir: Path | None = None) -> Path:
    ensure_step8_dir()
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")

    cases = _build_cases_spec()
    _tr_fields, tr_stats = oor.build_image_train_pool_only("mnist_spatial", 5, cache_dir=dataset_cache_dir)
    train_spec = {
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
    for geom_key, (K_g, M_g, W_g) in (
        ("K8_M60_W15", (8, 60, 15)),
        ("K10_M48_W12", (10, 48, 12)),
        ("K6_M60_W11", (6, 60, 11)),
    ):
        N_g = K_g * M_g * M_g
        D_g = 2 * W_g * 25 * 25
        nd_g = N_g / float(D_g)
        pred_full_d25 = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_g)))
        tail_fc = predict_tail_aware(N_g, W_g, 25, B_BIT, train_spec["train_eigenvalues"])
        pred_naive = min(
            1.0 / 3.0,
            10.0 ** (A_N - ALPHA_N * math.log10(N_g / (2.0 * train_spec["train_effective_rank_pr"] * 25.0 * W_g))),
        )
        forecasts[geom_key] = {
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

    # Build pre-registered M60_W15 interpolator curves from completed prior Step-8D/8E runs ONLY (no test/Step-8F leakage).
    s8d_doc = json.loads((RES_STEP8_DIR / "image_bw_fixed_gain_control.json").read_text(encoding="utf-8"))
    s8d_fc = s8d_doc["fixed_config"]
    s8e_doc = json.loads((RES_STEP8_DIR / "image_bw_replayable_extension.json").read_text(encoding="utf-8"))
    ref_runs_8d = [
        dict(r, M_layer=s8d_fc["M_layer"], W=s8d_fc["W"], loss_eps=s8d_fc["loss_eps"])
        for r in s8d_doc["runs"]
    ]
    ref_runs = [
        r for r in (ref_runs_8d + s8e_doc["runs"])
        if r["input_dist"] == "mnist_spatial" and int(r["M_layer"]) == 60 and int(r["W"]) == 15 and abs(float(r["loss_eps"]) - 1e-10) <= 1e-40
    ]
    ref_by_bw: dict[float, list[float]] = {}
    for r in ref_runs:
        ref_by_bw.setdefault(round(float(r["band_width"]), 6), []).append(float(r["eps_test_refit_per_entry"]))
    ref_pts = []
    for bw_val, vals in sorted(ref_by_bw.items()):
        assert len(vals) == 3, f"Expected 3 seeds at BW={bw_val}, got {len(vals)}"
        ref_pts.append({
            "band_width": float(bw_val),
            "phi_spec_raw": float(bw_val * 8.0 * 60.0 / 15.0),
            "adjacent_bw_spacing": float(bw_val / 14.0),
            "obs_mean_mse": float(sum(vals) / len(vals)),
        })
    assert len(ref_pts) == 6

    phi_xs = [p["phi_spec_raw"] for p in ref_pts]
    bw_xs = [p["band_width"] for p in ref_pts]
    adj_xs = [p["adjacent_bw_spacing"] for p in ref_pts]
    ys_ref = [p["obs_mean_mse"] for p in ref_pts]

    predeclared_geom_preds = {}
    for geom_key, phis, K_g, M_g, W_g in (
        ("F2_geom_K10_M48_W12", [3.2, 4.48, 5.6, 9.6], 10, 48, 12),
        ("F3_geom_K6_M60_W11", [3.2, 5.6, 9.6], 6, 60, 11),
    ):
        rows_p = []
        for ph in phis:
            bw_g = ph * W_g / float(K_g * M_g)
            adj_g = bw_g / float(W_g - 1)
            rows_p.append({
                "phi_spec_raw": float(ph),
                "band_width": float(bw_g),
                "adjacent_bw_spacing": float(adj_g),
                "pred_by_phi_raw": _interp_log10(phi_xs, ys_ref, ph),
                "pred_by_bw": _interp_log10(bw_xs, ys_ref, bw_g),
                "pred_by_adj_spacing": _interp_log10(adj_xs, ys_ref, adj_g),
            })
        predeclared_geom_preds[geom_key] = rows_p

    payload = {
        "schema_version": "step8f_image_bw_controls_lock_v1",
        "created_at_utc": timestamp_utc(),
        "n_cases": len(cases),
        "cases": cases,
        "train_only_calibration_spectra": {"mnist_spatial": train_spec},
        "forecasts_by_geometry": forecasts,
        "reference_M60_W15_training_curve_prior": ref_pts,
        "predeclared_geometry_interpolations": predeclared_geom_preds,
        "predeclared_criteria": {
            "F1_clamp_precision_2x2": "Isolate floor (1e-10 vs 1e-30) and loss_precision (complex64 vs complex128) on single GPU (alex RTX 5090) at (K=8,M=60,W=15,BW=0.05) with full clamp telemetry.",
            "F2_F3_cross_geometry_collapse": {
                "predictor_comparison": "Compare RMS(log10(obs/pred)) across Phi_raw, BW, and adjacent_bw_spacing predictors on F2 (K=10,M=48,W=12) and F3 (K=6,M=60,W=11).",
                "two_sided_rms_target_dex": 0.25,
                "two_sided_point_band_dex": 0.284,
            },
            "F4_dense_crossover": "Sample BW in {0.12, 0.20} on same GPU (alex) to resolve the 8-point MNIST transition from BW=0.05 to 0.30.",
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
    _tr, _te, cov_stats = oor.build_image_field_pools("mnist_spatial", 5, cache_dir=dataset_cache_dir)
    s_tr = cov_stats.pop("sigma_train_c128").detach().cpu().numpy()
    s_te = cov_stats.pop("sigma_test_c128").detach().cpu().numpy()
    meta = {
        "mnist_spatial": {
            "idx_train_gz_sha256": cov_stats["idx_train_gz_sha256"],
            "idx_test_gz_sha256": cov_stats["idx_test_gz_sha256"],
            "scale": cov_stats["scale"],
            "pairing_rule": cov_stats["pairing_rule"],
            "n_train_pool": cov_stats["n_train_pool"],
            "n_test_pool": cov_stats["n_test_pool"],
            "effective_rank_pr": cov_stats["effective_rank_pr"],
            "train_effective_rank_pr": cov_stats["train_effective_rank_pr"],
        }
    }
    tmp = moments_npz.with_name(f"{moments_npz.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, sigma_train_mnist_spatial_c128=s_tr, sigma_test_mnist_spatial_c128=s_te)
    os.replace(tmp, moments_npz)
    sigmas = {"mnist_spatial": (torch.from_numpy(s_tr), torch.from_numpy(s_te))}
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

    # Resume check strictly before writing any directory or archive file (#14).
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
    eff_moments_npz = moments_npz.resolve() if moments_npz is not None else (eff_archive_dir / "step8f_second_moments.npz")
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

            # Stage B post-training test evaluation ONLY after training finishes (#12).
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
                    "adjacent_bw_spacing", "N_over_D_full", "seed", "target_seed",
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
                f"[S8F {idx}/{len(assigned)}] {rid}: refit={eps_test_refit:.4e} | full={eps_full_ood:.4e} | "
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
            _s, image_meta, moments_sha = _ensure_moments_archive(
                dataset_cache_dir=dataset_cache_dir,
                archive_dir=eff_archive_dir,
                moments_npz=eff_moments_npz,
            )
    assert eff_moments_npz.is_file() and moments_sha and _sha256_file(eff_moments_npz) == moments_sha, (
        f"Refusing to publish PASS without verified moments archive: {eff_moments_npz}"
    )
    with np.load(eff_moments_npz) as mzd:
        s_tr_c = torch.from_numpy(mzd["sigma_train_mnist_spatial_c128"]).to(dtype=torch.complex128)
        s_te_c = torch.from_numpy(mzd["sigma_test_mnist_spatial_c128"]).to(dtype=torch.complex128)
    for rec in runs_out:
        with np.load(eff_archive_dir / f"{rec['run_id']}.npz") as zd:
            A_hat = torch.from_numpy(zd["A_hat_c128"]).to(dtype=torch.complex128)
            A_tgt = torch.from_numpy(zd["A_target_c128"]).to(dtype=torch.complex128)
            m_tr_arch = torch.from_numpy(zd["m_train_c128"]).to(dtype=torch.complex128)
        m_tr_rec = _fit_channel_gains(A_tgt, A_hat, s_tr_c)
        m_te_rec = _fit_channel_gains(A_tgt, A_hat, s_te_c)
        assert float(((m_tr_rec - m_tr_arch).abs() / m_tr_arch.abs().clamp(min=1.0)).max().item()) <= 1e-12
        e_te, _ = _eval_with_gain_per_entry(A_tgt, A_hat, s_te_c, m_te_rec)
        assert abs(e_te - float(rec["eps_test_refit_per_entry"])) <= 1e-12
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
    print(f"[S8F] COMPLETE shard={shard} ({len(runs_out)} runs) -> {out_json.name}", flush=True)


def summarize_runs(runs: list[dict], lock: dict) -> dict:
    groups = {}
    for r in runs:
        gkey = f"{r['cohort']}__K{r['K']}_M{r['M_layer']}_W{r['W']}__bw{_bw_tag(r['band_width'])}__{r['loss_precision']}__eps{r['loss_eps']:.0e}"
        groups.setdefault(gkey, []).append(r)

    cells = {}
    fc_map = lock["forecasts_by_geometry"]
    for gk, rs in sorted(groups.items()):
        r0 = rs[0]
        geom_k = f"K{r0['K']}_M{r0['M_layer']}_W{r0['W']}"
        d25 = float(fc_map[geom_k]["pred_full_d25"])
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

    # F1 2x2 factorial summary
    f1 = [r for r in runs if r["cohort"] == "F1_clamp_precision_2x2"]
    f1_arms = {}
    for eps_val, lp_val, tag in (
        (1e-10, "complex64", "c64_e10"),
        (1e-10, "complex128", "c128_e10"),
        (1e-30, "complex64", "c64_e30"),
        (1e-30, "complex128", "c128_e30"),
    ):
        sub = [r for r in f1 if abs(r["loss_eps"] - eps_val) <= 1e-40 and r["loss_precision"] == lp_val]
        if sub:
            f1_arms[tag] = {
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

    # Predeclared F2 & F3 predictor RMS evaluation (Phi_raw vs BW vs adjacent spacing)
    geom_eval = {}
    for gk, coh in (("F2_geom_K10_M48_W12", "F2_geom_K10_M48_W12"), ("F3_geom_K6_M60_W11", "F3_geom_K6_M60_W11")):
        pred_rows = lock["predeclared_geometry_interpolations"][gk]
        sub = [r for r in runs if r["cohort"] == coh]
        if len(sub) == 3 * len(pred_rows):
            row_eval = []
            sq_phi, sq_bw, sq_adj = [], [], []
            for pr in pred_rows:
                ph = pr["phi_spec_raw"]
                rs_ph = [r for r in sub if abs(r["phi_spec_raw"] - ph) < 1e-6]
                obs = sum(r["eps_test_refit_per_entry"] for r in rs_ph) / len(rs_ph)
                e_phi = math.log10(obs / pr["pred_by_phi_raw"])
                e_bw = math.log10(obs / pr["pred_by_bw"])
                e_adj = math.log10(obs / pr["pred_by_adj_spacing"])
                sq_phi.append(e_phi**2)
                sq_bw.append(e_bw**2)
                sq_adj.append(e_adj**2)
                row_eval.append({
                    "phi_spec_raw": ph,
                    "obs_mean": obs,
                    "pred_by_phi_raw": pr["pred_by_phi_raw"],
                    "pred_by_bw": pr["pred_by_bw"],
                    "pred_by_adj_spacing": pr["pred_by_adj_spacing"],
                    "log10_err_phi": e_phi,
                    "log10_err_bw": e_bw,
                    "log10_err_adj": e_adj,
                })
            geom_eval[gk] = {
                "rows": row_eval,
                "rms_dex_phi_raw": math.sqrt(sum(sq_phi) / len(sq_phi)),
                "rms_dex_bw": math.sqrt(sum(sq_bw) / len(sq_bw)),
                "rms_dex_adj_spacing": math.sqrt(sum(sq_adj) / len(sq_adj)),
            }

    max_parity = max(
        max(r["parity_diffs"]["test_refit_abs_diff"], r["parity_diffs"]["full_ood_abs_diff"], r["parity_diffs"]["eta_abs_diff"])
        for r in runs
    ) if runs else 0.0
    max_frozen_run = max((float(r["frozen_over_refit_ratio"]) for r in runs), default=1.0)
    max_frozen_ch = max((float(r["max_per_channel_frozen_over_refit_ratio"]) for r in runs), default=1.0)

    # Programmatic tail-aware vs. full-rank d=25 scorecard using Step-8E log-error rule (#1)
    tie_tol_dex = 1e-6
    wtl_total = {"n_runs": 0, "wins": 0, "ties": 0, "losses": 0, "tie_tol_dex": tie_tol_dex}
    wtl_by_cohort: dict[str, dict] = {}
    for r in runs:
        geom_k = f"K{r['K']}_M{r['M_layer']}_W{r['W']}"
        fc = fc_map[geom_k]
        pf = float(fc["pred_full_d25"])
        pt = float(fc["pred_tail_aware"])
        obs = float(r["eps_test_refit_per_entry"])
        ef = abs(math.log10(obs / pf))
        et = abs(math.log10(obs / pt))
        coh = str(r["cohort"])
        bucket = wtl_by_cohort.setdefault(coh, {"n_runs": 0, "wins": 0, "ties": 0, "losses": 0})
        wtl_total["n_runs"] += 1
        bucket["n_runs"] += 1
        if abs(et - ef) <= tie_tol_dex:
            wtl_total["ties"] += 1
            bucket["ties"] += 1
        elif et < ef:
            wtl_total["wins"] += 1
            bucket["wins"] += 1
        else:
            wtl_total["losses"] += 1
            bucket["losses"] += 1
    wtl_total["by_cohort"] = {k: wtl_by_cohort[k] for k in sorted(wtl_by_cohort)}

    return {
        "cells": cells,
        "f1_factorial_2x2": f1_arms,
        "geometry_predictor_comparison": geom_eval,
        "tail_vs_d25_scorecard": wtl_total,
        "max_parity_diff": float(max_parity),
        "max_run_frozen_over_refit_ratio": float(max_frozen_run),
        "max_per_channel_frozen_over_refit_ratio": float(max_frozen_ch),
        "full_ood_frozen_over_refit_min": min((float(r["full_ood_frozen_over_refit_ratio"]) for r in runs), default=1.0),
        "full_ood_frozen_over_refit_max": max((float(r["full_ood_frozen_over_refit_ratio"]) for r in runs), default=1.0),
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
        raise RuntimeError(f"Step-8F moments SHA {ref_moments_sha} not in {sorted(shard_moments_shas)}")
    if ref_moments_sha not in meta_candidates:
        raise RuntimeError(f"Canonical Step-8F moments SHA {ref_moments_sha} has no matching shard metadata (#19)")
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
    print(f"[S8F] Merged all {len(all_runs)}/{len(spec_by_id)} runs -> {out_path}", flush=True)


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
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--merge_out", type=Path, default=RES_STEP8_DIR / "image_bw_step8f_controls.json")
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
    out_p = args.out_json or (RES_STEP8_DIR / f"image_bw_step8f_controls_{args.shard}.json")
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
