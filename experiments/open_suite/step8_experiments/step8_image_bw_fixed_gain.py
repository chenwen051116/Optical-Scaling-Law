#!/usr/bin/env python3
"""Step-8D: Pre-locked fixed-(M=60, K=8, W=15, B=8, N/D_full=1.536) real-image
fractional-bandwidth sweep & train-frozen fixed-gain deployment control.

1. --create_lock writes open_suite/results_step8/image_bw_fixed_gain_lock.json
   with O_EXCL using ONLY train-split image pools (`build_image_train_pool_only`)
   prior to any GPU run (zero eval_* fields anywhere in the lock file).
2. Execution mode trains 12 paired runs per encoding (BW in [0.05, 0.10, 0.175, 0.30]
   x seeds {0, 1, 2}, holding target matrices and probe pools identical across BW),
   evaluates complex128 test-refitted MSE, train-frozen fixed-gain test MSE
   (per-channel gain m_train fit strictly on train-split second moment Sigma_train
   and applied frozen on Sigma_test), verify parity <= 1e-12 vs runner result.json,
   deletes temporary checkpoints immediately (0 .pt left behind), and saves relocatable JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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

LOCK_PATH = RES_STEP8_DIR / "image_bw_fixed_gain_lock.json"
BW_GRID = [0.05, 0.10, 0.175, 0.30]
SEEDS = [0, 1, 2]
ENCODINGS = ["mnist_spatial", "fmnist_pca_complex"]
FIXED_CFG = {
    "K": 8,
    "M_layer": 60,
    "W": 15,
    "B": 8,
    "Ni_side": 5,
    "No_side": 5,
    "prop_mode": "rs_exact",
    "pad_factor": 2,
    "aperture_outside": 0.0,
    "epochs": 50,
    "batch_size": 64,
    "lr": 0.02,
    "weight_decay": 1e-4,
    "loss_eps": 1e-10,
    "N_params": 8 * 60 * 60,
    "D_full": 2 * 15 * 25 * 25,
    "N_over_D_full": (8 * 60 * 60) / float(2 * 15 * 25 * 25),
}
A_N = -3.892009231496852
ALPHA_N = 2.754727322807301


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def create_lock() -> Path:
    ensure_step8_dir()
    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock file: {LOCK_PATH}")

    N = FIXED_CFG["N_params"]
    D_full = FIXED_CFG["D_full"]
    nd_full = N / float(D_full)
    pred_full_d25 = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_full)))

    train_spectra = {}
    forecasts_by_encoding = {}
    for enc in ENCODINGS:
        _tr_fields, tr_stats = oor.build_image_train_pool_only(enc, FIXED_CFG["Ni_side"])
        eigs = [float(v) for v in tr_stats["eigenvalues"]]
        tail_fc = predict_tail_aware(N, FIXED_CFG["W"], 25, FIXED_CFG["B"], eigs)
        train_spectra[enc] = {
            "n_train_pool": int(tr_stats["n_pool"]),
            "train_effective_rank_pr": float(tr_stats["effective_rank_pr"]),
            "train_effective_rank_95": int(tr_stats["effective_rank_95"]),
            "train_effective_rank_99": int(tr_stats["effective_rank_99"]),
            "train_eigenvalues": eigs,
        }
        forecasts_by_encoding[enc] = {
            "pred_full_d25": float(pred_full_d25),
            "pred_tail_aware": float(tail_fc["pred_tail_aware"]),
            "optimal_d_tail": int(tail_fc["optimal_d"]),
            "pred_naive_dpr": float(
                min(
                    1.0 / 3.0,
                    10.0 ** (A_N - ALPHA_N * math.log10(N / (2.0 * tr_stats["effective_rank_pr"] * 25.0 * FIXED_CFG["W"]))),
                )
            ),
            "sweep_predictions": [
                {
                    "band_width": float(bw),
                    "phi_spec_raw": float(bw * FIXED_CFG["K"] * FIXED_CFG["M_layer"] / FIXED_CFG["W"]),
                    "N_over_D_full": float(nd_full),
                    "regime_expected": "spectrally_crowded" if (bw * 8 * 60 / 15.0) < 4.5 else "uncrowded_above_phi4p5",
                }
                for bw in BW_GRID
            ],
        }

    payload = {
        "schema_version": "step8_image_bw_fixed_gain_lock_v1",
        "created_at_utc": timestamp_utc(),
        "fixed_config": FIXED_CFG,
        "encodings": ENCODINGS,
        "band_width_grid": BW_GRID,
        "seeds": SEEDS,
        "metrics_protocol": {
            "eps_test_refit_per_entry": "min_m Tr((A - m A_est) Sigma_test (A - m A_est)^H) / (No * Tr(Sigma_test))",
            "eps_test_frozen_train_gain_per_entry": "same test per-entry MSE evaluated with m_train fit strictly on Sigma_train",
            "eps_train_refit_per_entry": "train-split per-entry MSE under m_train",
            "frozen_over_refit_ratio": "eps_test_frozen_train_gain_per_entry / eps_test_refit_per_entry",
            "eta_fov_mean": "mean_w(P_out,FOV / P_in,FOV)",
            "eta_coh_mean": "mean_w(||A_est[w]||_F^2 / Ni)",
        },
        "predeclared_criteria": {
            "primary_hypothesis": "At fixed geometry (M=60, K=8, W=15, B=8, N/D_full=1.536), increasing BW across [0.05, 0.10, 0.175, 0.30] (Phi_raw=[1.60, 3.20, 5.60, 9.60]) with paired targets/seeds reduces both refitted and train-frozen test MSE by >10x from BW=0.05 to BW=0.175 and BW=0.30 across every seed (0,1,2) in both encodings.",
            "secondary_bw030_question": "Measure directly whether BW=0.30 (Phi_raw=9.60) reduces or preserves the ~2.76x gap observed at BW=0.175 vs pred_full_d25=3.9313e-5.",
            "fixed_gain_question": "Quantify test-vs-train gain shift overhead via frozen_over_refit_ratio when detector gains are fit strictly on training images and frozen at test evaluation.",
        },
        "train_only_calibration_spectra": train_spectra,
        "forecasts_by_encoding": forecasts_by_encoding,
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
    forbidden_eval_keys = [k for k in json.dumps(doc).splitlines() if "eval_" in k]
    if forbidden_eval_keys:
        raise RuntimeError(f"Lock file contains forbidden eval key: {forbidden_eval_keys[:3]}")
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


def _eval_with_gain_per_entry(A_true: torch.Tensor, A_est: torch.Tensor, sigma: torch.Tensor, m: torch.Tensor) -> float:
    W, No, _Ni = A_true.shape
    sig = sigma.to(A_true.device)
    if sig.ndim == 2:
        sig = sig[None].expand(W, -1, -1)
    D = A_true - m[:, None, None] * A_est
    err_tr = (torch.matmul(D, sig) * D.conj()).sum(dim=(-2, -1)).real
    tr_sig = torch.diagonal(sig, dim1=-2, dim2=-1).sum(dim=-1).real.clamp(min=1e-30)
    per_ch = err_tr / (float(No) * tr_sig)
    return float(per_ch.mean().item()), [float(v) for v in per_ch.detach().cpu().tolist()]


def _bw_tag(bw: float) -> str:
    return str(bw).replace(".", "p")


def run_encoding(enc: str, gpu: int, min_free_gb: float, out_json: Path) -> None:
    lock = verify_lock()
    cfg = lock["fixed_config"]
    locked_encs = list(lock["encodings"])
    if enc not in locked_encs:
        raise ValueError(f"Encoding '{enc}' not in locked encodings {locked_encs}")
    bw_grid = [float(x) for x in lock["band_width_grid"]]
    seeds = [int(s) for s in lock["seeds"]]
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    existing = {}
    if out_json.is_file():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        if old.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(
                f"Refusing to resume {out_json}: shard lock_sha256={old.get('lock_sha256')} "
                f"!= current lock {lock['lock_sha256']}"
            )
        for r in old.get("runs", []):
            if r.get("status") == "PASS":
                if (
                    r.get("input_dist") == enc
                    and round(float(r.get("band_width", -1.0)), 6) in {round(x, 6) for x in bw_grid}
                    and int(r.get("seed", -1)) in set(seeds)
                    and abs(float(r.get("N_over_D_full", -1.0)) - float(cfg["N_over_D_full"])) <= 1e-12
                ):
                    existing[r["run_id"]] = r

    tr_c, _tr_stats = oor.build_image_train_pool_only(enc, int(cfg["Ni_side"]))
    tr_f128 = tr_c.to(torch.complex128)
    sigma_train = (tr_f128.T @ tr_f128.conj()) / float(tr_f128.shape[0])

    _tr2, _te2, cov_stats = oor.build_image_field_pools(enc, int(cfg["Ni_side"]))
    sigma_test = cov_stats["sigma_test_c128"]

    Ni = int(cfg["Ni_side"]) ** 2
    No = int(cfg["No_side"]) ** 2
    W = int(cfg["W"])
    M_layer = int(cfg["M_layer"])
    K = int(cfg["K"])
    dx = 0.5 * 5.5e-7
    ap = M_layer * dx

    runner_py = OPEN_DIR / "open_optical_runner.py"
    runs_out = []
    t0 = time.time()

    for bw in bw_grid:
        for seed in seeds:
            rid = f"s8_imgbw_{enc}_bw{_bw_tag(bw)}_s{seed}"
            if rid in existing:
                print(f"[SKIP-PASS] {rid}", flush=True)
                runs_out.append(existing[rid])
                continue

            polite_wait(gpu, min_free_gb)
            with tempfile.TemporaryDirectory(prefix=f"tmp_{rid}_", dir="/tmp") as tmpdir:
                cmd = [
                    sys.executable,
                    str(runner_py),
                    "--run_id", rid,
                    "--out_dir", tmpdir,
                    "--prop_mode", str(cfg["prop_mode"]),
                    "--pad_factor", str(cfg["pad_factor"]),
                    "--aperture_outside", str(cfg["aperture_outside"]),
                    "--K", str(K),
                    "--M_layer", str(M_layer),
                    "--W", str(W),
                    "--B", str(cfg["B"]),
                    "--band_width", str(bw),
                    "--input_dist", enc,
                    "--seed", str(seed),
                    "--target_seed", str(seed),
                    "--epochs", str(cfg["epochs"]),
                    "--batch_size", str(cfg["batch_size"]),
                    "--lr", str(cfg["lr"]),
                    "--weight_decay", str(cfg["weight_decay"]),
                    "--loss_eps", str(cfg["loss_eps"]),
                    "--chunk_size", "16",
                    "--save_checkpoint",
                ]
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                subprocess.run(cmd, env=env, check=True)

                res = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
                ckpt = torch.load(Path(tmpdir) / "last.pt", map_location=device, weights_only=True)
                eval_dev = device
                wls = torch.linspace((1.0 - bw / 2.0) * 5.5e-7, (1.0 + bw / 2.0) * 5.5e-7, W, dtype=torch.float32, device=eval_dev)
                net = oor.OpenBoundaryDiffractiveNetwork(
                    K=K,
                    M_layer=M_layer,
                    Ni_side=int(cfg["Ni_side"]),
                    No_side=int(cfg["No_side"]),
                    wavelengths=wls,
                    dx=dx,
                    n_material=1.72,
                    kappa=0.0,
                    h_base=0.25 * 5.5e-7,
                    h_max=1.25 * 5.5e-7,
                    phase_init="zero",
                    B=int(cfg["B"]),
                    dil=1.5 * ap,
                    dlo=1.5 * ap,
                    dll=0.75 * ap,
                    prop_mode=str(cfg["prop_mode"]),
                    pad_factor=int(cfg["pad_factor"]),
                    aperture_outside=float(cfg["aperture_outside"]),
                ).to(eval_dev)
                net.load_state_dict(ckpt["model"])
                net.eval()

                targets = []
                for w in range(W):
                    rng = torch.Generator(device="cpu").manual_seed(1_000_000 + seed * 10_000 + w)
                    targets.append(torch.polar(torch.rand(No, Ni, generator=rng), torch.rand(No, Ni, generator=rng) * (2.0 * math.pi)))
                targets_c128 = torch.stack(targets, dim=0).to(device=eval_dev, dtype=torch.complex128)

                A_est, eta_basis = oor.probe_matrix_c128(net, W, Ni, No, 16, eval_dev)
                sig_tr_dev = sigma_train.to(eval_dev)
                sig_te_dev = sigma_test.to(eval_dev)

                m_train = _fit_channel_gains(targets_c128, A_est, sig_tr_dev)
                m_test = _fit_channel_gains(targets_c128, A_est, sig_te_dev)

                eps_train_refit, eps_train_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_tr_dev, m_train)
                eps_test_frozen, eps_test_frozen_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_te_dev, m_train)
                eps_test_refit, eps_test_refit_ch = _eval_with_gain_per_entry(targets_c128, A_est, sig_te_dev, m_test)

                eps_full_vec, _ = oor.compute_transform_errors(targets_c128, A_est)
                eps_full_ood = float(eps_full_vec.mean().item())
                eta_fov_mean = float(eta_basis.mean().item())
                eta_coh_mean = float(((A_est.abs() ** 2).sum(dim=(-2, -1)).real / float(Ni)).mean().item())

                ref_test_refit = float(res["metrics"]["eps_dist_per_entry_c128_mean"])
                ref_full_ood = float(res["metrics"]["eps_c128_mean"])
                ref_eta = float(res["metrics"]["eta_mean"])
                p_refit = abs(eps_test_refit - ref_test_refit)
                p_full = abs(eps_full_ood - ref_full_ood)
                p_eta = abs(eta_fov_mean - ref_eta)
                assert p_refit <= 1e-12 and p_full <= 1e-12 and p_eta <= 1e-12, (
                    f"{rid} parity failure: refit={p_refit}, full={p_full}, eta={p_eta}"
                )

                rec = {
                    "status": "PASS",
                    "run_id": rid,
                    "input_dist": enc,
                    "band_width": float(bw),
                    "phi_spec_raw": float(bw * K * M_layer / float(W)),
                    "N_over_D_full": float(cfg["N_over_D_full"]),
                    "seed": int(seed),
                    "target_seed": int(seed),
                    "eps_test_refit_per_entry": eps_test_refit,
                    "eps_test_frozen_train_gain_per_entry": eps_test_frozen,
                    "eps_train_refit_per_entry": eps_train_refit,
                    "frozen_over_refit_ratio": float(eps_test_frozen / max(eps_test_refit, 1e-30)),
                    "eps_full_ood_per_entry": eps_full_ood,
                    "eta_fov_mean": eta_fov_mean,
                    "eta_coh_mean": eta_coh_mean,
                    "per_channel_test_refit": eps_test_refit_ch,
                    "per_channel_test_frozen": eps_test_frozen_ch,
                    "per_channel_train_refit": eps_train_ch,
                    "parity_diffs": {
                        "test_refit_abs_diff": p_refit,
                        "full_ood_abs_diff": p_full,
                        "eta_abs_diff": p_eta,
                    },
                    "timing": res["timing"],
                    "device_name": res["provenance"]["device_name"],
                    "hostname": res["provenance"]["hostname"],
                }
                runs_out.append(rec)
                out_doc = {
                    "status": "PASS" if len(runs_out) == len(bw_grid) * len(seeds) else "IN_PROGRESS",
                    "generated_at_utc": timestamp_utc(),
                    "lock_sha256": lock["lock_sha256"],
                    "encoding": enc,
                    "fixed_config": cfg,
                    "n_runs": len(runs_out),
                    "runs": runs_out,
                }
                atomic_write_json(out_json, out_doc)
                print(
                    f"[IMGBW] {rid}: refit={eps_test_refit:.4e} | frozen={eps_test_frozen:.4e} "
                    f"({rec['frozen_over_refit_ratio']:.4f}x) | eta={eta_fov_mean:.3e}",
                    flush=True,
                )

    summary = summarize_runs(runs_out, lock)
    final_doc = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": lock["lock_sha256"],
        "encoding": enc,
        "fixed_config": cfg,
        "n_runs": len(runs_out),
        "total_wall_sec": time.time() - t0,
        "summary": summary,
        "runs": runs_out,
    }
    atomic_write_json(out_json, final_doc)
    print(f"[IMGBW] COMPLETE {enc} ({len(runs_out)} runs) -> {out_json.name}", flush=True)


def summarize_runs(runs: list[dict], lock: dict) -> dict:
    cfg = lock["fixed_config"]
    seeds = [int(s) for s in lock["seeds"]]
    bw_grid = [float(x) for x in lock["band_width_grid"]]
    by_enc_bw = {}
    for r in runs:
        key = f"{r['input_dist']}__bw{_bw_tag(r['band_width'])}"
        by_enc_bw.setdefault(key, []).append(r)

    cells = {}
    for k, rs in sorted(by_enc_bw.items()):
        enc = rs[0]["input_dist"]
        bw = rs[0]["band_width"]
        d25 = float(lock["forecasts_by_encoding"][enc]["pred_full_d25"])
        refits = [float(r["eps_test_refit_per_entry"]) for r in rs]
        frozens = [float(r["eps_test_frozen_train_gain_per_entry"]) for r in rs]
        ratios = [float(r["frozen_over_refit_ratio"]) for r in rs]
        etas = [float(r["eta_fov_mean"]) for r in rs]
        cells[k] = {
            "input_dist": enc,
            "band_width": bw,
            "phi_spec_raw": float(bw * float(cfg["K"]) * float(cfg["M_layer"]) / float(cfg["W"])),
            "n_seeds": len(rs),
            "refit_mean": sum(refits) / len(refits),
            "refit_min": min(refits),
            "refit_max": max(refits),
            "frozen_mean": sum(frozens) / len(frozens),
            "frozen_min": min(frozens),
            "frozen_max": max(frozens),
            "frozen_over_refit_ratios": ratios,
            "frozen_over_refit_mean": sum(ratios) / len(ratios),
            "eta_fov_mean": sum(etas) / len(etas),
            "refit_mean_over_full_d25": (sum(refits) / len(refits)) / d25,
            "frozen_mean_over_full_d25": (sum(frozens) / len(frozens)) / d25,
        }

    paired_drop = {}
    all_contrasts_pass = True
    for enc in sorted({r["input_dist"] for r in runs}):
        paired_drop[enc] = {}
        for s in seeds:
            r_map = {r["band_width"]: r for r in runs if r["input_dist"] == enc and int(r["seed"]) == s}
            if set(bw_grid).issubset(r_map):
                c = {
                    "refit_bw005_over_bw0175": r_map[0.05]["eps_test_refit_per_entry"] / r_map[0.175]["eps_test_refit_per_entry"],
                    "refit_bw005_over_bw030": r_map[0.05]["eps_test_refit_per_entry"] / r_map[0.30]["eps_test_refit_per_entry"],
                    "refit_bw0175_over_bw030": r_map[0.175]["eps_test_refit_per_entry"] / r_map[0.30]["eps_test_refit_per_entry"],
                    "frozen_bw005_over_bw0175": r_map[0.05]["eps_test_frozen_train_gain_per_entry"] / r_map[0.175]["eps_test_frozen_train_gain_per_entry"],
                    "frozen_bw005_over_bw030": r_map[0.05]["eps_test_frozen_train_gain_per_entry"] / r_map[0.30]["eps_test_frozen_train_gain_per_entry"],
                }
                paired_drop[enc][f"seed_{s}"] = c
                if min(c["refit_bw005_over_bw0175"], c["refit_bw005_over_bw030"], c["frozen_bw005_over_bw0175"], c["frozen_bw005_over_bw030"]) <= 10.0:
                    all_contrasts_pass = False

    max_parity = max(
        max(r["parity_diffs"]["test_refit_abs_diff"], r["parity_diffs"]["full_ood_abs_diff"], r["parity_diffs"]["eta_abs_diff"])
        for r in runs
    ) if runs else 0.0
    max_frozen_ratio = max((float(r["frozen_over_refit_ratio"]) for r in runs), default=1.0)
    return {
        "cells": cells,
        "paired_seed_improvements": paired_drop,
        "max_parity_diff": float(max_parity),
        "scientific_criteria_evaluation": {
            "primary_hypothesis_gt10x_all_paired_seeds_pass": bool(all_contrasts_pass and bool(paired_drop)),
            "max_run_frozen_over_refit_ratio": float(max_frozen_ratio),
        },
    }


def merge_shards(paths: list[Path], out_path: Path) -> None:
    lock = verify_lock()
    cfg = lock["fixed_config"]
    locked_encs = list(lock["encodings"])
    bw_grid = [float(x) for x in lock["band_width_grid"]]
    seeds = [int(s) for s in lock["seeds"]]
    expected_keys = {(e, round(bw, 6), int(s)) for e in locked_encs for bw in bw_grid for s in seeds}

    all_runs = []
    seen = set()
    seen_cells = set()
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("lock_sha256") != lock["lock_sha256"]:
            raise RuntimeError(f"Lock hash mismatch in {p}")
        if doc.get("status") != "PASS":
            raise RuntimeError(f"Shard {p} status={doc.get('status')}")
        for r in doc["runs"]:
            if r.get("status") != "PASS":
                raise RuntimeError(f"Run {r.get('run_id')} has status={r.get('status')}")
            if r["run_id"] in seen:
                raise RuntimeError(f"Duplicate run_id {r['run_id']}")
            cell_key = (str(r["input_dist"]), round(float(r["band_width"]), 6), int(r["seed"]))
            if cell_key in seen_cells:
                raise RuntimeError(f"Duplicate locked cell key {cell_key}")
            if cell_key not in expected_keys:
                raise RuntimeError(f"Unexpected non-locked cell key {cell_key}")
            if abs(float(r["N_over_D_full"]) - float(cfg["N_over_D_full"])) > 1e-12:
                raise RuntimeError(f"Config mismatch N_over_D_full in {r['run_id']}")
            seen.add(r["run_id"])
            seen_cells.add(cell_key)
            all_runs.append(r)

    missing_keys = sorted(expected_keys - seen_cells)
    if missing_keys or len(all_runs) != len(expected_keys):
        raise RuntimeError(
            f"Incomplete merge: got {len(all_runs)}/{len(expected_keys)} locked cases; "
            f"missing sample={missing_keys[:5]}"
        )

    merged = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": lock["lock_sha256"],
        "fixed_config": cfg,
        "encodings": locked_encs,
        "band_width_grid": bw_grid,
        "seeds": seeds,
        "n_runs": len(all_runs),
        "summary": summarize_runs(all_runs, lock),
        "runs": sorted(all_runs, key=lambda r: (r["input_dist"], r["band_width"], r["seed"])),
    }
    atomic_write_json(out_path, merged)
    print(f"[IMGBW] Merged {len(all_runs)}/{len(expected_keys)} locked runs -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create_lock", action="store_true")
    ap.add_argument("--encoding", choices=ENCODINGS, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--merge_out", type=Path, default=RES_STEP8_DIR / "image_bw_fixed_gain_control.json")
    args = ap.parse_args()

    if args.create_lock:
        lp = create_lock()
        doc = verify_lock()
        print(f"LOCK CREATED: {lp} | lock_sha256={doc['lock_sha256']}", flush=True)
        return
    if args.merge:
        merge_shards(args.merge, args.merge_out)
        return
    if args.encoding is None:
        raise SystemExit("Pass --create_lock, --merge ..., or --encoding {mnist_spatial,fmnist_pca_complex}")
    out_p = args.out_json or (RES_STEP8_DIR / f"image_bw_fixed_gain_{args.encoding}.json")
    run_encoding(args.encoding, args.gpu, args.min_free_gb, out_p)


if __name__ == "__main__":
    main()
