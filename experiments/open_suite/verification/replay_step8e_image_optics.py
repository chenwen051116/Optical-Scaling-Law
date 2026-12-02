#!/usr/bin/env python3
"""Offline CPU replay of Step-8E & Step-8F archived image optics (no GPU or retraining required)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def _fit_channel_gains_np(A_true: np.ndarray, A_est: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    W = A_true.shape[0]
    sig = np.broadcast_to(sigma[None], (W, sigma.shape[0], sigma.shape[1]))
    as_t = np.matmul(A_true, sig)
    as_e = np.matmul(A_est, sig)
    num = np.sum(as_t * np.conj(A_est), axis=(-2, -1))
    den = np.maximum(np.real(np.sum(as_e * np.conj(A_est), axis=(-2, -1))), 1e-30)
    return num / den


def _eval_with_gain_np(A_true: np.ndarray, A_est: np.ndarray, sigma: np.ndarray, m: np.ndarray) -> tuple[float, list[float]]:
    W, No, _Ni = A_true.shape
    sig = np.broadcast_to(sigma[None], (W, sigma.shape[0], sigma.shape[1]))
    diff = A_true - m[:, None, None] * A_est
    err_tr = np.real(np.sum(np.matmul(diff, sig) * np.conj(diff), axis=(-2, -1)))
    tr_sig = np.maximum(np.real(np.trace(sig, axis1=-2, axis2=-1)), 1e-30)
    per_ch = err_tr / (float(No) * tr_sig)
    return float(np.mean(per_ch)), [float(x) for x in per_ch.tolist()]


def _eval_full_space_np(A_true: np.ndarray, A_est: np.ndarray) -> float:
    W, No, Ni = A_true.shape
    a_t = A_true.reshape(W, No * Ni)
    a_e = A_est.reshape(W, No * Ni)
    num = np.sum(a_t * np.conj(a_e), axis=-1)
    den = np.maximum(np.real(np.sum(a_e * np.conj(a_e), axis=-1)), 1e-30)
    m = num / den
    diff = a_t - m[:, None] * a_e
    return float(np.mean(np.sum(np.abs(diff) ** 2, axis=-1) / float(No * Ni)))


def _eval_full_space_fixed_gain_np(A_true: np.ndarray, A_est: np.ndarray, m: np.ndarray) -> float:
    diff = A_true - m[:, None, None] * A_est
    return float(np.mean(np.abs(diff) ** 2))


def _verify_raw_data_and_pca(
    project_root: Path,
    ctrl: dict,
    lock: dict,
    moments: np.lib.npyio.NpzFile,
    cache_dir: Path | None,
    require_raw_data: bool = False,
    moments_8f: np.lib.npyio.NpzFile | None = None,
    meta_8f: dict | None = None,
    moments_8g: np.lib.npyio.NpzFile | None = None,
    meta_8g: dict | None = None,
    moments_8h: np.lib.npyio.NpzFile | None = None,
    meta_8h: dict | None = None,
    moments_8i: np.lib.npyio.NpzFile | None = None,
    meta_8i: dict | None = None,
) -> dict:
    pca_lock = lock["train_only_calibration_spectra"]["fmnist_pca_complex"]
    pca_meta = ctrl.get("image_inputs_metadata", {}).get("fmnist_pca_complex", {})
    for k in ("idx_train_gz_sha256", "pca_mean_sha256", "pca_topV_sha256", "pairing_rule"):
        assert pca_meta.get(k) == pca_lock.get(k), f"Step-8E PCA metadata mismatch vs lock on {k}: {pca_meta.get(k)} != {pca_lock.get(k)}"
    assert abs(float(pca_meta.get("scale", -1.0)) - float(pca_lock["scale"])) <= 1e-6, "Step-8E PCA scale metadata mismatch vs lock"

    canon_p = project_root / "open_suite" / "results_step8" / "archived_image_optics" / "fmnist_pca_transform_canonical.npz"
    assert canon_p.is_file(), f"Missing canonical PCA transform archive: {canon_p}"
    assert _sha256_file(canon_p) == "b892da6eab71e450abb1e6e6daa5ab51ef62c5fcdc78cd1ca5a61614a64e523d", "Canonical PCA NPZ file SHA mismatch"
    with np.load(canon_p) as cpz:
        mu_f32 = np.asarray(cpz["mu_f32"], dtype=np.float32)
        topv_f32 = np.asarray(cpz["top_V_f32"], dtype=np.float32)
        assert abs(float(cpz["scale_f64"]) - float(pca_lock["scale"])) <= 1e-8, "Canonical PCA scale_f64 mismatch vs lock"
        mu_sha = hashlib.sha256(mu_f32.tobytes()).hexdigest()
        topv_sha = hashlib.sha256(topv_f32.tobytes()).hexdigest()
        assert mu_sha == pca_lock["pca_mean_sha256"], f"Canonical PCA mu SHA mismatch: {mu_sha}"
        assert topv_sha == pca_lock["pca_topV_sha256"], f"Canonical PCA top_V SHA mismatch: {topv_sha}"
        assert str(cpz["idx_train_gz_sha256"].item()) == pca_lock["idx_train_gz_sha256"]
        assert str(cpz["idx_test_gz_sha256"].item()) == pca_meta["idx_test_gz_sha256"]

    import os
    eff_cache = cache_dir if cache_dir is not None else Path(os.environ.get("D2NN_DATASET_CACHE", "/tmp/d2nn_datasets"))
    req_files = [
        "mnist_train_images.gz",
        "mnist_test_images.gz",
        "fmnist_train_images.gz",
        "fmnist_test_images.gz",
    ]
    if meta_8i is not None or moments_8i is not None:
        req_files.extend(["kmnist_train_images.gz", "kmnist_test_images.gz"])
    missing_raw = [fn for fn in req_files if not (eff_cache / fn).is_file()]
    if missing_raw:
        if require_raw_data:
            raise AssertionError(
                f"--require_raw_data enabled but missing IDX .gz file(s) in {eff_cache}: {missing_raw}"
            )
        return {
            "status": "SKIPPED",
            "cache_dir_redacted": "<supplied>" if cache_dir is not None else "<default>",
            "missing_files": missing_raw,
            "checks_executed": [],
            "raw_pca_tol": 1e-8,
            "raw_spatial_tol": 1e-12,
        }

    import gzip
    import struct

    def _read_idx_f32(p: Path) -> np.ndarray:
        with gzip.open(p, "rb") as f:
            magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            assert magic == 2051
            arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols).astype(np.float32) / np.float32(255.0)
        return arr

    # Verify raw IDX hashes for all datasets against Step-8E..8I metadata
    idx_map = {
        "mnist_spatial": ("mnist_train_images.gz", "mnist_test_images.gz"),
        "fmnist_spatial": ("fmnist_train_images.gz", "fmnist_test_images.gz"),
        "fmnist_pca_complex": ("fmnist_train_images.gz", "fmnist_test_images.gz"),
    }
    img_meta = ctrl.get("image_inputs_metadata", {})
    idx_gz_shas: dict[str, str] = {}
    for enc, (tr_fn, te_fn) in idx_map.items():
        tr_sha = _sha256_file(eff_cache / tr_fn)
        te_sha = _sha256_file(eff_cache / te_fn)
        idx_gz_shas[tr_fn] = tr_sha
        idx_gz_shas[te_fn] = te_sha
        assert tr_sha == img_meta[enc]["idx_train_gz_sha256"], f"Raw IDX mismatch on {tr_fn}"
        assert te_sha == img_meta[enc]["idx_test_gz_sha256"], f"Raw IDX mismatch on {te_fn}"
        if meta_8f and enc in meta_8f:
            assert tr_sha == meta_8f[enc]["idx_train_gz_sha256"] and te_sha == meta_8f[enc]["idx_test_gz_sha256"]
        if meta_8g and enc in meta_8g:
            assert tr_sha == meta_8g[enc]["idx_train_gz_sha256"] and te_sha == meta_8g[enc]["idx_test_gz_sha256"]
        if meta_8h and enc in meta_8h:
            assert tr_sha == meta_8h[enc]["idx_train_gz_sha256"] and te_sha == meta_8h[enc]["idx_test_gz_sha256"]
        if meta_8i and enc in meta_8i:
            assert tr_sha == meta_8i[enc]["idx_train_gz_sha256"] and te_sha == meta_8i[enc]["idx_test_gz_sha256"]

    checks_done = ["idx_4gz_sha256"]
    if meta_8i and "kmnist_spatial" in meta_8i:
        km_tr_sha = _sha256_file(eff_cache / "kmnist_train_images.gz")
        km_te_sha = _sha256_file(eff_cache / "kmnist_test_images.gz")
        idx_gz_shas["kmnist_train_images.gz"] = km_tr_sha
        idx_gz_shas["kmnist_test_images.gz"] = km_te_sha
        assert km_tr_sha == meta_8i["kmnist_spatial"]["idx_train_gz_sha256"], "Raw IDX mismatch on kmnist_train_images.gz"
        assert km_te_sha == meta_8i["kmnist_spatial"]["idx_test_gz_sha256"], "Raw IDX mismatch on kmnist_test_images.gz"
        checks_done.append("idx_kmnist_2gz_sha256")
    raw_pca_tol = 1e-8
    raw_spatial_tol = 1e-12
    max_pca_diff = 0.0
    max_spatial_diff = 0.0

    # Reconstruct FMNIST PCA moments from raw IDX + canonical basis
    fm_tr_imgs = _read_idx_f32(eff_cache / "fmnist_train_images.gz").reshape(-1, 784)
    fm_te_imgs = _read_idx_f32(eff_cache / "fmnist_test_images.gz").reshape(-1, 784)
    with np.load(canon_p) as cpz:
        mu_np = np.asarray(cpz["mu_f32"], dtype=np.float32).reshape(1, 784)
        topv_np = np.asarray(cpz["top_V_f32"], dtype=np.float32).reshape(784, 25)
        scale_f = np.float32(float(cpz["scale_f64"]))
    import math
    import torch

    for split_name, imgs, m_key in (
        ("train", fm_tr_imgs, "sigma_train_fmnist_pca_complex_c128"),
        ("test", fm_te_imgs, "sigma_test_fmnist_pca_complex_c128"),
    ):
        proj = ((torch.from_numpy(imgs) - torch.from_numpy(mu_np)) @ torch.from_numpy(topv_np)).numpy()
        raw_c = ((proj[0::2] + 1j * proj[1::2]) * scale_f).astype(np.complex64).astype(np.complex128)
        sig_rec = (raw_c.T @ np.conj(raw_c)) / float(raw_c.shape[0])
        sig_ref = moments[m_key].astype(np.complex128)
        diff = float(np.max(np.abs(sig_rec - sig_ref)))
        max_pca_diff = max(max_pca_diff, diff)
        assert diff <= raw_pca_tol, f"PCA {split_name} raw reconstruction diff={diff} > {raw_pca_tol}"
    checks_done.append("fmnist_pca_complex_8e")

    # Reconstruct spatial 5x5 moments directly via adaptive 5x5 pooling + train-split energy normalization
    import math
    import torch

    spatial_specs = [
        ("mnist_spatial", "mnist_train_images.gz", "mnist_test_images.gz"),
        ("fmnist_spatial", "fmnist_train_images.gz", "fmnist_test_images.gz"),
    ]
    if moments_8i is not None and "sigma_train_kmnist_spatial_c128" in moments_8i.files:
        spatial_specs.append(("kmnist_spatial", "kmnist_train_images.gz", "kmnist_test_images.gz"))
    for enc, tr_fn, te_fn in spatial_specs:
        tr_t = torch.from_numpy(_read_idx_f32(eff_cache / tr_fn))
        te_t = torch.from_numpy(_read_idx_f32(eff_cache / te_fn))
        tr_down = torch.nn.functional.adaptive_avg_pool2d(tr_t[:, None], (5, 5)).reshape(-1, 25)
        te_down = torch.nn.functional.adaptive_avg_pool2d(te_t[:, None], (5, 5)).reshape(-1, 25)
        scale = math.sqrt((1.0 / 3.0) / float((tr_down ** 2).mean().item()))
        sig_tr_rec = ((tr_down * scale).to(torch.complex64).to(torch.complex128).T @ (tr_down * scale).to(torch.complex64).to(torch.complex128).conj() / tr_down.shape[0]).numpy()
        sig_te_rec = ((te_down * scale).to(torch.complex64).to(torch.complex128).T @ (te_down * scale).to(torch.complex64).to(torch.complex128).conj() / te_down.shape[0]).numpy()
        for mom_tag, mom_npz in [("8e", moments), ("8f", moments_8f), ("8g", moments_8g), ("8h", moments_8h), ("8i", moments_8i)]:
            if mom_npz is None:
                continue
            k_tr = f"sigma_train_{enc}_c128"
            k_te = f"sigma_test_{enc}_c128"
            if k_tr in mom_npz.files and k_te in mom_npz.files:
                d1 = float(np.max(np.abs(sig_tr_rec - mom_npz[k_tr].astype(np.complex128))))
                d2 = float(np.max(np.abs(sig_te_rec - mom_npz[k_te].astype(np.complex128))))
                max_spatial_diff = max(max_spatial_diff, d1, d2)
                assert d1 <= raw_spatial_tol and d2 <= raw_spatial_tol, (
                    f"{enc} ({mom_tag}) raw spatial reconstruction diff train={d1}, test={d2} > {raw_spatial_tol}"
                )
                checks_done.append(f"{enc}_{mom_tag}")

    return {
        "status": "EXECUTED",
        "cache_dir_redacted": "<supplied>" if cache_dir is not None else "<default>",
        "idx_gz_sha256": idx_gz_shas,
        "checks_executed": checks_done,
        "raw_pca_tol": raw_pca_tol,
        "raw_spatial_tol": raw_spatial_tol,
        "max_raw_pca_diff": max_pca_diff,
        "max_raw_spatial_diff": max_spatial_diff,
    }


def _replay_cohort(
    project_root: Path,
    runs: list[dict],
    spec_by_id: dict[str, dict],
    moments: np.lib.npyio.NpzFile,
    tol: float,
    check_full_ood_frozen: bool = False,
) -> dict:
    max_mse_err = 0.0
    max_gain_rel_err = 0.0
    max_eta_fov_err = 0.0
    max_eta_coh_vec_err = 0.0
    max_eta_coh_mean_err = 0.0
    ood_froz_ratios = []

    for r in runs:
        rid = r["run_id"]
        spec = spec_by_id[rid]
        for fk in ("cohort", "input_dist", "K", "M_layer", "W", "B", "seed", "target_seed"):
            assert r.get(fk) == spec.get(fk), f"{rid} field mismatch vs lock on {fk}: {r.get(fk)} != {spec.get(fk)}"
        assert abs(float(r["loss_eps"]) - float(spec["loss_eps"])) <= 1e-40
        assert abs(float(r["band_width"]) - float(spec["band_width"])) <= 1e-9

        npz_p = project_root / r["optics_npz_relpath"]
        assert npz_p.is_file(), f"Missing {npz_p}"
        assert _sha256_file(npz_p) == r["optics_npz_sha256"], f"SHA mismatch on {npz_p}"

        with np.load(npz_p) as dat:
            A_hat = dat["A_hat_c128"].astype(np.complex128)
            A_tgt = dat["A_target_c128"].astype(np.complex128)
            m_tr_ref = dat["m_train_c128"]
            m_te_ref = dat["m_test_c128"]
            eta_fov_ref = dat["eta_fov_ch_f64"]
            eta_coh_ref = dat["eta_coh_ch_f64"]
        enc = r["input_dist"]
        sig_tr = moments[f"sigma_train_{enc}_c128"].astype(np.complex128)
        sig_te = moments[f"sigma_test_{enc}_c128"].astype(np.complex128)

        m_tr = _fit_channel_gains_np(A_tgt, A_hat, sig_tr)
        m_te = _fit_channel_gains_np(A_tgt, A_hat, sig_te)
        rel_mtr = float(np.max(np.abs(m_tr - m_tr_ref) / np.maximum(np.abs(m_tr_ref), 1.0)))
        rel_mte = float(np.max(np.abs(m_te - m_te_ref) / np.maximum(np.abs(m_te_ref), 1.0)))
        assert rel_mtr <= tol, f"m_train relative replay diff exceeded tol on {rid}: {rel_mtr}"
        assert rel_mte <= tol, f"m_test relative replay diff exceeded tol on {rid}: {rel_mte}"
        max_gain_rel_err = max(max_gain_rel_err, rel_mtr, rel_mte)

        eps_tr, eps_tr_ch = _eval_with_gain_np(A_tgt, A_hat, sig_tr, m_tr)
        eps_fr, eps_fr_ch = _eval_with_gain_np(A_tgt, A_hat, sig_te, m_tr)
        eps_rf, eps_rf_ch = _eval_with_gain_np(A_tgt, A_hat, sig_te, m_te)
        eps_full = _eval_full_space_np(A_tgt, A_hat)
        eps_full_froz = _eval_full_space_fixed_gain_np(A_tgt, A_hat, m_tr)
        ood_froz_ratios.append(eps_full_froz / max(eps_full, 1e-30))

        _W, _No, Ni = A_hat.shape
        eta_coh = float(np.mean(np.sum(np.abs(A_hat) ** 2, axis=(-2, -1)) / float(Ni)))
        eta_fov_from_vec = float(np.mean(eta_fov_ref))
        d_eta_fov = abs(eta_fov_from_vec - float(r["eta_fov_mean"]))
        d_eta_coh_vec = float(np.max(np.abs(eta_coh_ref - np.sum(np.abs(A_hat) ** 2, axis=(-2, -1)) / float(Ni))))
        d_eta_coh_mean = abs(eta_coh - float(r["eta_coh_mean"]))
        max_eta_fov_err = max(max_eta_fov_err, d_eta_fov)
        max_eta_coh_vec_err = max(max_eta_coh_vec_err, d_eta_coh_vec)
        max_eta_coh_mean_err = max(max_eta_coh_mean_err, d_eta_coh_mean)
        assert d_eta_fov <= tol and d_eta_coh_vec <= tol and d_eta_coh_mean <= tol, f"eta diff exceeded tol on {rid}"

        mse_diffs = [
            abs(eps_tr - float(r["eps_train_refit_per_entry"])),
            abs(eps_fr - float(r["eps_test_frozen_train_gain_per_entry"])),
            abs(eps_rf - float(r["eps_test_refit_per_entry"])),
            abs(eps_full - float(r["eps_full_ood_per_entry"])),
            float(np.max(np.abs(np.array(eps_fr_ch) - np.array(r["per_channel_test_frozen"])))),
            float(np.max(np.abs(np.array(eps_rf_ch) - np.array(r["per_channel_test_refit"])))),
            float(np.max(np.abs(np.array(eps_tr_ch) - np.array(r["per_channel_train_refit"])))),
        ]
        if check_full_ood_frozen:
            mse_diffs.append(abs(eps_full_froz - float(r["eps_full_ood_frozen_train_gain_per_entry"])))
        m_d = max(mse_diffs)
        max_mse_err = max(max_mse_err, m_d)
        assert m_d <= tol, f"Replay MSE diff exceeded tol on {rid}: {m_d}"

    return {
        "n_replayed": len(runs),
        "max_abs_mse_diff": max_mse_err,
        "max_rel_gain_diff": max_gain_rel_err,
        "max_eta_fov_mean_diff": max_eta_fov_err,
        "max_eta_vec_coh_diff": max(max_eta_coh_vec_err, max_eta_coh_mean_err),
        "max_eta_diff": max(max_eta_fov_err, max_eta_coh_vec_err, max_eta_coh_mean_err),
        "full_ood_frozen_over_refit_min": min(ood_froz_ratios) if ood_froz_ratios else 1.0,
        "full_ood_frozen_over_refit_max": max(ood_froz_ratios) if ood_froz_ratios else 1.0,
    }


def verify_replay(
    project_root: Path,
    tol: float = 1e-12,
    dataset_cache_dir: Path | None = None,
    require_step8f: bool = False,
    require_step8g: bool = False,
    require_step8h: bool = False,
    require_step8i: bool = False,
    require_raw_data: bool = False,
) -> dict:
    s8_dir = project_root / "open_suite" / "results_step8"
    lock_p = s8_dir / "image_bw_replayable_extension_lock.json"
    ctrl_p = s8_dir / "image_bw_replayable_extension.json"
    assert lock_p.is_file(), f"Missing {lock_p}"
    assert ctrl_p.is_file(), f"Missing {ctrl_p}"

    lock_raw = lock_p.read_text(encoding="utf-8")
    assert "eval_" not in lock_raw, "image_bw_replayable_extension_lock.json contains eval_*"
    lock = json.loads(lock_raw)
    assert _canon_hash(lock) == lock["lock_sha256"], "Step-8E lock hash mismatch"

    ctrl = json.loads(ctrl_p.read_text(encoding="utf-8"))
    assert ctrl.get("status") == "PASS" and ctrl.get("lock_sha256") == lock["lock_sha256"]
    runs = ctrl["runs"]
    assert len(runs) == lock["n_cases"] == len(lock["cases"]) == 36
    assert {r["run_id"] for r in runs} == {c["run_id"] for c in lock["cases"]}

    moments_p = project_root / ctrl["second_moments_npz_relpath"]
    assert moments_p.is_file(), f"Missing {moments_p}"
    assert _sha256_file(moments_p) == ctrl["second_moments_npz_sha256"], "Second-moments NPZ hash mismatch"

    s8f_lock_p = s8_dir / "image_bw_step8f_controls_lock.json"
    s8f_ctrl_p = s8_dir / "image_bw_step8f_controls.json"
    has_8f = require_step8f or s8f_ctrl_p.is_file()
    l8f = c8f = m8f_p = None
    if has_8f:
        assert s8f_lock_p.is_file(), f"Missing {s8f_lock_p}"
        assert s8f_ctrl_p.is_file(), f"Missing {s8f_ctrl_p}"
        l8f_raw = s8f_lock_p.read_text(encoding="utf-8")
        assert "eval_" not in l8f_raw, "image_bw_step8f_controls_lock.json contains eval_*"
        l8f = json.loads(l8f_raw)
        assert _canon_hash(l8f) == l8f["lock_sha256"], "Step-8F lock hash mismatch"
        c8f = json.loads(s8f_ctrl_p.read_text(encoding="utf-8"))
        assert c8f.get("status") == "PASS" and c8f.get("lock_sha256") == l8f["lock_sha256"]
        assert len(c8f["runs"]) == l8f["n_cases"] == len(l8f["cases"]) == 39
        assert {r["run_id"] for r in c8f["runs"]} == {c["run_id"] for c in l8f["cases"]}
        m8f_p = project_root / c8f["second_moments_npz_relpath"]
        assert m8f_p.is_file(), f"Missing {m8f_p}"
        assert _sha256_file(m8f_p) == c8f["second_moments_npz_sha256"], "Step-8F second-moments NPZ hash mismatch"

    s8g_lock_p = s8_dir / "image_bw_step8g_identifiability_lock.json"
    s8g_ctrl_p = s8_dir / "image_bw_step8g_identifiability.json"
    has_8g = require_step8g or s8g_ctrl_p.is_file()
    l8g = c8g = m8g_p = None
    if has_8g:
        assert s8g_lock_p.is_file(), f"Missing {s8g_lock_p}"
        assert s8g_ctrl_p.is_file(), f"Missing {s8g_ctrl_p}"
        l8g_raw = s8g_lock_p.read_text(encoding="utf-8")
        assert "eval_" not in l8g_raw, "image_bw_step8g_identifiability_lock.json contains eval_*"
        l8g = json.loads(l8g_raw)
        assert _canon_hash(l8g) == l8g["lock_sha256"], "Step-8G lock hash mismatch"
        c8g = json.loads(s8g_ctrl_p.read_text(encoding="utf-8"))
        assert c8g.get("status") == "PASS" and c8g.get("lock_sha256") == l8g["lock_sha256"]
        assert len(c8g["runs"]) == l8g["n_cases"] == len(l8g["cases"]) == 45
        assert {r["run_id"] for r in c8g["runs"]} == {c["run_id"] for c in l8g["cases"]}
        m8g_p = project_root / c8g["second_moments_npz_relpath"]
        assert m8g_p.is_file(), f"Missing {m8g_p}"
        assert _sha256_file(m8g_p) == c8g["second_moments_npz_sha256"], "Step-8G second-moments NPZ hash mismatch"

    s8h_lock_p = s8_dir / "image_bw_step8h_2d_scaling_lock.json"
    s8h_ctrl_p = s8_dir / "image_bw_step8h_2d_scaling.json"
    has_8h = require_step8h or s8h_ctrl_p.is_file()
    l8h = c8h = m8h_p = None
    s8h_cross_host_diff = None
    if has_8h:
        assert s8h_lock_p.is_file(), f"Missing {s8h_lock_p}"
        assert s8h_ctrl_p.is_file(), f"Missing {s8h_ctrl_p}"
        l8h_raw = s8h_lock_p.read_text(encoding="utf-8")
        assert "eval_" not in l8h_raw, "image_bw_step8h_2d_scaling_lock.json contains eval_*"
        l8h = json.loads(l8h_raw)
        assert _canon_hash(l8h) == l8h["lock_sha256"], "Step-8H lock hash mismatch"
        c8h = json.loads(s8h_ctrl_p.read_text(encoding="utf-8"))
        assert c8h.get("status") == "PASS" and c8h.get("lock_sha256") == l8h["lock_sha256"]
        assert len(c8h["runs"]) == l8h["n_cases"] == len(l8h["cases"]) == 60
        assert {r["run_id"] for r in c8h["runs"]} == {c["run_id"] for c in l8h["cases"]}
        m8h_p = project_root / c8h["second_moments_npz_relpath"]
        assert m8h_p.is_file(), f"Missing {m8h_p}"
        assert _sha256_file(m8h_p) == c8h["second_moments_npz_sha256"], "Step-8H second-moments NPZ hash mismatch"
        m8h_cag_p = s8_dir / "archived_image_optics_step8h" / "step8h_second_moments_cagatay.npz"
        p8h_p = s8_dir / "step8h_moments_cross_host_parity.json"
        if m8h_cag_p.is_file():
            with np.load(m8h_p) as da, np.load(m8h_cag_p) as dc:
                assert sorted(da.files) == sorted(dc.files)
                s8h_cross_host_diff = float(max(np.max(np.abs(da[k].astype(np.complex128) - dc[k].astype(np.complex128))) for k in da.files))
                assert s8h_cross_host_diff <= 1e-15, f"Step-8H two-host moments diff > 1e-15: {s8h_cross_host_diff}"
            if p8h_p.is_file():
                p8h = json.loads(p8h_p.read_text(encoding="utf-8"))
                assert abs(float(p8h["max_abs_diff"]) - s8h_cross_host_diff) <= 1e-18

    s8i_lock_p = s8_dir / "image_bw_step8i_generalization_lock.json"
    s8i_ctrl_p = s8_dir / "image_bw_step8i_generalization.json"
    has_8i = require_step8i or s8i_ctrl_p.is_file()
    l8i = c8i = m8i_p = None
    s8i_cross_host_diff = None
    if has_8i:
        assert s8i_lock_p.is_file(), f"Missing {s8i_lock_p}"
        assert s8i_ctrl_p.is_file(), f"Missing {s8i_ctrl_p}"
        l8i_raw = s8i_lock_p.read_text(encoding="utf-8")
        assert "eval_" not in l8i_raw, "image_bw_step8i_generalization_lock.json contains eval_*"
        l8i = json.loads(l8i_raw)
        assert _canon_hash(l8i) == l8i["lock_sha256"], "Step-8I lock hash mismatch"
        c8i = json.loads(s8i_ctrl_p.read_text(encoding="utf-8"))
        assert c8i.get("status") == "PASS" and c8i.get("lock_sha256") == l8i["lock_sha256"]
        assert len(c8i["runs"]) == l8i["n_cases"] == len(l8i["cases"]) == 48
        assert {r["run_id"] for r in c8i["runs"]} == {c["run_id"] for c in l8i["cases"]}
        m8i_p = project_root / c8i["second_moments_npz_relpath"]
        assert m8i_p.is_file(), f"Missing {m8i_p}"
        assert _sha256_file(m8i_p) == c8i["second_moments_npz_sha256"], "Step-8I second-moments NPZ hash mismatch"
        m8i_cag_p = s8_dir / "archived_image_optics_step8i" / "step8i_second_moments_cagatay.npz"
        p8i_p = s8_dir / "step8i_moments_cross_host_parity.json"
        if m8i_cag_p.is_file():
            with np.load(m8i_p) as da, np.load(m8i_cag_p) as dc:
                assert sorted(da.files) == sorted(dc.files)
                s8i_cross_host_diff = float(max(np.max(np.abs(da[k].astype(np.complex128) - dc[k].astype(np.complex128))) for k in da.files))
                assert s8i_cross_host_diff <= 1e-15, f"Step-8I two-host moments diff > 1e-15: {s8i_cross_host_diff}"
            if p8i_p.is_file():
                p8i = json.loads(p8i_p.read_text(encoding="utf-8"))
                assert abs(float(p8i["max_abs_diff"]) - s8i_cross_host_diff) <= 1e-18

    with np.load(moments_p) as moments:
        m8f_ctx = np.load(m8f_p) if has_8f else None
        m8g_ctx = np.load(m8g_p) if has_8g else None
        m8h_ctx = np.load(m8h_p) if has_8h else None
        m8i_ctx = np.load(m8i_p) if has_8i else None
        try:
            raw_info = _verify_raw_data_and_pca(
                project_root,
                ctrl,
                lock,
                moments,
                dataset_cache_dir,
                require_raw_data=require_raw_data,
                moments_8f=m8f_ctx,
                meta_8f=c8f.get("image_inputs_metadata") if c8f else None,
                moments_8g=m8g_ctx,
                meta_8g=c8g.get("image_inputs_metadata") if c8g else None,
                moments_8h=m8h_ctx,
                meta_8h=c8h.get("image_inputs_metadata") if c8h else None,
                moments_8i=m8i_ctx,
                meta_8i=c8i.get("image_inputs_metadata") if c8i else None,
            )
            s8e_stats = _replay_cohort(
                project_root,
                runs,
                {c["run_id"]: c for c in lock["cases"]},
                moments,
                tol,
                check_full_ood_frozen=False,
            )
            s8f_stats = (
                _replay_cohort(
                    project_root,
                    c8f["runs"],
                    {c["run_id"]: c for c in l8f["cases"]},
                    m8f_ctx,
                    tol,
                    check_full_ood_frozen=True,
                )
                if has_8f
                else None
            )
            s8g_stats = (
                _replay_cohort(
                    project_root,
                    c8g["runs"],
                    {c["run_id"]: c for c in l8g["cases"]},
                    m8g_ctx,
                    tol,
                    check_full_ood_frozen=True,
                )
                if has_8g
                else None
            )
            s8h_stats = (
                _replay_cohort(
                    project_root,
                    c8h["runs"],
                    {c["run_id"]: c for c in l8h["cases"]},
                    m8h_ctx,
                    tol,
                    check_full_ood_frozen=True,
                )
                if has_8h
                else None
            )
            s8i_stats = (
                _replay_cohort(
                    project_root,
                    c8i["runs"],
                    {c["run_id"]: c for c in l8i["cases"]},
                    m8i_ctx,
                    tol,
                    check_full_ood_frozen=True,
                )
                if has_8i
                else None
            )
        finally:
            if m8f_ctx is not None:
                m8f_ctx.close()
            if m8g_ctx is not None:
                m8g_ctx.close()
            if m8h_ctx is not None:
                m8h_ctx.close()
            if m8i_ctx is not None:
                m8i_ctx.close()

    all_st = [s for s in (s8e_stats, s8f_stats, s8g_stats, s8h_stats, s8i_stats) if s is not None]
    out = {
        "n_replayed": sum(s["n_replayed"] for s in all_st),
        "n_replayed_8e": s8e_stats["n_replayed"],
        "n_replayed_8f": s8f_stats["n_replayed"] if s8f_stats else 0,
        "n_replayed_8g": s8g_stats["n_replayed"] if s8g_stats else 0,
        "n_replayed_8h": s8h_stats["n_replayed"] if s8h_stats else 0,
        "n_replayed_8i": s8i_stats["n_replayed"] if s8i_stats else 0,
        "max_abs_mse_diff": max(s["max_abs_mse_diff"] for s in all_st),
        "max_rel_gain_diff": max(s["max_rel_gain_diff"] for s in all_st),
        "max_eta_fov_mean_diff": max(s["max_eta_fov_mean_diff"] for s in all_st),
        "max_eta_vec_coh_diff": max(s["max_eta_vec_coh_diff"] for s in all_st),
        "max_eta_diff": max(s["max_eta_diff"] for s in all_st),
        "full_ood_frozen_over_refit_min_8e": s8e_stats["full_ood_frozen_over_refit_min"],
        "full_ood_frozen_over_refit_max_8e": s8e_stats["full_ood_frozen_over_refit_max"],
        "full_ood_frozen_over_refit_min_8f": s8f_stats["full_ood_frozen_over_refit_min"] if s8f_stats else None,
        "full_ood_frozen_over_refit_max_8f": s8f_stats["full_ood_frozen_over_refit_max"] if s8f_stats else None,
        "full_ood_frozen_over_refit_min_8g": s8g_stats["full_ood_frozen_over_refit_min"] if s8g_stats else None,
        "full_ood_frozen_over_refit_max_8g": s8g_stats["full_ood_frozen_over_refit_max"] if s8g_stats else None,
        "full_ood_frozen_over_refit_min_8h": s8h_stats["full_ood_frozen_over_refit_min"] if s8h_stats else None,
        "full_ood_frozen_over_refit_max_8h": s8h_stats["full_ood_frozen_over_refit_max"] if s8h_stats else None,
        "full_ood_frozen_over_refit_min_8i": s8i_stats["full_ood_frozen_over_refit_min"] if s8i_stats else None,
        "full_ood_frozen_over_refit_max_8i": s8i_stats["full_ood_frozen_over_refit_max"] if s8i_stats else None,
        "step8h_recomputed_cross_host_moments_diff": s8h_cross_host_diff,
        "step8i_recomputed_cross_host_moments_diff": s8i_cross_host_diff,
        "raw_data_checks": raw_info,
        "tol": tol,
    }
    out["max_abs_diff"] = max(out["max_abs_mse_diff"], out["max_rel_gain_diff"], out["max_eta_diff"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--dataset_cache_dir", type=Path, default=None)
    ap.add_argument("--require_step8f", action="store_true")
    ap.add_argument("--require_step8g", action="store_true")
    ap.add_argument("--require_step8h", action="store_true")
    ap.add_argument("--require_step8i", action="store_true")
    ap.add_argument("--require_raw_data", action="store_true")
    args = ap.parse_args()
    out = verify_replay(
        args.project_root.resolve(),
        tol=args.tol,
        dataset_cache_dir=args.dataset_cache_dir,
        require_step8f=args.require_step8f,
        require_step8g=args.require_step8g,
        require_step8h=args.require_step8h,
        require_step8i=args.require_step8i,
        require_raw_data=args.require_raw_data,
    )
    raw = out["raw_data_checks"]
    ood_parts = [f"8E=[{out['full_ood_frozen_over_refit_min_8e']:.4f}, {out['full_ood_frozen_over_refit_max_8e']:.4f}]"]
    if out["n_replayed_8f"]:
        ood_parts.append(f"8F=[{out['full_ood_frozen_over_refit_min_8f']:.4f}, {out['full_ood_frozen_over_refit_max_8f']:.4f}]")
    if out["n_replayed_8g"]:
        ood_parts.append(f"8G=[{out['full_ood_frozen_over_refit_min_8g']:.4f}, {out['full_ood_frozen_over_refit_max_8g']:.4f}]")
    if out["n_replayed_8h"]:
        ood_parts.append(f"8H=[{out['full_ood_frozen_over_refit_min_8h']:.4f}, {out['full_ood_frozen_over_refit_max_8h']:.4f}]")
    if out["n_replayed_8i"]:
        ood_parts.append(f"8I=[{out['full_ood_frozen_over_refit_min_8i']:.4f}, {out['full_ood_frozen_over_refit_max_8i']:.4f}]")
    raw_msg = (
        f"RAW_DATA_CHECKS=EXECUTED({','.join(raw['checks_executed'])}; pca={raw['max_raw_pca_diff']:.2e}<={raw['raw_pca_tol']:.0e}; spatial={raw['max_raw_spatial_diff']:.2e}<={raw['raw_spatial_tol']:.0e})"
        if raw["status"] == "EXECUTED"
        else f"RAW_DATA_CHECKS=SKIPPED(missing={raw['missing_files']} in {raw['cache_dir_redacted']})"
    )
    cohort_str = f"{out['n_replayed_8e']}/36 Step-8E + {out['n_replayed_8f']}/39 Step-8F + {out['n_replayed_8g']}/45 Step-8G"
    if out["n_replayed_8h"]:
        cohort_str += f" + {out['n_replayed_8h']}/60 Step-8H"
    if out["n_replayed_8i"]:
        cohort_str += f" + {out['n_replayed_8i']}/48 Step-8I"
    print(
        f"[PASS] STEP-8 IMAGE OPTICS CPU REPLAY ({cohort_str} = {out['n_replayed']} ops) | "
        f"max_abs_mse_diff={out['max_abs_mse_diff']:.3e} | max_rel_gain_diff={out['max_rel_gain_diff']:.3e} | "
        f"max_eta_fov_mean_diff={out['max_eta_fov_mean_diff']:.3e} | "
        f"max_eta_vec_coh_diff={out['max_eta_vec_coh_diff']:.3e} <= {out['tol']:.1e} | "
        f"ood_frozen_ratio: {' '.join(ood_parts)} | {raw_msg}"
    )


if __name__ == "__main__":
    main()
