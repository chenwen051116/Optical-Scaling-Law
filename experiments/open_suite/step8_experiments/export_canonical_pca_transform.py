#!/usr/bin/env python3
"""Export canonical FMNIST complex PCA transform (mu, top_V, scale) and verify moment reconstruction (#15)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))

import open_optical_runner as oor  # noqa: E402

ARCHIVE_DIR = OPEN_DIR / "results_step8" / "archived_image_optics"
CANON_PCA_NPZ = ARCHIVE_DIR / "fmnist_pca_transform_canonical.npz"
MOMENTS_NPZ = ARCHIVE_DIR / "image_second_moments.npz"
LOCK_PATH = OPEN_DIR / "results_step8" / "image_bw_replayable_extension_lock.json"


def export_and_verify(dataset_cache_dir: Path | None = None) -> dict:
    tr_imgs, tr_gz_sha = oor.load_idx_images_with_meta("fmnist", "train", cache_dir=dataset_cache_dir)
    te_imgs, te_gz_sha = oor.load_idx_images_with_meta("fmnist", "test", cache_dir=dataset_cache_dir)

    Ni = 25
    flat_tr = tr_imgs.reshape(-1, 784)
    mu = flat_tr.mean(dim=0, keepdim=True)
    Xc_tr = flat_tr - mu
    cov784 = (Xc_tr.T @ Xc_tr) / Xc_tr.shape[0]
    _, evecs_all = torch.linalg.eigh(cov784)
    top_V = evecs_all[:, -Ni:].flip(dims=[1])
    proj_tr = Xc_tr @ top_V
    tr_raw = torch.complex(proj_tr[0::2], proj_tr[1::2])
    scale = math.sqrt((1.0 / 3.0) / float((tr_raw.abs() ** 2).mean().item()))

    mu_np = np.asarray(mu.cpu().numpy(), dtype=np.float32)
    topv_np = np.asarray(top_V.cpu().numpy(), dtype=np.float32)
    mu_sha = hashlib.sha256(mu_np.tobytes()).hexdigest()
    topv_sha = hashlib.sha256(topv_np.tobytes()).hexdigest()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    pca_spec = lock["train_only_calibration_spectra"]["fmnist_pca_complex"]
    assert tr_gz_sha == pca_spec["idx_train_gz_sha256"], f"IDX train mismatch: {tr_gz_sha}"
    assert mu_sha == pca_spec["pca_mean_sha256"], f"pca_mean_sha256 mismatch: {mu_sha} != {pca_spec['pca_mean_sha256']}"
    assert topv_sha == pca_spec["pca_topV_sha256"], (
        f"pca_topV_sha256 mismatch on current host ({topv_sha} != {pca_spec['pca_topV_sha256']}); "
        "run this export on a host/runtime matching cagatay's canonical eigh eigenvector signs."
    )

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CANON_PCA_NPZ.with_name(f"{CANON_PCA_NPZ.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        mu_f32=mu_np,
        top_V_f32=topv_np,
        scale_f64=np.float64(scale),
        idx_train_gz_sha256=np.array(tr_gz_sha),
        idx_test_gz_sha256=np.array(te_gz_sha),
        pca_mean_sha256=np.array(mu_sha),
        pca_topV_sha256=np.array(topv_sha),
        pairing_rule=np.array("even_real_odd_imag_train_mean_centered"),
    )
    os.replace(tmp, CANON_PCA_NPZ)

    # Verify thread-invariant reconstruction via open_optical_runner(..., pca_transform_npz=CANON_PCA_NPZ)
    max_diff = 0.0
    with np.load(MOMENTS_NPZ) as mom:
        sig_tr_ref = mom["sigma_train_fmnist_pca_complex_c128"]
        sig_te_ref = mom["sigma_test_fmnist_pca_complex_c128"]
    for nt in (2, torch.get_num_threads()):
        prev_nt = torch.get_num_threads()
        try:
            torch.set_num_threads(nt)
            _tr_c, _te_c, cov_stats = oor.build_image_field_pools(
                "fmnist_pca_complex",
                5,
                cache_dir=dataset_cache_dir,
                pca_transform_npz=CANON_PCA_NPZ,
            )
            d_tr = float(np.max(np.abs(cov_stats["sigma_train_c128"].numpy() - sig_tr_ref)))
            d_te = float(np.max(np.abs(cov_stats["sigma_test_c128"].numpy() - sig_te_ref)))
            max_diff = max(max_diff, d_tr, d_te)
            assert d_tr <= 1e-12 and d_te <= 1e-8, f"PCA reconstruction diff too large (threads={nt}): {d_tr}, {d_te}"
        finally:
            torch.set_num_threads(prev_nt)

    return {
        "canon_npz": str(CANON_PCA_NPZ),
        "sha256": hashlib.sha256(CANON_PCA_NPZ.read_bytes()).hexdigest(),
        "pca_mean_sha256": mu_sha,
        "pca_topV_sha256": topv_sha,
        "scale_f64": float(scale),
        "max_moment_diff": max_diff,
    }


if __name__ == "__main__":
    cache_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    info = export_and_verify(dataset_cache_dir=cache_arg)
    print(f"[CANONICAL PCA OK] topV={info['pca_topV_sha256'][:12]} | scale={info['scale_f64']:.8f} | max_moment_diff={info['max_moment_diff']:.3e}")
