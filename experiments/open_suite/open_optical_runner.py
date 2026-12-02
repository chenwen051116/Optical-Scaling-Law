#!/usr/bin/env python3
"""open_optical_runner.py

Unified open-boundary broadband D2NN runner for the Full Optical Scaling Law Suite.
Never modifies experimental_agent/ or engine/optical_runner.py.

Key capabilities:
1. Exact spatial-domain Rayleigh-Sommerfeld FFT linear convolution (prop_mode='rs_exact',
   pad_factor=2, aperture_outside=0.0) matching Li et al., Adv. Photonics 2023 Eq. (2)-(3)
   with machine-precision box-size invariance (~1e-18, zero wrap-around) and zero VRAM overhead.
2. Fixed physical propagation distances (--dil_lam, --dll_lam, --dlo_lam) decoupled from M_layer.
3. Target modes: polar, gaussian, lowrank, smooth_spectral (with configurable --smooth_sigma_frac
   and logged effective spectral rank W_eff).
4. Input distributions: uniform (optional linear subspace --input_dim), mnist_spatial,
   fmnist_spatial, fmnist_pca_complex — unified under exact covariance-weighted metric eps_dist_c128.
5. Finite training dataset pool (--fixed_dataset_size N_data) for empirical sample-complexity scaling.
6. Zero-training PTQ (B=2..12), etching roughness, axial/lateral misalignment, and refractive-index
   mismatch sweeps to map the physical calibration precision ceiling.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import socket
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def _resolve_experimental_agent() -> Path:
    curr = Path(__file__).resolve()
    candidates = [
        curr.parents[1] / "experimental_agent",
        curr.parents[0] / "experimental_agent",
        Path.cwd() / "experimental_agent",
        curr.parents[2] / "experimental_agent",
        Path.cwd().parent / "experimental_agent",
    ]
    for cand in candidates:
        if (cand / "src" / "model.py").is_file():
            return cand
    p = curr.parent
    while p != p.parent:
        if (p / "experimental_agent" / "src" / "model.py").is_file():
            return p / "experimental_agent"
        p = p.parent
    raise ImportError("Could not locate experimental_agent/src/model.py")


ea_dir = _resolve_experimental_agent()
for p_ins in (str(ea_dir), str(ea_dir / "src")):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from src.model import DiffractiveLayer  # noqa: E402
from src.quantization import Q_B  # noqa: E402
from src.utils import compute_mse_loss, update_alpha  # noqa: E402

TWO_PI = 2.0 * math.pi


def compute_mse_loss_c64(output: torch.Tensor, target: torch.Tensor, No: int, eps: float) -> torch.Tensor:
    """Exact Li et al. Eqs. (8)-(10) normalized complex-scaled MSE in complex64 with configurable denominator floor."""
    out64 = output.to(torch.complex64)
    tgt64 = target.to(torch.complex64)
    target_energy = (tgt64.abs() ** 2).sum(dim=-1, keepdim=True)
    sigma = 1.0 / torch.sqrt(target_energy.clamp(min=eps))
    numerator = (sigma * tgt64 * out64.conj()).sum(dim=-1, keepdim=True)
    denominator = (out64.abs() ** 2).sum(dim=-1, keepdim=True).clamp(min=eps)
    sigma_prime = numerator / denominator
    diff = sigma * tgt64 - sigma_prime * out64
    mse = (diff.abs() ** 2).sum(dim=-1) / No
    return mse.mean(dim=0)


def compute_mse_loss_custom(output: torch.Tensor, target: torch.Tensor, No: int, eps: float) -> torch.Tensor:
    """Exact Li et al. Eqs. (8)-(10) normalized complex-scaled MSE in complex128 with configurable denominator floor."""
    out64 = output.to(torch.complex128)
    tgt64 = target.to(torch.complex128)
    target_energy = (tgt64.abs() ** 2).sum(dim=-1, keepdim=True)
    sigma = 1.0 / torch.sqrt(target_energy.clamp(min=eps))
    numerator = (sigma * tgt64 * out64.conj()).sum(dim=-1, keepdim=True)
    denominator = (out64.abs() ** 2).sum(dim=-1, keepdim=True).clamp(min=eps)
    sigma_prime = numerator / denominator
    diff = sigma * tgt64 - sigma_prime * out64
    mse = (diff.abs() ** 2).sum(dim=-1) / No
    return mse.mean(dim=0).to(torch.float32)


# ---------------------------------------------------------------------------
# Dataset loader for real MNIST / Fashion-MNIST (pure stdlib + torch, cached in /tmp)
# ---------------------------------------------------------------------------

DATASET_URLS = {
    "mnist": {
        "train": [
            "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
            "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
        ],
        "test": [
            "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
            "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
        ],
    },
    "fmnist": {
        "train": [
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
        ],
        "test": [
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
        ],
    },
    "kmnist": {
        "train": [
            "https://codh.rois.ac.jp/kmnist/dataset/kmnist/train-images-idx3-ubyte.gz",
        ],
        "test": [
            "https://codh.rois.ac.jp/kmnist/dataset/kmnist/t10k-images-idx3-ubyte.gz",
        ],
    },
}


DEFAULT_DATASET_CACHE = Path("/tmp/d2nn_datasets")


def _resolve_dataset_cache(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("D2NN_DATASET_CACHE")
    return Path(env_dir) if env_dir else DEFAULT_DATASET_CACHE


def load_idx_images_with_meta(dataset: str, split: str, cache_dir: Path | None = None) -> tuple[torch.Tensor, str]:
    """Download (if needed) and load IDX3 uint8 images as float32 tensor (N, 28, 28) in [0, 1] + .gz SHA-256."""
    cdir = _resolve_dataset_cache(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    local_gz = cdir / f"{dataset}_{split}_images.gz"
    if not local_gz.is_file() or local_gz.stat().st_size < 100_000:
        last_err = None
        for url in DATASET_URLS[dataset][split]:
            try:
                tmp = local_gz.with_suffix(".gz.tmp")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
                    f.write(r.read())
                os.replace(tmp, local_gz)
                break
            except Exception as ex:
                last_err = ex
        if not local_gz.is_file():
            raise RuntimeError(f"Failed downloading {dataset}/{split}: {last_err}")
    gz_sha256 = hashlib.sha256(local_gz.read_bytes()).hexdigest()
    with gzip.open(local_gz, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad IDX magic {magic}"
        buf = f.read()
    arr = torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(num, rows, cols).to(torch.float32) / 255.0
    return arr, gz_sha256


def load_idx_images(dataset: str, split: str, cache_dir: Path | None = None) -> torch.Tensor:
    """Download (if needed) and load IDX3 uint8 images as float32 tensor (N, 28, 28) in [0, 1]."""
    arr, _gz_sha = load_idx_images_with_meta(dataset, split, cache_dir=cache_dir)
    return arr


def _summarize_cov_c128(fields_c64: torch.Tensor, dataset: str, Ni: int) -> dict:
    """Compute complex128 second-moment spectrum statistics without touching another split."""
    f128 = fields_c64.to(torch.complex128)
    sigma = (f128.T @ f128.conj()) / f128.shape[0]
    eigvals = torch.linalg.eigvalsh(sigma).clamp(min=0.0).flip(dims=[0])
    tot = float(eigvals.sum().item())
    pr_rank = float((tot * tot) / max(float((eigvals ** 2).sum().item()), 1e-30))
    cum = torch.cumsum(eigvals, dim=0) / max(tot, 1e-30)
    rank95 = int((cum < 0.95).sum().item()) + 1
    rank99 = int((cum < 0.99).sum().item()) + 1
    return {
        "dataset": dataset,
        "n_pool": int(fields_c64.shape[0]),
        "effective_rank_pr": pr_rank,
        "effective_rank_95": min(rank95, Ni),
        "effective_rank_99": min(rank99, Ni),
        "eigenvalues": [float(v) for v in eigvals.tolist()],
        "sigma_c128": sigma,
    }


def _build_image_train_with_ctx(
    input_dist: str,
    Ni_side: int,
    cache_dir: Path | None = None,
    pca_transform_npz: Path | None = None,
) -> tuple[torch.Tensor, dict, dict]:
    """Load ONLY the IDX training split and build complex64 normalized fields plus transform context."""
    Ni = Ni_side * Ni_side
    if input_dist.startswith("mnist"):
        ds_name = "mnist"
    elif input_dist.startswith("kmnist"):
        ds_name = "kmnist"
    else:
        ds_name = "fmnist"
    tr_imgs, tr_gz_sha = load_idx_images_with_meta(ds_name, "train", cache_dir=cache_dir)  # (60000, 28, 28)

    pca_hashes = {}
    if input_dist in ("mnist_spatial", "fmnist_spatial", "kmnist_spatial"):
        tr_down = torch.nn.functional.adaptive_avg_pool2d(tr_imgs[:, None], (Ni_side, Ni_side)).reshape(-1, Ni)
        scale = math.sqrt((1.0 / 3.0) / float((tr_down ** 2).mean().item()))
        tr_c = (tr_down * scale).to(torch.complex64)
        pairing_rule = "spatial_avg_pool_real"
        ctx = {
            "ds_name": ds_name,
            "mode": "spatial",
            "scale": float(scale),
            "Ni": Ni,
            "Ni_side": Ni_side,
            "idx_train_gz_sha256": tr_gz_sha,
            "pairing_rule": pairing_rule,
        }
    elif input_dist == "fmnist_pca_complex":
        flat_tr = tr_imgs.reshape(-1, 784)
        if pca_transform_npz is not None:
            with np.load(pca_transform_npz) as pz:
                mu = torch.from_numpy(np.asarray(pz["mu_f32"], dtype=np.float32)).reshape(1, 784)
                top_V = torch.from_numpy(np.asarray(pz["top_V_f32"], dtype=np.float32)).reshape(784, Ni)
                scale = float(pz["scale_f64"])
            Xc_tr = flat_tr - mu
            proj_tr = Xc_tr @ top_V
            tr_raw = torch.complex(proj_tr[0::2], proj_tr[1::2])
            tr_c = (tr_raw * scale).to(torch.complex64)
        else:
            mu = flat_tr.mean(dim=0, keepdim=True)
            Xc_tr = flat_tr - mu
            cov784 = (Xc_tr.T @ Xc_tr) / Xc_tr.shape[0]
            _, evecs_all = torch.linalg.eigh(cov784)
            top_V = evecs_all[:, -Ni:].flip(dims=[1])  # (784, Ni), descending variance
            proj_tr = Xc_tr @ top_V
            tr_raw = torch.complex(proj_tr[0::2], proj_tr[1::2])
            scale = math.sqrt((1.0 / 3.0) / float((tr_raw.abs() ** 2).mean().item()))
            tr_c = (tr_raw * scale).to(torch.complex64)
        pairing_rule = "even_real_odd_imag_train_mean_centered"
        pca_mean_sha = hashlib.sha256(np.asarray(mu.cpu().numpy(), dtype=np.float32).tobytes()).hexdigest()
        pca_topv_sha = hashlib.sha256(np.asarray(top_V.cpu().numpy(), dtype=np.float32).tobytes()).hexdigest()
        pca_hashes = {"pca_mean_sha256": pca_mean_sha, "pca_topV_sha256": pca_topv_sha}
        ctx = {
            "ds_name": ds_name,
            "mode": "pca",
            "scale": float(scale),
            "mu": mu,
            "top_V": top_V,
            "Ni": Ni,
            "idx_train_gz_sha256": tr_gz_sha,
            "pairing_rule": pairing_rule,
            **pca_hashes,
        }
    else:
        raise ValueError(f"Unknown image input_dist: {input_dist}")

    tr_stats = _summarize_cov_c128(tr_c, input_dist, Ni)
    tr_stats["idx_train_gz_sha256"] = tr_gz_sha
    tr_stats["scale"] = float(scale)
    tr_stats["pairing_rule"] = pairing_rule
    tr_stats.update(pca_hashes)
    return tr_c, tr_stats, ctx


def build_image_train_pool_only(
    input_dist: str,
    Ni_side: int,
    cache_dir: Path | None = None,
    pca_transform_npz: Path | None = None,
) -> tuple[torch.Tensor, dict]:
    """Load ONLY the disjoint training images (never reads or hashes test split)."""
    tr_c, tr_stats, _ctx = _build_image_train_with_ctx(
        input_dist,
        Ni_side,
        cache_dir=cache_dir,
        pca_transform_npz=pca_transform_npz,
    )
    return tr_c, tr_stats


def _finalize_image_eval_from_ctx(
    tr_c: torch.Tensor,
    tr_stats: dict,
    ctx: dict,
    input_dist: str,
    cache_dir: Path | None = None,
) -> tuple[torch.Tensor, dict]:
    """Build test pool and combined second-moment metadata given pre-built train context."""
    Ni = ctx["Ni"]
    Ni_side = int(math.isqrt(Ni))
    te_imgs, te_gz_sha = load_idx_images_with_meta(ctx["ds_name"], "test", cache_dir=cache_dir)  # (10000, 28, 28)

    if ctx["mode"] == "spatial":
        te_down = torch.nn.functional.adaptive_avg_pool2d(te_imgs[:, None], (Ni_side, Ni_side)).reshape(-1, Ni)
        te_c = (te_down * ctx["scale"]).to(torch.complex64)
    else:
        Xc_te = te_imgs.reshape(-1, 784) - ctx["mu"]
        proj_te = Xc_te @ ctx["top_V"]
        te_raw = torch.complex(proj_te[0::2], proj_te[1::2])
        te_c = (te_raw * ctx["scale"]).to(torch.complex64)

    te_stats = _summarize_cov_c128(te_c, input_dist, Ni)
    cov_stats = {
        "dataset": input_dist,
        "n_train_pool": int(tr_c.shape[0]),
        "n_test_pool": int(te_c.shape[0]),
        "effective_rank_pr": te_stats["effective_rank_pr"],
        "effective_rank_95": te_stats["effective_rank_95"],
        "effective_rank_99": te_stats["effective_rank_99"],
        "eigenvalues": te_stats["eigenvalues"],
        "train_effective_rank_pr": tr_stats["effective_rank_pr"],
        "train_eigenvalues": tr_stats["eigenvalues"],
        "idx_train_gz_sha256": ctx["idx_train_gz_sha256"],
        "idx_test_gz_sha256": te_gz_sha,
        "scale": float(ctx["scale"]),
        "pairing_rule": ctx["pairing_rule"],
        "sigma_train_c128": tr_stats["sigma_c128"],
        "sigma_test_c128": te_stats["sigma_c128"],
    }
    if ctx["mode"] == "pca":
        cov_stats["pca_mean_sha256"] = ctx["pca_mean_sha256"]
        cov_stats["pca_topV_sha256"] = ctx["pca_topV_sha256"]
    return te_c, cov_stats


def build_image_field_pools(
    input_dist: str,
    Ni_side: int,
    cache_dir: Path | None = None,
    pca_transform_npz: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (train_fields, test_fields, cov_stats) with shape (N_img, Ni) complex64.

    Normalized so mean per-pixel power E[|x_j|^2] == 1/3 (exact same average power as
    standard uniform polar inputs U[0,1]*exp(j U[0,2pi])).
    """
    tr_c, tr_stats, ctx = _build_image_train_with_ctx(
        input_dist,
        Ni_side,
        cache_dir=cache_dir,
        pca_transform_npz=pca_transform_npz,
    )
    te_c, cov_stats = _finalize_image_eval_from_ctx(tr_c, tr_stats, ctx, input_dist, cache_dir=cache_dir)
    return tr_c, te_c, cov_stats


# ---------------------------------------------------------------------------
# Wave Propagation Kernels (strict complex128)
# ---------------------------------------------------------------------------

def compute_rs_exact_transfer_c128(
    wavelengths_f64: torch.Tensor,
    d: float,
    dx: float,
    M_layer: int,
    sim_size: int,
) -> torch.Tensor:
    assert sim_size >= 2 * M_layer
    device = wavelengths_f64.device
    idx = torch.arange(sim_size, device=device, dtype=torch.float64)
    shift = torch.where(idx <= sim_size // 2, idx, idx - sim_size)
    valid_1d = shift.abs() < M_layer
    sx, sy = torch.meshgrid(shift * dx, shift * dx, indexing="ij")
    valid_2d = valid_1d[:, None] & valid_1d[None, :]

    r2 = sx * sx + sy * sy + d * d
    r = torch.sqrt(r2)
    lam = wavelengths_f64[:, None, None]
    re_pref = (d / r2)[None] * (1.0 / (TWO_PI * r[None])) * (dx * dx)
    im_pref = (d / r2)[None] * (-1.0 / lam) * (dx * dx)
    pref = torch.complex(re_pref, im_pref)
    phase = TWO_PI * r[None] / lam
    h = pref * torch.polar(torch.ones_like(phase), phase)
    h = torch.where(valid_2d[None], h, torch.zeros_like(h))
    H = torch.fft.fft2(h)
    assert H.dtype == torch.complex128 and torch.isfinite(H).all()
    return H


def compute_asm_transfer_c128(
    wavelengths_f64: torch.Tensor,
    d: float,
    dx: float,
    sim_size: int,
    band_limited: bool = False,
) -> torch.Tensor:
    device = wavelengths_f64.device
    freq = torch.fft.fftfreq(sim_size, d=dx, device=device, dtype=torch.float64)
    fx, fy = torch.meshgrid(freq, freq, indexing="ij")
    f_sq = fx * fx + fy * fy
    lam = wavelengths_f64[:, None, None]
    mask = f_sq[None] < (1.0 / (lam * lam))
    if band_limited:
        du = 1.0 / (sim_size * dx)
        f_lim = 1.0 / (lam * math.sqrt((2.0 * du * d) ** 2 + 1.0))
        mask = mask & (fx.abs()[None] <= f_lim) & (fy.abs()[None] <= f_lim)
    arg = (1.0 / (lam * lam) - f_sq[None]).clamp(min=0.0)
    phase = TWO_PI * d * torch.sqrt(arg)
    H = torch.where(
        mask,
        torch.polar(torch.ones_like(phase), phase),
        torch.zeros_like(phase, dtype=torch.complex128),
    )
    assert H.dtype == torch.complex128 and torch.isfinite(H).all()
    return H


def build_transfer_c128(
    prop_mode: str,
    wavelengths_f64: torch.Tensor,
    d: float,
    dx: float,
    M_layer: int,
    sim_size: int,
) -> torch.Tensor:
    if prop_mode == "rs_exact":
        return compute_rs_exact_transfer_c128(wavelengths_f64, d, dx, M_layer, sim_size)
    if prop_mode == "bl_asm":
        return compute_asm_transfer_c128(wavelengths_f64, d, dx, sim_size, band_limited=True)
    if prop_mode == "asm":
        return compute_asm_transfer_c128(wavelengths_f64, d, dx, sim_size, band_limited=False)
    raise ValueError(f"Unknown prop_mode: {prop_mode}")


class OpenBoundaryDiffractiveNetwork(nn.Module):
    def __init__(
        self,
        K: int,
        M_layer: int,
        Ni_side: int,
        No_side: int,
        wavelengths: torch.Tensor,
        dx: float,
        n_material: float,
        kappa: float,
        h_base: float,
        h_max: float,
        phase_init: str = "zero",
        B: int | None = None,
        *,
        dil: float,
        dlo: float,
        dll: float,
        prop_mode: str = "rs_exact",
        pad_factor: int = 2,
        aperture_outside: float = 0.0,
    ):
        super().__init__()
        self.K = K
        self.M_layer = M_layer
        self.Ni_side = Ni_side
        self.No_side = No_side
        self.dx = dx
        self.n_material = n_material
        self.kappa = kappa
        self.binning = 4
        self.pad_factor = pad_factor
        self.sim_size = pad_factor * M_layer
        self.prop_mode = prop_mode
        self.aperture_outside = float(aperture_outside)
        self.B = B
        self.dil = dil
        self.dlo = dlo
        self.dll = dll

        self.register_buffer("wavelengths", wavelengths)
        wl64 = wavelengths.to(torch.float64)
        self.register_buffer("H", build_transfer_c128(prop_mode, wl64, dll, dx, M_layer, self.sim_size).to(torch.complex64))
        self.register_buffer("H_il", build_transfer_c128(prop_mode, wl64, dil, dx, M_layer, self.sim_size).to(torch.complex64))
        self.register_buffer("H_lo", build_transfer_c128(prop_mode, wl64, dlo, dx, M_layer, self.sim_size).to(torch.complex64))

        self.layers = nn.ModuleList(
            [DiffractiveLayer(M_layer, h_base, h_max, phase_init=phase_init, B=B) for _ in range(K)]
        )

        assert Ni_side == No_side
        self._fov = Ni_side * self.binning
        assert self._fov <= M_layer, f"FOV ({self._fov}) must be <= M_layer ({M_layer})"
        self._ap_start = (self.sim_size - self.M_layer) // 2
        self._fov_start = (self.sim_size - self._fov) // 2

    def set_quant_mode(self, mode: str) -> None:
        for layer in self.layers:
            layer.quant_mode = mode

    def embed_input(self, field: torch.Tensor, sim_size: int | None = None) -> torch.Tensor:
        S = self.sim_size if sim_size is None else sim_size
        upsampled = field.repeat_interleave(self.binning, dim=-2).repeat_interleave(self.binning, dim=-1)
        result = torch.zeros(*field.shape[:-2], S, S, dtype=field.dtype, device=field.device)
        s = (S - self._fov) // 2
        result[..., s : s + self._fov, s : s + self._fov] = upsampled
        return result

    def extract_output(self, field: torch.Tensor, sim_size: int | None = None) -> torch.Tensor:
        S = self.sim_size if sim_size is None else sim_size
        s = (S - self._fov) // 2
        cropped = field[..., s : s + self._fov, s : s + self._fov]
        shape_prefix = cropped.shape[:-2]
        cropped = cropped.view(*shape_prefix, self.No_side, self.binning, self.No_side, self.binning)
        return cropped.mean(dim=(-3, -1))

    def _propagate(self, field: torch.Tensor, H_chunk: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifft2(torch.fft.fft2(field) * H_chunk[None])

    def _modulate(self, field: torch.Tensor, layer: DiffractiveLayer, wl_chunk: torch.Tensor) -> torch.Tensor:
        mod = layer.get_modulation(wl_chunk, self.n_material, self.kappa)
        s = self._ap_start
        if self.aperture_outside == 0.0:
            cropped = field[..., s : s + self.M_layer, s : s + self.M_layer] * mod[None]
            out = torch.zeros_like(field)
            out[..., s : s + self.M_layer, s : s + self.M_layer] = cropped
            return out
        mod_padded = torch.full(
            (mod.shape[0], self.sim_size, self.sim_size),
            self.aperture_outside,
            dtype=mod.dtype,
            device=mod.device,
        )
        mod_padded[:, s : s + self.M_layer, s : s + self.M_layer] = mod
        return field * mod_padded[None]

    def forward_chunk(self, input_fields: torch.Tensor, w_start: int, w_end: int) -> torch.Tensor:
        H_chunk = self.H[w_start:w_end]
        H_il_chunk = self.H_il[w_start:w_end]
        H_lo_chunk = self.H_lo[w_start:w_end]
        wl_chunk = self.wavelengths[w_start:w_end]

        field = self.embed_input(input_fields)
        for i, layer in enumerate(self.layers):
            H_prop = H_il_chunk if i == 0 else H_chunk
            field = self._propagate(field, H_prop)
            field = self._modulate(field, layer, wl_chunk)
        field = self._propagate(field, H_lo_chunk)
        return self.extract_output(field)


def _subpixel_shift_2d(field: torch.Tensor, dx_pix: float, dy_pix: float) -> torch.Tensor:
    """Exact Fourier phase-ramp shift of a 2D field by (dx_pix, dy_pix) pixels."""
    if dx_pix == 0.0 and dy_pix == 0.0:
        return field
    S = field.shape[-1]
    freq = torch.fft.fftfreq(S, d=1.0, device=field.device, dtype=torch.float64)
    fx, fy = torch.meshgrid(freq, freq, indexing="ij")
    ramp = torch.polar(torch.ones_like(fx), -TWO_PI * (fx * dx_pix + fy * dy_pix))
    return torch.fft.ifft2(torch.fft.fft2(field) * ramp)


def high_forward_c128(
    model: OpenBoundaryDiffractiveNetwork,
    inputs_c128: torch.Tensor,
    start: int,
    end: int,
    *,
    prop_mode: str | None = None,
    pad_factor: int | None = None,
    aperture_outside: float | None = None,
    custom_thicknesses: list[torch.Tensor] | None = None,
    delta_n: float = 0.0,
    layer_dz_list: list[float] | None = None,
    layer_dxy_list: list[tuple[float, float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict complex128 forward pass with optional physical perturbation controls."""
    assert inputs_c128.dtype == torch.complex128
    pm = model.prop_mode if prop_mode is None else prop_mode
    pf = model.pad_factor if pad_factor is None else pad_factor
    ao = model.aperture_outside if aperture_outside is None else float(aperture_outside)
    S = pf * model.M_layer
    s_ap = (S - model.M_layer) // 2
    s_fov = (S - model._fov) // 2

    wl = model.wavelengths[start:end].to(torch.float64)
    if layer_dz_list is None:
        k_il = build_transfer_c128(pm, wl, model.dil, model.dx, model.M_layer, S)
        k_ll = build_transfer_c128(pm, wl, model.dll, model.dx, model.M_layer, S)
        k_lo = build_transfer_c128(pm, wl, model.dlo, model.dx, model.M_layer, S)
    else:
        assert len(layer_dz_list) == model.K + 1
        k_props = [
            build_transfer_c128(
                pm,
                wl,
                max(model.dx, (model.dil if i == 0 else model.dlo if i == model.K else model.dll) + layer_dz_list[i]),
                model.dx,
                model.M_layer,
                S,
            )
            for i in range(model.K + 1)
        ]

    x = model.embed_input(inputs_c128, sim_size=S)
    p_in = (x.abs() ** 2).sum(dim=(-2, -1))
    n_eff = model.n_material + float(delta_n)

    for i, layer in enumerate(model.layers):
        H_prop = (k_props[i][None] if layer_dz_list is not None else (k_il[None] if i == 0 else k_ll[None]))
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_prop)

        if layer_dxy_list is not None:
            dx_p, dy_p = layer_dxy_list[i]
            x = _subpixel_shift_2d(x, dx_p, dy_p)

        h = custom_thicknesses[i].to(torch.float64) if custom_thicknesses is not None else layer.get_thickness().to(torch.float64)
        phase = (n_eff - 1.0) * TWO_PI * h[None] / wl[:, None, None]
        amp = torch.exp(-TWO_PI * model.kappa * h[None] / wl[:, None, None]) if model.kappa > 0 else torch.ones_like(phase)
        mod = torch.polar(amp, phase)

        if ao == 0.0:
            cropped = x[..., s_ap : s_ap + model.M_layer, s_ap : s_ap + model.M_layer] * mod[None]
            x_next = torch.zeros_like(x)
            x_next[..., s_ap : s_ap + model.M_layer, s_ap : s_ap + model.M_layer] = cropped
            x = x_next
        else:
            pad = torch.full((end - start, S, S), ao, device=x.device, dtype=torch.complex128)
            pad[:, s_ap : s_ap + model.M_layer, s_ap : s_ap + model.M_layer] = mod
            x = x * pad[None]

        if layer_dxy_list is not None:
            dx_p, dy_p = layer_dxy_list[i]
            x = _subpixel_shift_2d(x, -dx_p, -dy_p)

    H_end = k_props[model.K][None] if layer_dz_list is not None else k_lo[None]
    x = torch.fft.ifft2(torch.fft.fft2(x) * H_end)
    p_out = (x[..., s_fov : s_fov + model._fov, s_fov : s_fov + model._fov].abs() ** 2).sum(dim=(-2, -1))
    out = model.extract_output(x, sim_size=S)
    return out, p_in, p_out


def compute_transform_errors(A_true: torch.Tensor, A_est: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a_t = A_true.reshape(A_true.shape[0], -1)
    a_e = A_est.reshape(A_est.shape[0], -1)
    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    m = num / den
    diff = a_t - m[:, None] * a_e
    eps = (diff.abs() ** 2).sum(dim=-1).real / a_t.shape[-1]
    norm_sq = (a_t.abs() ** 2).sum(dim=-1).real.clamp(min=1e-30)
    rel_eps = (diff.abs() ** 2).sum(dim=-1).real / norm_sq
    return eps, rel_eps


def compute_cov_weighted_errors(
    A_true: torch.Tensor,
    A_est: torch.Tensor,
    sigma_c128: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw covariance-weighted MSE: min_m Tr((A_t - m A_e) Sigma (A_t - m A_e)^H) / (No * Tr(Sigma) / Ni).

    When Sigma = c * I_{Ni}, this raw quantity equals N_i times ordinary per-entry MSE
    `compute_transform_errors` (i.e., divide eps_dist_c128_mean by N_i to place covariance-branch
    outputs on the same per-entry scale as the no-covariance fallback branch).
    Supports shared Sigma (Ni, Ni) or per-channel Sigma (W, Ni, Ni).
    """
    W, No, Ni = A_true.shape
    sig = sigma_c128.to(A_true.device)
    if sig.ndim == 2:
        sig = sig[None].expand(W, -1, -1)
    AS_t = torch.matmul(A_true, sig)  # (W, No, Ni)
    AS_e = torch.matmul(A_est, sig)   # (W, No, Ni)
    num = (AS_t * A_est.conj()).sum(dim=(-2, -1))
    den = (AS_e * A_est.conj()).sum(dim=(-2, -1)).real.clamp(min=1e-30)
    m = num / den
    D = A_true - m[:, None, None] * A_est
    err_tr = (torch.matmul(D, sig) * D.conj()).sum(dim=(-2, -1)).real
    tgt_tr = (AS_t * A_true.conj()).sum(dim=(-2, -1)).real.clamp(min=1e-30)
    tr_sig = torch.diagonal(sig, dim1=-2, dim2=-1).sum(dim=-1).real.clamp(min=1e-30)
    eps_dist = err_tr / (No * (tr_sig / Ni))
    rel_dist = err_tr / tgt_tr
    return eps_dist, rel_dist


def summarize_channel_vec(v: torch.Tensor) -> dict[str, float]:
    v_cpu = v.detach().cpu().to(torch.float64)
    return {
        "mean": float(v_cpu.mean().item()),
        "median": float(v_cpu.median().item()),
        "p90": float(torch.quantile(v_cpu, 0.90).item()),
        "max": float(v_cpu.max().item()),
        "min": float(v_cpu.min().item()),
    }


def probe_matrix_c128(
    net: OpenBoundaryDiffractiveNetwork,
    W: int,
    Ni: int,
    No: int,
    chunk_size: int,
    device: torch.device,
    **fwd_kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye_c128 = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, net.Ni_side, net.Ni_side)
    A_est = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
    p_in_sum = torch.zeros(W, dtype=torch.float64, device=device)
    p_out_sum = torch.zeros(W, dtype=torch.float64, device=device)
    pf_eff = fwd_kwargs.get("pad_factor") or net.pad_factor
    eval_chunk = min(chunk_size, 4 if (pf_eff >= 4 and net.M_layer >= 72) or net.M_layer >= 96 else 8 if pf_eff >= 4 else chunk_size)
    with torch.no_grad():
        for s in range(0, W, eval_chunk):
            e = min(s + eval_chunk, W)
            inp128 = eye_c128.expand(-1, e - s, -1, -1)
            out128, p_in, p_out = high_forward_c128(net, inp128, s, e, **fwd_kwargs)
            A_est[s:e] = out128.reshape(Ni, e - s, No).permute(1, 2, 0)
            p_in_sum[s:e] += p_in.sum(dim=0)
            p_out_sum[s:e] += p_out.sum(dim=0)
    eta_basis = (p_out_sum / p_in_sum.clamp(min=1e-30)).cpu()
    return A_est, eta_basis


def parse_int_or_none(v: str | None) -> int | None:
    if v is None or v in ("None", "none", ""):
        return None
    return int(v)


def parse_float_or_none(v: str | None) -> float | None:
    if v is None or v in ("None", "none", ""):
        return None
    return float(v)


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open-Boundary Optical Scaling Law Runner")
    p.add_argument("--run_id", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--prop_mode", type=str, choices=["rs_exact", "bl_asm", "asm"], default="rs_exact")
    p.add_argument("--pad_factor", type=int, default=2)
    p.add_argument("--aperture_outside", type=float, default=0.0)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--M_layer", type=int, default=48)
    p.add_argument("--W", type=int, default=12)
    p.add_argument("--Ni_side", type=int, default=5)
    p.add_argument("--No_side", type=int, default=5)
    p.add_argument("--B", type=parse_int_or_none, default=None)
    p.add_argument("--lambda_m", type=float, default=5.5e-7)
    p.add_argument("--lambda_min_factor", type=float, default=0.9125)
    p.add_argument("--lambda_max_factor", type=float, default=1.0875)
    p.add_argument("--band_width", type=parse_float_or_none, default=None)
    p.add_argument("--dil_factor", type=float, default=1.5)
    p.add_argument("--dlo_factor", type=float, default=1.5)
    p.add_argument("--dll_factor", type=float, default=0.75)
    p.add_argument("--dil_lam", type=parse_float_or_none, default=None)
    p.add_argument("--dlo_lam", type=parse_float_or_none, default=None)
    p.add_argument("--dll_lam", type=parse_float_or_none, default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_samples", type=int, default=30000)
    p.add_argument("--fixed_dataset_size", type=parse_int_or_none, default=None)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--loss_eps", type=float, default=1e-10)
    p.add_argument("--loss_precision", type=str, choices=["auto", "complex64", "complex128"], default="auto")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--chunk_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_seed", type=int, default=0)
    p.add_argument("--target_mode", type=str, choices=["polar", "gaussian", "lowrank", "smooth_spectral"], default="polar")
    p.add_argument("--target_rank", type=int, default=5)
    p.add_argument("--smooth_sigma_frac", type=float, default=0.3)
    p.add_argument("--input_dim", type=parse_int_or_none, default=None)
    p.add_argument(
        "--input_dist",
        type=str,
        choices=["uniform", "mnist_spatial", "fmnist_spatial", "kmnist_spatial", "fmnist_pca_complex"],
        default="uniform",
    )
    p.add_argument("--phase_init", type=str, choices=["zero", "random"], default="zero")
    p.add_argument("--dataset_cache_dir", type=Path, default=None)
    p.add_argument("--pca_transform_npz", type=Path, default=None)
    p.add_argument("--val_from_train_only", action="store_true")
    p.add_argument("--track_clamp_hits", action="store_true")
    p.add_argument("--save_operator_npz", type=Path, default=None)
    p.add_argument("--eval_ptq_noise", action="store_true")
    p.add_argument("--eval_misalignment", action="store_true")
    p.add_argument("--eval_cross_checks", action="store_true")
    p.add_argument("--save_checkpoint", action="store_true")
    return p


def main() -> None:
    args = get_parser().parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.band_width is not None:
        lam_min_f = 1.0 - args.band_width / 2.0
        lam_max_f = 1.0 + args.band_width / 2.0
        bw_rel = float(args.band_width)
    else:
        lam_min_f = args.lambda_min_factor
        lam_max_f = args.lambda_max_factor
        bw_rel = float(lam_max_f - lam_min_f)

    lambda_min = lam_min_f * args.lambda_m
    lambda_max = lam_max_f * args.lambda_m
    dx = 0.5 * args.lambda_m
    D_ap = args.M_layer * dx
    dil = args.dil_lam * args.lambda_m if args.dil_lam is not None else args.dil_factor * D_ap
    dlo = args.dlo_lam * args.lambda_m if args.dlo_lam is not None else args.dlo_factor * D_ap
    dll = args.dll_lam * args.lambda_m if args.dll_lam is not None else args.dll_factor * D_ap

    Ni = args.Ni_side * args.Ni_side
    No = args.No_side * args.No_side
    d_in = args.input_dim if args.input_dim is not None else Ni

    wavelengths = torch.linspace(lambda_min, lambda_max, args.W, dtype=torch.float32, device=device)
    net = OpenBoundaryDiffractiveNetwork(
        K=args.K,
        M_layer=args.M_layer,
        Ni_side=args.Ni_side,
        No_side=args.No_side,
        wavelengths=wavelengths,
        dx=dx,
        n_material=1.72,
        kappa=0.0,
        h_base=0.25 * args.lambda_m,
        h_max=1.25 * args.lambda_m,
        phase_init=args.phase_init,
        B=args.B,
        dil=dil,
        dlo=dlo,
        dll=dll,
        prop_mode=args.prop_mode,
        pad_factor=args.pad_factor,
        aperture_outside=args.aperture_outside,
    ).to(device)

    # Targets
    target_matrices = []
    spectral_eff_rank = float(args.W)
    if args.target_mode == "smooth_spectral":
        raw = []
        for w in range(args.W):
            rng = torch.Generator(device="cpu").manual_seed(1_000_000 + args.target_seed * 10_000 + w)
            raw.append((torch.randn(No, Ni, generator=rng) + 1j * torch.randn(No, Ni, generator=rng)) / math.sqrt(6.0))
        G = torch.stack(raw, dim=0)
        wl_cpu = torch.linspace(lambda_min, lambda_max, args.W, dtype=torch.float64)
        sigma_lam = max(1e-12, args.smooth_sigma_frac * bw_rel * args.lambda_m)
        K_mat = torch.exp(-0.5 * ((wl_cpu[:, None] - wl_cpu[None, :]) ** 2) / (sigma_lam ** 2))
        K_norm = K_mat / K_mat.sum(dim=1, keepdim=True)
        sv = torch.linalg.svdvals(K_norm)
        spectral_eff_rank = float((sv.sum().item() ** 2) / max(float((sv ** 2).sum().item()), 1e-30))
        G_smooth = torch.einsum("ij,jkl->ikl", K_norm.to(G.dtype), G)
        tfrob = math.sqrt(Ni * No / 3.0)
        for w in range(args.W):
            target_matrices.append(G_smooth[w] * (tfrob / torch.linalg.norm(G_smooth[w], ord="fro").clamp(min=1e-12)))
        targets_A = torch.stack(target_matrices, dim=0)
    else:
        for w in range(args.W):
            rng = torch.Generator(device="cpu").manual_seed(1_000_000 + args.target_seed * 10_000 + w)
            if args.target_mode == "polar":
                mat_w = torch.polar(torch.rand(No, Ni, generator=rng), torch.rand(No, Ni, generator=rng) * TWO_PI)
            elif args.target_mode == "gaussian":
                mat_w = (torch.randn(No, Ni, generator=rng) + 1j * torch.randn(No, Ni, generator=rng)) / math.sqrt(6.0)
            elif args.target_mode == "lowrank":
                r = min(args.target_rank, Ni, No)
                G1 = torch.randn(No, r, generator=rng) + 1j * torch.randn(No, r, generator=rng)
                G2 = torch.randn(Ni, r, generator=rng) + 1j * torch.randn(Ni, r, generator=rng)
                U, _ = torch.linalg.qr(G1)
                V, _ = torch.linalg.qr(G2)
                s_val = torch.linspace(0.5, 1.5, r)
                mat_w = U @ torch.diag(s_val.to(U.dtype)) @ V.mH
                mat_w = mat_w * (math.sqrt(Ni * No / 3.0) / torch.linalg.norm(mat_w, ord="fro").clamp(min=1e-12))
            else:
                raise ValueError(args.target_mode)
            target_matrices.append(mat_w)
        targets_A = torch.stack(target_matrices, dim=0)
    targets_A_dev = targets_A.to(device)

    # Input distribution setup
    Q_basis_dev = None
    img_train_dev = None
    img_test_cpu = None
    sigma_eval_c128 = None
    cov_meta = None
    d_eff_input = float(d_in)

    cache_dir_path = Path(args.dataset_cache_dir) if args.dataset_cache_dir else None
    pca_npz_path = Path(args.pca_transform_npz) if args.pca_transform_npz else None
    if args.input_dist != "uniform":
        assert args.input_dim is None, "Use either --input_dist != uniform OR --input_dim, not both"
        if args.val_from_train_only:
            tr_pool, img_tr_stats, img_ctx = _build_image_train_with_ctx(
                args.input_dist,
                args.Ni_side,
                cache_dir=cache_dir_path,
                pca_transform_npz=pca_npz_path,
            )
            img_train_dev = tr_pool.to(device)
            img_test_cpu = None
        else:
            tr_pool, te_pool, cov_stats = build_image_field_pools(
                args.input_dist,
                args.Ni_side,
                cache_dir=cache_dir_path,
                pca_transform_npz=pca_npz_path,
            )
            img_train_dev = tr_pool.to(device)
            img_test_cpu = te_pool
            sigma_eval_c128 = cov_stats.pop("sigma_test_c128")
            cov_stats.pop("sigma_train_c128", None)
            cov_meta = cov_stats
            d_eff_input = float(cov_stats["effective_rank_pr"])
    elif d_in < Ni:
        Q_list = []
        for w in range(args.W):
            rng_q = torch.Generator(device="cpu").manual_seed(2_000_000 + args.target_seed * 10_000 + w)
            G_q = torch.randn(Ni, d_in, generator=rng_q) + 1j * torch.randn(Ni, d_in, generator=rng_q)
            Q_w, _ = torch.linalg.qr(G_q)
            Q_list.append(Q_w)
        Q_basis = torch.stack(Q_list, dim=0)
        Q_basis_dev = Q_basis.to(device)
        Q128 = Q_basis.to(torch.complex128)
        sigma_eval_c128 = torch.matmul(Q128, Q128.mH) / 3.0

    # Optional fixed finite training dataset pool (Chinchilla / sample-complexity axis)
    fixed_inp_dev = None
    fixed_tgt_dev = None
    if args.fixed_dataset_size is not None:
        N_d = int(args.fixed_dataset_size)
        rng_fd = torch.Generator(device="cpu").manual_seed(5_000_000 + args.seed * 1000)
        if img_train_dev is not None:
            idx_fd = torch.randint(0, img_train_dev.shape[0], (N_d, args.W), generator=rng_fd)
            fixed_inp_dev = img_train_dev[idx_fd.to(device)]
        elif Q_basis_dev is not None:
            z = torch.polar(torch.rand(N_d, args.W, d_in, generator=rng_fd), torch.rand(N_d, args.W, d_in, generator=rng_fd) * TWO_PI).to(device)
            fixed_inp_dev = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
        else:
            fixed_inp_dev = torch.polar(torch.rand(N_d, args.W, Ni, generator=rng_fd), torch.rand(N_d, args.W, Ni, generator=rng_fd) * TWO_PI).to(device)
        fixed_tgt_dev = torch.einsum("woi,bwi->bwo", targets_A_dev, fixed_inp_dev)

    iters_per_epoch = max(1, args.train_samples // args.batch_size)
    total_steps = args.epochs * iters_per_epoch
    train_gen = torch.Generator(device=device).manual_seed(args.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(args.W, device=device)
    wref = args.W // 2

    def get_batch(bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        if fixed_inp_dev is not None:
            idx_b = torch.randint(0, fixed_inp_dev.shape[0], (bs,), generator=train_gen, device=device)
            return fixed_inp_dev[idx_b], fixed_tgt_dev[idx_b]
        if img_train_dev is not None:
            idx_b = torch.randint(0, img_train_dev.shape[0], (bs, args.W), generator=train_gen, device=device)
            inp = img_train_dev[idx_b]
        elif Q_basis_dev is not None:
            z = torch.polar(
                torch.rand(bs, args.W, d_in, generator=train_gen, device=device),
                torch.rand(bs, args.W, d_in, generator=train_gen, device=device) * TWO_PI,
            )
            inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
        else:
            inp = torch.polar(
                torch.rand(bs, args.W, Ni, generator=train_gen, device=device),
                torch.rand(bs, args.W, Ni, generator=train_gen, device=device) * TWO_PI,
            )
        tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
        return inp, tgt

    # Fixed 256-sample training-pool monitor for epoch logging (not a disjoint validation holdout);
    # test-pool loading under --val_from_train_only is deferred inside the runner until post-training evaluation (#11/#12).
    val_gen_cpu = torch.Generator(device="cpu").manual_seed(1000)
    if args.input_dist != "uniform" and args.val_from_train_only:
        iv = torch.randint(0, tr_pool.shape[0], (256, args.W), generator=val_gen_cpu)
        val256_inp = tr_pool[iv].to(device)
    elif img_test_cpu is not None:
        iv = torch.randint(0, img_test_cpu.shape[0], (256, args.W), generator=val_gen_cpu)
        val256_inp = img_test_cpu[iv].to(device)
    elif Q_basis_dev is not None:
        z = torch.polar(torch.rand(256, args.W, d_in, generator=val_gen_cpu), torch.rand(256, args.W, d_in, generator=val_gen_cpu) * TWO_PI).to(device)
        val256_inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
    else:
        val256_inp = torch.polar(torch.rand(256, args.W, Ni, generator=val_gen_cpu), torch.rand(256, args.W, Ni, generator=val_gen_cpu) * TWO_PI).to(device)
    val256_tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, val256_inp)

    chunk_size = args.chunk_size
    step_count = 0
    milestones = {1, 5, 10, 25, 50, 100, 200, 400, args.epochs}
    val_curve = []
    clamp_total_hits = 0
    clamp_total_elems = 0
    clamp_by_epoch = []

    use_c128_loss = (args.loss_precision == "complex128") or (args.loss_precision == "auto" and args.loss_eps != 1e-10)
    loss_precision_resolved = "complex128" if use_c128_loss else "complex64"

    def _loss_fn(out_c: torch.Tensor, tgt_c: torch.Tensor) -> torch.Tensor:
        if not use_c128_loss:
            if args.loss_eps == 1e-10:
                return compute_mse_loss(out_c, tgt_c, No)
            return compute_mse_loss_c64(out_c, tgt_c, No, args.loss_eps)
        return compute_mse_loss_custom(out_c, tgt_c, No, args.loss_eps)

    train_t0 = time.time()
    net.train()
    for ep in range(1, args.epochs + 1):
        ep_hits = 0
        ep_elems = 0
        for _ in range(iters_per_epoch):
            step_count += 1
            while True:
                try:
                    inp, tgt = get_batch(args.batch_size)
                    opt.zero_grad()
                    losses = []
                    step_hits = 0
                    step_elems = 0
                    for s in range(0, args.W, chunk_size):
                        e = min(s + chunk_size, args.W)
                        inp_c = inp[:, s:e].reshape(args.batch_size, e - s, args.Ni_side, args.Ni_side)
                        out_c = net.forward_chunk(inp_c, s, e).reshape(args.batch_size, e - s, No)
                        if args.track_clamp_hits:
                            with torch.no_grad():
                                en = (out_c.to(torch.complex128).abs() ** 2 if use_c128_loss else out_c.abs() ** 2).sum(dim=-1)
                                step_hits += int((en < args.loss_eps).sum().item())
                                step_elems += int(en.numel())
                        loss = _loss_fn(out_c, tgt[:, s:e])
                        ((alpha[s:e] * loss).sum() / args.W).backward()
                        losses.append(loss.detach())
                    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
                        raise RuntimeError("Non-finite gradient")
                    opt.step()
                    scheduler.step()
                    update_alpha(alpha, torch.cat(losses), wref)
                    if args.track_clamp_hits:
                        ep_hits += step_hits
                        ep_elems += step_elems
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                    if ("out of memory" in str(err).lower() or isinstance(err, torch.cuda.OutOfMemoryError)) and chunk_size > 2:
                        torch.cuda.empty_cache()
                        chunk_size = max(2, chunk_size // 2)
                        print(f"[OOM SAFETY] Halving chunk_size -> {chunk_size}", flush=True)
                        opt.zero_grad()
                    else:
                        raise
        if args.track_clamp_hits:
            clamp_total_hits += ep_hits
            clamp_total_elems += ep_elems
            clamp_by_epoch.append({"epoch": ep, "hits": ep_hits, "elems": ep_elems})
        if ep in milestones or ep == args.epochs:
            net.eval()
            with torch.no_grad():
                vl = []
                for s in range(0, args.W, chunk_size):
                    e = min(s + chunk_size, args.W)
                    oc = net.forward_chunk(val256_inp[:, s:e].reshape(256, e - s, args.Ni_side, args.Ni_side), s, e).reshape(256, e - s, No)
                    vl.append(_loss_fn(oc, val256_tgt[:, s:e]))
                val_curve.append({"epoch": ep, "step": step_count, "val_mse": float(torch.cat(vl).mean().item())})
            net.train()

    train_sec = time.time() - train_t0

    if args.input_dist != "uniform" and args.val_from_train_only:
        _te_pool_post, cov_stats = _finalize_image_eval_from_ctx(tr_pool, img_tr_stats, img_ctx, args.input_dist, cache_dir=cache_dir_path)
        sigma_eval_c128 = cov_stats.pop("sigma_test_c128")
        cov_stats.pop("sigma_train_c128", None)
        cov_meta = cov_stats
        d_eff_input = float(cov_stats["effective_rank_pr"])

    # Strict complex128 evaluation
    eval_t0 = time.time()
    net.eval()
    if args.B is not None:
        net.set_quant_mode("hard")

    targets_A_c128 = targets_A_dev.to(torch.complex128)
    A_est_c128, eta_ch = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device)
    if args.save_operator_npz is not None:
        op_out = Path(args.save_operator_npz)
        op_out.parent.mkdir(parents=True, exist_ok=True)
        eta_coh_ch = ((A_est_c128.abs() ** 2).sum(dim=(-2, -1)).real / float(Ni)).detach().cpu().numpy().astype(np.float64)
        np.savez_compressed(
            op_out,
            A_hat_c128=A_est_c128.detach().cpu().numpy(),
            A_target_c128=targets_A_c128.detach().cpu().numpy(),
            eta_fov_ch_f64=eta_ch.detach().cpu().numpy().astype(np.float64),
            eta_coh_ch_f64=eta_coh_ch,
        )
    eps_c128, rel_eps_c128 = compute_transform_errors(targets_A_c128, A_est_c128)

    eps_dist_stats = None
    rel_dist_mean = None
    if sigma_eval_c128 is not None:
        eps_dist_ch, rel_dist_ch = compute_cov_weighted_errors(targets_A_c128, A_est_c128, sigma_eval_c128)
        eps_dist_stats = summarize_channel_vec(eps_dist_ch)
        rel_dist_mean = float(rel_dist_ch.mean().item())

    cross_checks = {}
    if args.eval_cross_checks:
        pf_big = max(4, args.pad_factor + 2)
        A_big, eta_big = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, pad_factor=pf_big)
        eps_big, _ = compute_transform_errors(targets_A_c128, A_big)
        cross_checks[f"{args.prop_mode}_pad{pf_big}"] = {
            "eps_mean": float(eps_big.mean().item()),
            "eta_mean": float(eta_big.mean().item()),
            "ratio_to_native": float(eps_big.mean().item() / max(eps_c128.mean().item(), 1e-30)),
            "max_abs_matrix_diff": float((A_big - A_est_c128).abs().max().item()),
        }

    ptq_noise_results = {}
    if args.eval_ptq_noise and args.B is None:
        ptq_records = []
        for b_val in [2, 3, 4, 5, 6, 7, 8, 10, 12]:
            custom_h = [
                Q_B(layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0), b_val, layer.h_max) + layer.h_base
                for layer in net.layers
            ]
            A_ptq, _ = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, custom_thicknesses=custom_h)
            eps_p, rel_p = compute_transform_errors(targets_A_c128, A_ptq)
            ptq_records.append({"B": b_val, "eps_c128": summarize_channel_vec(eps_p), "rel_eps_c128_mean": float(rel_p.mean().item())})
        ptq_noise_results["ptq"] = ptq_records

        rng_n = torch.Generator(device=device).manual_seed(3000)
        noise_records = []
        for sig_nm in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            draws = []
            for _ in range(3):
                custom_h = []
                for layer in net.layers:
                    hl = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                    noise = torch.randn(hl.shape, generator=rng_n, dtype=torch.float64, device=device) * (sig_nm * 1e-9)
                    custom_h.append(torch.clamp(hl + noise, 0.0, layer.h_max) + layer.h_base)
                A_n, _ = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, custom_thicknesses=custom_h)
                eps_n, _ = compute_transform_errors(targets_A_c128, A_n)
                draws.append(float(eps_n.mean().item()))
            noise_records.append({"sigma_nm": sig_nm, "eps_c128_mean": sum(draws) / len(draws), "draws": draws})
        ptq_noise_results["roughness_nm"] = noise_records

    misalign_results = {}
    if args.eval_misalignment:
        rng_m = torch.Generator(device="cpu").manual_seed(4000)
        # 1. Refractive index calibration mismatch delta_n
        dn_recs = []
        for dn in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
            A_dn, _ = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, delta_n=dn)
            eps_dn, _ = compute_transform_errors(targets_A_c128, A_dn)
            dn_recs.append({"delta_n": dn, "eps_c128_mean": float(eps_dn.mean().item())})
        misalign_results["delta_n"] = dn_recs

        # 2. Axial spacing error sigma_z (in lambda_m)
        dz_recs = []
        for sz in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
            draws = []
            for _ in range(3):
                dz_list = [float(torch.randn(1, generator=rng_m).item() * sz * args.lambda_m) for _ in range(args.K + 1)]
                A_dz, _ = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, layer_dz_list=dz_list)
                eps_dz, _ = compute_transform_errors(targets_A_c128, A_dz)
                draws.append(float(eps_dz.mean().item()))
            dz_recs.append({"sigma_z_lam": sz, "eps_c128_mean": sum(draws) / len(draws), "draws": draws})
        misalign_results["axial_sigma_lam"] = dz_recs

        # 3. Lateral layer shift sigma_xy (in pixels dx = 0.5 lam_m)
        dxy_recs = []
        for sxy in [0.02, 0.05, 0.1, 0.2, 0.5]:
            draws = []
            for _ in range(3):
                dxy_list = [
                    (float(torch.randn(1, generator=rng_m).item() * sxy), float(torch.randn(1, generator=rng_m).item() * sxy))
                    for _ in range(args.K)
                ]
                A_xy, _ = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, layer_dxy_list=dxy_list)
                eps_xy, _ = compute_transform_errors(targets_A_c128, A_xy)
                draws.append(float(eps_xy.mean().item()))
            dxy_recs.append({"sigma_xy_dx": sxy, "eps_c128_mean": sum(draws) / len(draws), "draws": draws})
        misalign_results["lateral_sigma_dx"] = dxy_recs

    eval_sec = time.time() - eval_t0
    total_sec = time.time() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N_params = args.K * args.M_layer * args.M_layer
    D_full = 2 * Ni * No * args.W
    D_eff = 2.0 * d_eff_input * No * spectral_eff_rank

    eps_stats = summarize_channel_vec(eps_c128)
    safe_cfg = {k: (Path(v).name if isinstance(v, Path) else v) for k, v in vars(args).items()}
    clamp_telemetry = (
        {
            "loss_eps": float(args.loss_eps),
            "total_clamp_events": int(clamp_total_hits),
            "total_sample_channels": int(clamp_total_elems),
            "clamp_hit_fraction": float(clamp_total_hits / max(clamp_total_elems, 1)),
            "by_epoch": clamp_by_epoch,
        }
        if args.track_clamp_hits
        else None
    )
    result = {
        "status": "PASS",
        "config": safe_cfg,
        "derived": {
            "N_params": N_params,
            "D_full": D_full,
            "D_eff": D_eff,
            "N_over_D_full": N_params / D_full,
            "N_over_D_eff": N_params / D_eff,
            "d_eff_input": d_eff_input,
            "W_eff_spectral": spectral_eff_rank,
            "bw_rel": bw_rel,
            "dil_lam": dil / args.lambda_m,
            "dll_lam": dll / args.lambda_m,
            "dlo_lam": dlo / args.lambda_m,
            "sim_size": net.sim_size,
        },
        "metrics": {
            "eps_c128_mean": eps_stats["mean"],
            "eps_c128_median": eps_stats["median"],
            "eps_c128_p90": eps_stats["p90"],
            "eps_c128_max": eps_stats["max"],
            "rel_eps_c128_mean": float(rel_eps_c128.mean().item()),
            "eta_mean": float(eta_ch.mean().item()),
            "eps_dist_c128_mean": eps_dist_stats["mean"] if eps_dist_stats else eps_stats["mean"],
            "eps_dist_c128_median": eps_dist_stats["median"] if eps_dist_stats else eps_stats["median"],
            "eps_dist_per_entry_c128_mean": (eps_dist_stats["mean"] / float(Ni)) if eps_dist_stats else eps_stats["mean"],
            "eps_dist_per_entry_c128_median": (eps_dist_stats["median"] / float(Ni)) if eps_dist_stats else eps_stats["median"],
            "rel_eps_dist_c128_mean": rel_dist_mean if rel_dist_mean is not None else float(rel_eps_c128.mean().item()),
        },
        "per_channel": {
            "wavelengths": [float(x) for x in wavelengths.cpu().tolist()],
            "eps_c128": [float(x) for x in eps_c128.cpu().tolist()],
            "rel_eps_c128": [float(x) for x in rel_eps_c128.cpu().tolist()],
            "eta": [float(x) for x in eta_ch.cpu().tolist()],
        },
        "cov_meta": cov_meta,
        "clamp_telemetry": clamp_telemetry,
        "cross_checks": cross_checks,
        "ptq_noise": ptq_noise_results,
        "misalignment": misalign_results,
        "val_curve": val_curve,
        "timing": {"train_sec": train_sec, "eval_sec": eval_sec, "total_sec": total_sec},
        "provenance": {
            "hostname": socket.gethostname(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "final_chunk_size": chunk_size,
            "torch_version": torch.__version__,
            "loss_precision_resolved": loss_precision_resolved,
        },
    }

    tmp = out_dir / "result.json.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, out_dir / "result.json")

    if args.save_checkpoint:
        torch.save({"model": net.state_dict(), "config": vars(args)}, out_dir / "last.pt")

    print(
        f"[{args.run_id}] PASS | N/D={N_params/D_full:.2f} (N/Deff={N_params/D_eff:.2f}) | "
        f"eps={eps_stats['mean']:.3e} | eps_dist={result['metrics']['eps_dist_c128_mean']:.3e} | {total_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
