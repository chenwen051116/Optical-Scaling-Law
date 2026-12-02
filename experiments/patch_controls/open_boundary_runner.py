#!/usr/bin/env python3
"""open_boundary_runner.py

Standalone open-boundary runner for broadband wavelength-multiplexed D2NNs.
Leaves experimental_agent/ and engine/optical_runner.py completely untouched.

Propagation modes (all computed in complex128, cast to complex64 during training):
- rs_exact : Exact spatial-domain Rayleigh-Sommerfeld diffraction (Li et al.,
             Advanced Photonics 2023, Eq. 2-3) via FFT linear convolution on
             sim_size = pad_factor * M_layer (pad_factor >= 2) with opaque border
             (aperture_outside = 0.0). Mathematically invariant to pad_factor >= 2
             to ~1e-15 (zero circular wrap-around!).
- bl_asm   : Band-Limited Angular Spectrum Method (Matsushima & Shimobaba,
             Opt. Express 2009) on sim_size = pad_factor * M_layer.
- asm      : Standard Angular Spectrum Method on sim_size = pad_factor * M_layer.

Also supports fixed physical distances (--dil_lam, --dll_lam, --dlo_lam in units
of lambda_m) to decouple propagation geometry from layer width M_layer, and
automatically runs post-training box-size convergence & cross-propagator checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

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
if str(ea_dir) not in sys.path:
    sys.path.insert(0, str(ea_dir))
if str(ea_dir / "src") not in sys.path:
    sys.path.insert(0, str(ea_dir / "src"))

from src.model import DiffractiveLayer  # noqa: E402
from src.quantization import Q_B  # noqa: E402
from src.utils import compute_mse_loss, update_alpha  # noqa: E402

TWO_PI = 2.0 * math.pi


def compute_rs_exact_transfer_c128(
    wavelengths_f64: torch.Tensor,
    d: float,
    dx: float,
    M_layer: int,
    sim_size: int,
) -> torch.Tensor:
    """Exact spatial-domain Rayleigh-Sommerfeld linear-convolution transfer function.

    Matches Li et al., Adv. Photonics 2023 Eq. (2)-(3):
        f(x, y, z) = (z / r^2) * (1/(2*pi*r) + 1/(j*lam)) * exp(j*2*pi*r/lam) * dx^2
    Note: 1/(j*lam) = -j/lam.
    Valid shifts |shift| < M_layer ensure zero circular wrap-around for any sim_size >= 2*M_layer
    whenever fields are supported inside the M_layer x M_layer aperture (aperture_outside = 0.0).
    """
    assert sim_size >= 2 * M_layer, f"rs_exact requires sim_size >= 2*M_layer, got {sim_size} < {2 * M_layer}"
    device = wavelengths_f64.device
    idx = torch.arange(sim_size, device=device, dtype=torch.float64)
    shift = torch.where(idx <= sim_size // 2, idx, idx - sim_size)
    valid_1d = shift.abs() < M_layer
    sx, sy = torch.meshgrid(shift * dx, shift * dx, indexing="ij")
    valid_2d = valid_1d[:, None] & valid_1d[None, :]

    r2 = sx * sx + sy * sy + d * d
    r = torch.sqrt(r2)
    lam = wavelengths_f64[:, None, None]

    # Complex prefactor: (d / r^2) * (1/(2*pi*r) - 1j/lam) * dx^2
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
    """Standard or Band-Limited Angular Spectrum transfer function in strict complex128."""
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
    """Broadband D2NN with configurable open/baffled boundary and propagator."""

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

        assert Ni_side == No_side, "Currently expects Ni_side == No_side"
        self._fov = Ni_side * self.binning
        assert self._fov <= M_layer, f"FOV ({self._fov}) must be <= M_layer ({M_layer})"
        # Center the M_layer aperture inside sim_size (exact same centering as model.py)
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
            # Fast opaque baffle: zero outside M_layer x M_layer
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict complex128 forward pass returning (out_field, p_in_per_sample, p_out_per_sample)."""
    assert inputs_c128.dtype == torch.complex128
    pm = model.prop_mode if prop_mode is None else prop_mode
    pf = model.pad_factor if pad_factor is None else pad_factor
    ao = model.aperture_outside if aperture_outside is None else float(aperture_outside)
    S = pf * model.M_layer
    s_ap = (S - model.M_layer) // 2
    s_fov = (S - model._fov) // 2

    wl = model.wavelengths[start:end].to(torch.float64)
    k_il = build_transfer_c128(pm, wl, model.dil, model.dx, model.M_layer, S)
    k_ll = build_transfer_c128(pm, wl, model.dll, model.dx, model.M_layer, S)
    k_lo = build_transfer_c128(pm, wl, model.dlo, model.dx, model.M_layer, S)

    x = model.embed_input(inputs_c128, sim_size=S)
    p_in = (x.abs() ** 2).sum(dim=(-2, -1))

    for i, layer in enumerate(model.layers):
        H_prop = k_il[None] if i == 0 else k_ll[None]
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_prop)

        h = custom_thicknesses[i].to(torch.float64) if custom_thicknesses is not None else layer.get_thickness().to(torch.float64)
        phase = (model.n_material - 1.0) * TWO_PI * h[None] / wl[:, None, None]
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

    x = torch.fft.ifft2(torch.fft.fft2(x) * k_lo[None])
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


def summarize_channel_vec(v: torch.Tensor) -> dict[str, float]:
    v_cpu = v.detach().cpu().to(torch.float64)
    return {
        "mean": float(v_cpu.mean().item()),
        "median": float(v_cpu.median().item()),
        "p90": float(torch.quantile(v_cpu, 0.90).item()),
        "max": float(v_cpu.max().item()),
        "min": float(v_cpu.min().item()),
    }


def parse_int_or_none(v: str | None) -> int | None:
    if v is None or v in ("None", "none", ""):
        return None
    return int(v)


def parse_float_or_none(v: str | None) -> float | None:
    if v is None or v in ("None", "none", ""):
        return None
    return float(v)


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open-Boundary Broadband D2NN Runner")
    p.add_argument("--run_id", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--prop_mode", type=str, choices=["rs_exact", "bl_asm", "asm"], default="rs_exact")
    p.add_argument("--pad_factor", type=int, default=2)
    p.add_argument("--aperture_outside", type=float, default=0.0)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--M_layer", type=int, default=50)
    p.add_argument("--W", type=int, default=16)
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
    # Fixed physical distances in units of lambda_m (override *_factor * D when provided)
    p.add_argument("--dil_lam", type=parse_float_or_none, default=None)
    p.add_argument("--dlo_lam", type=parse_float_or_none, default=None)
    p.add_argument("--dll_lam", type=parse_float_or_none, default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_samples", type=int, default=30000)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--chunk_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_seed", type=int, default=0)
    p.add_argument("--target_mode", type=str, choices=["polar", "gaussian", "lowrank"], default="polar")
    p.add_argument("--target_rank", type=int, default=5)
    p.add_argument("--input_dim", type=parse_int_or_none, default=None)
    p.add_argument("--phase_init", type=str, choices=["zero", "random"], default="zero")
    p.add_argument("--eval_ptq_noise", action="store_true")
    p.add_argument("--eval_cross_checks", action="store_true", help="Evaluate at pad_factor=4 and bl_asm(4M)")
    p.add_argument("--save_checkpoint", action="store_true")
    return p


def probe_matrix_c128(
    net: OpenBoundaryDiffractiveNetwork,
    W: int,
    Ni: int,
    No: int,
    chunk_size: int,
    device: torch.device,
    *,
    prop_mode: str | None = None,
    pad_factor: int | None = None,
    aperture_outside: float | None = None,
    custom_thicknesses: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye_c128 = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, net.Ni_side, net.Ni_side)
    A_est = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
    p_in_sum = torch.zeros(W, dtype=torch.float64, device=device)
    p_out_sum = torch.zeros(W, dtype=torch.float64, device=device)
    # Use smaller eval chunk for larger pad_factor=4 to guarantee safe VRAM on 11 GB 2080 Ti
    pf_eff = net.pad_factor if pad_factor is None else pad_factor
    eval_chunk = min(chunk_size, 4 if pf_eff >= 4 and net.M_layer >= 72 else 8 if pf_eff >= 4 else chunk_size)
    with torch.no_grad():
        for s in range(0, W, eval_chunk):
            e = min(s + eval_chunk, W)
            inp128 = eye_c128.expand(-1, e - s, -1, -1)
            out128, p_in, p_out = high_forward_c128(
                net,
                inp128,
                s,
                e,
                prop_mode=prop_mode,
                pad_factor=pad_factor,
                aperture_outside=aperture_outside,
                custom_thicknesses=custom_thicknesses,
            )
            A_est[s:e] = out128.reshape(Ni, e - s, No).permute(1, 2, 0)
            p_in_sum[s:e] += p_in.sum(dim=0)
            p_out_sum[s:e] += p_out.sum(dim=0)
    # Note: for isotropic inputs, E[||A i||^2]/E[||i||^2] equals mean over orthonormal basis probes!
    eta_basis = (p_out_sum / p_in_sum.clamp(min=1e-30)).cpu()
    return A_est, eta_basis


def main():
    args = get_parser().parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.band_width is not None:
        lam_min_f = 1.0 - args.band_width / 2.0
        lam_max_f = 1.0 + args.band_width / 2.0
    else:
        lam_min_f = args.lambda_min_factor
        lam_max_f = args.lambda_max_factor

    lambda_min = lam_min_f * args.lambda_m
    lambda_max = lam_max_f * args.lambda_m

    dx = 0.5 * args.lambda_m
    D_ap = args.M_layer * dx
    dil = args.dil_lam * args.lambda_m if args.dil_lam is not None else args.dil_factor * D_ap
    dlo = args.dlo_lam * args.lambda_m if args.dlo_lam is not None else args.dlo_factor * D_ap
    dll = args.dll_lam * args.lambda_m if args.dll_lam is not None else args.dll_factor * D_ap

    n_material = 1.72
    kappa = 0.0
    h_base = 0.25 * args.lambda_m
    h_max = 1.25 * args.lambda_m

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
        n_material=n_material,
        kappa=kappa,
        h_base=h_base,
        h_max=h_max,
        phase_init=args.phase_init,
        B=args.B,
        dil=dil,
        dlo=dlo,
        dll=dll,
        prop_mode=args.prop_mode,
        pad_factor=args.pad_factor,
        aperture_outside=args.aperture_outside,
    ).to(device)

    # Identical CPU target generation to engine/optical_runner.py for exact 1-to-1 comparison
    target_matrices = []
    for w in range(args.W):
        ch_seed = 1_000_000 + args.target_seed * 10_000 + w
        rng = torch.Generator(device="cpu").manual_seed(ch_seed)
        if args.target_mode == "polar":
            amp = torch.rand(No, Ni, generator=rng, dtype=torch.float32)
            phase = torch.rand(No, Ni, generator=rng, dtype=torch.float32) * TWO_PI
            mat_w = torch.polar(amp, phase)
        elif args.target_mode == "gaussian":
            mat_w = (
                torch.randn(No, Ni, generator=rng, dtype=torch.float32)
                + 1j * torch.randn(No, Ni, generator=rng, dtype=torch.float32)
            ) / math.sqrt(6.0)
        elif args.target_mode == "lowrank":
            r = min(args.target_rank, Ni, No)
            G1 = torch.randn(No, r, generator=rng, dtype=torch.float32) + 1j * torch.randn(No, r, generator=rng, dtype=torch.float32)
            G2 = torch.randn(Ni, r, generator=rng, dtype=torch.float32) + 1j * torch.randn(Ni, r, generator=rng, dtype=torch.float32)
            U, _ = torch.linalg.qr(G1)
            V, _ = torch.linalg.qr(G2)
            s_val = torch.linspace(0.5, 1.5, r, dtype=torch.float32)
            mat_w = U @ torch.diag(s_val.to(U.dtype)) @ V.mH
            mat_w = mat_w * (math.sqrt(Ni * No / 3.0) / torch.linalg.norm(mat_w, ord="fro").clamp(min=1e-12))
        else:
            raise ValueError(args.target_mode)
        target_matrices.append(mat_w)
    targets_A = torch.stack(target_matrices, dim=0)
    targets_A_dev = targets_A.to(device)

    Q_basis = None
    Q_basis_dev = None
    if d_in < Ni:
        Q_list = []
        for w in range(args.W):
            rng_q = torch.Generator(device="cpu").manual_seed(2_000_000 + args.target_seed * 10_000 + w)
            G_q = torch.randn(Ni, d_in, generator=rng_q, dtype=torch.float32) + 1j * torch.randn(Ni, d_in, generator=rng_q, dtype=torch.float32)
            Q_w, _ = torch.linalg.qr(G_q)
            Q_list.append(Q_w)
        Q_basis = torch.stack(Q_list, dim=0)
        Q_basis_dev = Q_basis.to(device)

    iters_per_epoch = max(1, args.train_samples // args.batch_size)
    total_steps = args.epochs * iters_per_epoch
    train_gen = torch.Generator(device=device).manual_seed(args.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(args.W, device=device)
    wref = args.W // 2

    rng_val = torch.Generator(device="cpu").manual_seed(1000)
    if d_in < Ni:
        z = torch.polar(torch.rand(256, args.W, d_in, generator=rng_val), torch.rand(256, args.W, d_in, generator=rng_val) * TWO_PI)
        val256_inp = torch.einsum("wnk,bwk->bwn", Q_basis, z).to(device)
    else:
        val256_inp = torch.polar(torch.rand(256, args.W, Ni, generator=rng_val), torch.rand(256, args.W, Ni, generator=rng_val) * TWO_PI).to(device)
    val256_tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, val256_inp)

    def get_batch(bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        if d_in < Ni:
            z = torch.polar(torch.rand(bs, args.W, d_in, generator=train_gen, device=device), torch.rand(bs, args.W, d_in, generator=train_gen, device=device) * TWO_PI)
            inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
        else:
            inp = torch.polar(torch.rand(bs, args.W, Ni, generator=train_gen, device=device), torch.rand(bs, args.W, Ni, generator=train_gen, device=device) * TWO_PI)
        tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
        return inp, tgt

    chunk_size = args.chunk_size
    step_count = 0
    milestones = {1, 5, 10, 25, 50, 100, 200, 400, args.epochs}
    val_curve = []

    train_t0 = time.time()
    net.train()
    for ep in range(1, args.epochs + 1):
        for _ in range(iters_per_epoch):
            step_count += 1
            while True:
                try:
                    inp, tgt = get_batch(args.batch_size)
                    opt.zero_grad()
                    losses = []
                    for s in range(0, args.W, chunk_size):
                        e = min(s + chunk_size, args.W)
                        inp_c = inp[:, s:e].reshape(args.batch_size, e - s, args.Ni_side, args.Ni_side)
                        out_c = net.forward_chunk(inp_c, s, e).reshape(args.batch_size, e - s, No)
                        loss = compute_mse_loss(out_c, tgt[:, s:e], No)
                        ((alpha[s:e] * loss).sum() / args.W).backward()
                        losses.append(loss.detach())
                    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
                        raise RuntimeError("Non-finite gradient")
                    opt.step()
                    scheduler.step()
                    update_alpha(alpha, torch.cat(losses), wref)
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                    if ("out of memory" in str(err).lower() or isinstance(err, torch.cuda.OutOfMemoryError)) and chunk_size > 2:
                        torch.cuda.empty_cache()
                        chunk_size = max(2, chunk_size // 2)
                        print(f"[OOM SAFETY] Halving chunk_size -> {chunk_size}", flush=True)
                        opt.zero_grad()
                    else:
                        raise
        if ep in milestones or ep == args.epochs:
            net.eval()
            with torch.no_grad():
                vl = []
                for s in range(0, args.W, chunk_size):
                    e = min(s + chunk_size, args.W)
                    oc = net.forward_chunk(val256_inp[:, s:e].reshape(256, e - s, args.Ni_side, args.Ni_side), s, e).reshape(256, e - s, No)
                    vl.append(compute_mse_loss(oc, val256_tgt[:, s:e], No))
                v_all = torch.cat(vl)
                val_curve.append({"epoch": ep, "step": step_count, "val_mse": float(v_all.mean().item())})
            net.train()

    train_sec = time.time() - train_t0

    # Strict complex128 evaluation in native training propagator
    eval_t0 = time.time()
    net.eval()
    if args.B is not None:
        net.set_quant_mode("hard")

    targets_A_c128 = targets_A_dev.to(torch.complex128)
    A_est_c128, eta_ch = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device)
    eps_c128, rel_eps_c128 = compute_transform_errors(targets_A_c128, A_est_c128)

    # Cross-box and cross-propagator verification (frozen weights!)
    cross_checks = {}
    if args.eval_cross_checks:
        # 1. Enlarged simulation box (pad_factor = max(4, pad_factor + 2)) in same prop_mode
        pf_big = max(4, args.pad_factor + 2)
        A_big, eta_big = probe_matrix_c128(net, args.W, Ni, No, chunk_size, device, pad_factor=pf_big)
        eps_big, rel_big = compute_transform_errors(targets_A_c128, A_big)
        cross_checks[f"{args.prop_mode}_pad{pf_big}"] = {
            "eps_c128": summarize_channel_vec(eps_big),
            "rel_eps_c128_mean": float(rel_big.mean().item()),
            "eta_mean": float(eta_big.mean().item()),
            "ratio_to_native": float(eps_big.mean().item() / max(eps_c128.mean().item(), 1e-30)),
            "max_abs_matrix_diff": float((A_big - A_est_c128).abs().max().item()),
        }
        # 2. Cross-check against Band-Limited ASM at 4M (opaque)
        other_mode = "bl_asm" if args.prop_mode == "rs_exact" else "rs_exact"
        other_pf = 4 if other_mode == "bl_asm" else 2
        A_oth, eta_oth = probe_matrix_c128(
            net, args.W, Ni, No, chunk_size, device, prop_mode=other_mode, pad_factor=other_pf, aperture_outside=0.0
        )
        eps_oth, rel_oth = compute_transform_errors(targets_A_c128, A_oth)
        cross_checks[f"{other_mode}_pad{other_pf}"] = {
            "eps_c128": summarize_channel_vec(eps_oth),
            "rel_eps_c128_mean": float(rel_oth.mean().item()),
            "eta_mean": float(eta_oth.mean().item()),
            "ratio_to_native": float(eps_oth.mean().item() / max(eps_c128.mean().item(), 1e-30)),
        }

    # Optional PTQ and manufacturing roughness sweep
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
        for sig_nm in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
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
        ptq_noise_results["noise"] = noise_records

    eval_sec = time.time() - eval_t0
    total_sec = time.time() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N_params = args.K * args.M_layer * args.M_layer
    D_eff = 2 * d_in * No * args.W

    eps_stats = summarize_channel_vec(eps_c128)
    result = {
        "status": "PASS",
        "config": vars(args),
        "derived": {
            "N_params": N_params,
            "D_eff": D_eff,
            "N_over_D": N_params / D_eff,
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
        },
        "per_channel": {
            "wavelengths": [float(x) for x in wavelengths.cpu().tolist()],
            "eps_c128": [float(x) for x in eps_c128.cpu().tolist()],
            "rel_eps_c128": [float(x) for x in rel_eps_c128.cpu().tolist()],
            "eta": [float(x) for x in eta_ch.cpu().tolist()],
        },
        "cross_checks": cross_checks,
        "ptq_noise": ptq_noise_results,
        "val_curve": val_curve,
        "timing": {"train_sec": train_sec, "eval_sec": eval_sec, "total_sec": total_sec},
        "provenance": {
            "hostname": socket.gethostname(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "final_chunk_size": chunk_size,
            "torch_version": torch.__version__,
        },
    }

    tmp = out_dir / "result.json.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, out_dir / "result.json")

    if args.save_checkpoint:
        torch.save({"model": net.state_dict(), "config": vars(args)}, out_dir / "last.pt")

    print(
        f"[{args.run_id}] PASS | {args.prop_mode} pad={args.pad_factor} ao={args.aperture_outside} | "
        f"N/D={N_params/D_eff:.3f} | eps_mean={eps_stats['mean']:.3e} (med={eps_stats['median']:.3e}) | "
        f"eta={result['metrics']['eta_mean']:.4e} | {total_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
