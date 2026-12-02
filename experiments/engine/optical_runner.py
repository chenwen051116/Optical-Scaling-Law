#!/usr/bin/env python3
"""optical_runner.py

Standalone runner for wavelength-multiplexed Broadband Diffractive Networks (D2NN).
Supports:
- Kernel transfer function calculation in complex128 cast to complex64 (float64_to_c64) or native c64
- Deterministic CPU channel targets: polar, gaussian, lowrank, smooth_spectral
- Input subspace restriction (d_in < Ni) with orthonormal basis Q_w
- Dynamic OOM safety chunk reduction
- Full precision complex128 evaluation (high_forward_c128)
- Exact transformation error eps_c128, rel_eps_c128, subspace errors, and val_mse
- Diffraction efficiency eta (P_out / P_in)
- Post-training PTQ (B in 2..14) and additive manufacturing thickness noise evaluation
- Atomic JSON result output (result.json)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


def _resolve_experimental_agent() -> Path:
    """Locate experimental_agent directory containing src/model.py."""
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
    raise ImportError("Could not locate experimental_agent/src/model.py in repository hierarchy")


ea_dir = _resolve_experimental_agent()
if str(ea_dir) not in sys.path:
    sys.path.insert(0, str(ea_dir))
if str(ea_dir / "src") not in sys.path:
    sys.path.insert(0, str(ea_dir / "src"))

from src.model import BroadbandDiffractiveNetwork, compute_transfer_functions
from src.quantization import Q_B
from src.utils import compute_mse_loss, update_alpha


def high_forward_c128(
    model: BroadbandDiffractiveNetwork,
    inputs_c128: torch.Tensor,
    start: int,
    end: int,
    custom_thicknesses: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Forward pass in strict complex128 arithmetic matching task004_precision."""
    assert inputs_c128.dtype == torch.complex128, f"Expected complex128 input, got {inputs_c128.dtype}"
    wl = model.wavelengths[start:end].to(torch.float64)
    k_il = compute_transfer_functions(wl, model.dil, model.dx, model.sim_size)
    k_ll = compute_transfer_functions(wl, model.dll, model.dx, model.sim_size)
    k_lo = compute_transfer_functions(wl, model.dlo, model.dx, model.sim_size)
    assert k_il.dtype == torch.complex128 and k_ll.dtype == torch.complex128 and k_lo.dtype == torch.complex128

    x = model.embed_input(inputs_c128)
    for i, layer in enumerate(model.layers):
        spectrum = torch.fft.fft2(x)
        H_prop = k_il[None] if i == 0 else k_ll[None]
        x = torch.fft.ifft2(spectrum * H_prop)

        if custom_thicknesses is not None:
            h = custom_thicknesses[i].to(torch.float64)
        else:
            h = layer.get_thickness().to(torch.float64)

        phase = (model.n_material - 1.0) * (2.0 * math.pi) * h[None] / wl[:, None, None]
        amp = (
            torch.exp(-2.0 * math.pi * model.kappa * h[None] / wl[:, None, None])
            if model.kappa > 0
            else torch.ones_like(phase)
        )
        mod = torch.polar(amp, phase)

        pad = torch.ones((end - start, model.sim_size, model.sim_size), device=x.device, dtype=torch.complex128)
        s = (model.sim_size - model.M_layer) // 2
        pad[:, s : s + model.M_layer, s : s + model.M_layer] = mod
        x = x * pad[None]

    spectrum = torch.fft.fft2(x)
    x = torch.fft.ifft2(spectrum * k_lo[None])
    out = model.extract_output(x)
    assert out.dtype == torch.complex128
    return out


def compute_transform_errors(
    A_true: torch.Tensor, A_est: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel MSE and relative Frobenius error after optimal complex scaling m_w."""
    a_t = A_true.reshape(A_true.shape[0], -1)
    a_e = A_est.reshape(A_est.shape[0], -1)

    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-12)
    m = num / den
    diff = a_t - m[:, None] * a_e

    eps = (diff.abs() ** 2).sum(dim=-1).real / a_t.shape[-1]
    norm_sq = (a_t.abs() ** 2).sum(dim=-1).real.clamp(min=1e-12)
    rel_eps = (diff.abs() ** 2).sum(dim=-1).real / norm_sq
    return eps, rel_eps


def parse_b_argument(v: str | None) -> int | None:
    if v is None or v == "None" or v == "" or v == "none":
        return None
    return int(v)


def parse_int_or_none(v: str | None) -> int | None:
    if v is None or v == "None" or v == "" or v == "none":
        return None
    return int(v)


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Broadband Diffractive Optical Network Runner")
    p.add_argument("--run_id", type=str, required=True, help="Unique run identifier")
    p.add_argument("--out_dir", type=str, default=None, help="Output directory")
    p.add_argument("--K", type=int, default=8, help="Number of diffractive layers")
    p.add_argument("--M_layer", type=int, default=75, help="Width of diffractive layers")
    p.add_argument("--W", type=int, default=20, help="Number of wavelength channels")
    p.add_argument("--Ni_side", type=int, default=5, help="Input plane side length")
    p.add_argument("--No_side", type=int, default=5, help="Output plane side length")
    p.add_argument("--B", type=parse_b_argument, default=None, help="Bit quantization level (None for continuous)")
    p.add_argument(
        "--kernel",
        type=str,
        choices=["float64_to_c64", "original_c64"],
        default="float64_to_c64",
        help="Kernel transfer function computation precision",
    )
    p.add_argument("--lambda_m", type=float, default=5.5e-7, help="Central wavelength in meters")
    p.add_argument("--lambda_min_factor", type=float, default=0.9125, help="Min wavelength factor relative to lambda_m")
    p.add_argument("--lambda_max_factor", type=float, default=1.0875, help="Max wavelength factor relative to lambda_m")
    p.add_argument(
        "--band_width",
        type=float,
        default=None,
        help="Relative spectral bandwidth. If specified, overrides lambda_min/max symmetrically around 1.0",
    )
    p.add_argument("--dil_factor", type=float, default=1.5, help="Input distance factor (dil = dil_factor * D)")
    p.add_argument("--dlo_factor", type=float, default=1.5, help="Output distance factor (dlo = dlo_factor * D)")
    p.add_argument("--dll_factor", type=float, default=0.75, help="Inter-layer distance factor (dll = dll_factor * D)")
    p.add_argument("--epochs", type=int, default=50, help="Training epochs")
    p.add_argument("--batch_size", type=int, default=64, help="Batch size")
    p.add_argument("--train_samples", type=int, default=30000, help="Train samples per epoch")
    p.add_argument("--val_samples", type=int, default=5000, help="Validation sample count")
    p.add_argument("--lr", type=float, default=0.02, help="Learning rate")
    p.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    p.add_argument("--chunk_size", type=int, default=16, help="Chunk size along wavelength dimension")
    p.add_argument("--seed", type=int, default=0, help="Training seed")
    p.add_argument("--target_seed", type=int, default=0, help="Target matrix seed")
    p.add_argument(
        "--target_mode",
        type=str,
        choices=["polar", "gaussian", "lowrank", "smooth_spectral"],
        default="polar",
        help="Target matrix generation mode",
    )
    p.add_argument("--target_rank", type=int, default=5, help="Target matrix rank for lowrank mode")
    p.add_argument("--input_dim", type=parse_int_or_none, default=None, help="Input subspace dimension d_in <= Ni")
    p.add_argument("--phase_init", type=str, choices=["zero", "random"], default="zero", help="Phase init")
    p.add_argument("--eval_ptq_noise", action="store_true", help="Evaluate PTQ and manufacturing noise post-training")
    p.add_argument("--save_checkpoint", action="store_true", help="Save model checkpoint last.pt")
    p.add_argument("--eval_samples", type=int, default=5000, help="Validation samples to evaluate post-training")
    return p


def main():
    parser = get_parser()
    args = parser.parse_args()

    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Determine wavelength range
    if args.band_width is not None:
        lambda_min_factor = 1.0 - args.band_width / 2.0
        lambda_max_factor = 1.0 + args.band_width / 2.0
    else:
        lambda_min_factor = args.lambda_min_factor
        lambda_max_factor = args.lambda_max_factor

    lambda_min = lambda_min_factor * args.lambda_m
    lambda_max = lambda_max_factor * args.lambda_m

    # Geometric & physical dimensions
    dx = 0.5 * args.lambda_m
    D = args.M_layer * dx
    dil = args.dil_factor * D
    dlo = args.dlo_factor * D
    dll = args.dll_factor * D
    n_material = 1.72
    kappa = 0.0
    h_base = 0.25 * args.lambda_m
    h_max = 1.25 * args.lambda_m

    Ni = args.Ni_side * args.Ni_side
    No = args.No_side * args.No_side
    d_in = args.input_dim if args.input_dim is not None else Ni

    # Model instantiation
    wavelengths = torch.linspace(lambda_min, lambda_max, args.W, dtype=torch.float32, device=device)
    net = BroadbandDiffractiveNetwork(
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
    ).to(device)

    # Kernel construction
    if args.kernel == "float64_to_c64":
        wl64 = net.wavelengths.to(torch.float64)
        H64 = compute_transfer_functions(wl64, dll, dx, net.sim_size)
        H_il64 = compute_transfer_functions(wl64, dil, dx, net.sim_size)
        H_lo64 = compute_transfer_functions(wl64, dlo, dx, net.sim_size)
        for name, k in [("H", H64), ("H_il", H_il64), ("H_lo", H_lo64)]:
            assert k.dtype == torch.complex128, f"{name} kernel dtype must be complex128, got {k.dtype}"
            assert torch.isfinite(k).all(), f"{name} kernel contains non-finite values"
        net.H.copy_(H64.to(torch.complex64))
        net.H_il.copy_(H_il64.to(torch.complex64))
        net.H_lo.copy_(H_lo64.to(torch.complex64))

    # Channel-consistent deterministic targets on CPU
    target_matrices = []
    if args.target_mode == "smooth_spectral":
        raw_matrices = []
        for w in range(args.W):
            ch_seed = 1_000_000 + args.target_seed * 10_000 + w
            rng = torch.Generator(device="cpu").manual_seed(ch_seed)
            mat_w = (
                torch.randn(No, Ni, generator=rng, dtype=torch.float32)
                + 1j * torch.randn(No, Ni, generator=rng, dtype=torch.float32)
            ) / math.sqrt(6.0)
            raw_matrices.append(mat_w)
        G = torch.stack(raw_matrices, dim=0)

        wl_cpu = torch.linspace(lambda_min, lambda_max, args.W, dtype=torch.float64)
        sigma_lam = 0.03 * args.lambda_m
        dist_sq = (wl_cpu[:, None] - wl_cpu[None, :]) ** 2
        K_mat = torch.exp(-0.5 * dist_sq / (sigma_lam**2))
        K_norm = K_mat / K_mat.sum(dim=1, keepdim=True)
        G_smooth = torch.einsum("ij,jkl->ikl", K_norm.to(G.dtype), G)

        target_frob = math.sqrt(Ni * No / 3.0)
        for w in range(args.W):
            norm_w = torch.linalg.norm(G_smooth[w], ord="fro")
            mat_w = G_smooth[w] * (target_frob / norm_w.clamp(min=1e-12))
            target_matrices.append(mat_w)
        targets_A = torch.stack(target_matrices, dim=0)
    else:
        for w in range(args.W):
            ch_seed = 1_000_000 + args.target_seed * 10_000 + w
            rng = torch.Generator(device="cpu").manual_seed(ch_seed)
            if args.target_mode == "polar":
                amp = torch.rand(No, Ni, generator=rng, dtype=torch.float32)
                phase = torch.rand(No, Ni, generator=rng, dtype=torch.float32) * (2.0 * math.pi)
                mat_w = torch.polar(amp, phase)
            elif args.target_mode == "gaussian":
                mat_w = (
                    torch.randn(No, Ni, generator=rng, dtype=torch.float32)
                    + 1j * torch.randn(No, Ni, generator=rng, dtype=torch.float32)
                ) / math.sqrt(6.0)
            elif args.target_mode == "lowrank":
                r = min(args.target_rank, Ni, No)
                G1 = torch.randn(No, r, generator=rng, dtype=torch.float32) + 1j * torch.randn(
                    No, r, generator=rng, dtype=torch.float32
                )
                G2 = torch.randn(Ni, r, generator=rng, dtype=torch.float32) + 1j * torch.randn(
                    Ni, r, generator=rng, dtype=torch.float32
                )
                U, _ = torch.linalg.qr(G1)
                V, _ = torch.linalg.qr(G2)
                s = torch.linspace(0.5, 1.5, r, dtype=torch.float32)
                mat_w = U @ torch.diag(s.to(U.dtype)) @ V.mH
                norm_w = torch.linalg.norm(mat_w, ord="fro")
                mat_w = mat_w * (math.sqrt(Ni * No / 3.0) / norm_w.clamp(min=1e-12))
            else:
                raise ValueError(f"Unknown target_mode: {args.target_mode}")
            target_matrices.append(mat_w)
        targets_A = torch.stack(target_matrices, dim=0)

    targets_A_dev = targets_A.to(device)

    # Input subspace basis Q_w if d_in < Ni
    Q_basis = None
    Q_basis_dev = None
    if d_in < Ni:
        Q_list = []
        for w in range(args.W):
            seed_w = 2_000_000 + args.target_seed * 10_000 + w
            rng_q = torch.Generator(device="cpu").manual_seed(seed_w)
            G_q = torch.randn(Ni, d_in, generator=rng_q, dtype=torch.float32) + 1j * torch.randn(
                Ni, d_in, generator=rng_q, dtype=torch.float32
            )
            Q_w, _ = torch.linalg.qr(G_q)
            Q_list.append(Q_w)
        Q_basis = torch.stack(Q_list, dim=0)
        Q_basis_dev = Q_basis.to(device)

    # Optimization setup
    iters_per_epoch = max(1, args.train_samples // args.batch_size)
    total_steps = args.epochs * iters_per_epoch
    train_gen = torch.Generator(device=device).manual_seed(args.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(args.W, device=device)
    wref = args.W // 2

    # Fixed 256-sample validation set for validation milestone curve
    rng_val256 = torch.Generator(device="cpu").manual_seed(1000)
    if d_in < Ni:
        amp_z = torch.rand(256, args.W, d_in, generator=rng_val256)
        pha_z = torch.rand(256, args.W, d_in, generator=rng_val256) * (2.0 * math.pi)
        z = torch.polar(amp_z, pha_z)
        val256_inp = torch.einsum("wnk,bwk->bwn", Q_basis, z).to(device)
    else:
        amp = torch.rand(256, args.W, Ni, generator=rng_val256)
        pha = torch.rand(256, args.W, Ni, generator=rng_val256) * (2.0 * math.pi)
        val256_inp = torch.polar(amp, pha).to(device)
    val256_tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, val256_inp)

    def get_batch(bs: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        if d_in < Ni:
            amp_z = torch.rand(bs, args.W, d_in, generator=gen, device=device)
            pha_z = torch.rand(bs, args.W, d_in, generator=gen, device=device) * (2.0 * math.pi)
            z = torch.polar(amp_z, pha_z)
            inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
        else:
            amp = torch.rand(bs, args.W, Ni, generator=gen, device=device)
            pha = torch.rand(bs, args.W, Ni, generator=gen, device=device) * (2.0 * math.pi)
            inp = torch.polar(amp, pha)
        tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
        return inp, tgt

    chunk_size = args.chunk_size
    step_count = 0
    milestones = {1, 5, 10, 25, 50, 100, 200, 400, args.epochs}
    val_curve = []

    train_start_t = time.time()
    net.train()
    for ep in range(1, args.epochs + 1):
        for _ in range(iters_per_epoch):
            step_count += 1
            success = False
            while not success:
                try:
                    inp, tgt = get_batch(args.batch_size, train_gen)
                    opt.zero_grad()
                    losses = []
                    for s in range(0, args.W, chunk_size):
                        e = min(s + chunk_size, args.W)
                        inp_chunk = inp[:, s:e].reshape(args.batch_size, e - s, args.Ni_side, args.Ni_side)
                        out_chunk = net.forward_chunk(inp_chunk, s, e).reshape(args.batch_size, e - s, No)
                        loss = compute_mse_loss(out_chunk, tgt[:, s:e], No)
                        ((alpha[s:e] * loss).sum() / args.W).backward()
                        losses.append(loss.detach())
                    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
                        raise RuntimeError("Non-finite gradient encountered during backpropagation")
                    opt.step()
                    scheduler.step()
                    update_alpha(alpha, torch.cat(losses), wref)
                    success = True
                except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                    if "out of memory" in str(err).lower() or isinstance(err, torch.cuda.OutOfMemoryError):
                        if chunk_size > 4:
                            torch.cuda.empty_cache()
                            chunk_size = max(4, chunk_size // 2)
                            print(f"[OOM SAFETY] Caught CUDA OOM. Halving chunk_size to {chunk_size}")
                            opt.zero_grad()
                        else:
                            raise err
                    else:
                        raise err

        if ep in milestones or ep == args.epochs:
            net.eval()
            with torch.no_grad():
                val_losses = []
                for s in range(0, args.W, chunk_size):
                    e = min(s + chunk_size, args.W)
                    out = net.forward_chunk(
                        val256_inp[:, s:e].reshape(256, e - s, args.Ni_side, args.Ni_side), s, e
                    ).reshape(256, e - s, No)
                    loss = compute_mse_loss(out, val256_tgt[:, s:e], No)
                    val_losses.append(loss)
                val_loss_all = torch.cat(val_losses)
                val_curve.append(
                    {
                        "epoch": ep,
                        "step": step_count,
                        "val_mse": float(val_loss_all.mean().item()),
                        "val_mse_per_channel": [float(x) for x in val_loss_all.cpu().tolist()],
                    }
                )
            net.train()

    train_sec = time.time() - train_start_t

    # Post-training evaluation
    eval_start_t = time.time()
    net.eval()
    if args.B is not None:
        net.set_quant_mode("hard")

    # Probe basis vectors in c128 and c64
    eye_c64 = torch.eye(Ni, dtype=torch.complex64, device=device).reshape(Ni, 1, args.Ni_side, args.Ni_side)
    eye_c128 = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, args.Ni_side, args.Ni_side)
    A_est_c64 = torch.zeros(args.W, No, Ni, dtype=torch.complex64, device=device)
    A_est_c128 = torch.zeros(args.W, No, Ni, dtype=torch.complex128, device=device)

    with torch.no_grad():
        for s in range(0, args.W, chunk_size):
            e = min(s + chunk_size, args.W)
            inp64 = eye_c64.expand(-1, e - s, -1, -1)
            out64 = net.forward_chunk(inp64, s, e).reshape(Ni, e - s, No).permute(1, 2, 0)
            A_est_c64[s:e] = out64

            inp128 = eye_c128.expand(-1, e - s, -1, -1)
            out128 = high_forward_c128(net, inp128, s, e).reshape(Ni, e - s, No).permute(1, 2, 0)
            A_est_c128[s:e] = out128

    targets_A_c128 = targets_A_dev.to(torch.complex128)
    eps_c128, rel_eps_c128 = compute_transform_errors(targets_A_c128, A_est_c128)
    eps_c64, rel_eps_c64 = compute_transform_errors(targets_A_dev, A_est_c64)

    # Subspace transformation error when d_in < Ni
    eps_subspace_c128 = None
    rel_eps_subspace_c128 = None
    if d_in < Ni:
        Q_c128 = Q_basis_dev.to(torch.complex128)
        T_true = torch.einsum("woi,win->won", targets_A_c128, Q_c128)
        T_est = torch.einsum("woi,win->won", A_est_c128, Q_c128)
        t_t = T_true.reshape(args.W, -1)
        t_e = T_est.reshape(args.W, -1)
        m_sub = (t_t * t_e.conj()).sum(dim=-1) / (t_e.abs() ** 2).sum(dim=-1).clamp(min=1e-12)
        diff_sub = t_t - m_sub[:, None] * t_e
        eps_subspace_c128 = (diff_sub.abs() ** 2).sum(dim=-1).real / (No * d_in)
        norm_sub_sq = (t_t.abs() ** 2).sum(dim=-1).real.clamp(min=1e-12)
        rel_eps_subspace_c128 = (diff_sub.abs() ** 2).sum(dim=-1).real / norm_sub_sq

    # Full validation set evaluation in c128 and c64
    eval_samples = args.eval_samples
    rng_eval = torch.Generator(device="cpu").manual_seed(1000)
    if d_in < Ni:
        amp_z = torch.rand(eval_samples, args.W, d_in, generator=rng_eval)
        pha_z = torch.rand(eval_samples, args.W, d_in, generator=rng_eval) * (2.0 * math.pi)
        z = torch.polar(amp_z, pha_z)
        eval_inp_cpu = torch.einsum("wnk,bwk->bwn", Q_basis, z)
    else:
        amp = torch.rand(eval_samples, args.W, Ni, generator=rng_eval)
        pha = torch.rand(eval_samples, args.W, Ni, generator=rng_eval) * (2.0 * math.pi)
        eval_inp_cpu = torch.polar(amp, pha)
    eval_tgt_cpu = torch.einsum("woi,bwi->bwo", targets_A, eval_inp_cpu)

    bs_eval = min(128, eval_samples)
    val_mse_c64_total = torch.zeros(args.W, dtype=torch.float32, device=device)
    val_mse_c128_total = torch.zeros(args.W, dtype=torch.float64, device=device)

    # Because high_forward_c128 is strictly C-linear in the input field, evaluating A_est_c128 @ inp
    # is algebraically identical to running high_forward_c128 on all 5000 samples while saving ~3 min/run.
    # We also run direct high_forward_c128 on up to 128 samples as a linearity cross-check.
    linearity_check_max_abs = 0.0
    with torch.no_grad():
        n_check = min(128, eval_samples)
        inp_chk = eval_inp_cpu[:n_check].to(device).to(torch.complex128)
        out_direct = torch.zeros(n_check, args.W, No, dtype=torch.complex128, device=device)
        for s in range(0, args.W, chunk_size):
            e = min(s + chunk_size, args.W)
            out_direct[:, s:e] = high_forward_c128(
                net, inp_chk[:, s:e].reshape(n_check, e - s, args.Ni_side, args.Ni_side), s, e
            ).reshape(n_check, e - s, No)
        out_mat = torch.einsum("woi,bwi->bwo", A_est_c128, inp_chk)
        linearity_check_max_abs = float((out_direct - out_mat).abs().max().item())

        for b_idx in range(0, eval_samples, bs_eval):
            b_cur = min(bs_eval, eval_samples - b_idx)
            inp_b = eval_inp_cpu[b_idx : b_idx + b_cur].to(device)
            tgt_b = eval_tgt_cpu[b_idx : b_idx + b_cur].to(device)

            # Fast linear c128 validation via exact probed A_est_c128
            out128_b = torch.einsum("woi,bwi->bwo", A_est_c128, inp_b.to(torch.complex128))
            loss128 = compute_mse_loss(out128_b, tgt_b.to(torch.complex128), No)
            val_mse_c128_total += loss128 * b_cur

            for s in range(0, args.W, chunk_size):
                e = min(s + chunk_size, args.W)
                out64 = net.forward_chunk(
                    inp_b[:, s:e].reshape(b_cur, e - s, args.Ni_side, args.Ni_side), s, e
                ).reshape(b_cur, e - s, No)
                loss64 = compute_mse_loss(out64, tgt_b[:, s:e], No)
                val_mse_c64_total[s:e] += loss64 * b_cur

    val_mse_c64 = (val_mse_c64_total / eval_samples).cpu()
    val_mse_c128 = (val_mse_c128_total / eval_samples).cpu()

    # Diffraction efficiency eta (P_out / P_in) over 256 samples in c128
    n_eta_samples = 256
    rng_eta = torch.Generator(device="cpu").manual_seed(2000)
    if d_in < Ni:
        amp_z = torch.rand(n_eta_samples, args.W, d_in, generator=rng_eta)
        pha_z = torch.rand(n_eta_samples, args.W, d_in, generator=rng_eta) * (2.0 * math.pi)
        z = torch.polar(amp_z, pha_z)
        eta_inp_cpu = torch.einsum("wnk,bwk->bwn", Q_basis, z)
    else:
        amp = torch.rand(n_eta_samples, args.W, Ni, generator=rng_eta)
        pha = torch.rand(n_eta_samples, args.W, Ni, generator=rng_eta) * (2.0 * math.pi)
        eta_inp_cpu = torch.polar(amp, pha)

    p_in_sum = torch.zeros(args.W, dtype=torch.float64, device=device)
    p_out_sum = torch.zeros(args.W, dtype=torch.float64, device=device)
    bs_eta = min(64, n_eta_samples)

    with torch.no_grad():
        for b_idx in range(0, n_eta_samples, bs_eta):
            b_cur = min(bs_eta, n_eta_samples - b_idx)
            inp_b = eta_inp_cpu[b_idx : b_idx + b_cur].to(device).to(torch.complex128)

            for s in range(0, args.W, chunk_size):
                e = min(s + chunk_size, args.W)
                wl_c = net.wavelengths[s:e].to(torch.float64)
                k_il = compute_transfer_functions(wl_c, net.dil, net.dx, net.sim_size)
                k_ll = compute_transfer_functions(wl_c, net.dll, net.dx, net.sim_size)
                k_lo = compute_transfer_functions(wl_c, net.dlo, net.dx, net.sim_size)

                field = net.embed_input(inp_b[:, s:e].reshape(b_cur, e - s, args.Ni_side, args.Ni_side))
                p_in = (field.abs() ** 2).sum(dim=(-2, -1))

                for i, layer in enumerate(net.layers):
                    spec = torch.fft.fft2(field)
                    H_p = k_il[None] if i == 0 else k_ll[None]
                    field = torch.fft.ifft2(spec * H_p)

                    h = layer.get_thickness().to(torch.float64)
                    phase = (net.n_material - 1.0) * (2.0 * math.pi) * h[None] / wl_c[:, None, None]
                    amp = (
                        torch.exp(-2.0 * math.pi * net.kappa * h[None] / wl_c[:, None, None])
                        if net.kappa > 0
                        else torch.ones_like(phase)
                    )
                    mod = torch.polar(amp, phase)
                    pad = torch.ones(
                        (e - s, net.sim_size, net.sim_size), device=field.device, dtype=torch.complex128
                    )
                    soff = (net.sim_size - net.M_layer) // 2
                    pad[:, soff : soff + net.M_layer, soff : soff + net.M_layer] = mod
                    field = field * pad[None]

                spec = torch.fft.fft2(field)
                field = torch.fft.ifft2(spec * k_lo[None])

                s_crop, fov = net._fov_start, net._fov
                p_out = (field[..., s_crop : s_crop + fov, s_crop : s_crop + fov].abs() ** 2).sum(dim=(-2, -1))

                p_in_sum[s:e] += p_in.sum(dim=0)
                p_out_sum[s:e] += p_out.sum(dim=0)

    eta_per_channel = (p_out_sum / p_in_sum.clamp(min=1e-12)).cpu()
    eta_mean = float(eta_per_channel.mean().item())

    # PTQ and manufacturing noise post-training evaluation
    ptq_noise_results = {}
    if args.eval_ptq_noise and args.B is None:
        ptq_levels = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]
        ptq_records = []
        for b_val in ptq_levels:
            custom_h = []
            for layer in net.layers:
                h_learnable = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                h_q = Q_B(h_learnable, b_val, layer.h_max) + layer.h_base
                custom_h.append(h_q)

            A_ptq = torch.zeros(args.W, No, Ni, dtype=torch.complex128, device=device)
            with torch.no_grad():
                for s in range(0, args.W, chunk_size):
                    e = min(s + chunk_size, args.W)
                    inp128 = eye_c128.expand(-1, e - s, -1, -1)
                    out_ptq = high_forward_c128(net, inp128, s, e, custom_thicknesses=custom_h)
                    A_ptq[s:e] = out_ptq.reshape(Ni, e - s, No).permute(1, 2, 0)

            eps_ptq, rel_eps_ptq = compute_transform_errors(targets_A_c128, A_ptq)
            ptq_records.append(
                {
                    "B": b_val,
                    "eps_c128_mean": float(eps_ptq.mean().item()),
                    "rel_eps_c128_mean": float(rel_eps_ptq.mean().item()),
                    "eps_c128_per_channel": [float(x) for x in eps_ptq.cpu().tolist()],
                }
            )
        ptq_noise_results["ptq"] = ptq_records

        noise_sigmas = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
        rng_noise = torch.Generator(device=device).manual_seed(3000)
        noise_records = []
        for sig in noise_sigmas:
            sig_m = sig * 1e-9
            draws_eps = []
            draws_rel = []
            for _ in range(5):
                custom_h_noisy = []
                for layer in net.layers:
                    h_learnable = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                    noise = (
                        torch.randn(h_learnable.shape, generator=rng_noise, dtype=torch.float64, device=device) * sig_m
                    )
                    h_noisy = torch.clamp(h_learnable + noise, 0.0, layer.h_max) + layer.h_base
                    custom_h_noisy.append(h_noisy)

                A_noise = torch.zeros(args.W, No, Ni, dtype=torch.complex128, device=device)
                with torch.no_grad():
                    for s in range(0, args.W, chunk_size):
                        e = min(s + chunk_size, args.W)
                        inp128 = eye_c128.expand(-1, e - s, -1, -1)
                        out_noise = high_forward_c128(net, inp128, s, e, custom_thicknesses=custom_h_noisy)
                        A_noise[s:e] = out_noise.reshape(Ni, e - s, No).permute(1, 2, 0)

                eps_n, rel_eps_n = compute_transform_errors(targets_A_c128, A_noise)
                draws_eps.append(float(eps_n.mean().item()))
                draws_rel.append(float(rel_eps_n.mean().item()))

            noise_records.append(
                {
                    "sigma_nm": sig,
                    "eps_c128_mean": float(sum(draws_eps) / len(draws_eps)),
                    "rel_eps_c128_mean": float(sum(draws_rel) / len(draws_rel)),
                    "draws_eps": draws_eps,
                    "draws_rel": draws_rel,
                }
            )
        ptq_noise_results["noise"] = noise_records

    eval_sec = time.time() - eval_start_t
    total_sec = time.time() - start_time

    # Output preparation
    out_dir = Path(args.out_dir) if args.out_dir else Path("results") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result_data = {
        "status": "PASS",
        "config": vars(args),
        "metrics": {
            "eps_c128_mean": float(eps_c128.mean().item()),
            "rel_eps_c128_mean": float(rel_eps_c128.mean().item()),
            "eps_c64_mean": float(eps_c64.mean().item()),
            "rel_eps_c64_mean": float(rel_eps_c64.mean().item()),
            "val_mse_c128_mean": float(val_mse_c128.mean().item()),
            "val_mse_c64_mean": float(val_mse_c64.mean().item()),
            "eta_mean": eta_mean,
            "linearity_check_max_abs": linearity_check_max_abs,
        },
        "per_channel": {
            "wavelengths": [float(x) for x in wavelengths.cpu().tolist()],
            "eps_c128": [float(x) for x in eps_c128.cpu().tolist()],
            "rel_eps_c128": [float(x) for x in rel_eps_c128.cpu().tolist()],
            "eps_c64": [float(x) for x in eps_c64.cpu().tolist()],
            "rel_eps_c64": [float(x) for x in rel_eps_c64.cpu().tolist()],
            "val_mse_c128": [float(x) for x in val_mse_c128.cpu().tolist()],
            "val_mse_c64": [float(x) for x in val_mse_c64.cpu().tolist()],
            "eta": [float(x) for x in eta_per_channel.cpu().tolist()],
        },
        "val_curve": val_curve,
        "timing": {
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "total_sec": total_sec,
        },
        "device_info": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "cuda_version": torch.version.cuda if device.type == "cuda" else None,
            "torch_version": torch.__version__,
        },
    }

    if d_in < Ni:
        result_data["metrics"]["eps_subspace_c128_mean"] = float(eps_subspace_c128.mean().item())
        result_data["metrics"]["rel_eps_subspace_c128_mean"] = float(rel_eps_subspace_c128.mean().item())
        result_data["per_channel"]["eps_subspace_c128"] = [float(x) for x in eps_subspace_c128.cpu().tolist()]
        result_data["per_channel"]["rel_eps_subspace_c128"] = [float(x) for x in rel_eps_subspace_c128.cpu().tolist()]

    if ptq_noise_results:
        result_data["ptq_noise"] = ptq_noise_results

    # Write atomic result.json
    res_tmp = out_dir / "result.json.tmp"
    with open(res_tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result_data, f, indent=2)
    os.replace(res_tmp, out_dir / "result.json")

    # Optionally save checkpoint
    if args.save_checkpoint:
        ckpt_path = out_dir / "last.pt"
        torch.save(
            {
                "epoch": args.epochs,
                "step": step_count,
                "model": net.state_dict(),
                "opt": opt.state_dict(),
                "config": vars(args),
            },
            ckpt_path,
        )

    print(
        f"[{args.run_id}] Finished successfully. eps_c128: {result_data['metrics']['eps_c128_mean']:.6e}, "
        f"eta: {result_data['metrics']['eta_mean']:.4f}, total_sec: {total_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
