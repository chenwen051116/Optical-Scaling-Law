#!/usr/bin/env python3
"""Step-6 Experiment 2: Physical-Height Jacobian Null-Space Verification + Common-Cut SVD.

Fixes both Step-5 P6B flaws across all 8 archived .npz masks AND 4 E=0->E=50 trajectories:
1. Differentiates directly wrt physical thickness h_lam = h_eff / lam_m (removing the
   dh/dhv = cos(hv) singularity that caused silent skipping on trained masks).
2. Verifies the gain-projection null space via BOTH J_h @ v and complex128 finite differences
   (delta_h = 1e-4 * lam_m) on every single layer, plus a same-sign non-cancelling positive
   ramp control v_pos (tested_count == total_masks, skipped_count == 0).
3. Computes J_raw and gain-projected J_perp ranks under BOTH common threshold thresh * sigma_max(J_raw)
   and self-normalized threshold thresh * sigma_max(J_perp).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step6_common import (  # noqa: E402
    RES_STEP6_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    ensure_step6_dir,
    extract_physical_thicknesses_c64,
    make_wavelengths,
    oor,
    polite_wait,
    timestamp_utc,
)

ARCHIVED_MASKS = [
    ("m1_M36_W4_Bnone_s0.npz", "m1_M36_W4_Bnone_s0"),
    ("m1_M36_W8_Bnone_s0.npz", "m1_M36_W8_Bnone_s0"),
    ("m1_M48_W10_Bnone_s0.npz", "m1_M48_W10_Bnone_s0"),
    ("m1_M48_W15_Bnone_s0.npz", "m1_M48_W15_Bnone_s0"),
    ("s5_p1_M36_W4_B8_s0.npz", "s5_p1_M36_W4_B8_s0"),
    ("s5_p1_M36_W8_B8_s0.npz", "s5_p1_M36_W8_B8_s0"),
    ("s5_p1_M48_W10_B8_s0.npz", "s5_p1_M48_W10_B8_s0"),
    ("s5_p1_M48_W15_B8_s0.npz", "s5_p1_M48_W15_B8_s0"),
]


def summarize_svd_with_cut(svals: torch.Tensor, cut_ref: float | None = None) -> dict:
    svals64 = svals.detach().cpu().to(torch.float64)
    smax = float(svals64[0].item())
    smin = float(svals64[-1].item())
    ref = smax if cut_ref is None else float(cut_ref)
    snorm = svals64 / max(ref, 1e-30)
    e2 = svals64 ** 2
    eff_pr = float((e2.sum().item() ** 2) / max(float((e2 ** 2).sum().item()), 1e-30))
    return {
        "cut_ref": ref,
        "sigma_max": smax,
        "sigma_min": smin,
        "cond": float(smax / max(smin, 1e-30)),
        "eff_pr": eff_pr,
        "ranks": {
            "1e-1": int((snorm > 1e-1).sum().item()),
            "1e-2": int((snorm > 1e-2).sum().item()),
            "1e-3": int((snorm > 1e-3).sum().item()),
            "1e-4": int((snorm > 1e-4).sum().item()),
        },
    }


def forward_A_from_hlam_f32(
    h_lam_flat: torch.Tensor,
    *,
    K: int,
    M: int,
    S: int,
    Ni_side: int,
    No_side: int,
    binning: int,
    n_material: float,
    lam_m: float,
    wl_f32: torch.Tensor,
    H_il: torch.Tensor,
    H_ll: torch.Tensor,
    H_lo: torch.Tensor,
    eye_embed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward map wrt unconstrained physical thickness h_lam = h_eff / lam_m.

    Returns (vec_real_f32 [2*W*No*Ni], A_c64 [W, No*Ni]).
    """
    W = int(wl_f32.shape[0])
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    fov = No_side * binning
    s_ap = (S - M) // 2
    pad_ap = (s_ap, S - s_ap - M, s_ap, S - s_ap - M)
    s_fov = (S - fov) // 2

    h_lam = h_lam_flat.view(K, M, M)
    scale_lam = (n_material - 1.0) * TWO_PI * lam_m / wl_f32[:, None, None]

    x = eye_embed.expand(Ni, W, S, S)
    for i in range(K):
        H_prop = H_il if i == 0 else H_ll
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_prop[None])
        phase = scale_lam * h_lam[i][None]
        mod = torch.complex(torch.cos(phase), torch.sin(phase))
        x_ap = x[:, :, s_ap : s_ap + M, s_ap : s_ap + M] * mod[None]
        x = F.pad(x_ap, pad_ap)

    x = torch.fft.ifft2(torch.fft.fft2(x) * H_lo[None])
    crop = x[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov]
    out = crop.view(Ni, W, No_side, binning, No_side, binning).mean(dim=(-3, -1))
    # out[ni, w, no_x, no_y] -> A_w[no, ni]
    A_c64 = out.reshape(Ni, W, No).permute(1, 2, 0).reshape(W, No * Ni)
    vec = torch.cat([A_c64.real, A_c64.imag], dim=-1).reshape(-1)  # (W * 2 * No * Ni)
    return vec, A_c64


@torch.no_grad()
def forward_A_from_hlam_c128(
    h_lam_flat: torch.Tensor,
    *,
    K: int,
    M: int,
    S: int,
    Ni_side: int,
    No_side: int,
    binning: int,
    n_material: float,
    lam_m: float,
    wl_f64: torch.Tensor,
    H_il_128: torch.Tensor,
    H_ll_128: torch.Tensor,
    H_lo_128: torch.Tensor,
    eye_embed_128: torch.Tensor,
) -> torch.Tensor:
    """Exact complex128 forward map wrt physical thickness h_lam = h_eff / lam_m."""
    W = int(wl_f64.shape[0])
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    fov = No_side * binning
    s_ap = (S - M) // 2
    s_fov = (S - fov) // 2
    h_lam = h_lam_flat.to(torch.float64).view(K, M, M)
    scale_lam = (n_material - 1.0) * TWO_PI * lam_m / wl_f64[:, None, None]

    x = eye_embed_128.expand(Ni, W, S, S).clone()
    for i in range(K):
        H_prop = H_il_128 if i == 0 else H_ll_128
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_prop[None])
        phase = scale_lam * h_lam[i][None]
        mod = torch.polar(torch.ones_like(phase), phase)
        cropped = x[:, :, s_ap : s_ap + M, s_ap : s_ap + M] * mod[None]
        nxt = torch.zeros_like(x)
        nxt[:, :, s_ap : s_ap + M, s_ap : s_ap + M] = cropped
        x = nxt
    x = torch.fft.ifft2(torch.fft.fft2(x) * H_lo_128[None])
    crop = x[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov]
    out = crop.view(Ni, W, No_side, binning, No_side, binning).mean(dim=(-3, -1))
    return out.reshape(Ni, W, No).permute(1, 2, 0).reshape(W, No * Ni)


def project_channel_gains(A_w: torch.Tensor, dA_w: torch.Tensor) -> torch.Tensor:
    """Project dA_w (W, D, ...) orthogonal to span{Re/Im(A_w), Re/Im(i A_w)} per channel."""
    # Real inner product formulation on (W, 2*No*Ni, ...)
    ar = A_w.real
    ai = A_w.imag
    u1 = torch.cat([ar, ai], dim=-1)  # (W, 2D)
    u2 = torch.cat([-ai, ar], dim=-1)  # (W, 2D) == i * A_w
    norm = torch.linalg.vector_norm(u1, dim=-1, keepdim=True).clamp(min=1e-30)
    u1 = u1 / norm
    u2 = u2 / norm

    if dA_w.ndim == 2:
        # vector (W, 2D) when real-stacked
        raise ValueError("Use project_real_stacked or complex (W, D)")
    return dA_w


def project_real_block(A_c: torch.Tensor, X_real: torch.Tensor) -> torch.Tensor:
    """Project real tensor X_real of shape (W, 2*No*Ni, ...) orthogonal to per-channel scalar gains."""
    ar = A_c.real
    ai = A_c.imag
    norm = torch.sqrt((ar ** 2 + ai ** 2).sum(dim=-1, keepdim=True)).clamp(min=1e-30)
    u1 = torch.cat([ar, ai], dim=-1) / norm  # (W, 2D)
    u2 = torch.cat([-ai, ar], dim=-1) / norm  # (W, 2D)
    if X_real.ndim == 2:
        c1 = (u1 * X_real).sum(dim=-1, keepdim=True)
        c2 = (u2 * X_real).sum(dim=-1, keepdim=True)
        return X_real - c1 * u1 - c2 * u2
    c1 = torch.einsum("wd,wdn->wn", u1, X_real)
    c2 = torch.einsum("wd,wdn->wn", u2, X_real)
    return X_real - torch.einsum("wd,wn->wdn", u1, c1) - torch.einsum("wd,wn->wdn", u2, c2)


def analyze_physical_thickness(
    h_eff_list: list[torch.Tensor],
    *,
    K: int,
    M: int,
    W: int,
    band_width: float,
    device: torch.device,
) -> dict:
    """Run full physical-height Jacobian SVD, null test, and same-sign positive control."""
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    S = 2 * M
    binning = 4
    Ni_side = No_side = 5
    Ni = No = 25
    ap = M * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap

    wl_f32 = make_wavelengths(W, band_width=band_width, lambda_m=lam_m, device=device)
    wl_f64 = wl_f32.to(torch.float64)

    H_il_128 = oor.build_transfer_c128("rs_exact", wl_f64, dil, dx, M, S)
    H_ll_128 = oor.build_transfer_c128("rs_exact", wl_f64, dll, dx, M, S)
    H_lo_128 = oor.build_transfer_c128("rs_exact", wl_f64, dlo, dx, M, S)
    H_il = H_il_128.to(torch.complex64)
    H_ll = H_ll_128.to(torch.complex64)
    H_lo = H_lo_128.to(torch.complex64)

    eye = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, Ni_side, No_side)
    fov = No_side * binning
    s_fov = (S - fov) // 2
    ups = eye.repeat_interleave(binning, dim=-2).repeat_interleave(binning, dim=-1)
    eye_embed_128 = torch.zeros(Ni, 1, S, S, dtype=torch.complex128, device=device)
    eye_embed_128[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov] = ups
    eye_embed_32 = eye_embed_128.to(torch.complex64)

    h_lam_flat_32 = torch.cat([(t.to(device=device, dtype=torch.float64) / lam_m).reshape(-1) for t in h_eff_list]).to(torch.float32)
    h_lam_flat_64 = torch.cat([(t.to(device=device, dtype=torch.float64) / lam_m).reshape(-1) for t in h_eff_list])

    def fn_vec(hv: torch.Tensor) -> torch.Tensor:
        vec, _ = forward_A_from_hlam_f32(
            hv,
            K=K,
            M=M,
            S=S,
            Ni_side=Ni_side,
            No_side=No_side,
            binning=binning,
            n_material=1.72,
            lam_m=lam_m,
            wl_f32=wl_f32,
            H_il=H_il,
            H_ll=H_ll,
            H_lo=H_lo,
            eye_embed=eye_embed_32,
        )
        return vec

    _, A0_c64 = forward_A_from_hlam_f32(
        h_lam_flat_32,
        K=K,
        M=M,
        S=S,
        Ni_side=Ni_side,
        No_side=No_side,
        binning=binning,
        n_material=1.72,
        lam_m=lam_m,
        wl_f32=wl_f32,
        H_il=H_il,
        H_ll=H_ll,
        H_lo=H_lo,
        eye_embed=eye_embed_32,
    )

    n_rows = 2 * W * No * Ni
    n_cols = K * M * M
    chunk = 64 if M >= 48 else 128
    J_raw = torch.func.jacrev(fn_vec, chunk_size=chunk)(h_lam_flat_32).detach()  # (W*2*D, N_p)
    J_blocks = J_raw.view(W, 2 * No * Ni, n_cols)
    J_perp = project_real_block(A0_c64.detach(), J_blocks).reshape(n_rows, n_cols)

    # Complex128 reference for exact finite-difference tests
    A0_128 = forward_A_from_hlam_c128(
        h_lam_flat_64,
        K=K,
        M=M,
        S=S,
        Ni_side=Ni_side,
        No_side=No_side,
        binning=binning,
        n_material=1.72,
        lam_m=lam_m,
        wl_f64=wl_f64,
        H_il_128=H_il_128,
        H_ll_128=H_ll_128,
        H_lo_128=H_lo_128,
        eye_embed_128=eye_embed_128,
    )

    eps_fd = 1e-4  # 1e-4 * lam_m physical thickness step
    jac_null_per_layer = []
    fd_null_per_layer = []
    with torch.no_grad():
        for l in range(K):
            v_l = torch.zeros(n_cols, dtype=torch.float32, device=device)
            v_l[l * M * M : (l + 1) * M * M] = 1.0 / float(M)
            jv = J_raw @ v_l
            jpv = J_perp @ v_l
            jac_null_per_layer.append(float(torch.linalg.vector_norm(jpv).item() / max(torch.linalg.vector_norm(jv).item(), 1e-30)))

            # Direct FD with constant +1e-4 * lam_m thickness shift on layer l
            delta = torch.zeros(n_cols, dtype=torch.float64, device=device)
            delta[l * M * M : (l + 1) * M * M] = eps_fd
            Ap = forward_A_from_hlam_c128(
                h_lam_flat_64 + delta,
                K=K,
                M=M,
                S=S,
                Ni_side=Ni_side,
                No_side=No_side,
                binning=binning,
                n_material=1.72,
                lam_m=lam_m,
                wl_f64=wl_f64,
                H_il_128=H_il_128,
                H_ll_128=H_ll_128,
                H_lo_128=H_lo_128,
                eye_embed_128=eye_embed_128,
            )
            dA = Ap - A0_128
            dA_real = torch.cat([dA.real, dA.imag], dim=-1)  # (W, 2D)
            dA_perp = project_real_block(A0_128, dA_real)
            fd_null_per_layer.append(float(torch.linalg.vector_norm(dA_perp).item() / max(torch.linalg.vector_norm(dA_real).item(), 1e-30)))

        # Same-sign NON-cancelling positive control: strict positive spatial ramp (x+1)/M on layer 0
        xs = (torch.arange(M, dtype=torch.float64, device=device) + 1.0) / float(M)
        ramp = xs[:, None].expand(M, M).reshape(-1)
        ramp_unit_32 = torch.zeros(n_cols, dtype=torch.float32, device=device)
        ramp_unit_32[: M * M] = (ramp / torch.linalg.vector_norm(ramp)).to(torch.float32)
        j_pos = J_raw @ ramp_unit_32
        jp_pos = J_perp @ ramp_unit_32
        jac_pos_rel = float(torch.linalg.vector_norm(jp_pos).item() / max(torch.linalg.vector_norm(j_pos).item(), 1e-30))

        delta_pos = torch.zeros(n_cols, dtype=torch.float64, device=device)
        delta_pos[: M * M] = eps_fd * ramp  # max 1e-4 * lam_m, min (1/M)*1e-4 * lam_m > 0 everywhere
        Ap_pos = forward_A_from_hlam_c128(
            h_lam_flat_64 + delta_pos,
            K=K,
            M=M,
            S=S,
            Ni_side=Ni_side,
            No_side=No_side,
            binning=binning,
            n_material=1.72,
            lam_m=lam_m,
            wl_f64=wl_f64,
            H_il_128=H_il_128,
            H_ll_128=H_ll_128,
            H_lo_128=H_lo_128,
            eye_embed_128=eye_embed_128,
        )
        dA_pos = Ap_pos - A0_128
        dA_pos_real = torch.cat([dA_pos.real, dA_pos.imag], dim=-1)
        dA_pos_perp = project_real_block(A0_128, dA_pos_real)
        fd_pos_rel = float(torch.linalg.vector_norm(dA_pos_perp).item() / max(torch.linalg.vector_norm(dA_pos_real).item(), 1e-30))

    assert max(fd_null_per_layer) < 1e-5, f"FD null-space check failed: {max(fd_null_per_layer)}"
    assert fd_pos_rel > 1e-2 and jac_pos_rel > 1e-2, f"Positive control too small: fd={fd_pos_rel}, jac={jac_pos_rel}"

    s_raw = torch.linalg.svdvals(J_raw.to(torch.float32))
    s_perp = torch.linalg.svdvals(J_perp.to(torch.float32))
    smax_raw = float(s_raw[0].item())

    del J_raw, J_perp, J_blocks
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "N_params": n_cols,
        "D_rows": n_rows,
        "tested": True,
        "raw": summarize_svd_with_cut(s_raw, cut_ref=smax_raw),
        "gain_projected_common_cut": summarize_svd_with_cut(s_perp, cut_ref=smax_raw),
        "gain_projected_self_cut": summarize_svd_with_cut(s_perp, cut_ref=None),
        "null_test_physical_h": {
            "jac_null_max_rel": float(max(jac_null_per_layer)),
            "jac_null_per_layer": jac_null_per_layer,
            "fd_1e4lam_null_max_rel": float(max(fd_null_per_layer)),
            "fd_1e4lam_null_per_layer": fd_null_per_layer,
            "pos_ctrl_ramp_jac_rel": jac_pos_rel,
            "pos_ctrl_ramp_fd_rel": fd_pos_rel,
        },
    }


def run_archived_masks(device: torch.device, min_free_gb: float, gpu: int) -> list[dict]:
    mask_dir = OPEN_DIR / "results_step5" / "archived_masks"
    rows = []
    for fname, label in ARCHIVED_MASKS:
        polite_wait(gpu, min_free_gb)
        t0 = time.time()
        npz = np.load(mask_dir / fname)
        h_eff = [torch.from_numpy(npz["h_eff"][i]) for i in range(int(npz["K"]))]
        K = int(npz["K"])
        M = int(npz["M_layer"])
        W = int(npz["W"])
        B_val = int(npz["B"])
        B = None if B_val < 0 else B_val
        res = analyze_physical_thickness(h_eff, K=K, M=M, W=W, band_width=0.175, device=device)
        res.update({
            "mask_file": fname,
            "label": label,
            "K": K,
            "M_layer": M,
            "W": W,
            "B": B,
            "total_sec": time.time() - t0,
        })
        rows.append(res)
        print(
            f"[JAC-NPZ] {label:24s} | raw={res['raw']['ranks']['1e-3']} "
            f"perp_common={res['gain_projected_common_cut']['ranks']['1e-3']} "
            f"perp_self={res['gain_projected_self_cut']['ranks']['1e-3']} | "
            f"fd_null={res['null_test_physical_h']['fd_1e4lam_null_max_rel']:.2e} "
            f"pos={res['null_test_physical_h']['pos_ctrl_ramp_fd_rel']:.3f}",
            flush=True,
        )
    return rows


def run_trajectories(device: torch.device, min_free_gb: float, gpu: int, out_path: Path, output: dict) -> list[dict]:
    specs = [
        ("zero", "broadband", 0.175, 8),
        ("zero", "narrowband", 0.0227, 8),
        ("random", "broadband", 0.175, 8),
        ("random", "narrowband", 0.0227, 8),
    ]
    trajs = []
    for phase_init, bw_label, bw, W in specs:
        polite_wait(gpu, min_free_gb)
        t0 = time.time()
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)

        K, M_layer = 8, 36
        Ni = No = 25
        Ni_side = No_side = 5
        net = build_network(K=K, M_layer=M_layer, W=W, B=None, band_width=bw, phase_init=phase_init, device=device)
        targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device)

        net.eval()
        h0 = extract_physical_thicknesses_c64(net, quantized=False)
        svd_e0 = analyze_physical_thickness(h0, K=K, M=M_layer, W=W, band_width=bw, device=device)

        train_gen = torch.Generator(device=device).manual_seed(0)
        opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50 * 468)
        alpha = torch.ones(W, device=device)
        wref = W // 2
        net.train()
        for _ep in range(50):
            for _ in range(468):
                inp = torch.polar(
                    torch.rand(64, W, Ni, generator=train_gen, device=device),
                    torch.rand(64, W, Ni, generator=train_gen, device=device) * TWO_PI,
                )
                tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
                opt.zero_grad()
                out_c = net.forward_chunk(inp.reshape(64, W, Ni_side, Ni_side), 0, W).reshape(64, W, No)
                loss_w = oor.compute_mse_loss(out_c, tgt, No)
                ((alpha * loss_w).sum() / float(W)).backward()
                opt.step()
                scheduler.step()
                oor.update_alpha(alpha, loss_w.detach(), wref)

        net.eval()
        A_est, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device)
        eps_ch, _ = oor.compute_transform_errors(targets_A.to(torch.complex128), A_est)
        h50 = extract_physical_thicknesses_c64(net, quantized=False)
        svd_e50 = analyze_physical_thickness(h50, K=K, M=M_layer, W=W, band_width=bw, device=device)

        rec = {
            "phase_init": phase_init,
            "bw_label": bw_label,
            "band_width": bw,
            "W": W,
            "K": K,
            "M_layer": M_layer,
            "eps_c128_mean": float(eps_ch.mean().item()),
            "E0_init": svd_e0,
            "E50_trained": svd_e50,
            "total_sec": time.time() - t0,
        }
        trajs.append(rec)
        output["trajectories_e0_to_e50"] = trajs
        atomic_write_json(out_path, output)
        print(
            f"[JAC-TRAJ] {phase_init:6s} {bw_label:10s} W={W} eps={rec['eps_c128_mean']:.2e} | "
            f"raw_1e3: {svd_e0['raw']['ranks']['1e-3']}->{svd_e50['raw']['ranks']['1e-3']} | "
            f"common_cut_1e3: {svd_e0['gain_projected_common_cut']['ranks']['1e-3']}->{svd_e50['gain_projected_common_cut']['ranks']['1e-3']} | "
            f"self_cut_1e3: {svd_e0['gain_projected_self_cut']['ranks']['1e-3']}->{svd_e50['gain_projected_self_cut']['ranks']['1e-3']} | "
            f"E50_fd_null={svd_e50['null_test_physical_h']['fd_1e4lam_null_max_rel']:.2e} pos={svd_e50['null_test_physical_h']['pos_ctrl_ramp_fd_rel']:.3f}",
            flush=True,
        )
    return trajs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step6_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = RES_STEP6_DIR / "jacobian_null_and_common_cut.json"

    output = {
        "status": "RUNNING",
        "generated_at_utc": timestamp_utc(),
        "parameterization": "physical_thickness_h_eff_over_lambda_m",
        "archived_masks": [],
        "trajectories_e0_to_e50": [],
        "tested_count": 0,
        "skipped_count": 0,
    }
    output["archived_masks"] = run_archived_masks(device, args.min_free_gb, args.gpu)
    output["tested_count"] = len(output["archived_masks"])
    output["skipped_count"] = sum(1 for r in output["archived_masks"] if not r["tested"])
    atomic_write_json(out_path, output)

    trajs = run_trajectories(device, args.min_free_gb, args.gpu, out_path, output)
    output["trajectories_e0_to_e50"] = trajs
    output["tested_count"] = len(output["archived_masks"]) + 2 * len(trajs)
    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_path, output)
    print(f"[JAC-STEP6] PASS (tested={output['tested_count']}, skipped={output['skipped_count']})", flush=True)


if __name__ == "__main__":
    main()
