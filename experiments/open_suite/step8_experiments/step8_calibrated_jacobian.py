#!/usr/bin/env python3
"""Step-8A: True float64 Gain-Calibrated Jacobian P(m_w J_w) + Finite-Difference Verification.

Addresses Step-7 Review Sec. 3 & Step-8 Review Sec. 1:
1. Computes exact physical-thickness forward operator A(h/lam_m) and jacrev in
   float64 / complex128 as the differentiated forward calculation precision (saved physical
   heights and the wavelength vector originate from float32 checkpoints/setup).
2. Evaluates BOTH unscaled P(J_raw) AND the gain-normal component of the calibrated field
   derivative J_{cal,perp} = P(m_w * J_w) in the identical real coordinate space & metric as
   the calibrated objective L_cal = mean_{w,i,o} |T_{w,oi} - m_w(h) A_{w,oi}(h)|^2.
3. Archives per-channel optimal complex gains m_w, |m_w|, arg(m_w), eta_FOV_w, eta_coh_w.
4. Verifies J_{cal,perp} across multiple random directions and the steepest-descent
   direction via central finite differences (delta = 1e-6) against BOTH:
     (a) calibrated objective directional derivative D_v L_cal (Envelope Theorem) using an
         explicit absolute-plus-relative pass criterion across all tested directions, and
     (b) projected calibrated field shift P_perp[m*(h+dv)A(h+dv) - m*(h-dv)A(h-dv)]/(2d).
5. Repeats across 2 seeds (0, 1) and 3 trajectory checkpoints (E=0, E=10, E=50) for
   matched K=8, M=36, W=6, B=None broadband (0.175) vs narrowband (0.0227).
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
STEP6_DIR = OPEN_DIR / "step6_experiments"
for p in (str(HERE), str(STEP6_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step6_jacobian_null_and_common_cut import project_real_block, summarize_svd_with_cut  # noqa: E402
from step8_common import (  # noqa: E402
    RES_STEP8_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    ensure_step8_dir,
    extract_physical_thicknesses_c64,
    make_wavelengths,
    oor,
    polite_wait,
    timestamp_utc,
)


def forward_A_from_hlam_f64(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable strict float64/complex128 forward map wrt h_lam = h_eff / lam_m."""
    W = int(wl_f64.shape[0])
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    fov = No_side * binning
    s_ap = (S - M) // 2
    pad_ap = (s_ap, S - s_ap - M, s_ap, S - s_ap - M)
    s_fov = (S - fov) // 2

    h_lam = h_lam_flat.view(K, M, M)
    scale_lam = (n_material - 1.0) * TWO_PI * lam_m / wl_f64[:, None, None]

    x = eye_embed_128.expand(Ni, W, S, S)
    for i in range(K):
        H_prop = H_il_128 if i == 0 else H_ll_128
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_prop[None])
        phase = scale_lam * h_lam[i][None]
        mod = torch.complex(torch.cos(phase), torch.sin(phase))
        x_ap = x[:, :, s_ap : s_ap + M, s_ap : s_ap + M] * mod[None]
        x = F.pad(x_ap, pad_ap)

    x = torch.fft.ifft2(torch.fft.fft2(x) * H_lo_128[None])
    crop = x[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov]
    out = crop.view(Ni, W, No_side, binning, No_side, binning).mean(dim=(-3, -1))
    A_c128 = out.reshape(Ni, W, No).permute(1, 2, 0).reshape(W, No * Ni)
    vec = torch.cat([A_c128.real, A_c128.imag], dim=-1).reshape(-1)
    return vec, A_c128


def multiply_real_jac_by_complex_gain(
    J_real: torch.Tensor,
    m_c128: torch.Tensor,
    W: int,
    D_c: int,
) -> torch.Tensor:
    """Apply per-channel complex gain m_w = a_w + j b_w to J_real (W*2*D_c, N).

    Layout per channel w is [Re(dA_w), Im(dA_w)] each of length D_c = No * Ni.
    Multiplying complex dA_w by m_w gives:
      Re(m_w dA_w) = a_w * J_re - b_w * J_im
      Im(m_w dA_w) = b_w * J_re + a_w * J_im
    """
    n_cols = J_real.shape[1]
    Jv = J_real.view(W, 2, D_c, n_cols)
    J_re = Jv[:, 0]
    J_im = Jv[:, 1]
    a = m_c128.real[:, None, None]
    b = m_c128.imag[:, None, None]
    out_re = a * J_re - b * J_im
    out_im = b * J_re + a * J_im
    return torch.stack([out_re, out_im], dim=1).reshape(W * 2 * D_c, n_cols)


def compute_spectrum_and_projection(
    J_proj: torch.Tensor,
    r_real: torch.Tensor,
    T_ref_c128: torch.Tensor,
    W: int,
    D_c: int,
    common_cut_smax: float | None = None,
) -> tuple[dict, torch.Tensor]:
    """Full float64 SVD of projected Jacobian (7500 x 10368) and normalized residual projection."""
    n_rows = int(J_proj.shape[0])
    n_cols = int(J_proj.shape[1])
    U, S, Vh = torch.linalg.svd(J_proj, full_matrices=False)
    # Free Vh immediately
    del Vh
    gc.collect()

    smax = float(S[0].item())
    d_nontriv = n_rows - 2 * W  # 7488 outside exact per-channel gain nullspace
    # Smallest nontrivial mode at index d_nontriv - 1 (7487)
    sigma_min_nontriv = float(S[d_nontriv - 1].item())
    cond_nontriv = float(smax / max(sigma_min_nontriv, 1e-30))

    r_norm = float(torch.linalg.vector_norm(r_real).item())
    r_hat = r_real / max(r_norm, 1e-30)

    # Check residual orthogonality to gain tangent space
    r_orth = project_real_block(T_ref_c128, r_real.view(W, 2 * D_c)).reshape(-1)
    orth_frac = float((torch.linalg.vector_norm(r_orth) / max(r_norm, 1e-30)).item())

    coeffs = U.T @ r_hat
    e_modes = coeffs ** 2
    e_gain_2W = float(e_modes[d_nontriv:].sum().item())

    # Active non-gain modes S_nontriv (len = n_rows - 2W = 7488)
    S_nt = S[:d_nontriv]
    e_nt = e_modes[:d_nontriv]
    rel_self = S_nt / max(smax, 1e-30)

    buckets_self = {}
    for label, lo, hi in [
        ("ge_1e1", 1e-1, float("inf")),
        ("lt_1e1", 0.0, 1e-1),
        ("lt_1e2", 0.0, 1e-2),
        ("lt_1e3", 0.0, 1e-3),
        ("lt_1e4", 0.0, 1e-4),
    ]:
        mask = (rel_self >= lo) & (rel_self < hi)
        cnt = int(mask.sum().item())
        ef = float(e_nt[mask].sum().item())
        iso = float(cnt / float(d_nontriv))
        buckets_self[label] = {
            "count": cnt,
            "energy_frac": ef,
            "isotropic_ref": iso,
            "ratio_to_isotropic": float(ef / iso) if iso > 0 else 0.0,
        }

    # Exact weighted Rayleigh quotient
    jt_r = J_proj.T @ r_hat
    rayleigh_over_smax = float(torch.linalg.vector_norm(jt_r).item() / max(smax, 1e-30))
    half = d_nontriv // 2

    res = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "d_nontriv": d_nontriv,
        "sigma_max": smax,
        "sigma_7488": sigma_min_nontriv,
        "cond_nontriv": cond_nontriv,
        "sigma_tail_leak_2W_max": float(S[d_nontriv:].max().item()),
        "r_hat_orth_to_gain_norm_frac": orth_frac,
        "gain_2W_leak_energy": e_gain_2W,
        "rayleigh_norm_grad_over_smax": rayleigh_over_smax,
        "e_top_half_modes": float(e_nt[:half].sum().item()),
        "e_bottom_half_modes": float(e_nt[half:].sum().item()),
        "ranks_self_cut": {
            "1e-1": int((rel_self >= 1e-1).sum().item()),
            "1e-2": int((rel_self >= 1e-2).sum().item()),
            "1e-3": int((rel_self >= 1e-3).sum().item()),
            "1e-4": int((rel_self >= 1e-4).sum().item()),
        },
        "buckets_self_cut": buckets_self,
        "sv_summary": summarize_svd_with_cut(S_nt, cut_ref=smax),
    }
    if common_cut_smax is not None:
        rel_comm = S_nt / max(common_cut_smax, 1e-30)
        res["common_bb_cut_ref"] = float(common_cut_smax)
        res["ranks_common_bb_cut"] = {
            "1e-1": int((rel_comm >= 1e-1).sum().item()),
            "1e-2": int((rel_comm >= 1e-2).sum().item()),
            "1e-3": int((rel_comm >= 1e-3).sum().item()),
            "1e-4": int((rel_comm >= 1e-4).sum().item()),
        }
    return res, jt_r


@torch.no_grad()
def analyze_snapshot(
    *,
    net: oor.OpenBoundaryDiffractiveNetwork,
    targets_A: torch.Tensor,
    epoch: int,
    seed: int,
    bw_label: str,
    bw: float,
    device: torch.device,
    common_bb_ref: dict | None = None,
) -> dict:
    """Compute float64 J_raw, P(J_raw), true calibrated P(m_w J_w), SVDs, projections, and FD checks."""
    K, M, W = net.K, net.M_layer, int(net.wavelengths.shape[0])
    Ni_side = No_side = 5
    Ni = No = 25
    D_c = No * Ni  # 625
    binning = 4
    S = 2 * M
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap

    net.eval()
    A_est128, eta_fov_ch = oor.probe_matrix_c128(net, W, Ni, No, 16, device)
    T128 = targets_A.to(torch.complex128)
    eps_ch, rel_ch = oor.compute_transform_errors(T128, A_est128)
    eta_coh_ch = (A_est128.abs() ** 2).sum(dim=(-2, -1)).cpu().to(torch.float64) / float(Ni)

    t_flat = T128.reshape(W, D_c)
    a_flat = A_est128.reshape(W, D_c)
    m_opt = (t_flat * a_flat.conj()).sum(dim=-1) / (a_flat.abs() ** 2).sum(dim=-1).clamp(min=1e-30)

    # Build strict float64/complex128 forward setup
    wl_f64 = make_wavelengths(W, band_width=bw, lambda_m=lam_m, device=device).to(torch.float64)
    H_il_128 = oor.build_transfer_c128("rs_exact", wl_f64, dil, dx, M, S)
    H_ll_128 = oor.build_transfer_c128("rs_exact", wl_f64, dll, dx, M, S)
    H_lo_128 = oor.build_transfer_c128("rs_exact", wl_f64, dlo, dx, M, S)

    eye = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, Ni_side, No_side)
    fov = No_side * binning
    s_fov = (S - fov) // 2
    ups = eye.repeat_interleave(binning, dim=-2).repeat_interleave(binning, dim=-1)
    eye_embed_128 = torch.zeros(Ni, 1, S, S, dtype=torch.complex128, device=device)
    eye_embed_128[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov] = ups

    # Match high_forward_c128's exact layer.get_thickness().to(torch.float64) thickness convention
    h_eff = [layer.get_thickness().detach().to(dtype=torch.float64, device=device) for layer in net.layers]
    h_lam_flat = torch.cat([(t / lam_m).reshape(-1) for t in h_eff])

    def fn_vec_f64(hv: torch.Tensor) -> torch.Tensor:
        vec, _ = forward_A_from_hlam_f64(
            hv,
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
        return vec

    vec0, A0_c128 = forward_A_from_hlam_f64(
        h_lam_flat,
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
    fwd_parity = float(torch.linalg.vector_norm(A0_c128 - a_flat) / torch.linalg.vector_norm(a_flat).clamp(min=1e-30))
    assert fwd_parity < 1e-13, f"Forward float64 parity mismatch: {fwd_parity}"

    # Calibrated residual r_w = T_w - m_w A_w
    r_c = t_flat - m_opt[:, None] * a_flat
    r_real = torch.cat([r_c.real, r_c.imag], dim=-1).reshape(-1).to(torch.float64)

    # Exact float64 Jacobian via jacrev (chunk_size=16 keeps VRAM comfortably under ~4 GB)
    n_rows = 2 * W * D_c
    n_cols = K * M * M
    with torch.enable_grad():
        J_raw = torch.func.jacrev(fn_vec_f64, chunk_size=16)(h_lam_flat).detach().to(torch.float64)

    # 1. Raw Jacobian (unscaled) & P(J_raw)
    s_raw_f64 = torch.linalg.svdvals(J_raw)
    smax_raw_f64 = float(s_raw_f64[0].item())
    J_raw_perp = project_real_block(A0_c128, J_raw.view(W, 2 * D_c, n_cols)).reshape(n_rows, n_cols)

    # 2. True gain-calibrated tangent Jacobian J_{cal,perp} = P(m_w * J_w)
    J_cal_unproj = multiply_real_jac_by_complex_gain(J_raw, m_opt, W, D_c)
    del J_raw
    gc.collect()
    torch.cuda.empty_cache()

    T_hat0 = m_opt[:, None] * A0_c128
    J_cal_perp = project_real_block(T_hat0, J_cal_unproj.view(W, 2 * D_c, n_cols)).reshape(n_rows, n_cols)
    del J_cal_unproj
    gc.collect()

    # Run SVD + residual projection on both P(J_raw) and P(m J_raw)
    cut_raw_bb = None if common_bb_ref is None else common_bb_ref["raw_proj"]["sigma_max"]
    cut_cal_bb = None if common_bb_ref is None else common_bb_ref["cal_proj"]["sigma_max"]

    raw_proj_stats, _ = compute_spectrum_and_projection(J_raw_perp, r_real, A0_c128, W, D_c, common_cut_smax=cut_raw_bb)
    del J_raw_perp
    gc.collect()
    torch.cuda.empty_cache()

    cal_proj_stats, grad_dir_raw = compute_spectrum_and_projection(J_cal_perp, r_real, T_hat0, W, D_c, common_cut_smax=cut_cal_bb)

    # 3. Finite-difference directional-derivative verification of P(m_w J_w)
    # Test 3 random unit directions + normalized steepest-descent direction J_cal_perp^T r_real
    rng_fd = torch.Generator(device="cpu").manual_seed(9000 + seed * 100 + epoch)
    dirs = []
    for k in range(3):
        v = torch.randn(n_cols, generator=rng_fd, dtype=torch.float64).to(device)
        v = v / torch.linalg.vector_norm(v).clamp(min=1e-30)
        dirs.append((f"rand_{k}", v))
    gn = float(torch.linalg.vector_norm(grad_dir_raw).item())
    if gn > 1e-30:
        dirs.append(("grad", grad_dir_raw / gn))

    def eval_opt_field_and_loss(hv_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        _, A_p = forward_A_from_hlam_f64(
            hv_p,
            K=K, M=M, S=S, Ni_side=Ni_side, No_side=No_side, binning=binning,
            n_material=1.72, lam_m=lam_m, wl_f64=wl_f64,
            H_il_128=H_il_128, H_ll_128=H_ll_128, H_lo_128=H_lo_128,
            eye_embed_128=eye_embed_128,
        )
        m_p = (t_flat * A_p.conj()).sum(dim=-1) / (A_p.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
        T_hat_p = m_p[:, None] * A_p
        loss_p = float((((t_flat - T_hat_p).abs() ** 2).sum() / float(W * D_c)).item())
        t_real_p = torch.cat([T_hat_p.real, T_hat_p.imag], dim=-1).reshape(-1).to(torch.float64)
        return t_real_p, A_p, loss_p

    delta_fd = 1e-6
    fd_checks = []
    max_tan_rel_err = 0.0
    max_obj_rel_err = 0.0
    max_obj_abs_err = 0.0
    for dlabel, v in dirs:
        tp, _, lp = eval_opt_field_and_loss(h_lam_flat + delta_fd * v)
        tm, _, lm = eval_opt_field_and_loss(h_lam_flat - delta_fd * v)
        # Projected FD field shift removes parallel (D_v m*) A_0 term
        fd_tan = project_real_block(T_hat0, ((tp - tm) / (2.0 * delta_fd)).view(W, 2 * D_c)).reshape(-1)
        ana_tan = J_cal_perp @ v
        tan_norm = float(torch.linalg.vector_norm(ana_tan).item())
        tan_diff = float(torch.linalg.vector_norm(fd_tan - ana_tan).item())
        tan_rel = tan_diff / max(tan_norm, 1e-30)

        fd_dL = (lp - lm) / (2.0 * delta_fd)
        ana_dL = float((-2.0 / float(W * D_c)) * torch.dot(r_real, ana_tan).item())
        obj_abs = abs(fd_dL - ana_dL)
        obj_rel = obj_abs / max(abs(ana_dL), 1e-12)
        max_tan_rel_err = max(max_tan_rel_err, tan_rel)
        max_obj_abs_err = max(max_obj_abs_err, obj_abs)
        if abs(ana_dL) > 1e-10:
            max_obj_rel_err = max(max_obj_rel_err, obj_rel)

        fd_checks.append({
            "direction": dlabel,
            "ana_tangent_norm": tan_norm,
            "fd_tangent_rel_err": tan_rel,
            "ana_dL_dv": ana_dL,
            "fd_dL_dv": fd_dL,
            "fd_dL_abs_err": obj_abs,
            "fd_dL_rel_err": obj_rel,
        })

    del J_cal_perp
    gc.collect()
    torch.cuda.empty_cache()

    assert max_tan_rel_err < 1e-5, f"FD tangent check failed: {max_tan_rel_err}"
    assert all(
        (d["fd_dL_abs_err"] <= 1e-10) or (d["fd_dL_rel_err"] <= 1e-4) for d in fd_checks
    ), f"FD objective abs+rel check failed: {fd_checks}"

    m_abs = m_opt.abs().cpu().to(torch.float64)
    m_ang = torch.angle(m_opt).cpu().to(torch.float64)

    return {
        "seed": int(seed),
        "bw_label": bw_label,
        "band_width": float(bw),
        "epoch": int(epoch),
        "K": K,
        "M_layer": M,
        "W": W,
        "D_rows": n_rows,
        "N_params": n_cols,
        "precision": "float64_complex128",
        "forward_parity_rel_err": fwd_parity,
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(x) for x in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "eta_fov_mean": float(eta_fov_ch.mean().item()),
        "eta_fov_per_ch": [float(x) for x in eta_fov_ch.tolist()],
        "eta_coh_mean": float(eta_coh_ch.mean().item()),
        "eta_coh_per_ch": [float(x) for x in eta_coh_ch.tolist()],
        "gain_m_abs_per_ch": [float(x) for x in m_abs.tolist()],
        "gain_m_abs_mean": float(m_abs.mean().item()),
        "gain_m_abs_median": float(m_abs.median().item()),
        "gain_m_abs_min": float(m_abs.min().item()),
        "gain_m_abs_max": float(m_abs.max().item()),
        "gain_m_angle_rad_per_ch": [float(x) for x in m_ang.tolist()],
        "sigma_max_raw_unproj": smax_raw_f64,
        "raw_proj": raw_proj_stats,
        "cal_proj": cal_proj_stats,
        "fd_verification": {
            "delta_h_lam": delta_fd,
            "max_tangent_rel_err": max_tan_rel_err,
            "max_objective_rel_err": max_obj_rel_err,
            "max_objective_abs_err": max_obj_abs_err,
            "directions": fd_checks,
        },
    }


def run_trajectory(seed: int, bw_label: str, bw: float, device: torch.device, min_free_gb: float, gpu: int, bb_refs: dict | None = None) -> list[dict]:
    polite_wait(gpu, min_free_gb)
    K, M, W = 8, 36, 6
    Ni = No = 25
    Ni_side = No_side = 5

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net = build_network(K=K, M_layer=M, W=W, B=None, band_width=bw, phase_init="zero", device=device)
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(device)
    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50 * 468)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    snapshots = []
    # E=0 snapshot
    print(f"[S8A] s{seed} {bw_label} E=0 ...", flush=True)
    snap0 = analyze_snapshot(
        net=net, targets_A=targets_A, epoch=0, seed=seed, bw_label=bw_label, bw=bw,
        device=device, common_bb_ref=None if bb_refs is None else bb_refs.get(0),
    )
    snapshots.append(snap0)

    for ep in range(1, 51):
        net.train()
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

        if ep in (10, 50):
            print(f"[S8A] s{seed} {bw_label} E={ep} ...", flush=True)
            snap = analyze_snapshot(
                net=net, targets_A=targets_A, epoch=ep, seed=seed, bw_label=bw_label, bw=bw,
                device=device, common_bb_ref=None if bb_refs is None else bb_refs.get(ep),
            )
            snapshots.append(snap)
            print(
                f"[S8A] s{seed} {bw_label} E={ep}: mse={snap['eps_c128_mean']:.3e} | "
                f"|m|={snap['gain_m_abs_mean']:.1f} | cal_smax={snap['cal_proj']['sigma_max']:.4f} | "
                f"cond={snap['cal_proj']['cond_nontriv']:.1f} | fd_tan={snap['fd_verification']['max_tangent_rel_err']:.2e}",
                flush=True,
            )

    net.eval()
    return snapshots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["s0", "s1", "all"], default="all")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step8_dir()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    seeds = [0] if args.slice == "s0" else ([1] if args.slice == "s1" else [0, 1])
    suffix = "" if args.slice == "all" else f"_{args.slice}"
    out_path = RES_STEP8_DIR / f"calibrated_jacobian_narrowband{suffix}.json"

    t0 = time.time()
    records = []
    for seed in seeds:
        bb_snaps = run_trajectory(seed, "broadband", 0.175, device, args.min_free_gb, args.gpu, bb_refs=None)
        bb_map = {s["epoch"]: s for s in bb_snaps}
        nb_snaps = run_trajectory(seed, "narrowband", 0.0227, device, args.min_free_gb, args.gpu, bb_refs=bb_map)
        records.extend(bb_snaps)
        records.extend(nb_snaps)

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "parameterization": "physical_h_over_lambda_m_float64_jacrev_true_calibrated_P_mJ",
        "n_trained_runs": 2 * len(seeds),
        "n_snapshots": len(records),
        "total_sec": time.time() - t0,
        "snapshots": records,
    }
    atomic_write_json(out_path, out)
    print(f"[S8A] PASS -> {out_path.name} ({out['total_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
