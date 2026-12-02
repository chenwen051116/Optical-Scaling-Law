#!/usr/bin/env python3
"""Priority 6: Frozen-gain vs refitted-gain perturbations (6A) & matched-trajectory gain-projected Jacobians (6B)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))

import open_optical_runner as oor  # noqa: E402
from step5_common import (  # noqa: E402
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    polite_wait,
    timestamp_utc,
)

# Validated W=10 QAT log-linear fit from Phase 2/4
A_B_W10 = 0.19731601998495896
ALPHA_B_W10 = 1.8288989049662285


def mse_to_beff(mse: float) -> float:
    return (A_B_W10 - math.log10(max(mse, 1e-30))) / (ALPHA_B_W10 * math.log10(2.0))


def fit_loglog_slope(xs: list[float], ys: list[float]) -> dict:
    lx = np.log10(np.asarray(xs, dtype=np.float64))
    ly = np.log10(np.asarray(ys, dtype=np.float64))
    b, a = np.polyfit(lx, ly, 1)
    pred = a + b * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    return {"slope": float(b), "r2": 1.0 - ss_res / max(ss_tot, 1e-30)}


def eval_frozen_and_refit(A_true: torch.Tensor, A_est: torch.Tensor, m0: torch.Tensor) -> tuple[float, float]:
    """Return (eps_refitted_mean, eps_frozen_gain_mean)."""
    W = int(A_true.shape[0])
    a_t = A_true.reshape(W, -1)
    a_e = A_est.reshape(W, -1)
    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    m_opt = num / den
    eps_refit = float((((a_t - m_opt[:, None] * a_e).abs() ** 2).sum(dim=-1).real / a_t.shape[-1]).mean().item())
    eps_frozen = float((((a_t - m0[:, None] * a_e).abs() ** 2).sum(dim=-1).real / a_t.shape[-1]).mean().item())
    return eps_refit, eps_frozen


def run_part_6a(device: torch.device, min_free_gb: float) -> dict:
    """Evaluate existing m1_M48_W10_Bnone_s0 checkpoint under frozen nominal vs refitted channel gains."""
    polite_wait(0, min_free_gb)
    t0 = time.time()
    run_dir = OPEN_DIR / "results" / "m1_M48_W10_Bnone_s0"
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    K, M_layer, W = 8, 48, 10
    Ni = No = 25
    net = build_network(K=K, M_layer=M_layer, W=W, B=None, device=device, phase_init="zero")
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device=device, dtype=torch.complex128)
    A0, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device)
    a_t = targets_A.reshape(W, -1)
    a_0 = A0.reshape(W, -1)
    m0 = (a_t * a_0.conj()).sum(dim=-1) / (a_0.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    base_refit, base_frozen = eval_frozen_and_refit(targets_A, A0, m0)

    n_mc = 20
    out = {"baseline_refit": base_refit, "baseline_frozen": base_frozen, "n_mc": n_mc}

    # 1. delta_n
    dn_rows = []
    for dn in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
        Ap, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device, delta_n=dn)
        er, ef = eval_frozen_and_refit(targets_A, Ap, m0)
        dn_rows.append({"level": dn, "eps_refit": er, "eps_frozen": ef, "B_eff_refit": mse_to_beff(er), "B_eff_frozen": mse_to_beff(ef), "ratio_frozen_over_refit": ef / max(er, 1e-30)})
    out["delta_n"] = dn_rows

    # 2. roughness_nm
    rng_r = torch.Generator(device=device).manual_seed(3000)
    r_rows = []
    for sig_nm in [0.2, 0.5, 1.0, 2.0, 5.0]:
        er_d, ef_d = [], []
        for _ in range(n_mc):
            ch = []
            for layer in net.layers:
                hl = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                noise = torch.randn(hl.shape, generator=rng_r, dtype=torch.float64, device=device) * (sig_nm * 1e-9)
                ch.append(torch.clamp(hl + noise, 0.0, layer.h_max) + layer.h_base)
            Ap, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device, custom_thicknesses=ch)
            er, ef = eval_frozen_and_refit(targets_A, Ap, m0)
            er_d.append(er)
            ef_d.append(ef)
        erm, efm = float(np.mean(er_d)), float(np.mean(ef_d))
        r_rows.append({"level": sig_nm, "eps_refit": erm, "eps_frozen": efm, "B_eff_refit": mse_to_beff(erm), "B_eff_frozen": mse_to_beff(efm), "ratio_frozen_over_refit": efm / max(erm, 1e-30)})
    out["roughness_nm"] = r_rows

    # 3. axial_sigma_lam
    rng_z = torch.Generator(device="cpu").manual_seed(4000)
    z_rows = []
    for sz in [0.005, 0.01, 0.02, 0.05, 0.1]:
        er_d, ef_d = [], []
        for _ in range(n_mc):
            dz_l = [float(torch.randn(1, generator=rng_z).item() * sz * 5.5e-7) for _ in range(K + 1)]
            Ap, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device, layer_dz_list=dz_l)
            er, ef = eval_frozen_and_refit(targets_A, Ap, m0)
            er_d.append(er)
            ef_d.append(ef)
        erm, efm = float(np.mean(er_d)), float(np.mean(ef_d))
        z_rows.append({"level": sz, "eps_refit": erm, "eps_frozen": efm, "B_eff_refit": mse_to_beff(erm), "B_eff_frozen": mse_to_beff(efm), "ratio_frozen_over_refit": efm / max(erm, 1e-30)})
    out["axial_sigma_lam"] = z_rows

    # 4. lateral_sigma_dx
    rng_xy = torch.Generator(device="cpu").manual_seed(4100)
    xy_rows = []
    for sxy in [0.002, 0.005, 0.01, 0.02, 0.05]:
        er_d, ef_d = [], []
        for _ in range(n_mc):
            dxy_l = [(float(torch.randn(1, generator=rng_xy).item() * sxy), float(torch.randn(1, generator=rng_xy).item() * sxy)) for _ in range(K)]
            Ap, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device, layer_dxy_list=dxy_l)
            er, ef = eval_frozen_and_refit(targets_A, Ap, m0)
            er_d.append(er)
            ef_d.append(ef)
        erm, efm = float(np.mean(er_d)), float(np.mean(ef_d))
        xy_rows.append({"level": sxy, "eps_refit": erm, "eps_frozen": efm, "B_eff_refit": mse_to_beff(erm), "B_eff_frozen": mse_to_beff(efm), "ratio_frozen_over_refit": efm / max(erm, 1e-30)})
    out["lateral_sigma_dx"] = xy_rows

    out["slopes"] = {
        "delta_n_refit": fit_loglog_slope([r["level"] for r in dn_rows], [r["eps_refit"] for r in dn_rows]),
        "delta_n_frozen": fit_loglog_slope([r["level"] for r in dn_rows], [r["eps_frozen"] for r in dn_rows]),
        "roughness_refit": fit_loglog_slope([r["level"] for r in r_rows], [r["eps_refit"] for r in r_rows]),
        "roughness_frozen": fit_loglog_slope([r["level"] for r in r_rows], [r["eps_frozen"] for r in r_rows]),
        "axial_refit": fit_loglog_slope([r["level"] for r in z_rows], [r["eps_refit"] for r in z_rows]),
        "axial_frozen": fit_loglog_slope([r["level"] for r in z_rows], [r["eps_frozen"] for r in z_rows]),
        "lateral_refit": fit_loglog_slope([r["level"] for r in xy_rows[:4]], [r["eps_refit"] for r in xy_rows[:4]]),
        "lateral_frozen": fit_loglog_slope([r["level"] for r in xy_rows[:4]], [r["eps_frozen"] for r in xy_rows[:4]]),
    }
    out["total_sec"] = time.time() - t0
    return out


def summarize_svd(svals: torch.Tensor) -> dict:
    svals64 = svals.cpu().to(torch.float64)
    smax = float(svals64[0].item())
    smin = float(svals64[-1].item())
    snorm = svals64 / max(smax, 1e-30)
    e2 = svals64 ** 2
    eff_pr = float((e2.sum().item() ** 2) / max(float((e2 ** 2).sum().item()), 1e-30))
    return {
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


def compute_raw_and_projected_svd(net: oor.OpenBoundaryDiffractiveNetwork) -> dict:
    """Compute both raw block-normalized J and gain-projected J_perp + verify K-1 cancelling offset nullspace."""
    device = net.wavelengths.device
    K, M, W = net.K, net.M_layer, int(net.wavelengths.shape[0])
    Ni_side, No_side = net.Ni_side, net.No_side
    Ni, No = Ni_side * Ni_side, No_side * No_side
    eye_in = torch.eye(Ni, dtype=torch.complex64, device=device).reshape(Ni, 1, Ni_side, Ni_side)
    params_flat = torch.cat([layer.hv.detach().reshape(-1) for layer in net.layers]).requires_grad_(True)
    h_base = 0.25 * 5.5e-7
    h_max = 1.25 * 5.5e-7
    layer_sz = M * M
    s_ap = net._ap_start

    def single_wl_vec(p_flat: torch.Tensor, w_idx: int) -> torch.Tensor:
        wl_w = net.wavelengths[w_idx : w_idx + 1]
        x = net.embed_input(eye_in)
        offset = 0
        for i in range(K):
            H_p = net.H_il[w_idx : w_idx + 1] if i == 0 else net.H[w_idx : w_idx + 1]
            x = torch.fft.ifft2(torch.fft.fft2(x) * H_p[None])
            hv_i = p_flat[offset : offset + layer_sz].reshape(M, M)
            offset += layer_sz
            h = h_base + 0.5 * h_max * (torch.sin(hv_i) + 1.0)
            phase = (1.72 - 1.0) * TWO_PI * h[None] / wl_w[:, None, None]
            mod = torch.polar(torch.ones_like(phase), phase)
            cropped = x[..., s_ap : s_ap + M, s_ap : s_ap + M] * mod[None]
            x_next = torch.zeros_like(x)
            x_next[..., s_ap : s_ap + M, s_ap : s_ap + M] = cropped
            x = x_next
        x = torch.fft.ifft2(torch.fft.fft2(x) * net.H_lo[w_idx : w_idx + 1][None])
        out = net.extract_output(x).reshape(Ni, No).T
        return torch.cat([out.real.reshape(-1), out.imag.reshape(-1)], dim=0)

    J_raw_blocks, J_perp_blocks = [], []
    # Also compute exact physical-thickness Jacobian test for K-1=7 cancelling uniform layer offsets
    J_phys_norm_sq = 0.0
    cancel_null_sq = [0.0] * (K - 1)

    with torch.no_grad():
        hv_blocks = [layer.hv.detach().reshape(-1) for layer in net.layers]
        # Uniform height sensitivity inverse factor 1/cos(hv) clipped safely away from pi/2
        cos_list = [torch.cos(hv) for hv in hv_blocks]

    for w_idx in range(W):
        with torch.no_grad():
            f0 = single_wl_vec(params_flat, w_idx)  # (2*No*Ni,)
            half = f0.shape[0] // 2
            re_f, im_f = f0[:half], f0[half:]
            g1 = torch.cat([re_f, im_f], dim=0)
            g2 = torch.cat([-im_f, re_f], dim=0)
            u1 = g1 / g1.norm().clamp(min=1e-12)
            u2 = g2 / g2.norm().clamp(min=1e-12)
        jw = torch.func.jacrev(lambda pf: single_wl_vec(pf, w_idx))(params_flat).detach()
        norm_w = jw.norm().clamp(min=1e-12)
        jw_raw = jw / norm_w
        proj1 = u1[:, None] * (u1 @ jw)[None, :]
        proj2 = u2[:, None] * (u2 @ jw)[None, :]
        jw_perp = (jw - proj1 - proj2) / norm_w
        J_raw_blocks.append(jw_raw)
        J_perp_blocks.append(jw_perp)

        # Verify cancelling uniform physical height offset directions u_k (+1 on layer 0, -1 on layer k)
        J_phys_norm_sq += float((jw ** 2).sum().item())
        for k in range(1, K):
            v = torch.zeros_like(params_flat)
            # In hv coords, dA/dh = (dA/dhv) / ((h_max/2)*cos(hv)) -> wait: for uniform dh_phys = delta on layer i,
            # dh_v = dh_phys / ((h_max/2)*cos(hv)). Only avoid cos~0.
            c0 = cos_list[0]
            ck = cos_list[k]
            if float(c0.abs().min().item()) > 1e-3 and float(ck.abs().min().item()) > 1e-3:
                v[0:layer_sz] = 1.0 / c0
                v[k * layer_sz : (k + 1) * layer_sz] = -1.0 / ck
                v = v / v.norm().clamp(min=1e-12)
                cancel_null_sq[k - 1] += float(((jw @ v) ** 2).sum().item())

    J_raw = torch.cat(J_raw_blocks, dim=0)
    J_perp = torch.cat(J_perp_blocks, dim=0)
    s_raw = torch.linalg.svdvals(J_raw)
    s_perp = torch.linalg.svdvals(J_perp)
    null_ratios = [math.sqrt(nsq / max(J_phys_norm_sq, 1e-30)) for nsq in cancel_null_sq]

    return {
        "N_params": K * M * M,
        "D_rows": 2 * No * Ni * W,
        "raw": summarize_svd(s_raw),
        "gain_projected": summarize_svd(s_perp),
        "max_cancelling_offset_rel_norm": float(max(null_ratios)) if null_ratios else 0.0,
    }


def run_part_6b(device: torch.device, min_free_gb: float, out_json: Path, output: dict) -> list[dict]:
    """Matched E=0 -> E=50 Jacobian trajectories for zero and random initializations."""
    specs = []
    for bw_label, bw in (("broadband", 0.175), ("narrowband", 0.0227)):
        for W in (6, 8, 12):
            specs.append(("zero", bw_label, bw, W))
    for bw_label, bw in (("broadband", 0.175), ("narrowband", 0.0227)):
        for W in (6, 8):
            specs.append(("random", bw_label, bw, W))

    results = []
    for phase_init, bw_label, bw, W in specs:
        polite_wait(0, min_free_gb)
        t0 = time.time()
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)

        K, M_layer = 8, 36
        Ni = No = 25
        Ni_side = No_side = 5
        net = build_network(K=K, M_layer=M_layer, W=W, B=None, band_width=bw, phase_init=phase_init, device=device)
        targets_A_dev = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device)

        net.eval()
        init_svd = compute_raw_and_projected_svd(net)

        # Train E=50 on THIS EXACT INITIALIZED NETWORK
        train_gen = torch.Generator(device=device).manual_seed(0)
        opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
        total_steps = 50 * 468
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
        alpha = torch.ones(W, device=device)
        wref = W // 2

        net.train()
        for _ep in range(50):
            for _ in range(468):
                inp = torch.polar(
                    torch.rand(64, W, Ni, generator=train_gen, device=device),
                    torch.rand(64, W, Ni, generator=train_gen, device=device) * TWO_PI,
                )
                tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
                opt.zero_grad()
                out_c = net.forward_chunk(inp.reshape(64, W, Ni_side, Ni_side), 0, W).reshape(64, W, No)
                loss_w = oor.compute_mse_loss(out_c, tgt, No)
                ((alpha * loss_w).sum() / float(W)).backward()
                opt.step()
                scheduler.step()
                oor.update_alpha(alpha, loss_w.detach(), wref)

        net.eval()
        A_est, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device)
        eps_ch, _ = oor.compute_transform_errors(targets_A_dev.to(torch.complex128), A_est)
        final_svd = compute_raw_and_projected_svd(net)

        rec = {
            "phase_init": phase_init,
            "bw_label": bw_label,
            "band_width": bw,
            "W": W,
            "eps_c128_mean": float(eps_ch.mean().item()),
            "E0_init": init_svd,
            "E50_trained": final_svd,
            "total_sec": time.time() - t0,
        }
        results.append(rec)
        output["part_6b_matched_jacobians"] = results
        atomic_write_json(out_json, output)
        print(
            f"[P6B] {phase_init:6s} {bw_label:10s} W={W:2d} eps={rec['eps_c128_mean']:.2e} | "
            f"raw 1e-3: {init_svd['raw']['ranks']['1e-3']}->{final_svd['raw']['ranks']['1e-3']} | "
            f"perp 1e-3: {init_svd['gain_projected']['ranks']['1e-3']}->{final_svd['gain_projected']['ranks']['1e-3']} | "
            f"null={final_svd['max_cancelling_offset_rel_norm']:.2e}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_json = OPEN_DIR / "results_step5" / "p6_frozen_gain_and_jacobian_v2.json"

    output = {
        "status": "RUNNING",
        "generated_at_utc": timestamp_utc(),
        "part_6a_frozen_vs_refit": None,
        "part_6b_matched_jacobians": [],
    }
    output["part_6a_frozen_vs_refit"] = run_part_6a(device, args.min_free_gb)
    atomic_write_json(out_json, output)
    print(f"[P6A] Done in {output['part_6a_frozen_vs_refit']['total_sec']:.1f}s", flush=True)

    output["part_6b_matched_jacobians"] = run_part_6b(device, args.min_free_gb, out_json, output)
    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print("[P6] PASS", flush=True)


if __name__ == "__main__":
    main()
