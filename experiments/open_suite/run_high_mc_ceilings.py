#!/usr/bin/env python3
"""run_high_mc_ceilings.py

Set 4G control: Reproduces m1_M48_W10_Bnone_s0 (M=48, K=8, W=10, B=None, rs_exact,
ao=0, 2M box, zero init) and evaluates all four physical calibration perturbations
with high-precision Monte Carlo statistics (n=20 independent draws per stochastic level;
deterministic 1 draw for delta_n) including extended small-noise sweeps for lateral
misalignment (sigma_xy in [0.002, 0.5] dx) and axial drift (sigma_z in [0.005, 1.0] lam_m).

No checkpoints are saved to disk. Outputs strictly to results_step4/high_mc_ceilings_M48_W10.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from open_optical_runner import (
    OpenBoundaryDiffractiveNetwork,
    TWO_PI,
    compute_mse_loss,
    compute_transform_errors,
    probe_matrix_c128,
    update_alpha,
)


def summarize_draws(draws: list[float]) -> dict:
    arr = np.asarray(draws, dtype=np.float64)
    return {
        "n_draws": int(len(draws)),
        "eps_mean": float(np.mean(arr)),
        "eps_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "eps_median": float(np.median(arr)),
        "eps_min": float(np.min(arr)),
        "eps_max": float(np.max(arr)),
        "eps_q25": float(np.percentile(arr, 25)),
        "eps_q75": float(np.percentile(arr, 75)),
        "draws": [float(v) for v in draws],
    }


def bootstrap_log_fit(x_vals: list[float], y_vals: list[float], n_boot: int = 4000, seed: int = 42) -> dict:
    lx = np.log10(np.asarray(x_vals, dtype=np.float64))
    ly = np.log10(np.asarray(y_vals, dtype=np.float64))
    b, a = np.polyfit(lx, ly, 1)
    pred = a + b * lx
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    rms_dex = float(np.sqrt(ss_res / len(lx)))
    rng = np.random.default_rng(seed)
    bs_b = []
    n = len(lx)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(lx[idx])) < 2:
            continue
        bb, _ = np.polyfit(lx[idx], ly[idx], 1)
        bs_b.append(float(bb))
    return {
        "n_points": int(n),
        "slope": float(b),
        "slope_ci95": [float(np.percentile(bs_b, 2.5)), float(np.percentile(bs_b, 97.5))],
        "intercept_log10": float(a),
        "r2_log": r2,
        "rms_dex": rms_dex,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=str, default="results_step4/high_mc_ceilings_M48_W10.json")
    ap.add_argument("--n_mc", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    K = 8
    M_layer = 48
    W = 10
    Ni_side = 5
    No_side = 5
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    lambda_m = 5.5e-7
    lambda_min = 0.9125 * lambda_m
    lambda_max = 1.0875 * lambda_m
    dx = 0.5 * lambda_m
    D_ap = M_layer * dx
    dil = 1.5 * D_ap
    dlo = 1.5 * D_ap
    dll = 0.75 * D_ap

    wavelengths = torch.linspace(lambda_min, lambda_max, W, dtype=torch.float32, device=device)
    net = OpenBoundaryDiffractiveNetwork(
        K=K,
        M_layer=M_layer,
        Ni_side=Ni_side,
        No_side=No_side,
        wavelengths=wavelengths,
        dx=dx,
        n_material=1.72,
        kappa=0.0,
        h_base=0.25 * lambda_m,
        h_max=1.25 * lambda_m,
        phase_init="zero",
        B=None,
        dil=dil,
        dlo=dlo,
        dll=dll,
        prop_mode="rs_exact",
        pad_factor=2,
        aperture_outside=0.0,
    ).to(device)

    target_matrices = []
    for w in range(W):
        rng_t = torch.Generator(device="cpu").manual_seed(1_000_000 + w)
        mat_w = torch.polar(torch.rand(No, Ni, generator=rng_t), torch.rand(No, Ni, generator=rng_t) * TWO_PI)
        target_matrices.append(mat_w)
    targets_A = torch.stack(target_matrices, dim=0)
    targets_A_dev = targets_A.to(device)

    batch_size = 64
    iters_per_epoch = 30000 // batch_size  # 468
    epochs = 50
    total_steps = epochs * iters_per_epoch
    train_gen = torch.Generator(device=device).manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2
    chunk_size = 16

    net.train()
    for ep in range(1, epochs + 1):
        for _ in range(iters_per_epoch):
            inp = torch.polar(
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device),
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device) * TWO_PI,
            )
            tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
            opt.zero_grad()
            losses = []
            for s in range(0, W, chunk_size):
                e = min(s + chunk_size, W)
                inp_c = inp[:, s:e].reshape(batch_size, e - s, Ni_side, Ni_side)
                out_c = net.forward_chunk(inp_c, s, e).reshape(batch_size, e - s, No)
                loss = compute_mse_loss(out_c, tgt[:, s:e], No)
                ((alpha[s:e] * loss).sum() / W).backward()
                losses.append(loss.detach())
            opt.step()
            scheduler.step()
            update_alpha(alpha, torch.cat(losses), wref)

    train_sec = time.time() - t0
    net.eval()
    targets_A_c128 = targets_A_dev.to(torch.complex128)
    A_base, eta_base = probe_matrix_c128(net, W, Ni, No, chunk_size, device)
    eps_base, _ = compute_transform_errors(targets_A_c128, A_base)
    base_eps_mean = float(eps_base.mean().item())
    base_eta_mean = float(eta_base.mean().item())
    print(f"[Set 4G baseline] eps={base_eps_mean:.4e} | eta={base_eta_mean:.3e} | train={train_sec:.1f}s", flush=True)

    eval_t0 = time.time()

    # 1. Deterministic refractive index offset delta_n
    dn_recs = []
    for dn in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
        A_dn, _ = probe_matrix_c128(net, W, Ni, No, chunk_size, device, delta_n=dn)
        eps_dn, _ = compute_transform_errors(targets_A_c128, A_dn)
        st = summarize_draws([float(eps_dn.mean().item())])
        st["delta_n"] = dn
        dn_recs.append(st)

    # 2. Height roughness sigma_h (nm), n_mc draws
    rng_n = torch.Generator(device=device).manual_seed(3000)
    rough_recs = []
    for sig_nm in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        draws = []
        for _ in range(args.n_mc):
            custom_h = []
            for layer in net.layers:
                hl = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                noise = torch.randn(hl.shape, generator=rng_n, dtype=torch.float64, device=device) * (sig_nm * 1e-9)
                custom_h.append(torch.clamp(hl + noise, 0.0, layer.h_max) + layer.h_base)
            A_r, _ = probe_matrix_c128(net, W, Ni, No, chunk_size, device, custom_thicknesses=custom_h)
            eps_r, _ = compute_transform_errors(targets_A_c128, A_r)
            draws.append(float(eps_r.mean().item()))
        st = summarize_draws(draws)
        st["sigma_nm"] = sig_nm
        rough_recs.append(st)
        print(f"  roughness {sig_nm:4.1f}nm -> mean={st['eps_mean']:.3e} +- {st['eps_std']:.2e}", flush=True)

    # 3. Axial drift sigma_z (lam_m), n_mc draws across K+1 gaps
    rng_z = torch.Generator(device="cpu").manual_seed(4000)
    axial_recs = []
    for sz in [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
        draws = []
        for _ in range(args.n_mc):
            dz_list = [float(torch.randn(1, generator=rng_z).item() * sz * lambda_m) for _ in range(K + 1)]
            A_dz, _ = probe_matrix_c128(net, W, Ni, No, chunk_size, device, layer_dz_list=dz_list)
            eps_dz, _ = compute_transform_errors(targets_A_c128, A_dz)
            draws.append(float(eps_dz.mean().item()))
        st = summarize_draws(draws)
        st["sigma_z_lam"] = sz
        axial_recs.append(st)
        print(f"  axial {sz:5.3f}lam -> mean={st['eps_mean']:.3e} +- {st['eps_std']:.2e}", flush=True)

    # 4. Lateral layer shift sigma_xy (dx), n_mc draws across K layers
    rng_xy = torch.Generator(device="cpu").manual_seed(4100)
    lateral_recs = []
    for sxy in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:
        draws = []
        for _ in range(args.n_mc):
            dxy_list = [
                (float(torch.randn(1, generator=rng_xy).item() * sxy), float(torch.randn(1, generator=rng_xy).item() * sxy))
                for _ in range(K)
            ]
            A_xy, _ = probe_matrix_c128(net, W, Ni, No, chunk_size, device, layer_dxy_list=dxy_list)
            eps_xy, _ = compute_transform_errors(targets_A_c128, A_xy)
            draws.append(float(eps_xy.mean().item()))
        st = summarize_draws(draws)
        st["sigma_xy_dx"] = sxy
        lateral_recs.append(st)
        print(f"  lateral {sxy:5.3f}dx -> mean={st['eps_mean']:.3e} +- {st['eps_std']:.2e}", flush=True)

    # Power-law fits on small-noise quadratic scaling regime
    fits = {
        "delta_n": bootstrap_log_fit([r["delta_n"] for r in dn_recs], [r["eps_mean"] for r in dn_recs]),
        "roughness_nm": bootstrap_log_fit(
            [r["sigma_nm"] for r in rough_recs if r["sigma_nm"] <= 10.0],
            [r["eps_mean"] for r in rough_recs if r["sigma_nm"] <= 10.0],
        ),
        "axial_sigma_lam": bootstrap_log_fit(
            [r["sigma_z_lam"] for r in axial_recs if r["sigma_z_lam"] <= 0.1],
            [r["eps_mean"] for r in axial_recs if r["sigma_z_lam"] <= 0.1],
        ),
        "lateral_sigma_dx": bootstrap_log_fit(
            [r["sigma_xy_dx"] for r in lateral_recs if r["sigma_xy_dx"] <= 0.02],
            [r["eps_mean"] for r in lateral_recs if r["sigma_xy_dx"] <= 0.02],
        ),
    }

    eval_sec = time.time() - eval_t0
    out = {
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_ref": "m1_M48_W10_Bnone_s0",
        "n_mc_stochastic": args.n_mc,
        "baseline": {
            "K": K,
            "M_layer": M_layer,
            "W": W,
            "B": None,
            "eps_c128_mean": base_eps_mean,
            "eta_mean": base_eta_mean,
        },
        "delta_n": dn_recs,
        "roughness_nm": rough_recs,
        "axial_sigma_lam": axial_recs,
        "lateral_sigma_dx": lateral_recs,
        "small_noise_power_fits": fits,
        "timing": {"train_sec": train_sec, "eval_sec": eval_sec, "total_sec": time.time() - t0},
        "provenance": {
            "hostname": socket.gethostname(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    print(f"Saved Set 4G high-MC ceilings -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
