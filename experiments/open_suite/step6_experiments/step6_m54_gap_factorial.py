#!/usr/bin/env python3
"""Step-6 Experiment 1: M=54 2x2 Optical Gap Factorial (d_il/d_lo vs d_ll) + Plane-by-Plane Transmission.

Separates input/output gap d_il=d_lo in {75.0, 40.5}*lambda_m from layer-to-layer gap
d_ll in {37.5, 30.375}*lambda_m under fixed training conditions (K=8, M=54, W=12, B=None,
complex64 MSE loss with eps=1e-10, 50 epochs, batch_size=64, lr=0.02), and measures
plane-by-plane aperture energy transmission across all K layers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step6_common import (  # noqa: E402
    RES_STEP6_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    ensure_step6_dir,
    oor,
    polite_wait,
    probe_eta_fov_and_coh,
    timestamp_utc,
)

CELLS = {
    "c0_75_375": {"cell_id": "c0_75_375", "dil_lam": 75.0, "dll_lam": 37.5, "dlo_lam": 75.0},
    "c1_75_30375": {"cell_id": "c1_75_30375", "dil_lam": 75.0, "dll_lam": 30.375, "dlo_lam": 75.0},
    "c2_405_375": {"cell_id": "c2_405_375", "dil_lam": 40.5, "dll_lam": 37.5, "dlo_lam": 40.5},
    "c3_405_30375": {"cell_id": "c3_405_30375", "dil_lam": 40.5, "dll_lam": 30.375, "dlo_lam": 40.5},
}


def compute_loss_with_telemetry(
    output: torch.Tensor, target: torch.Tensor, No: int, eps: float = 1e-30
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Step-4/Step-5 complex128 unclamped MSE loss (eps=1e-30) with 1e-10 clamp telemetry."""
    tgt = target.to(torch.complex128)
    out = output.to(torch.complex128)
    tgt_e = (tgt.abs() ** 2).sum(dim=-1, keepdim=True)
    out_e = (out.abs() ** 2).sum(dim=-1, keepdim=True)
    tgt_clamped = (tgt_e.squeeze(-1) < eps).sum(dim=0)
    out_clamped = (out_e.squeeze(-1) < eps).sum(dim=0)
    would_clamp_1e10 = (out_e.squeeze(-1) < 1e-10).sum(dim=0)
    sigma = 1.0 / torch.sqrt(tgt_e.clamp(min=eps))
    num = (sigma * tgt * out.conj()).sum(dim=-1, keepdim=True)
    den = out_e.clamp(min=eps)
    sigma_prime = num / den
    diff = sigma * tgt - sigma_prime * out
    mse = (diff.abs() ** 2).sum(dim=-1) / float(No)
    return mse.mean(dim=0).to(torch.float32), tgt_clamped, out_clamped, would_clamp_1e10


@torch.no_grad()
def measure_plane_transmission_c128(
    net: oor.OpenBoundaryDiffractiveNetwork, device: torch.device
) -> dict:
    """Measure mean basis-probe energy fraction remaining inside M x M aperture at every plane."""
    W = int(net.wavelengths.shape[0])
    Ni = net.Ni_side * net.Ni_side
    M = net.M_layer
    S = net.sim_size
    s_ap = (S - M) // 2
    s_fov = (S - net._fov) // 2

    wl = net.wavelengths.to(torch.float64)
    k_il = oor.build_transfer_c128(net.prop_mode, wl, net.dil, net.dx, M, S)
    k_ll = oor.build_transfer_c128(net.prop_mode, wl, net.dll, net.dx, M, S)
    k_lo = oor.build_transfer_c128(net.prop_mode, wl, net.dlo, net.dx, M, S)

    eye = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, net.Ni_side, net.Ni_side)
    x = net.embed_input(eye.expand(Ni, W, net.Ni_side, net.Ni_side), sim_size=S)
    p_in = (x.abs() ** 2).sum(dim=(-2, -1)).clamp(min=1e-30)  # (Ni, W)

    # Energy immediately arriving inside M x M aperture before layer 0 modulation
    x_first = torch.fft.ifft2(torch.fft.fft2(x) * k_il[None])
    ap_arriving_l0 = (x_first[..., s_ap : s_ap + M, s_ap : s_ap + M].abs() ** 2).sum(dim=(-2, -1))
    frac_arriving_l0 = float((ap_arriving_l0 / p_in).mean().item())

    layer_ap_fracs = []
    field = x
    for i, layer in enumerate(net.layers):
        H_prop = k_il[None] if i == 0 else k_ll[None]
        field = torch.fft.ifft2(torch.fft.fft2(field) * H_prop)
        h = layer.get_thickness().to(torch.float64)
        phase = (net.n_material - 1.0) * TWO_PI * h[None] / wl[:, None, None]
        mod = torch.polar(torch.ones_like(phase), phase)
        cropped = field[..., s_ap : s_ap + M, s_ap : s_ap + M] * mod[None]
        nxt = torch.zeros_like(field)
        nxt[..., s_ap : s_ap + M, s_ap : s_ap + M] = cropped
        field = nxt
        p_ap = (field[..., s_ap : s_ap + M, s_ap : s_ap + M].abs() ** 2).sum(dim=(-2, -1))
        layer_ap_fracs.append(float((p_ap / p_in).mean().item()))

    field = torch.fft.ifft2(torch.fft.fft2(field) * k_lo[None])
    p_out_sim = (field.abs() ** 2).sum(dim=(-2, -1))
    p_out_ap = (field[..., s_ap : s_ap + M, s_ap : s_ap + M].abs() ** 2).sum(dim=(-2, -1))
    p_out_fov = (field[..., s_fov : s_fov + net._fov, s_fov : s_fov + net._fov].abs() ** 2).sum(dim=(-2, -1))

    # Mean per-step retention across layer-to-layer jumps (1..K-1)
    ll_ratios = [
        layer_ap_fracs[i] / max(layer_ap_fracs[i - 1], 1e-30) for i in range(1, len(layer_ap_fracs))
    ]
    return {
        "frac_in_ap_arriving_l0": frac_arriving_l0,
        "layer_ap_fracs": layer_ap_fracs,
        "mean_ll_step_retention": float(sum(ll_ratios) / len(ll_ratios)),
        "frac_out_full_sim": float((p_out_sim / p_in).mean().item()),
        "frac_out_ap": float((p_out_ap / p_in).mean().item()),
        "frac_out_fov": float((p_out_fov / p_in).mean().item()),
    }


def run_cell(cell_cfg: dict, device: torch.device, min_free_gb: float, gpu: int) -> dict:
    polite_wait(gpu, min_free_gb)
    t0 = time.time()
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    K, M_layer, W = 8, 54, 12
    Ni = No = 25
    Ni_side = No_side = 5
    epochs = 50
    batch_size = 64
    iters_per_epoch = 468
    total_steps = epochs * iters_per_epoch
    chunk_size = 16

    net = build_network(
        K=K,
        M_layer=M_layer,
        W=W,
        B=None,
        device=device,
        phase_init="zero",
        dil_lam=cell_cfg["dil_lam"],
        dll_lam=cell_cfg["dll_lam"],
        dlo_lam=cell_cfg["dlo_lam"],
    )
    targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device)
    train_gen = torch.Generator(device=device).manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    tot_tgt_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    tot_out_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    tot_would_clamp_1e10 = torch.zeros(W, dtype=torch.int64, device=device)
    last_ep_out_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    last_ep_would_clamp_1e10 = torch.zeros(W, dtype=torch.int64, device=device)
    total_samples = 0
    last_ep_samples = 0
    nonfinite_steps = 0

    net.train()
    for ep in range(1, epochs + 1):
        for _ in range(iters_per_epoch):
            inp = torch.polar(
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device),
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device) * TWO_PI,
            )
            tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(batch_size, W, Ni_side, Ni_side), 0, W).reshape(batch_size, W, No)
            loss_w, tc, oc, wc10 = compute_loss_with_telemetry(out_c, tgt, No, eps=1e-30)
            ((alpha * loss_w).sum() / float(W)).backward()
            tot_tgt_clamped += tc
            tot_out_clamped += oc
            tot_would_clamp_1e10 += wc10
            total_samples += batch_size
            if ep == epochs:
                last_ep_out_clamped += oc
                last_ep_would_clamp_1e10 += wc10
                last_ep_samples += batch_size

            ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            if not ok:
                nonfinite_steps += 1
                opt.zero_grad()
                scheduler.step()
                continue
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)

    net.eval()
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=chunk_size)
    eps_ch, rel_ch = oor.compute_transform_errors(targets_A.to(torch.complex128), A_est)
    plane_tx = measure_plane_transmission_c128(net, device)

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M_layer * dx
    return {
        "cell_id": cell_cfg["cell_id"],
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "B": None,
        "loss_prec": "complex128",
        "loss_eps": 1e-30,
        "dil_lam": cell_cfg["dil_lam"],
        "dll_lam": cell_cfg["dll_lam"],
        "dlo_lam": cell_cfg["dlo_lam"],
        "N_F_il": float((ap * ap) / (lam_m * cell_cfg["dil_lam"] * lam_m)),
        "N_F_ll": float((ap * ap) / (lam_m * cell_cfg["dll_lam"] * lam_m)),
        "N_F_lo": float((ap * ap) / (lam_m * cell_cfg["dlo_lam"] * lam_m)),
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(v) for v in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_fov_min_ch": float(eta_fov.min().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "eta_coh_min_ch": float(eta_coh.min().item()),
        "clamped_out_frac_mean": float(tot_out_clamped.sum().item() / max(W * total_samples, 1)),
        "clamped_out_last_epoch_frac_mean": float(last_ep_out_clamped.sum().item() / max(W * last_ep_samples, 1)),
        "would_clamp_1e10_frac_mean": float(tot_would_clamp_1e10.sum().item() / max(W * total_samples, 1)),
        "would_clamp_1e10_last_epoch_frac_mean": float(last_ep_would_clamp_1e10.sum().item() / max(W * last_ep_samples, 1)),
        "clamped_tgt_frac_mean": float(tot_tgt_clamped.sum().item() / max(W * total_samples, 1)),
        "nonfinite_steps": nonfinite_steps,
        "plane_transmission": plane_tx,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=list(CELLS.keys()) + ["all"], required=True)
    ap.add_argument("--slice", choices=["alex", "cagatay"], default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step6_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.slice is not None:
        todo = ["c0_75_375", "c1_75_30375"] if args.slice == "alex" else ["c2_405_375", "c3_405_30375"]
        out_path = RES_STEP6_DIR / f"m54_gap_factorial_{args.slice}.json"
    elif args.cell == "all":
        todo = list(CELLS.keys())
        out_path = RES_STEP6_DIR / "m54_gap_factorial_all.json"
    else:
        todo = [args.cell]
        out_path = RES_STEP6_DIR / f"m54_gap_factorial_{args.cell}.json"

    existing = {}
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for r in old.get("cells", []):
            existing[r["cell_id"]] = r

    output = {
        "status": "RUNNING",
        "slice_or_cell": args.slice or args.cell,
        "generated_at_utc": timestamp_utc(),
        "cells": [existing[c] for c in todo if c in existing],
    }

    for cid in todo:
        if cid in existing:
            print(f"[M54-FACT] Skip completed {cid}", flush=True)
            continue
        rec = run_cell(CELLS[cid], device, args.min_free_gb, args.gpu)
        output["cells"].append(rec)
        atomic_write_json(out_path, output)
        print(
            f"[M54-FACT] {cid}: MSE={rec['eps_c128_mean']:.3e} | eta_fov={rec['eta_fov_mean']:.3e} | "
            f"clamp_out={rec['clamped_out_frac_mean']:.3e} | last_clamp={rec['clamped_out_last_epoch_frac_mean']:.3e} | "
            f"arr_l0={rec['plane_transmission']['frac_in_ap_arriving_l0']:.3e} ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_path, output)
    print(f"[M54-FACT] PASS -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
