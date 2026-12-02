#!/usr/bin/env python3
"""Priority 2: 2x2 factorial of denominator clamp (1e-10 vs 1e-30) x loss precision (complex64 vs complex128),
plus matched M=54, N_F=24 Fresnel control."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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
    probe_eta_fov_and_coh,
    timestamp_utc,
)


def compute_loss_with_telemetry(
    out: torch.Tensor,
    tgt: torch.Tensor,
    No: int,
    loss_eps: float,
    loss_prec: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (per_channel_loss_f32 [Wc], tgt_clamped_count [Wc], out_clamped_count [Wc])."""
    dtype = torch.complex128 if loss_prec == "complex128" else torch.complex64
    out_c = out.to(dtype)
    tgt_c = tgt.to(dtype)
    tgt_e = (tgt_c.abs() ** 2).sum(dim=-1, keepdim=True)
    out_e = (out_c.abs() ** 2).sum(dim=-1, keepdim=True)
    with torch.no_grad():
        tgt_clamped = (tgt_e.squeeze(-1) < loss_eps).sum(dim=0).to(torch.int64)
        out_clamped = (out_e.squeeze(-1) < loss_eps).sum(dim=0).to(torch.int64)
    sigma = 1.0 / torch.sqrt(tgt_e.clamp(min=loss_eps))
    num = (sigma * tgt_c * out_c.conj()).sum(dim=-1, keepdim=True)
    den = out_e.clamp(min=loss_eps)
    sigma_p = num / den
    diff = sigma * tgt_c - sigma_p * out_c
    mse = (diff.abs() ** 2).sum(dim=-1) / float(No)
    return mse.mean(dim=0).to(torch.float32), tgt_clamped, out_clamped


def run_cell(cfg: dict, loss_eps: float, loss_prec: str, device: torch.device, min_free_gb: float) -> dict:
    polite_wait(0, min_free_gb)
    t0 = time.time()
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    K = cfg["K"]
    M_layer = cfg["M_layer"]
    W = cfg["W"]
    Ni_side = 5
    No_side = 5
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    epochs = 50
    batch_size = 64
    iters_per_epoch = 30000 // batch_size  # 468
    total_steps = epochs * iters_per_epoch

    net = build_network(
        K=K,
        M_layer=M_layer,
        W=W,
        B=None,
        device=device,
        phase_init="zero",
        dil_lam=cfg.get("dil_lam"),
        dlo_lam=cfg.get("dlo_lam"),
        dll_lam=cfg.get("dll_lam"),
        dil_factor=cfg.get("dil_factor", 1.5),
        dlo_factor=cfg.get("dlo_factor", 1.5),
        dll_factor=cfg.get("dll_factor", 0.75),
    )
    targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar")
    targets_A_dev = targets_A.to(device)

    train_gen = torch.Generator(device=device).manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2
    chunk_size = 16

    tot_tgt_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    tot_out_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    last_ep_out_clamped = torch.zeros(W, dtype=torch.int64, device=device)
    total_samples = 0
    last_ep_samples = 0
    nonfinite_count = 0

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
                loss_w, tc, oc = compute_loss_with_telemetry(out_c, tgt[:, s:e], No, loss_eps, loss_prec)
                ((alpha[s:e] * loss_w).sum() / W).backward()
                losses.append(loss_w.detach())
                tot_tgt_clamped[s:e] += tc
                tot_out_clamped[s:e] += oc
                if ep == epochs:
                    last_ep_out_clamped[s:e] += oc
            total_samples += batch_size
            if ep == epochs:
                last_ep_samples += batch_size

            ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            if not ok:
                nonfinite_count += 1
                opt.zero_grad()
                scheduler.step()
                continue
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, torch.cat(losses), wref)

    net.eval()
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=chunk_size)
    eps_ch, rel_ch = oor.compute_transform_errors(targets_A_dev.to(torch.complex128), A_est)

    clamped_out_ch = (tot_out_clamped.cpu().to(torch.float64) / float(total_samples)).tolist()
    clamped_last_ch = (last_ep_out_clamped.cpu().to(torch.float64) / float(max(last_ep_samples, 1))).tolist()
    clamped_tgt_ch = (tot_tgt_clamped.cpu().to(torch.float64) / float(total_samples)).tolist()

    return {
        "arch_id": cfg["arch_id"],
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "N_F": cfg["N_F"],
        "loss_eps": loss_eps,
        "loss_prec": loss_prec,
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(v) for v in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_fov_min_ch": float(eta_fov.min().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "eta_coh_min_ch": float(eta_coh.min().item()),
        "clamped_out_frac_mean": float(sum(clamped_out_ch) / W),
        "clamped_out_frac_per_ch": clamped_out_ch,
        "clamped_out_last_epoch_frac_mean": float(sum(clamped_last_ch) / W),
        "clamped_out_last_epoch_frac_per_ch": clamped_last_ch,
        "clamped_tgt_frac_mean": float(sum(clamped_tgt_ch) / W),
        "nonfinite_steps": nonfinite_count,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_json = OPEN_DIR / "results_step5" / "p2_clamp_precision_2x2.json"

    archs = [
        {"arch_id": "K16_M36_W11_aspect", "K": 16, "M_layer": 36, "W": 11, "N_F": 24.0, "dil_factor": 1.5, "dlo_factor": 1.5, "dll_factor": 0.75},
        {"arch_id": "M48_K8_W10_dll36", "K": 8, "M_layer": 48, "W": 10, "N_F": 16.0, "dil_lam": 36.0, "dlo_lam": 36.0, "dll_lam": 36.0},
        {"arch_id": "M50_K8_W16_aspect", "K": 8, "M_layer": 50, "W": 16, "N_F": 33.3333, "dil_factor": 1.5, "dlo_factor": 1.5, "dll_factor": 0.75},
    ]

    output = {
        "status": "RUNNING",
        "generated_at_utc": timestamp_utc(),
        "factorial_2x2": [],
        "m54_nf24_control": None,
    }

    for cfg in archs:
        for loss_eps in (1e-10, 1e-30):
            for loss_prec in ("complex64", "complex128"):
                rec = run_cell(cfg, loss_eps, loss_prec, device, args.min_free_gb)
                output["factorial_2x2"].append(rec)
                atomic_write_json(out_json, output)
                print(
                    f"[P2] {cfg['arch_id']} | eps={loss_eps:.0e} {loss_prec:10s} -> "
                    f"MSE={rec['eps_c128_mean']:.3e} | clamp_out={rec['clamped_out_frac_mean']:.4f} | "
                    f"eta_fov={rec['eta_fov_mean']:.3e} | eta_coh={rec['eta_coh_mean']:.3e}",
                    flush=True,
                )

    m54_cfg = {"arch_id": "M54_K8_W12_NF24", "K": 8, "M_layer": 54, "W": 12, "N_F": 24.0, "dil_lam": 40.5, "dlo_lam": 40.5, "dll_lam": 30.375}
    rec_m54 = run_cell(m54_cfg, 1e-30, "complex128", device, args.min_free_gb)
    output["m54_nf24_control"] = rec_m54
    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P2] M54 N_F=24 control -> MSE={rec_m54['eps_c128_mean']:.3e}, eta_fov={rec_m54['eta_fov_mean']:.3e}", flush=True)


if __name__ == "__main__":
    main()
