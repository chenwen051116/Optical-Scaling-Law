#!/usr/bin/env python3
"""Step-7 Experiment 2: M=54 Multi-Seed Gap Repeats + Separate Input vs Output Outer-Gap Intervention.

Extends Step-6 m54_gap_factorial (K=8, M=54, W=12, B=None, complex128, loss_eps=1e-30) with:
- Multi-seed repeats (seeds 1, 2) on both N_F_ll=24 cells:
  * c1_75_30375 (dil=75.0, dll=30.375, dlo=75.0)
  * c3_405_30375 (dil=40.5, dll=30.375, dlo=40.5)
- Separate single-gap asymmetric interventions (seed 0) isolating input vs output gap:
  * c4_in405_ll30375_out75 (dil=40.5, dll=30.375, dlo=75.0)
  * c5_in75_ll30375_out405 (dil=75.0, dll=30.375, dlo=40.5)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP6_DIR = OPEN_DIR / "step6_experiments"
for p in (str(HERE), str(STEP6_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step6_m54_gap_factorial import compute_loss_with_telemetry, measure_plane_transmission_c128  # noqa: E402
from step7_common import (  # noqa: E402
    RES_STEP7_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    ensure_step7_dir,
    oor,
    polite_wait,
    probe_eta_fov_and_coh,
    timestamp_utc,
)

TASKS = {
    "c1_75_30375_s1": {"cell_id": "c1_75_30375_s1", "base_cell": "c1_75_30375", "dil_lam": 75.0, "dll_lam": 30.375, "dlo_lam": 75.0, "seed": 1},
    "c1_75_30375_s2": {"cell_id": "c1_75_30375_s2", "base_cell": "c1_75_30375", "dil_lam": 75.0, "dll_lam": 30.375, "dlo_lam": 75.0, "seed": 2},
    "c4_in405_ll30375_out75_s0": {"cell_id": "c4_in405_ll30375_out75_s0", "base_cell": "c4_split_in", "dil_lam": 40.5, "dll_lam": 30.375, "dlo_lam": 75.0, "seed": 0},
    "c3_405_30375_s1": {"cell_id": "c3_405_30375_s1", "base_cell": "c3_405_30375", "dil_lam": 40.5, "dll_lam": 30.375, "dlo_lam": 40.5, "seed": 1},
    "c3_405_30375_s2": {"cell_id": "c3_405_30375_s2", "base_cell": "c3_405_30375", "dil_lam": 40.5, "dll_lam": 30.375, "dlo_lam": 40.5, "seed": 2},
    "c5_in75_ll30375_out405_s0": {"cell_id": "c5_in75_ll30375_out405_s0", "base_cell": "c5_split_out", "dil_lam": 75.0, "dll_lam": 30.375, "dlo_lam": 40.5, "seed": 0},
}


def run_cell(cfg: dict, device: torch.device, min_free_gb: float, gpu: int) -> dict:
    polite_wait(gpu, min_free_gb)
    t0 = time.time()
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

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
        dil_lam=cfg["dil_lam"],
        dll_lam=cfg["dll_lam"],
        dlo_lam=cfg["dlo_lam"],
    )
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(device)
    train_gen = torch.Generator(device=device).manual_seed(seed)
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
        "cell_id": cfg["cell_id"],
        "base_cell": cfg["base_cell"],
        "seed": seed,
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "B": None,
        "loss_prec": "complex128",
        "loss_eps": 1e-30,
        "dil_lam": cfg["dil_lam"],
        "dll_lam": cfg["dll_lam"],
        "dlo_lam": cfg["dlo_lam"],
        "N_F_il": float((ap * ap) / (lam_m * cfg["dil_lam"] * lam_m)),
        "N_F_ll": float((ap * ap) / (lam_m * cfg["dll_lam"] * lam_m)),
        "N_F_lo": float((ap * ap) / (lam_m * cfg["dlo_lam"] * lam_m)),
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
    ap.add_argument("--slice", choices=["alex", "cagatay", "all"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    ensure_step7_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (22.0 if args.slice == "alex" else 14.0)

    if args.slice == "alex":
        todo = ["c1_75_30375_s1", "c1_75_30375_s2", "c4_in405_ll30375_out75_s0"]
    elif args.slice == "cagatay":
        todo = ["c3_405_30375_s1", "c3_405_30375_s2", "c5_in75_ll30375_out405_s0"]
    else:
        todo = list(TASKS.keys())

    out_path = RES_STEP7_DIR / f"m54_gap_seeds_and_split_{args.slice}.json"
    done = {}
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for r in old.get("cells", []):
            done[r["cell_id"]] = r

    output = {
        "status": "RUNNING",
        "slice": args.slice,
        "generated_at_utc": timestamp_utc(),
        "cells": [done[c] for c in todo if c in done],
    }

    for cid in todo:
        if cid in done:
            print(f"[S7-M54:{args.slice}] Skip completed {cid}", flush=True)
            continue
        rec = run_cell(TASKS[cid], device, min_free, args.gpu)
        done[cid] = rec
        output["cells"] = [done[c] for c in todo if c in done]
        atomic_write_json(out_path, output)
        print(
            f"[S7-M54:{args.slice}] {cid}: MSE={rec['eps_c128_mean']:.3e} | eta_fov={rec['eta_fov_mean']:.3e} "
            f"| arr_l0={rec['plane_transmission']['frac_in_ap_arriving_l0']:.3f} ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_path, output)
    print(f"[S7-M54:{args.slice}] PASS -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
