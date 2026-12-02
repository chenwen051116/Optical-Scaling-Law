#!/usr/bin/env python3
"""Priority 3: Nested-pool probe-count transition across N_data in {24, 25, 26, 28, 35, 50},
seeds {0, 1, 2}, and per_sample_gain vs shared_channel_gain."""

from __future__ import annotations

import argparse
import os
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

ND_VALUES = (24, 25, 26, 28, 35, 50)
SEEDS = (0, 1, 2)
MODES = ("per_sample_gain", "shared_channel_gain")


def get_slice_tasks(slice_name: str) -> list[tuple[str, int, int]]:
    slices = {
        "shiqi_g0": (
            [("per_sample_gain", 0, n) for n in ND_VALUES]
            + [("per_sample_gain", 1, n) for n in (24, 25, 26, 28, 35)]
        ),
        "shiqi_g1": (
            [("shared_channel_gain", 0, n) for n in ND_VALUES]
            + [("shared_channel_gain", 1, n) for n in (24, 25, 26, 28)]
            + [("per_sample_gain", 1, 50)]
        ),
        "alex": (
            [("per_sample_gain", 2, n) for n in ND_VALUES]
            + [("shared_channel_gain", 2, n) for n in (24, 25, 26, 28)]
        ),
        "cagatay": (
            [("shared_channel_gain", 2, n) for n in (35, 50)]
            + [("shared_channel_gain", 1, n) for n in (35, 50)]
        ),
    }
    all_tasks = sum(slices.values(), [])
    expected = [(m, s, n) for m in MODES for s in SEEDS for n in ND_VALUES]
    assert len(all_tasks) == 36 and set(all_tasks) == set(expected), "Slice partition mismatch"
    return slices[slice_name]


def shared_channel_mse_loss(out: torch.Tensor, tgt: torch.Tensor, No: int, eps: float = 1e-10) -> torch.Tensor:
    """Single shared complex gain per wavelength across the mini-batch."""
    tgt_e_mean = (tgt.abs() ** 2).sum(dim=-1).mean(dim=0)  # (W,)
    sigma = 1.0 / torch.sqrt(tgt_e_mean.clamp(min=eps))[None, :, None]  # (1, W, 1)
    out_e_mean = (out.abs() ** 2).sum(dim=-1).mean(dim=0)  # (W,)
    num = (sigma * tgt * out.conj()).sum(dim=(0, -1)) / float(out.shape[0])  # (W,)
    sigma_p = (num / out_e_mean.clamp(min=eps))[None, :, None]  # (1, W, 1)
    diff = sigma * tgt - sigma_p * out
    return (diff.abs() ** 2).sum(dim=-1).mean(dim=0) / float(No)


def compute_pool_conditioning(pool_sub: torch.Tensor) -> dict:
    """Exact rank, sigma_min, and condition number of each (N_data, 25) input matrix X_w."""
    X128 = pool_sub.to(torch.complex128)  # (N_data, W, 25)
    W = int(X128.shape[1])
    ranks_1e6, smins, conds = [], [], []
    for w in range(W):
        sv = torch.linalg.svdvals(X128[:, w, :])
        smax = float(sv[0].item())
        smin = float(sv[-1].item()) if sv.shape[0] == 25 else 0.0
        ranks_1e6.append(int((sv > 1e-6 * max(smax, 1e-30)).sum().item()))
        smins.append(smin)
        conds.append(float(smax / max(smin, 1e-30)))
    return {
        "n_probes": int(pool_sub.shape[0]),
        "min_rank_1e6": int(min(ranks_1e6)),
        "max_rank_1e6": int(max(ranks_1e6)),
        "ranks_per_ch": ranks_1e6,
        "sigma_min_min": float(min(smins)),
        "cond_max": float(max(conds)),
        "cond_median": float(sorted(conds)[len(conds) // 2]),
    }


def run_one(mode: str, seed: int, N_data: int, device: torch.device, min_free_gb: float, gpu_idx: int) -> dict:
    polite_wait(gpu_idx, min_free_gb)
    t0 = time.time()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    K, M_layer, W = 8, 48, 10
    Ni = No = 25
    Ni_side = No_side = 5
    epochs = 50
    batch_size = 64
    iters_per_epoch = 468
    total_steps = epochs * iters_per_epoch

    net = build_network(K=K, M_layer=M_layer, W=W, B=None, device=device, phase_init="zero")
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar")
    targets_A_dev = targets_A.to(device)

    # Nested 50-probe pool per seed (prefix [:N_data] guarantees exact nested pools)
    rng_pool = torch.Generator(device="cpu").manual_seed(5_000_000 + seed * 1000)
    pool50 = torch.polar(torch.rand(50, W, Ni, generator=rng_pool), torch.rand(50, W, Ni, generator=rng_pool) * TWO_PI)
    fixed_inp = pool50[:N_data].to(device)
    cond_stats = compute_pool_conditioning(pool50[:N_data])
    fixed_tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, fixed_inp)

    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    net.train()
    for _ep in range(1, epochs + 1):
        for _ in range(iters_per_epoch):
            idx_b = torch.randint(0, N_data, (batch_size,), generator=train_gen, device=device)
            inp, tgt = fixed_inp[idx_b], fixed_tgt[idx_b]
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(batch_size, W, Ni_side, Ni_side), 0, W).reshape(batch_size, W, No)
            if mode == "per_sample_gain":
                loss_w = oor.compute_mse_loss(out_c, tgt, No)
            else:
                loss_w = shared_channel_mse_loss(out_c, tgt, No, eps=1e-10)
            ((alpha * loss_w).sum() / float(W)).backward()
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)

    net.eval()
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=16)
    eps_ch, rel_ch = oor.compute_transform_errors(targets_A_dev.to(torch.complex128), A_est)

    # Also compute training-pool MSE using both single-gain and per-sample normalization
    A_est64 = A_est.to(torch.complex128)
    pred_pool = torch.einsum("woi,bwi->bwo", A_est64, fixed_inp.to(torch.complex128))
    tgt_pool = fixed_tgt.to(torch.complex128)
    t_f32 = tgt_pool.to(torch.complex64)
    p_f32 = pred_pool.to(torch.complex64)
    pool_per_sample_mse = float(oor.compute_mse_loss(p_f32, t_f32, No).mean().item())
    # Channel-optimal single gain on the training pool
    num_p = (tgt_pool * pred_pool.conj()).sum(dim=(0, 2))
    den_p = (pred_pool.abs() ** 2).sum(dim=(0, 2)).clamp(min=1e-30)
    m_pool = num_p / den_p
    pool_single_gain_mse = float((((tgt_pool - m_pool[None, :, None] * pred_pool).abs() ** 2).mean()).item())

    return {
        "mode": mode,
        "seed": seed,
        "N_data": N_data,
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(v) for v in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "train_pool_per_sample_mse": pool_per_sample_mse,
        "train_pool_single_gain_mse": pool_single_gain_mse,
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "input_conditioning": cond_stats,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["alex", "cagatay", "shiqi_g0", "shiqi_g1"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (
        24.0 if args.slice == "alex" else 14.0 if args.slice == "cagatay" else 6.0
    )
    tasks = get_slice_tasks(args.slice)
    out_json = OPEN_DIR / "results_step5" / f"p3_probe_transition_{args.slice}.json"

    output = {
        "status": "RUNNING",
        "slice": args.slice,
        "generated_at_utc": timestamp_utc(),
        "runs": [],
    }
    for mode, seed, N_data in tasks:
        rec = run_one(mode, seed, N_data, device, min_free, args.gpu)
        output["runs"].append(rec)
        atomic_write_json(out_json, output)
        print(
            f"[P3:{args.slice}] {mode} s{seed} N={N_data} -> MSE={rec['eps_c128_mean']:.3e} "
            f"(min_rank={rec['input_conditioning']['min_rank_1e6']}, cond_med={rec['input_conditioning']['cond_median']:.1f}, {rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P3:{args.slice}] PASS ({len(output['runs'])} runs)", flush=True)


if __name__ == "__main__":
    main()
