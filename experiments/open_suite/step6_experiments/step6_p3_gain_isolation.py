#!/usr/bin/env python3
"""Step-6 Experiment 4: Pure Shared-Gain Isolation Control in Probe Transition (P3).

Matches Step-5 per_sample_gain identically in per-sample target weighting sigma_{b,w},
changing ONLY the output scaling from per-sample sigma'_{b,w} to one batch-shared scalar g_w
per wavelength channel. Tests N_data in {24, 25, 26, 28, 35} x seeds {0, 1, 2} (15 runs).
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
STEP5_DIR = OPEN_DIR / "step5_experiments"
for p in (str(HERE), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step5_p3_probe_transition import compute_pool_conditioning  # noqa: E402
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

ND_VALUES = (24, 25, 26, 28, 35)


def get_slice_tasks(slice_name: str) -> list[tuple[int, int]]:
    slices = {
        "shiqi_g0": [(0, n) for n in ND_VALUES] + [(1, 24)],
        "shiqi_g1": [(1, n) for n in (25, 26, 28, 35)] + [(2, n) for n in (24, 25, 26)],
        "alex": [(2, 28), (2, 35)],
    }
    return slices[slice_name]


def shared_output_gain_isolated_loss(
    output: torch.Tensor, target: torch.Tensor, No: int, eps: float = 1e-10
) -> torch.Tensor:
    """Keep exact per-sample target weight sigma_{b,w}; share ONLY scalar gain g_w per channel."""
    out64 = output.to(torch.complex128)
    tgt64 = target.to(torch.complex128)
    tgt_e = (tgt64.abs() ** 2).sum(dim=-1, keepdim=True)
    sigma_bw = 1.0 / torch.sqrt(tgt_e.clamp(min=eps))
    t_w = sigma_bw * tgt64
    o_w = sigma_bw * out64
    num = (t_w * o_w.conj()).sum(dim=(0, 2), keepdim=True)
    den = (o_w.abs() ** 2).sum(dim=(0, 2), keepdim=True).clamp(min=eps)
    g_w = num / den
    mse_w = ((t_w - g_w * o_w).abs() ** 2).sum(dim=-1) / float(No)
    return mse_w.mean(dim=0).to(torch.float32)


def run_one(seed: int, N_data: int, device: torch.device, min_free_gb: float, gpu: int) -> dict:
    polite_wait(gpu, min_free_gb)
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
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(device)

    rng_pool = torch.Generator(device="cpu").manual_seed(5_000_000 + seed * 1000)
    pool50 = torch.polar(
        torch.rand(50, W, Ni, generator=rng_pool),
        torch.rand(50, W, Ni, generator=rng_pool) * TWO_PI,
    )
    fixed_inp = pool50[:N_data].to(device)
    cond_stats = compute_pool_conditioning(pool50[:N_data])
    fixed_tgt = torch.einsum("woi,bwi->bwo", targets_A, fixed_inp)

    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    net.train()
    for _ep in range(epochs):
        for _ in range(iters_per_epoch):
            idx_b = torch.randint(0, N_data, (batch_size,), generator=train_gen, device=device)
            inp, tgt = fixed_inp[idx_b], fixed_tgt[idx_b]
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(batch_size, W, Ni_side, Ni_side), 0, W).reshape(batch_size, W, No)
            loss_w = shared_output_gain_isolated_loss(out_c, tgt, No, eps=1e-10)
            ((alpha * loss_w).sum() / float(W)).backward()
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)

    net.eval()
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=16)
    eps_ch, rel_ch = oor.compute_transform_errors(targets_A.to(torch.complex128), A_est)

    A_est64 = A_est.to(torch.complex128)
    pred_pool = torch.einsum("woi,bwi->bwo", A_est64, fixed_inp.to(torch.complex128))
    tgt_pool = fixed_tgt.to(torch.complex128)
    num_p = (tgt_pool * pred_pool.conj()).sum(dim=(0, 2))
    den_p = (pred_pool.abs() ** 2).sum(dim=(0, 2)).clamp(min=1e-30)
    m_pool = num_p / den_p
    pool_single_gain_mse = float((((tgt_pool - m_pool[None, :, None] * pred_pool).abs() ** 2).mean()).item())

    return {
        "mode": "shared_output_gain_only",
        "seed": seed,
        "N_data": N_data,
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(v) for v in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "train_pool_single_gain_mse": pool_single_gain_mse,
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "input_conditioning": cond_stats,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["alex", "shiqi_g0", "shiqi_g1"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    ensure_step6_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (22.0 if args.slice == "alex" else 6.0)
    tasks = get_slice_tasks(args.slice)
    out_json = RES_STEP6_DIR / f"p3_gain_isolation_{args.slice}.json"

    done = {}
    if out_json.is_file():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        for r in old.get("runs", []):
            done[(r["seed"], r["N_data"])] = r

    output = {
        "status": "RUNNING",
        "slice": args.slice,
        "generated_at_utc": timestamp_utc(),
        "runs": [done[t] for t in tasks if t in done],
    }

    for seed, N_data in tasks:
        if (seed, N_data) in done:
            print(f"[P3-ISO:{args.slice}] Skip completed s{seed} N={N_data}", flush=True)
            continue
        rec = run_one(seed, N_data, device, min_free, args.gpu)
        done[(seed, N_data)] = rec
        output["runs"] = [done[t] for t in tasks if t in done]
        atomic_write_json(out_json, output)
        print(
            f"[P3-ISO:{args.slice}] s{seed} N={N_data} -> MSE={rec['eps_c128_mean']:.3e} ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P3-ISO:{args.slice}] PASS ({len(output['runs'])} runs)", flush=True)


if __name__ == "__main__":
    main()
