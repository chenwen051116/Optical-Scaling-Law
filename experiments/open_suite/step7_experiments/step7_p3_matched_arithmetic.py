#!/usr/bin/env python3
"""Step-7 Experiment 1: Matched-Arithmetic Probe-Count Transition (P3 Deconfounding).

Runs BOTH per_sample_gain_c128 and shared_output_gain_only_c128 under strictly
matched complex128 loss arithmetic, identical inactive denominator floor eps=1e-30,
and identical per-sample target weighting sigma_{b,w}, recording clamp telemetry
at both 1e-30 (active) and 1e-10 (hypothetical legacy threshold).

Grid: 2 modes x N_data in {24, 25, 26, 28, 35} x seeds {0, 1, 2} = 30 runs.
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

ND_VALUES = (24, 25, 26, 28, 35)
MODES = ("per_sample_gain_c128", "shared_output_gain_only_c128")


def get_slice_tasks(slice_name: str) -> list[tuple[str, int, int]]:
    slices = {
        "alex": (
            [("per_sample_gain_c128", 0, n) for n in ND_VALUES]
            + [("per_sample_gain_c128", 1, n) for n in (24, 25, 26, 28)]
        ),
        "cagatay": (
            [("shared_output_gain_only_c128", 0, n) for n in ND_VALUES]
            + [("shared_output_gain_only_c128", 1, n) for n in ND_VALUES]
            + [("per_sample_gain_c128", 1, 35)]
        ),
        "shiqi_g0": [("per_sample_gain_c128", 2, n) for n in ND_VALUES],
        "shiqi_g1": [("shared_output_gain_only_c128", 2, n) for n in ND_VALUES],
    }
    all_tasks = sum(slices.values(), [])
    expected = [(m, s, n) for m in MODES for s in (0, 1, 2) for n in ND_VALUES]
    assert len(all_tasks) == 30 and set(all_tasks) == set(expected), "Slice partition mismatch"
    return slices[slice_name]


def matched_c128_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    No: int,
    shared_gain: bool,
    eps: float = 1e-30,
) -> tuple[torch.Tensor, dict]:
    """Strictly matched complex128 weighted MSE with inactive eps=1e-30 floor + telemetry."""
    out64 = output.to(torch.complex128)
    tgt64 = target.to(torch.complex128)
    bs = int(out64.shape[0])

    tgt_e = (tgt64.abs() ** 2).sum(dim=-1, keepdim=True)  # (bs, W, 1)
    out_e_raw = (out64.abs() ** 2).sum(dim=-1, keepdim=True)
    sigma_bw = 1.0 / torch.sqrt(tgt_e.clamp(min=eps))
    t_w = sigma_bw * tgt64
    o_w = sigma_bw * out64

    o_w_e_sample = (o_w.abs() ** 2).sum(dim=-1, keepdim=True)  # (bs, W, 1)
    o_w_e_batch = o_w_e_sample.sum(dim=0, keepdim=True)  # (1, W, 1)

    if shared_gain:
        num = (t_w * o_w.conj()).sum(dim=(0, 2), keepdim=True)
        den_raw = o_w_e_batch
        clamped_1e30 = (den_raw.squeeze(-1).squeeze(0) < eps).sum() * bs
    else:
        num = (t_w * o_w.conj()).sum(dim=-1, keepdim=True)
        den_raw = o_w_e_sample
        clamped_1e30 = (den_raw.squeeze(-1) < eps).sum()

    g = num / den_raw.clamp(min=eps)
    mse_w = ((t_w - g * o_w).abs() ** 2).sum(dim=-1) / float(No)

    telem = {
        "tgt_clamped_1e30": int((tgt_e.squeeze(-1) < eps).sum().item()),
        "den_clamped_1e30": int(clamped_1e30.item()),
        "would_clamp_unweighted_out_1e10": int((out_e_raw.squeeze(-1) < 1e-10).sum().item()),
        "would_clamp_weighted_sample_1e10": int((o_w_e_sample.squeeze(-1) < 1e-10).sum().item()),
        "would_clamp_weighted_batch_1e10": int((o_w_e_batch.squeeze(-1).squeeze(0) < 1e-10).sum().item()),
        "n_entries": bs * int(out64.shape[1]),
        "n_batch_ch": int(out64.shape[1]),
    }
    return mse_w.mean(dim=0).to(torch.float32), telem


def run_one(mode: str, seed: int, N_data: int, device: torch.device, min_free_gb: float, gpu: int) -> dict:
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
    shared_gain = mode == "shared_output_gain_only_c128"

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

    cnt = {
        "tgt_clamped_1e30": 0,
        "den_clamped_1e30": 0,
        "would_clamp_unweighted_out_1e10": 0,
        "would_clamp_weighted_sample_1e10": 0,
        "would_clamp_weighted_batch_1e10": 0,
        "n_entries": 0,
        "n_batch_ch": 0,
        "nonfinite_steps": 0,
    }

    net.train()
    for _ep in range(epochs):
        for _ in range(iters_per_epoch):
            idx_b = torch.randint(0, N_data, (batch_size,), generator=train_gen, device=device)
            inp, tgt = fixed_inp[idx_b], fixed_tgt[idx_b]
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(batch_size, W, Ni_side, Ni_side), 0, W).reshape(batch_size, W, No)
            loss_w, telem = matched_c128_loss(out_c, tgt, No, shared_gain=shared_gain, eps=1e-30)
            for k in ("tgt_clamped_1e30", "den_clamped_1e30", "would_clamp_unweighted_out_1e10",
                      "would_clamp_weighted_sample_1e10", "would_clamp_weighted_batch_1e10",
                      "n_entries", "n_batch_ch"):
                cnt[k] += telem[k]
            ((alpha * loss_w).sum() / float(W)).backward()
            ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            if not ok:
                cnt["nonfinite_steps"] += 1
                opt.zero_grad()
                scheduler.step()
                continue
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)

    net.eval()
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=16)
    eps_ch, rel_ch = oor.compute_transform_errors(targets_A.to(torch.complex128), A_est)

    A_est64 = A_est.to(torch.complex128)
    pred_pool = torch.einsum("woi,bwi->bwo", A_est64, fixed_inp.to(torch.complex128))
    tgt_pool = fixed_tgt.to(torch.complex128)
    # Per-sample gain MSE on training pool (complex128)
    ps_loss, _ = matched_c128_loss(pred_pool, tgt_pool, No, shared_gain=False, eps=1e-30)
    # Single shared gain MSE on training pool (complex128)
    num_p = (tgt_pool * pred_pool.conj()).sum(dim=(0, 2))
    den_p = (pred_pool.abs() ** 2).sum(dim=(0, 2)).clamp(min=1e-30)
    m_pool = num_p / den_p
    pool_single_gain_mse = float((((tgt_pool - m_pool[None, :, None] * pred_pool).abs() ** 2).mean()).item())

    return {
        "mode": mode,
        "loss_prec": "complex128",
        "loss_eps": 1e-30,
        "seed": seed,
        "N_data": N_data,
        "eps_c128_mean": float(eps_ch.mean().item()),
        "eps_c128_per_ch": [float(v) for v in eps_ch.cpu().tolist()],
        "rel_eps_c128_mean": float(rel_ch.mean().item()),
        "train_pool_per_sample_mse": float(ps_loss.mean().item()),
        "train_pool_single_gain_mse": pool_single_gain_mse,
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "clamp_telemetry": {
            "tgt_clamped_1e30_frac": cnt["tgt_clamped_1e30"] / max(cnt["n_entries"], 1),
            "den_clamped_1e30_frac": cnt["den_clamped_1e30"] / max(cnt["n_entries"], 1),
            "would_clamp_unweighted_out_1e10_frac": cnt["would_clamp_unweighted_out_1e10"] / max(cnt["n_entries"], 1),
            "would_clamp_weighted_sample_1e10_frac": cnt["would_clamp_weighted_sample_1e10"] / max(cnt["n_entries"], 1),
            "would_clamp_weighted_batch_1e10_frac": cnt["would_clamp_weighted_batch_1e10"] / max(cnt["n_batch_ch"], 1),
            "nonfinite_steps": cnt["nonfinite_steps"],
        },
        "input_conditioning": cond_stats,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["alex", "cagatay", "shiqi_g0", "shiqi_g1"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    ensure_step7_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    defaults = {"alex": 22.0, "cagatay": 14.0, "shiqi_g0": 6.0, "shiqi_g1": 6.0}
    min_free = args.min_free_gb if args.min_free_gb is not None else defaults[args.slice]
    tasks = get_slice_tasks(args.slice)
    out_json = RES_STEP7_DIR / f"p3_matched_arithmetic_{args.slice}.json"

    done = {}
    if out_json.is_file():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        for r in old.get("runs", []):
            done[(r["mode"], r["seed"], r["N_data"])] = r

    output = {
        "status": "RUNNING",
        "slice": args.slice,
        "generated_at_utc": timestamp_utc(),
        "runs": [done[t] for t in tasks if t in done],
    }

    for mode, seed, N_data in tasks:
        if (mode, seed, N_data) in done:
            print(f"[S7-P3:{args.slice}] Skip completed {mode} s{seed} N={N_data}", flush=True)
            continue
        rec = run_one(mode, seed, N_data, device, min_free, args.gpu)
        done[(mode, seed, N_data)] = rec
        output["runs"] = [done[t] for t in tasks if t in done]
        atomic_write_json(out_json, output)
        print(
            f"[S7-P3:{args.slice}] {mode} s{seed} N={N_data} -> MSE={rec['eps_c128_mean']:.3e} "
            f"| clamp30={rec['clamp_telemetry']['den_clamped_1e30_frac']:.2e} ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[S7-P3:{args.slice}] PASS ({len(output['runs'])} runs)", flush=True)


if __name__ == "__main__":
    main()
