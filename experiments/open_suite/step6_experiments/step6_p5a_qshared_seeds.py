#!/usr/bin/env python3
"""Step-6 Experiment 5: Multi-seed Q_shared Subspace Controls at Transition Edges.

Runs seeds {1, 2} for the two low-phi_raw shared-subspace boundary points:
- (d_in=5, W=45) -> N/D_eff=1.6384, phi_raw=1.493, phi_spec_eff=7.4667
- (d_in=10, W=22) -> N/D_eff=1.6756, phi_raw=3.055, phi_spec_eff=7.6364
with K=8, M_layer=48, B=8, 50 epochs.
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


def get_slice_tasks(slice_name: str) -> list[tuple[int, int, int]]:
    slices = {
        "alex": [(5, 45, 1), (5, 45, 2)],
        "shiqi_g0": [(10, 22, 1)],
        "shiqi_g1": [(10, 22, 2)],
        "all": [(5, 45, 1), (5, 45, 2), (10, 22, 1), (10, 22, 2)],
    }
    return slices[slice_name]


def run_shared_subspace_seed(d_in: int, W: int, seed: int, device: torch.device, min_free_gb: float, gpu: int) -> dict:
    polite_wait(gpu, min_free_gb)
    t0 = time.time()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    K, M_layer, B = 8, 48, 8
    Ni = No = 25
    Ni_side = No_side = 5
    epochs = 50
    batch_size = 64
    iters_per_epoch = 468
    total_steps = epochs * iters_per_epoch
    chunk_size = 16

    net = build_network(K=K, M_layer=M_layer, W=W, B=B, device=device, phase_init="zero")
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(device)

    q_subspace_seed = 2_000_000 + seed
    rng_q = torch.Generator(device="cpu").manual_seed(q_subspace_seed)
    G_q = torch.randn(Ni, d_in, generator=rng_q) + 1j * torch.randn(Ni, d_in, generator=rng_q)
    Q_shared, _ = torch.linalg.qr(G_q)
    Q_basis_dev = Q_shared[None].expand(W, -1, -1).contiguous().to(device)
    Q128 = Q_shared.to(torch.complex128)
    sigma_shared = torch.matmul(Q128, Q128.mH) / 3.0

    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    net.train()
    for _ep in range(epochs):
        for _ in range(iters_per_epoch):
            z = torch.polar(
                torch.rand(batch_size, W, d_in, generator=train_gen, device=device),
                torch.rand(batch_size, W, d_in, generator=train_gen, device=device) * TWO_PI,
            )
            inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
            tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
            opt.zero_grad()
            losses = []
            for s in range(0, W, chunk_size):
                e = min(s + chunk_size, W)
                inp_c = inp[:, s:e].reshape(batch_size, e - s, Ni_side, Ni_side)
                out_c = net.forward_chunk(inp_c, s, e).reshape(batch_size, e - s, No)
                loss_w = oor.compute_mse_loss(out_c, tgt[:, s:e], No)
                ((alpha[s:e] * loss_w).sum() / float(W)).backward()
                losses.append(loss_w.detach())
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, torch.cat(losses), wref)

    net.eval()
    net.set_quant_mode("hard")
    A_est, eta_fov, eta_coh = probe_eta_fov_and_coh(net, chunk_size=chunk_size)
    eps_dist_ch, rel_dist_ch = oor.compute_cov_weighted_errors(
        targets_A.to(torch.complex128), A_est, sigma_shared
    )
    eps_dist_cal = float(eps_dist_ch.mean().item()) / float(Ni)
    rel_check = float(rel_dist_ch.mean().item()) / 3.0

    D_eff = 2 * d_in * No * W
    N_p = K * M_layer * M_layer
    return {
        "run_id": f"s6_p5a_shared_Q_d{d_in}_M48_W{W}_B8_s{seed}",
        "subspace_mode": "shared_across_wavelengths",
        "d_in": d_in,
        "W": W,
        "M_layer": M_layer,
        "K": K,
        "B": B,
        "seed": seed,
        "target_seed": seed,
        "q_subspace_seed": q_subspace_seed,
        "N_over_D_eff": N_p / float(D_eff),
        "phi_raw": 0.175 * K * M_layer / float(W),
        "phi_spec_eff": (0.175 * K * M_layer / float(W)) * (Ni / float(d_in)),
        "eps_dist_raw": float(eps_dist_ch.mean().item()),
        "eps_dist_calibrated": eps_dist_cal,
        "rel_dist_over_3": rel_check,
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["alex", "shiqi_g0", "shiqi_g1", "all"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    ensure_step6_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (22.0 if args.slice == "alex" else 6.0)
    tasks = get_slice_tasks(args.slice)
    out_json = RES_STEP6_DIR / f"p5a_qshared_seeds_{args.slice}.json"

    done = {}
    if out_json.is_file():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        for r in old.get("runs", []):
            done[(r["d_in"], r["W"], r["seed"])] = r

    output = {
        "status": "RUNNING",
        "slice": args.slice,
        "generated_at_utc": timestamp_utc(),
        "runs": [done[t] for t in tasks if t in done],
    }

    for d_in, W, seed in tasks:
        if (d_in, W, seed) in done:
            print(f"[P5A-S6:{args.slice}] Skip completed d={d_in} W={W} s={seed}", flush=True)
            continue
        rec = run_shared_subspace_seed(d_in, W, seed, device, min_free, args.gpu)
        done[(d_in, W, seed)] = rec
        output["runs"] = [done[t] for t in tasks if t in done]
        atomic_write_json(out_json, output)
        print(
            f"[P5A-S6:{args.slice}] d={d_in} W={W} s={seed} -> cal_MSE={rec['eps_dist_calibrated']:.3e} ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P5A-S6:{args.slice}] PASS ({len(output['runs'])} runs)", flush=True)


if __name__ == "__main__":
    main()
