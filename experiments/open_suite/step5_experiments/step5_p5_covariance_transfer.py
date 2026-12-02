#!/usr/bin/env python3
"""Priority 5: Shared-subspace control across wavelengths (5A) & parameter-free tail-mass natural-image predictor (5B)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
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

# Frozen Step 1-2 law parameters from PREREGISTERED_PREDICTIONS.json
A_N = -3.892009231496852
ALPHA_N = 2.754727322807301
ALPHA_B = 1.8288989049662285


def predict_tail_aware(N: int, W: int, No: int, B: int, eigenvalues: list[float]) -> dict:
    """Parameter-free min_d predictor trading off capacity error on top-d modes vs discarded tail variance."""
    eigs = sorted([max(0.0, float(v)) for v in eigenvalues], reverse=True)
    tot = max(sum(eigs), 1e-30)
    best = None
    for d in range(1, len(eigs) + 1):
        ret_frac = sum(eigs[:d]) / tot
        tail_frac = sum(eigs[d:]) / tot
        D_eff = 2.0 * float(d) * float(No) * float(W)
        nd = float(N) / D_eff
        log_eps = A_N - ALPHA_N * math.log10(max(nd, 1e-12)) - ALPHA_B * (B - 8) * math.log10(2.0)
        cap_mse = min(1.0 / 3.0, 10.0 ** log_eps)
        total_mse = ret_frac * cap_mse + (1.0 / 3.0) * tail_frac
        if best is None or total_mse < best["pred_tail_aware"]:
            best = {
                "optimal_d": d,
                "retained_var_frac": ret_frac,
                "tail_var_frac": tail_frac,
                "cap_mse_d": cap_mse,
                "pred_tail_aware": total_mse,
            }
    return best


def run_shared_subspace(d_in: int, W: int, device: torch.device, min_free_gb: float) -> dict:
    polite_wait(0, min_free_gb)
    t0 = time.time()
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    K, M_layer, B = 8, 48, 8
    Ni = No = 25
    Ni_side = No_side = 5
    epochs = 50
    batch_size = 64
    iters_per_epoch = 468
    total_steps = epochs * iters_per_epoch
    chunk_size = 16

    net = build_network(K=K, M_layer=M_layer, W=W, B=B, device=device, phase_init="zero")
    targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar")
    targets_A_dev = targets_A.to(device)

    # One common orthonormal subspace shared identically across all W wavelengths
    rng_q = torch.Generator(device="cpu").manual_seed(2_000_000)
    G_q = torch.randn(Ni, d_in, generator=rng_q) + 1j * torch.randn(Ni, d_in, generator=rng_q)
    Q_shared, _ = torch.linalg.qr(G_q)  # (25, d_in)
    Q_basis_dev = Q_shared[None].expand(W, -1, -1).contiguous().to(device)
    Q128 = Q_shared.to(torch.complex128)
    sigma_shared = torch.matmul(Q128, Q128.mH) / 3.0

    train_gen = torch.Generator(device=device).manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    net.train()
    for _ep in range(1, epochs + 1):
        for _ in range(iters_per_epoch):
            z = torch.polar(
                torch.rand(batch_size, W, d_in, generator=train_gen, device=device),
                torch.rand(batch_size, W, d_in, generator=train_gen, device=device) * TWO_PI,
            )
            inp = torch.einsum("wnk,bwk->bwn", Q_basis_dev, z)
            tgt = torch.einsum("woi,bwi->bwo", targets_A_dev, inp)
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
        targets_A_dev.to(torch.complex128), A_est, sigma_shared
    )
    eps_dist_cal = float(eps_dist_ch.mean().item()) / float(Ni)
    rel_check = float(rel_dist_ch.mean().item()) / 3.0

    D_eff = 2 * d_in * No * W
    N_p = K * M_layer * M_layer
    return {
        "run_id": f"s5_p5a_shared_Q_d{d_in}_M48_W{W}_B8",
        "subspace_mode": "shared_across_wavelengths",
        "d_in": d_in,
        "W": W,
        "M_layer": M_layer,
        "K": K,
        "B": B,
        "N_over_D_eff": N_p / float(D_eff),
        "phi_spec_eff": (0.175 * K * M_layer / float(W)) * (Ni / float(d_in)),
        "eps_dist_raw": float(eps_dist_ch.mean().item()),
        "eps_dist_calibrated": eps_dist_cal,
        "rel_dist_over_3": rel_check,
        "eta_fov_mean": float(eta_fov.mean().item()),
        "eta_coh_mean": float(eta_coh.mean().item()),
        "total_sec": time.time() - t0,
    }


def run_heldout_image(input_dist: str, M_layer: int, W: int, min_free_gb: float) -> dict:
    polite_wait(0, min_free_gb)
    runner_py = OPEN_DIR / "open_optical_runner.py"
    rid = f"s5_p5b_{input_dist}_M{M_layer}_W{W}_B8"
    with tempfile.TemporaryDirectory(prefix=f"{rid}_", dir="/tmp") as tmpdir:
        cmd = [
            sys.executable,
            str(runner_py),
            "--run_id", rid,
            "--out_dir", tmpdir,
            "--K", "8",
            "--M_layer", str(M_layer),
            "--W", str(W),
            "--B", "8",
            "--input_dist", input_dist,
            "--epochs", "50",
        ]
        subprocess.run(cmd, check=True)
        d = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
    obs = float(d["metrics"]["eps_dist_c128_mean"]) / 25.0
    eigs = d["cov_meta"]["eigenvalues"]
    tail = predict_tail_aware(d["derived"]["N_params"], W, 25, 8, eigs)
    return {
        "run_id": rid,
        "input_dist": input_dist,
        "M_layer": M_layer,
        "W": W,
        "N_params": d["derived"]["N_params"],
        "eps_dist_calibrated": obs,
        "d_pr": d["cov_meta"]["effective_rank_pr"],
        "eta_mean": d["metrics"]["eta_mean"],
        "total_sec": d["timing"]["total_sec"],
        **tail,
        "obs_over_tail_pred": obs / tail["pred_tail_aware"],
    }


def evaluate_archived_15_image_runs() -> list[dict]:
    merged = OPEN_DIR / "results" / "merged"
    rows = []
    for rf in sorted(merged.glob("m5_*_M48_W*_B8/result.json")):
        rid = rf.parent.name
        if not any(tag in rid for tag in ("mnist_spatial", "fmnist_spatial", "fmnist_pca_complex")):
            continue
        d = json.loads(rf.read_text(encoding="utf-8"))
        c = d["config"]
        obs = float(d["metrics"]["eps_dist_c128_mean"]) / 25.0
        N_p = int(d["derived"]["N_params"])
        W = int(c["W"])
        d_pr = float(d["cov_meta"]["effective_rank_pr"])
        nd_pr = N_p / (2.0 * d_pr * 25.0 * W)
        pred_dpr = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_pr)))
        tail = predict_tail_aware(N_p, W, 25, 8, d["cov_meta"]["eigenvalues"])
        rows.append({
            "run_id": rid,
            "dataset": c["input_dist"],
            "W": W,
            "eps_obs": obs,
            "pred_dpr_naive": pred_dpr,
            "obs_over_naive": obs / pred_dpr,
            **tail,
            "obs_over_tail_pred": obs / tail["pred_tail_aware"],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["d5_and_images", "d10"], required=True)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (24.0 if args.part == "d5_and_images" else 14.0)
    out_json = OPEN_DIR / "results_step5" / f"p5_covariance_transfer_{args.part}.json"

    output = {
        "status": "RUNNING",
        "part": args.part,
        "generated_at_utc": timestamp_utc(),
        "shared_subspace_runs": [],
        "heldout_image_runs": [],
        "archived_15_image_tail_eval": [],
    }

    if args.part == "d5_and_images":
        for W in (45, 65):
            rec = run_shared_subspace(5, W, device, min_free)
            output["shared_subspace_runs"].append(rec)
            atomic_write_json(out_json, output)
            print(f"[P5A:d5] W={W} -> cal_MSE={rec['eps_dist_calibrated']:.3e}", flush=True)
        for dist, M_layer, W in [("fmnist_pca_complex", 60, 15), ("fmnist_pca_complex", 60, 22), ("mnist_spatial", 60, 22)]:
            rec = run_heldout_image(dist, M_layer, W, min_free)
            output["heldout_image_runs"].append(rec)
            atomic_write_json(out_json, output)
            print(f"[P5B] {rec['run_id']}: obs={rec['eps_dist_calibrated']:.3e} vs tail_pred={rec['pred_tail_aware']:.3e}", flush=True)
    else:
        output["archived_15_image_tail_eval"] = evaluate_archived_15_image_runs()
        atomic_write_json(out_json, output)
        for W in (22, 46):
            rec = run_shared_subspace(10, W, device, min_free)
            output["shared_subspace_runs"].append(rec)
            atomic_write_json(out_json, output)
            print(f"[P5A:d10] W={W} -> cal_MSE={rec['eps_dist_calibrated']:.3e}", flush=True)

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P5:{args.part}] PASS", flush=True)


if __name__ == "__main__":
    main()
