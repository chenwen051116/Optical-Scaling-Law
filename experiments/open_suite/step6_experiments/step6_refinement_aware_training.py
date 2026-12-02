#!/usr/bin/env python3
"""Step-6 Experiment 3: Quadrature-Refinement-Aware Training (q_train=1 vs q_train=2).

Tests whether training directly on a 2x refined subpixel quadrature grid (q_train=2,
dx=lambda_m/4) suppresses coarse-grid quadrature exploit and separates B=8 vs B=None
at fine physical quadrature q_eval in {1, 2, 4, 6}.

Covers M=36, K=8, W in {4, 8}, B in {None, 8}, q_train in {1, 2}, seeds {0, 1}, 50 epochs.
Evaluates every trained mask across q_eval={1,2,4,6} under BOTH:
- refitted per-channel gains m_opt(q_eval), and
- frozen nominal gain m_train calibrated on q_train.
Saves compact height maps (.npz) under results_step6/archived_masks_q2/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
for p in (str(HERE), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step5_p1_grid_convergence import compute_op_diff, eval_frozen_on_grid  # noqa: E402
from step6_common import (  # noqa: E402
    RES_STEP6_DIR,
    TWO_PI,
    atomic_write_json,
    build_target_matrices,
    ensure_step6_dir,
    make_wavelengths,
    oor,
    polite_wait,
    timestamp_utc,
)


class RefinedDiffractiveNetwork(torch.nn.Module):
    """Differentiable Rayleigh-Sommerfeld open-boundary D2NN at refinement q_train >= 1."""

    def __init__(
        self,
        *,
        K: int,
        M_layer: int,
        W: int,
        B: int | None,
        q_train: int,
        device: torch.device,
        phase_init: str = "zero",
        lam_m: float = 5.5e-7,
    ):
        super().__init__()
        self.K = K
        self.M_layer = M_layer
        self.W = W
        self.B = B
        self.q_train = int(q_train)
        self.Ni_side = 5
        self.No_side = 5
        self.n_material = 1.72
        self.kappa = 0.0
        self.h_base = 0.25 * lam_m
        self.h_max = 1.25 * lam_m

        dx_phys = 0.5 * lam_m
        ap = M_layer * dx_phys
        dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap

        dx_q = dx_phys / float(self.q_train)
        self.M_q = self.q_train * M_layer
        self.S_q = 2 * self.M_q
        self.binning_q = 4 * self.q_train
        self.fov_q = self.Ni_side * self.binning_q
        self.s_ap_q = (self.S_q - self.M_q) // 2
        self.s_fov_q = (self.S_q - self.fov_q) // 2

        wl32 = make_wavelengths(W, band_width=0.175, lambda_m=lam_m, device=device)
        wl64 = wl32.to(torch.float64)
        self.register_buffer("wavelengths", wl32)
        self.register_buffer("H_il", oor.build_transfer_c128("rs_exact", wl64, dil, dx_q, self.M_q, self.S_q).to(torch.complex64))
        self.register_buffer("H_ll", oor.build_transfer_c128("rs_exact", wl64, dll, dx_q, self.M_q, self.S_q).to(torch.complex64))
        self.register_buffer("H_lo", oor.build_transfer_c128("rs_exact", wl64, dlo, dx_q, self.M_q, self.S_q).to(torch.complex64))

        self.layers = torch.nn.ModuleList(
            [oor.DiffractiveLayer(M_layer, self.h_base, self.h_max, phase_init=phase_init, B=B) for _ in range(K)]
        )

    def set_quant_mode(self, mode: str) -> None:
        for layer in self.layers:
            layer.quant_mode = mode

    def forward_chunk(self, inp: torch.Tensor) -> torch.Tensor:
        """inp: (batch, W, 5, 5) complex64 -> (batch, W, 25) complex64."""
        bs = inp.shape[0]
        up = inp.repeat_interleave(self.binning_q, dim=-2).repeat_interleave(self.binning_q, dim=-1)
        field = torch.zeros(bs, self.W, self.S_q, self.S_q, dtype=inp.dtype, device=inp.device)
        s_fov = self.s_fov_q
        field[:, :, s_fov : s_fov + self.fov_q, s_fov : s_fov + self.fov_q] = up

        s_ap = self.s_ap_q
        q = self.q_train
        for i, layer in enumerate(self.layers):
            H_prop = self.H_il if i == 0 else self.H_ll
            field = torch.fft.ifft2(torch.fft.fft2(field) * H_prop[None])
            mod_coarse = layer.get_modulation(self.wavelengths, self.n_material, self.kappa)  # (W, M, M)
            mod_q = mod_coarse if q == 1 else mod_coarse.repeat_interleave(q, dim=-2).repeat_interleave(q, dim=-1)
            cropped = field[:, :, s_ap : s_ap + self.M_q, s_ap : s_ap + self.M_q] * mod_q[None]
            nxt = torch.zeros_like(field)
            nxt[:, :, s_ap : s_ap + self.M_q, s_ap : s_ap + self.M_q] = cropped
            field = nxt

        field = torch.fft.ifft2(torch.fft.fft2(field) * self.H_lo[None])
        crop = field[:, :, s_fov : s_fov + self.fov_q, s_fov : s_fov + self.fov_q]
        out = crop.view(bs, self.W, self.No_side, self.binning_q, self.No_side, self.binning_q).mean(dim=(-3, -1))
        return out.reshape(bs, self.W, 25)


def eval_with_fixed_and_refit(A_true: torch.Tensor, A_est: torch.Tensor, m_train: torch.Tensor) -> dict:
    W = int(A_true.shape[0])
    a_t = A_true.reshape(W, -1)
    a_e = A_est.reshape(W, -1)
    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    m_opt = num / den
    eps_opt = (((a_t - m_opt[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1]))
    eps_frozen = (((a_t - m_train[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1]))
    return {
        "eps_m_opt_mean": float(eps_opt.mean().item()),
        "eps_m_train_mean": float(eps_frozen.mean().item()),
        "m_opt": m_opt,
    }


def run_one(W: int, B: int | None, q_train: int, seed: int, device: torch.device, min_free_gb: float, gpu: int) -> dict:
    polite_wait(gpu, min_free_gb)
    t0 = time.time()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    K, M_layer = 8, 36
    Ni = No = 25
    epochs = 50
    batch_size = 64
    iters_per_epoch = 468
    total_steps = epochs * iters_per_epoch

    net = RefinedDiffractiveNetwork(
        K=K, M_layer=M_layer, W=W, B=B, q_train=q_train, device=device, phase_init="zero"
    ).to(device)
    targets_A = build_target_matrices(W, Ni, No, target_seed=seed, target_mode="polar").to(device)

    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    net.train()
    for _ep in range(epochs):
        for _ in range(iters_per_epoch):
            inp = torch.polar(
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device),
                torch.rand(batch_size, W, Ni, generator=train_gen, device=device) * TWO_PI,
            )
            tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(batch_size, W, 5, 5))
            loss_w = oor.compute_mse_loss(out_c, tgt, No)
            ((alpha * loss_w).sum() / float(W)).backward()
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)

    net.eval()
    net.set_quant_mode("hard")

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M_layer * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap
    wls_f64 = make_wavelengths(W, band_width=0.175, lambda_m=lam_m, device=device).to(torch.float64)

    hv_list = [layer.hv.detach().cpu() for layer in net.layers]
    h_list = []
    for layer in net.layers:
        hl32 = (layer.h_max / 2.0) * (torch.sin(layer.hv.detach().to(torch.float32)) + 1.0)
        if B is not None:
            hl32 = oor.Q_B(hl32, int(B), layer.h_max)
        h_list.append((hl32 + layer.h_base).to(torch.float64))

    b_tag = "Bnone" if B is None else f"B{B}"
    tag = f"s6_M36_W{W}_{b_tag}_qtr{q_train}_s{seed}"
    npz_path = RES_STEP6_DIR / "archived_masks_q2" / f"{tag}.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        hv=np.stack([t.numpy().astype(np.float32) for t in hv_list], axis=0),
        h_eff=np.stack([t.detach().cpu().numpy().astype(np.float64) for t in h_list], axis=0),
        K=np.array(K),
        M_layer=np.array(M_layer),
        W=np.array(W),
        B=np.array(-1 if B is None else int(B)),
        q_train=np.array(q_train),
        seed=np.array(seed),
    )

    tgt_128 = targets_A.to(torch.complex128)
    by_q = {}
    for q_eval in (1, 2, 4, 6):
        tq0 = time.time()
        res_q = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M_layer,
            wavelengths_f64=wls_f64,
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            Ni_side=5,
            No_side=5,
            q=q_eval,
            device=device,
        )
        by_q[q_eval] = {**res_q, "eval_sec": time.time() - tq0}

    # Nominal gain calibrated on q_train
    train_scores = eval_with_fixed_and_refit(tgt_128, by_q[q_train]["A_est"], torch.ones(W, dtype=torch.complex128, device=device))
    m_train = train_scores["m_opt"]
    A_ref = by_q[6]["A_est"]

    q_levels = []
    for q_eval in (1, 2, 4, 6):
        scores = eval_with_fixed_and_refit(tgt_128, by_q[q_eval]["A_est"], m_train)
        diff = compute_op_diff(A_ref, by_q[q_eval]["A_est"])
        q_levels.append({
            "q_eval": q_eval,
            "eps_m_opt_mean": scores["eps_m_opt_mean"],
            "eps_m_train_mean": scores["eps_m_train_mean"],
            "eta_fov_mean": by_q[q_eval]["eta_fov_mean"],
            "eta_coh_mean": by_q[q_eval]["eta_coh_mean"],
            "eval_sec": by_q[q_eval]["eval_sec"],
            **diff,
        })

    return {
        "tag": tag,
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "B": B,
        "q_train": q_train,
        "seed": seed,
        "archived_npz": str(npz_path.relative_to(OPEN_DIR)).replace("\\", "/"),
        "q_levels": q_levels,
        "total_sec": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=[0, 1], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step6_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = RES_STEP6_DIR / f"refinement_aware_training_s{args.seed}.json"

    specs = [
        (W, B, q_tr)
        for q_tr in (1, 2)
        for W in (4, 8)
        for B in (None, 8)
    ]

    existing = {}
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for r in old.get("runs", []):
            existing[r["tag"]] = r

    output = {
        "status": "RUNNING",
        "seed": args.seed,
        "generated_at_utc": timestamp_utc(),
        "runs": [existing[k] for k in sorted(existing.keys())],
    }

    for W, B, q_tr in specs:
        b_tag = "Bnone" if B is None else f"B{B}"
        tag = f"s6_M36_W{W}_{b_tag}_qtr{q_tr}_s{args.seed}"
        if tag in existing:
            print(f"[REF-TRAIN] Skip completed {tag}", flush=True)
            continue
        rec = run_one(W, B, q_tr, args.seed, device, args.min_free_gb, args.gpu)
        existing[tag] = rec
        output["runs"] = [existing[f"s6_M36_W{w}_{('Bnone' if b is None else f'B{b}')}_qtr{q}_s{args.seed}"] for q in (1, 2) for w in (4, 8) for b in (None, 8) if f"s6_M36_W{w}_{('Bnone' if b is None else f'B{b}')}_qtr{q}_s{args.seed}" in existing]
        atomic_write_json(out_path, output)
        q6 = [q for q in rec["q_levels"] if q["q_eval"] == 6][0]
        q_tr_row = [q for q in rec["q_levels"] if q["q_eval"] == q_tr][0]
        print(
            f"[REF-TRAIN] {tag} | MSE(q_tr={q_tr})={q_tr_row['eps_m_opt_mean']:.3e} | "
            f"MSE(q6,m_opt)={q6['eps_m_opt_mean']:.3e} | MSE(q6,m_tr)={q6['eps_m_train_mean']:.3e} | "
            f"opdiff(q_tr->q6)={100.0*q_tr_row['rel_op_diff_global_gain']:.2f}% ({rec['total_sec']:.1f}s)",
            flush=True,
        )

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_path, output)
    print(f"[REF-TRAIN:s{args.seed}] PASS ({len(output['runs'])}/8 runs)", flush=True)


if __name__ == "__main__":
    main()
