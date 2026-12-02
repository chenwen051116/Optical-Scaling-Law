#!/usr/bin/env python3
"""Priority 1: Frozen trained masks evaluated on finer physical grids q in {1, 2, 4, 6}."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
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
    build_target_matrices,
    polite_wait,
    timestamp_utc,
)


def compute_op_diff(A_ref: torch.Tensor, A_q: torch.Tensor) -> dict[str, float]:
    """Gain-aligned relative Frobenius field-operator difference ||A_ref - m A_q||_F / ||A_ref||_F."""
    ref_flat = A_ref.reshape(-1)
    q_flat = A_q.reshape(-1)
    num = (ref_flat * q_flat.conj()).sum()
    den = (q_flat.abs() ** 2).sum().real.clamp(min=1e-30)
    m_glob = num / den
    rel_glob = float(torch.linalg.norm(ref_flat - m_glob * q_flat) / torch.linalg.norm(ref_flat).clamp(min=1e-30))

    r_w = A_ref.reshape(A_ref.shape[0], -1)
    q_w = A_q.reshape(A_q.shape[0], -1)
    num_w = (r_w * q_w.conj()).sum(dim=-1)
    den_w = (q_w.abs() ** 2).sum(dim=-1).real.clamp(min=1e-30)
    m_w = num_w / den_w
    diff_w = r_w - m_w[:, None] * q_w
    rel_per_w = float(torch.sqrt((diff_w.abs() ** 2).sum().real / (r_w.abs() ** 2).sum().real.clamp(min=1e-30)))
    return {
        "rel_op_diff_per_wl_gain": rel_per_w,
        "rel_op_diff_global_gain": rel_glob,
    }


def eval_frozen_on_grid(
    *,
    h_list: list[torch.Tensor],
    K: int,
    M_layer: int,
    wavelengths_f64: torch.Tensor,
    dx_phys: float,
    dil: float,
    dll: float,
    dlo: float,
    Ni_side: int,
    No_side: int,
    q: int,
    device: torch.device,
    n_material: float = 1.72,
    binning: int = 4,
) -> dict:
    """Evaluate fixed piecewise-constant physical masks on q x q subdivided physical pixels."""
    W = int(wavelengths_f64.shape[0])
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    dx_q = dx_phys / float(q)
    M_q = int(q * M_layer)
    S_q = 2 * M_q
    s_ap = (S_q - M_q) // 2
    b_q = binning * q
    fov_q = Ni_side * b_q
    s_fov = (S_q - fov_q) // 2

    eye_in = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, Ni_side, Ni_side)
    x0 = eye_in.repeat_interleave(b_q, dim=-2).repeat_interleave(b_q, dim=-1)
    pad0 = torch.zeros(Ni, S_q, S_q, dtype=torch.complex128, device=device)
    pad0[:, s_fov : s_fov + fov_q, s_fov : s_fov + fov_q] = x0
    p_in_total = float((pad0.abs() ** 2).sum().item())

    h_upsampled = [
        h.to(device=device, dtype=torch.float64).repeat_interleave(q, dim=-2).repeat_interleave(q, dim=-1)
        for h in h_list
    ]

    A_est = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
    eta_fov_ch = torch.zeros(W, dtype=torch.float64)
    eta_coh_ch = torch.zeros(W, dtype=torch.float64)

    with torch.no_grad():
        for w_idx in range(W):
            wl_w = wavelengths_f64[w_idx : w_idx + 1]
            H_il = oor.compute_rs_exact_transfer_c128(wl_w, dil, dx_q, M_q, S_q)[0]
            H_ll = oor.compute_rs_exact_transfer_c128(wl_w, dll, dx_q, M_q, S_q)[0]
            H_lo = oor.compute_rs_exact_transfer_c128(wl_w, dlo, dx_q, M_q, S_q)[0]

            x = pad0.clone()
            for i in range(K):
                H_p = H_il if i == 0 else H_ll
                x = torch.fft.ifft2(torch.fft.fft2(x) * H_p[None])
                phase = (n_material - 1.0) * TWO_PI * h_upsampled[i] / float(wl_w.item())
                mod = torch.polar(torch.ones_like(phase), phase)
                cropped = x[:, s_ap : s_ap + M_q, s_ap : s_ap + M_q] * mod[None]
                x_next = torch.zeros_like(x)
                x_next[:, s_ap : s_ap + M_q, s_ap : s_ap + M_q] = cropped
                x = x_next
            x = torch.fft.ifft2(torch.fft.fft2(x) * H_lo[None])

            fov_field = x[:, s_fov : s_fov + fov_q, s_fov : s_fov + fov_q]
            p_out_total = float((fov_field.abs() ** 2).sum().item())
            eta_fov = p_out_total / p_in_total

            out_cells = fov_field.view(Ni, No_side, b_q, No_side, b_q).mean(dim=(-3, -1)).reshape(Ni, No).T
            eta_coh = float((out_cells.abs() ** 2).sum().item() / float(Ni))
            assert eta_coh <= eta_fov + 1e-11, f"Coherent eta {eta_coh} exceeded FOV eta {eta_fov}"

            A_est[w_idx] = out_cells
            eta_fov_ch[w_idx] = eta_fov
            eta_coh_ch[w_idx] = eta_coh

    return {
        "q": q,
        "A_est": A_est,
        "eta_fov_mean": float(eta_fov_ch.mean().item()),
        "eta_coh_mean": float(eta_coh_ch.mean().item()),
        "eta_fov_per_ch": [float(v) for v in eta_fov_ch.tolist()],
        "eta_coh_per_ch": [float(v) for v in eta_coh_ch.tolist()],
    }


def evaluate_mask_series(
    *,
    tag: str,
    hv_list: list[torch.Tensor],
    B: int | None,
    K: int,
    M_layer: int,
    W: int,
    targets_A: torch.Tensor,
    device: torch.device,
    archive_npz_path: Path | None = None,
    expected_eps_ref: float | None = None,
) -> dict:
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M_layer * dx
    dil = 1.5 * ap
    dll = 0.75 * ap
    dlo = 1.5 * ap
    h_base = 0.25 * lam_m
    h_max = 1.25 * lam_m
    # Match OpenBoundaryDiffractiveNetwork float32 buffer -> float64 eval precision bit-for-bit
    wls = torch.linspace(0.9125 * lam_m, 1.0875 * lam_m, W, dtype=torch.float32, device=device).to(torch.float64)

    h_list = []
    for hv in hv_list:
        hv32 = hv.detach().to(device=device, dtype=torch.float32)
        hl32 = (h_max / 2.0) * (torch.sin(hv32) + 1.0)
        if B is not None:
            hl32 = oor.Q_B(hl32, int(B), h_max)
        h_list.append((hl32 + h_base).to(torch.float64))

    if archive_npz_path is not None:
        archive_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            archive_npz_path,
            hv=np.stack([t.detach().cpu().numpy().astype(np.float32) for t in hv_list], axis=0),
            h_eff=np.stack([t.detach().cpu().numpy().astype(np.float64) for t in h_list], axis=0),
            K=np.array(K),
            M_layer=np.array(M_layer),
            W=np.array(W),
            B=np.array(-1 if B is None else int(B)),
        )

    tgt_dev = targets_A.to(device=device, dtype=torch.complex128)
    by_q = {}
    t0 = time.time()
    for q in (1, 2, 4, 6):
        tq0 = time.time()
        res = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M_layer,
            wavelengths_f64=wls,
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            Ni_side=5,
            No_side=5,
            q=q,
            device=device,
        )
        eps_q, rel_q = oor.compute_transform_errors(tgt_dev, res["A_est"])
        eps_mean = float(eps_q.mean().item())
        if q == 1 and expected_eps_ref is not None:
            rel_err = abs(eps_mean - expected_eps_ref) / max(abs(expected_eps_ref), 1e-30)
            assert rel_err < 1e-10, f"[{tag}] q=1 MSE mismatch: {eps_mean} vs {expected_eps_ref} (rel={rel_err})"
        by_q[q] = {
            "q": q,
            "eps_c128_mean": eps_mean,
            "eps_c128_per_ch": [float(v) for v in eps_q.cpu().tolist()],
            "rel_eps_c128_mean": float(rel_q.mean().item()),
            "eta_fov_mean": res["eta_fov_mean"],
            "eta_coh_mean": res["eta_coh_mean"],
            "eval_sec": time.time() - tq0,
            "A_est": res["A_est"],
        }

    A_ref = by_q[6]["A_est"]
    grid_rows = []
    for q in (1, 2, 4, 6):
        diff = compute_op_diff(A_ref, by_q[q]["A_est"])
        row = {k: v for k, v in by_q[q].items() if k != "A_est"}
        row.update(diff)
        grid_rows.append(row)

    return {
        "tag": tag,
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "B": B,
        "N_params": K * M_layer * M_layer,
        "N_over_D": (K * M_layer * M_layer) / float(2 * 25 * 25 * W),
        "archived_npz": str(archive_npz_path.relative_to(OPEN_DIR)) if archive_npz_path else None,
        "total_sec": time.time() - t0,
        "q_levels": grid_rows,
    }


def run_untrained_sanity(device: torch.device) -> dict:
    """Reproduce exact review diagnostic on M=36, K=8, W=1 (550nm): flat & random 20261120."""
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    M_layer, K = 36, 8
    ap = M_layer * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap
    wls = torch.tensor([lam_m], dtype=torch.float64, device=device)
    h_base, h_max = 0.25 * lam_m, 1.25 * lam_m

    rng_np = np.random.default_rng(20261120)
    hv_rand = torch.from_numpy(rng_np.standard_normal((K, M_layer, M_layer)))
    h_rand = [h_base + 0.5 * h_max * (torch.sin(hv_rand[i]) + 1.0) for i in range(K)]
    h_flat = [torch.full((M_layer, M_layer), 0.875 * lam_m, dtype=torch.float64) for _ in range(K)]

    out = {}
    for label, h_stack in (("flat_plates", h_flat), ("random_20261120", h_rand)):
        by_q = {}
        for q in (1, 2, 4, 6):
            by_q[q] = eval_frozen_on_grid(
                h_list=h_stack,
                K=K,
                M_layer=M_layer,
                wavelengths_f64=wls,
                dx_phys=dx,
                dil=dil,
                dll=dll,
                dlo=dlo,
                Ni_side=5,
                No_side=5,
                q=q,
                device=device,
            )
        rows = {}
        for q in (1, 2, 4, 6):
            d = compute_op_diff(by_q[6]["A_est"], by_q[q]["A_est"])
            rows[str(q)] = {
                "rel_op_diff_pct": 100.0 * d["rel_op_diff_global_gain"],
                "eta_fov": by_q[q]["eta_fov_mean"],
                "eta_coh": by_q[q]["eta_coh_mean"],
            }
        out[label] = rows
    return out


def load_ckpt_and_eval(run_dir: Path, tag: str, archive_npz: Path, device: torch.device) -> dict:
    res_json = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    cfg = res_json["config"]
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    K = int(cfg["K"])
    M_layer = int(cfg["M_layer"])
    W = int(cfg["W"])
    B = cfg.get("B")
    st = ckpt["model"]
    hv_list = [st[f"layers.{i}.hv"].detach().cpu() for i in range(K)]
    targets_A = build_target_matrices(W, 25, 25, int(cfg.get("target_seed", 0)), cfg.get("target_mode", "polar"))
    return evaluate_mask_series(
        tag=tag,
        hv_list=hv_list,
        B=B,
        K=K,
        M_layer=M_layer,
        W=W,
        targets_A=targets_A,
        device=device,
        archive_npz_path=archive_npz,
        expected_eps_ref=float(res_json["metrics"]["eps_c128_mean"]),
    )


def train_b8_and_eval(M_layer: int, W: int, archive_npz: Path, out_dir_json_tag: str, device: torch.device, min_free_gb: float) -> dict:
    polite_wait(0, min_free_gb)
    runner_py = OPEN_DIR / "open_optical_runner.py"
    with tempfile.TemporaryDirectory(prefix=f"s5p1_{M_layer}_{W}_", dir="/tmp") as tmpdir:
        cmd = [
            sys.executable,
            str(runner_py),
            "--run_id", out_dir_json_tag,
            "--out_dir", tmpdir,
            "--K", "8",
            "--M_layer", str(M_layer),
            "--W", str(W),
            "--B", "8",
            "--epochs", "50",
            "--save_checkpoint",
        ]
        subprocess.run(cmd, check=True)
        return load_ckpt_and_eval(Path(tmpdir), out_dir_json_tag, archive_npz, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", choices=["alex", "cagatay"], required=True)
    ap.add_argument("--min_free_gb", type=float, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_free = args.min_free_gb if args.min_free_gb is not None else (24.0 if args.node == "alex" else 14.0)
    res_dir = OPEN_DIR / "results_step5"
    mask_dir = res_dir / "archived_masks"
    out_json = res_dir / f"p1_grid_convergence_{args.node}.json"

    output = {
        "status": "RUNNING",
        "node": args.node,
        "generated_at_utc": timestamp_utc(),
        "cases": [],
    }

    if args.node == "alex":
        polite_wait(0, min_free)
        sanity = run_untrained_sanity(device)
        output["untrained_sanity"] = sanity
        rand_1 = sanity["random_20261120"]["1"]["rel_op_diff_pct"]
        assert abs(rand_1 - 48.68) < 0.25, f"Unexpected untrained q=1 diff: {rand_1}%"
        atomic_write_json(out_json, output)

        for rid, npz_name in [
            ("m1_M36_W4_Bnone_s0", "m1_M36_W4_Bnone_s0.npz"),
            ("m1_M36_W8_Bnone_s0", "m1_M36_W8_Bnone_s0.npz"),
        ]:
            polite_wait(0, min_free)
            rec = load_ckpt_and_eval(OPEN_DIR / "results" / rid, rid, mask_dir / npz_name, device)
            output["cases"].append(rec)
            atomic_write_json(out_json, output)

        for M_layer, W in [(36, 4), (36, 8), (48, 10), (48, 15)]:
            tag = f"s5_p1_M{M_layer}_W{W}_B8_s0"
            rec = train_b8_and_eval(M_layer, W, mask_dir / f"{tag}.npz", tag, device, min_free)
            output["cases"].append(rec)
            atomic_write_json(out_json, output)
    else:
        for rid, npz_name in [
            ("m1_M48_W10_Bnone_s0", "m1_M48_W10_Bnone_s0.npz"),
            ("m1_M48_W15_Bnone_s0", "m1_M48_W15_Bnone_s0.npz"),
        ]:
            polite_wait(0, min_free)
            rec = load_ckpt_and_eval(OPEN_DIR / "results" / rid, rid, mask_dir / npz_name, device)
            output["cases"].append(rec)
            atomic_write_json(out_json, output)

    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_json, output)
    print(f"[P1:{args.node}] PASS ({len(output['cases'])} cases)", flush=True)


if __name__ == "__main__":
    main()
