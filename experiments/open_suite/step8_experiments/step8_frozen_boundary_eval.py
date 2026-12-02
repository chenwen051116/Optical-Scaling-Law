#!/usr/bin/env python3
"""Step-8B: Frozen-Mask Boundary Cross-Solver & Box-Size Audit + Untrained Uniform-Stack Padding Check.

Addresses Step-7 Review Sec. 2:
1. Re-trains the 4 M=50, K=8, W=16, B=None, seed=0 boundary cells:
     (rs_exact, asm) x (ao=0.0, 1.0) at pad_factor=2
   preserving physical thickness profiles in compact .npz format under
   results_step8/archived_boundary_masks/ (and saving zero .pt files locally).
2. Evaluates each of the 4 frozen masks across BOTH solvers (rs_exact, asm) x
   both exteriors (ao=0.0, 1.0) x three box sizes (pad in {2, 4, 6}), PLUS
   bl_asm (ao=0.0, pad in {4, 6}) = 14 frozen cross-evaluations per mask.
3. Also reproduces the untrained uniform-stack M=50, K=8 single-wavelength padding
   check (2M -> 4M -> 6M) under opaque (ao=0.0) vs transparent truncated-RS (ao=1.0).
"""

from __future__ import annotations

import argparse
import hashlib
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
for p in (str(HERE), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step8_common import (  # noqa: E402
    RES_STEP8_DIR,
    atomic_write_json,
    build_network,
    build_target_matrices,
    extract_physical_thicknesses_c64,
    oor,
    polite_wait,
    timestamp_utc,
)


def rel_op_diff_gain_aligned(A_ref: torch.Tensor, A_test: torch.Tensor) -> dict[str, float]:
    """Gain-aligned relative Frobenius difference ||A_ref - m A_test||_F / ||A_ref||_F."""
    rf = A_ref.reshape(-1)
    tf = A_test.reshape(-1)
    num = (rf * tf.conj()).sum()
    den = (tf.abs() ** 2).sum().real.clamp(min=1e-30)
    m_glob = num / den
    rel_glob = float(torch.linalg.vector_norm(rf - m_glob * tf) / torch.linalg.vector_norm(rf).clamp(min=1e-30))

    rw = A_ref.reshape(A_ref.shape[0], -1)
    tw = A_test.reshape(A_test.shape[0], -1)
    mw = (rw * tw.conj()).sum(dim=-1) / (tw.abs() ** 2).sum(dim=-1).real.clamp(min=1e-30)
    dw = rw - mw[:, None] * tw
    rel_pw = float(torch.sqrt((dw.abs() ** 2).sum().real / (rw.abs() ** 2).sum().real.clamp(min=1e-30)))
    return {
        "rel_op_diff_per_wl_gain": rel_pw,
        "rel_op_diff_global_gain": rel_glob,
    }


def extract_npz_from_checkpoint(ckpt_path: Path, npz_path: Path, run_id: str, prop_mode: str, ao: float) -> list[torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"]
    lam_m = 5.5e-7
    h_base = 0.25 * lam_m
    h_max = 1.25 * lam_m
    K = 8
    hv_list = [sd[f"layers.{i}.hv"].to(torch.float32) for i in range(K)]
    # Match DiffractiveLayer.get_thickness().to(torch.float64) exact float32->float64 parity
    h_list = [((h_max / 2.0) * (torch.sin(hv) + 1.0) + h_base).to(torch.float64) for hv in hv_list]

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        hv=np.stack([t.numpy().astype(np.float32) for t in hv_list], axis=0),
        h_eff=np.stack([t.numpy().astype(np.float64) for t in h_list], axis=0),
        K=np.array(K),
        M_layer=np.array(50),
        W=np.array(16),
        B=np.array(-1),
        seed=np.array(0),
        prop_mode=np.array(prop_mode),
        aperture_outside=np.array(ao),
    )
    return h_list


def eval_mask_across_solvers(
    *,
    run_id: str,
    trained_prop: str,
    trained_ao: float,
    trained_eps: float,
    trained_eta: float,
    h_list_cpu: list[torch.Tensor],
    device: torch.device,
) -> dict:
    K, M, W = 8, 50, 16
    Ni = No = 25
    net = build_network(
        K=K,
        M_layer=M,
        W=W,
        B=None,
        device=device,
        prop_mode=trained_prop,
        pad_factor=2,
        aperture_outside=trained_ao,
    )
    h_dev = [t.to(device=device, dtype=torch.float64) for t in h_list_cpu]
    targets_128 = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device=device, dtype=torch.complex128)

    grid_specs = []
    for pm in ("rs_exact", "asm"):
        for ao in (0.0, 1.0):
            for pf in (2, 4, 6):
                grid_specs.append((pm, ao, pf))
    for pf in (4, 6):
        grid_specs.append(("bl_asm", 0.0, pf))

    A_cache = {}
    evals = []
    for pm, ao, pf in grid_specs:
        A_est, eta_fov = oor.probe_matrix_c128(
            net, W, Ni, No, 16, device,
            prop_mode=pm, pad_factor=pf, aperture_outside=ao, custom_thicknesses=h_dev,
        )
        eps_ch, rel_ch = oor.compute_transform_errors(targets_128, A_est)
        eta_coh = (A_est.abs() ** 2).sum(dim=(-2, -1)).cpu().to(torch.float64) / float(Ni)
        A_cache[(pm, ao, pf)] = A_est
        evals.append({
            "prop_mode": pm,
            "aperture_outside": float(ao),
            "pad_factor": int(pf),
            "sim_size": int(pf * M),
            "eps_c128_mean": float(eps_ch.mean().item()),
            "rel_eps_c128_mean": float(rel_ch.mean().item()),
            "eta_fov_mean": float(eta_fov.mean().item()),
            "eta_coh_mean": float(eta_coh.mean().item()),
        })

    A_ref_rs6 = A_cache[("rs_exact", 0.0, 6)]
    for row in evals:
        key = (row["prop_mode"], row["aperture_outside"], row["pad_factor"])
        row["diff_vs_rs_ao0_pad6"] = rel_op_diff_gain_aligned(A_ref_rs6, A_cache[key])

    # Same-solver box expansion diffs
    box_diffs = {}
    for pm in ("rs_exact", "asm"):
        for ao in (0.0, 1.0):
            box_diffs[f"{pm}_ao{int(ao)}_2M_to_4M"] = rel_op_diff_gain_aligned(
                A_cache[(pm, ao, 4)], A_cache[(pm, ao, 2)]
            )
            box_diffs[f"{pm}_ao{int(ao)}_4M_to_6M"] = rel_op_diff_gain_aligned(
                A_cache[(pm, ao, 6)], A_cache[(pm, ao, 4)]
            )
    box_diffs["bl_asm_ao0_4M_to_6M"] = rel_op_diff_gain_aligned(
        A_cache[("bl_asm", 0.0, 6)], A_cache[("bl_asm", 0.0, 4)]
    )

    native_key = (trained_prop, trained_ao, 2)
    native_row = [r for r in evals if (r["prop_mode"], r["aperture_outside"], r["pad_factor"]) == native_key][0]
    parity_rel = abs(native_row["eps_c128_mean"] - trained_eps) / max(trained_eps, 1e-30)

    return {
        "run_id": run_id,
        "trained_prop_mode": trained_prop,
        "trained_aperture_outside": float(trained_ao),
        "trained_pad_factor": 2,
        "trained_eps_c128_mean": float(trained_eps),
        "trained_eta_mean": float(trained_eta),
        "native_reprobe_eps_c128_mean": native_row["eps_c128_mean"],
        "native_reprobe_parity_rel_diff": parity_rel,
        "h_eff_sha256": hashlib.sha256(np.stack([t.numpy().astype(np.float64) for t in h_list_cpu]).tobytes()).hexdigest(),
        "box_expansion_diffs": box_diffs,
        "cross_evaluations": evals,
    }


def run_uniform_untrained_padding_check(device: torch.device) -> dict:
    """Single-wavelength untrained uniform M=50, K=8 check across 2M -> 4M -> 6M (opaque vs transparent)."""
    K, M, W = 8, 50, 1
    Ni = No = 25
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    wl64 = torch.tensor([lam_m], dtype=torch.float32, device=device)
    net = oor.OpenBoundaryDiffractiveNetwork(
        K=K, M_layer=M, Ni_side=5, No_side=5, wavelengths=wl64,
        dx=dx, n_material=1.72, kappa=0.0, h_base=0.25 * lam_m, h_max=1.25 * lam_m,
        phase_init="zero", B=None, dil=37.5 * lam_m, dll=18.75 * lam_m, dlo=37.5 * lam_m,
        prop_mode="rs_exact", pad_factor=2, aperture_outside=0.0,
    ).to(device)
    h_uniform = [torch.full((M, M), 0.875 * lam_m, dtype=torch.float64, device=device) for _ in range(K)]

    out = {"config": {"K": K, "M_layer": M, "W": W, "lambda_m": lam_m, "dil_lam": 37.5, "dll_lam": 18.75, "dlo_lam": 37.5}}
    for pm in ("rs_exact", "asm"):
        for ao in (0.0, 1.0):
            A_by_pf = {}
            etas = {}
            for pf in (2, 4, 6):
                A_p, eta_p = oor.probe_matrix_c128(
                    net, W, Ni, No, 16, device,
                    prop_mode=pm, pad_factor=pf, aperture_outside=ao, custom_thicknesses=h_uniform,
                )
                A_by_pf[pf] = A_p
                etas[f"pad{pf}"] = float(eta_p.mean().item())
            d24 = rel_op_diff_gain_aligned(A_by_pf[4], A_by_pf[2])
            d46 = rel_op_diff_gain_aligned(A_by_pf[6], A_by_pf[4])
            out[f"{pm}_ao{int(ao)}"] = {
                "eta_fov": etas,
                "diff_2M_to_4M": d24["rel_op_diff_global_gain"],
                "diff_4M_to_6M": d46["rel_op_diff_global_gain"],
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["rs", "asm", "all"], default="all")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    RES_STEP8_DIR.mkdir(parents=True, exist_ok=True)
    mask_dir = RES_STEP8_DIR / "archived_boundary_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    runner_py = OPEN_DIR / "open_optical_runner.py"

    all_specs = [
        ("s8_bnd_rs_ao0", "rs_exact", 0.0),
        ("s8_bnd_rs_ao1", "rs_exact", 1.0),
        ("s8_bnd_asm_ao0", "asm", 0.0),
        ("s8_bnd_asm_ao1", "asm", 1.0),
    ]
    if args.slice == "rs":
        specs = [s for s in all_specs if s[1] == "rs_exact"]
    elif args.slice == "asm":
        specs = [s for s in all_specs if s[1] == "asm"]
    else:
        specs = all_specs

    suffix = "" if args.slice == "all" else f"_{args.slice}"
    out_path = RES_STEP8_DIR / f"frozen_boundary_cross_eval{suffix}.json"

    t0 = time.time()
    masks_results = []
    for rid, pm, ao in specs:
        polite_wait(args.gpu, args.min_free_gb)
        with tempfile.TemporaryDirectory(prefix=f"{rid}_", dir="/tmp") as tmpdir:
            cmd = [
                sys.executable,
                str(runner_py),
                "--run_id", rid,
                "--out_dir", tmpdir,
                "--K", "8",
                "--M_layer", "50",
                "--W", "16",
                "--pad_factor", "2",
                "--prop_mode", pm,
                "--aperture_outside", str(ao),
                "--epochs", "50",
                "--seed", "0",
                "--target_seed", "0",
                "--save_checkpoint",
            ]
            subprocess.run(cmd, check=True)
            d = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
            trained_eps = float(d["metrics"]["eps_c128_mean"])
            trained_eta = float(d["metrics"]["eta_mean"])
            npz_path = mask_dir / f"{rid}.npz"
            h_list_cpu = extract_npz_from_checkpoint(Path(tmpdir) / "last.pt", npz_path, rid, pm, ao)

        rec = eval_mask_across_solvers(
            run_id=rid,
            trained_prop=pm,
            trained_ao=ao,
            trained_eps=trained_eps,
            trained_eta=trained_eta,
            h_list_cpu=h_list_cpu,
            device=device,
        )
        masks_results.append(rec)
        print(f"[S8B] {rid}: trained_eps={trained_eps:.4e}, parity_diff={rec['native_reprobe_parity_rel_diff']:.2e}", flush=True)

    untrained_check = None
    if args.slice in ("rs", "all"):
        untrained_check = run_uniform_untrained_padding_check(device)
        print(
            f"[S8B] Untrained uniform M=50 K=8 RS padding: "
            f"ao0(2M->4M={untrained_check['rs_exact_ao0']['diff_2M_to_4M']:.2e}, 4M->6M={untrained_check['rs_exact_ao0']['diff_4M_to_6M']:.2e}) | "
            f"ao1(2M->4M={untrained_check['rs_exact_ao1']['diff_2M_to_4M']*100:.2f}%, 4M->6M={untrained_check['rs_exact_ao1']['diff_4M_to_6M']*100:.2f}%)",
            flush=True,
        )

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "n_trained_runs": len(masks_results),
        "total_sec": time.time() - t0,
        "masks": masks_results,
        "untrained_uniform_stack_padding": untrained_check,
    }
    atomic_write_json(out_path, out)
    print(f"[S8B] PASS -> {out_path.name} ({out['total_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
