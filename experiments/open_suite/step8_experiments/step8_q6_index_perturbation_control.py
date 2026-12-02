#!/usr/bin/env python3
"""Zero-training fine-grid refractive-index perturbation control (dn = +0.001) on archived masks.

Evaluates archived float64 physical height profiles (h_eff) at n = 1.720 vs n = 1.721 on BOTH
native/training quadrature and q = 6 fine quadrature, with each grid's frozen nominal gain m0(q)
fitted at n = 1.720 on that SAME evaluation grid q:
1. open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz at q in {1, 6}
2. All 4 open_suite/results_step6/archived_masks_q2/s6_M36_W4_*_qtr2_s*.npz at q in {2, 6}
"""

from __future__ import annotations

import argparse
import hashlib
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step8_common import (  # noqa: E402
    OPEN_DIR,
    RES_STEP8_DIR,
    STEP5_DIR,
    atomic_write_json,
    build_target_matrices,
    make_wavelengths,
    timestamp_utc,
)

if str(STEP5_DIR) not in sys.path:
    sys.path.insert(0, str(STEP5_DIR))

from step5_p1_grid_convergence import eval_frozen_on_grid  # noqa: E402
from step5_p6_frozen_gain_and_jacobian_v2 import mse_to_beff  # noqa: E402


def eval_pair_at_q(
    *,
    h_list: list[torch.Tensor],
    K: int,
    M_layer: int,
    wavelengths_f64: torch.Tensor,
    dx_phys: float,
    dil: float,
    dll: float,
    dlo: float,
    targets_128: torch.Tensor,
    q: int,
    device: torch.device,
    dn: float = 0.001,
) -> dict:
    """Evaluate nominal (1.720) vs perturbed (1.720 + dn) on grid q with m0(q) calibrated at n=1.720."""
    res_nom = eval_frozen_on_grid(
        h_list=h_list,
        K=K,
        M_layer=M_layer,
        wavelengths_f64=wavelengths_f64,
        dx_phys=dx_phys,
        dil=dil,
        dll=dll,
        dlo=dlo,
        Ni_side=5,
        No_side=5,
        q=q,
        device=device,
        n_material=1.72,
    )
    res_prt = eval_frozen_on_grid(
        h_list=h_list,
        K=K,
        M_layer=M_layer,
        wavelengths_f64=wavelengths_f64,
        dx_phys=dx_phys,
        dil=dil,
        dll=dll,
        dlo=dlo,
        Ni_side=5,
        No_side=5,
        q=q,
        device=device,
        n_material=1.72 + dn,
    )

    W = int(targets_128.shape[0])
    a_t = targets_128.reshape(W, -1)
    a_nom = res_nom["A_est"].reshape(W, -1)
    a_prt = res_prt["A_est"].reshape(W, -1)

    m_nom = (a_t * a_nom.conj()).sum(dim=-1) / (a_nom.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    m_prt = (a_t * a_prt.conj()).sum(dim=-1) / (a_prt.abs() ** 2).sum(dim=-1).clamp(min=1e-30)

    eps_nom_refit = float((((a_t - m_nom[:, None] * a_nom).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1])).mean().item())
    eps_prt_refit = float((((a_t - m_prt[:, None] * a_prt).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1])).mean().item())
    eps_prt_frozen = float((((a_t - m_nom[:, None] * a_prt).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1])).mean().item())

    return {
        "q_eval": int(q),
        "n_nominal": 1.72,
        "n_perturbed": 1.72 + dn,
        "nominal_refit_mse": eps_nom_refit,
        "perturbed_refit_mse": eps_prt_refit,
        "perturbed_frozen_mse": eps_prt_frozen,
        "frozen_over_refit_perturbed": eps_prt_frozen / max(eps_prt_refit, 1e-30),
        "nominal_eta_fov_mean": float(res_nom["eta_fov_mean"]),
        "perturbed_eta_fov_mean": float(res_prt["eta_fov_mean"]),
        "nominal_eta_coh_mean": float(res_nom["eta_coh_mean"]),
        "perturbed_eta_coh_mean": float(res_prt["eta_coh_mean"]),
    }


def evaluate_mask(mask_rel: str, q_list: list[int], device: torch.device) -> dict:
    root = OPEN_DIR.parent
    mask_path = root / mask_rel
    npz = np.load(mask_path)

    K = int(npz["K"])
    M_layer = int(npz["M_layer"])
    W = int(npz["W"])
    B_val = int(npz["B"])
    B = None if B_val < 0 else B_val
    seed = int(npz["seed"]) if "seed" in npz else 0
    q_train = int(npz["q_train"]) if "q_train" in npz else 1

    h_eff_np = npz["h_eff"].astype(np.float64)
    h_eff_sha256 = hashlib.sha256(h_eff_np.tobytes()).hexdigest()
    h_list = [torch.from_numpy(h_eff_np[i]).to(device=device, dtype=torch.float64) for i in range(K)]

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M_layer * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap
    wls_f64 = make_wavelengths(W, band_width=0.175, lambda_m=lam_m, device=device).to(torch.float64)
    targets_128 = build_target_matrices(W, 25, 25, target_seed=seed, target_mode="polar").to(device=device, dtype=torch.complex128)

    grid_rows = []
    for q in q_list:
        row = eval_pair_at_q(
            h_list=h_list,
            K=K,
            M_layer=M_layer,
            wavelengths_f64=wls_f64,
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            targets_128=targets_128,
            q=q,
            device=device,
            dn=0.001,
        )
        if W == 10 and M_layer == 48 and q == 1:
            row["q1_W10_beff_nominal_fit_curve_perturbed_refit"] = float(mse_to_beff(row["perturbed_refit_mse"]))
            row["q1_W10_beff_nominal_fit_curve_perturbed_frozen"] = float(mse_to_beff(row["perturbed_frozen_mse"]))
        grid_rows.append(row)

    return {
        "tag": mask_path.stem,
        "archived_npz": mask_rel,
        "h_eff_sha256": h_eff_sha256,
        "K": K,
        "M_layer": M_layer,
        "W": W,
        "B": B,
        "q_train": q_train,
        "seed": seed,
        "grid_evaluations": grid_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--out_path",
        type=Path,
        default=RES_STEP8_DIR / "q6_index_perturbation_control.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)

    specs = [
        ("open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz", [1, 6]),
        ("open_suite/results_step6/archived_masks_q2/s6_M36_W4_Bnone_qtr2_s0.npz", [2, 6]),
        ("open_suite/results_step6/archived_masks_q2/s6_M36_W4_B8_qtr2_s0.npz", [2, 6]),
        ("open_suite/results_step6/archived_masks_q2/s6_M36_W4_Bnone_qtr2_s1.npz", [2, 6]),
        ("open_suite/results_step6/archived_masks_q2/s6_M36_W4_B8_qtr2_s1.npz", [2, 6]),
    ]

    masks_out = []
    for rel_p, q_list in specs:
        rec = evaluate_mask(rel_p, q_list, device)
        masks_out.append(rec)
        for gr in rec["grid_evaluations"]:
            print(
                f"[Q6-DN] {rec['tag']:26s} q={gr['q_eval']} | "
                f"nom={gr['nominal_refit_mse']:.6e} pert_refit={gr['perturbed_refit_mse']:.6e} "
                f"pert_froz={gr['perturbed_frozen_mse']:.6e} ratio={gr['frozen_over_refit_perturbed']:.4f}x",
                flush=True,
            )

    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "n_trained_runs": 0,
        "dn_offset": 0.001,
        "hostname": socket.gethostname(),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "notes": (
            "Zero-training forward evaluation comparing n=1.720 vs n=1.721 on archived float64 height arrays. "
            "In every grid row, the frozen nominal gain m0(q) is calibrated at n=1.720 on THAT SAME evaluation grid q."
        ),
        "masks": masks_out,
        "total_sec": time.time() - t0,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_path, out)
    print(f"Wrote {args.out_path} in {out['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
