#!/usr/bin/env python3
"""Zero-training CPU fixed-target small wavelength detuning control (#11).

Evaluates archived float64 physical height arrays (h_eff) across small common
wavelength detunings delta_lambda_nm in {0.0, +0.01, +0.10, -0.10, +1.00} nm while
holding physical mask geometry, layer spacing, n=1.72, and per-index seed target
matrices fixed:
1. open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz at q in {1, 2}
2. open_suite/results_step6/archived_masks_q2/s6_M36_W4_B8_qtr2_s0.npz at q = 2

For each grid q, reports nominal-calibrated frozen gain m0(q), full channel-wise
recalibrated gain m_opt(q), phase-only tracking (|m0| * exp(i * angle(m_opt))),
and amplitude-only tracking (|m_opt| * exp(i * angle(m0))).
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

DEFAULT_DETUNING_NM = (0.0, 0.01, 0.10, -0.10, 1.00)


def _mean_mse(a_t: torch.Tensor, a_est: torch.Tensor, gains: torch.Tensor) -> float:
    diff = a_t - gains[:, None] * a_est
    per_ch = (diff.abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1])
    return float(per_ch.mean().item())


def evaluate_mask_detuning(
    mask_rel: str,
    q_list: list[int],
    detunings_nm: tuple[float, ...],
    device: torch.device,
) -> dict:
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
    wls_nom = make_wavelengths(W, band_width=0.175, lambda_m=lam_m, device=device).to(torch.float64)
    targets_128 = build_target_matrices(W, 25, 25, target_seed=seed, target_mode="polar").to(
        device=device, dtype=torch.complex128
    )
    a_t = targets_128.reshape(W, -1)

    grid_evaluations = []
    for q in q_list:
        res0 = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M_layer,
            wavelengths_f64=wls_nom,
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            Ni_side=5,
            No_side=5,
            q=q,
            device=device,
            n_material=1.72,
        )
        a0 = res0["A_est"].reshape(W, -1)
        m0 = (a_t * a0.conj()).sum(dim=-1) / (a0.abs() ** 2).sum(dim=-1).clamp(min=1e-30)

        rows = []
        for dl_nm in detunings_nm:
            if dl_nm == 0.0:
                res = res0
                a = a0
                m_opt = m0
            else:
                wls = wls_nom + float(dl_nm) * 1e-9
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
                    n_material=1.72,
                )
                a = res["A_est"].reshape(W, -1)
                m_opt = (a_t * a.conj()).sum(dim=-1) / (a.abs() ** 2).sum(dim=-1).clamp(min=1e-30)

            m_phase_only = m0.abs() * torch.exp(1j * torch.angle(m_opt))
            m_amp_only = m_opt.abs() * torch.exp(1j * torch.angle(m0))
            frozen_mse = _mean_mse(a_t, a, m0)
            refit_mse = _mean_mse(a_t, a, m_opt)
            phase_only_mse = _mean_mse(a_t, a, m_phase_only)
            amp_only_mse = _mean_mse(a_t, a, m_amp_only)
            rows.append(
                {
                    "delta_lambda_nm": float(dl_nm),
                    "frozen_mse": frozen_mse,
                    "refit_mse": refit_mse,
                    "phase_only_mse": phase_only_mse,
                    "amp_only_mse": amp_only_mse,
                    "frozen_over_refit": frozen_mse / max(refit_mse, 1e-30),
                    "eta_fov_mean": float(res["eta_fov_mean"]),
                    "eta_coh_mean": float(res["eta_coh_mean"]),
                }
            )
        grid_evaluations.append({"q_eval": int(q), "nominal_mse": rows[0]["refit_mse"], "detunings": rows})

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
        "nominal_wavelengths_nm": [float(x * 1e9) for x in wls_nom],
        "grid_evaluations": grid_evaluations,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--out_path",
        type=Path,
        default=RES_STEP8_DIR / "wavelength_detuning_control.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    specs = [
        ("open_suite/results_step5/archived_masks/m1_M48_W10_Bnone_s0.npz", [1, 2]),
        ("open_suite/results_step6/archived_masks_q2/s6_M36_W4_B8_qtr2_s0.npz", [2]),
    ]

    masks_out = []
    for rel_p, q_list in specs:
        rec = evaluate_mask_detuning(rel_p, q_list, DEFAULT_DETUNING_NM, device)
        masks_out.append(rec)
        for ge in rec["grid_evaluations"]:
            for dr in ge["detunings"]:
                print(
                    f"[DETUNE] {rec['tag']} q={ge['q_eval']} dlam={dr['delta_lambda_nm']:+.2f}nm | "
                    f"frozen={dr['frozen_mse']:.4e} refit={dr['refit_mse']:.4e} "
                    f"phase_only={dr['phase_only_mse']:.4e} amp_only={dr['amp_only_mse']:.4e}",
                    flush=True,
                )

    out = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "n_trained_runs": 0,
        "hostname": socket.gethostname(),
        "device_name": "CPU" if device.type == "cpu" else torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "detunings_nm": list(DEFAULT_DETUNING_NM),
        "notes": (
            "Zero-training CPU forward control holding archived physical height map, n=1.72, "
            "and fixed per-channel target matrices constant while shifting all discrete design "
            "wavelengths by a common offset delta_lambda_nm."
        ),
        "masks": masks_out,
        "total_sec": time.time() - t0,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_path, out)
    print(f"Wrote {args.out_path} in {out['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
