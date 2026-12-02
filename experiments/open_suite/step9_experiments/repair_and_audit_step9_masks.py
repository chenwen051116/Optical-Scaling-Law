#!/usr/bin/env python3
"""Repair Step-9 archived .npz phase-height arrays on CUDA and audit q=1..4 on CPU.

Background (#2/#1 of SCIENTIFIC_REVIEW_STEP9_757_RUNS_ZH.md):
  During the initial Step-9 archive export, hv (float32) was moved to CPU before
  torch.sin() + oor.Q_B(), creating 1-bin float32 rounding flips vs. the RTX 4090
  CUDA scoring pass (637/73,728 on s9a_M96_W4_B8_s601; 2,330/41,472 on s9d_fov6_M72_W8_B8_s601).
  This script:
    1. Reads the legacy CPU h_eff digest from each .npz (or preserves an existing
       legacy_cpu_h_eff_sha256 tag if already repaired).
    2. Recomputes h_eff (float64) and integer height_codes (int32) from hv (float32) on
       RTX 4090 CUDA, matching open_optical_runner.py evaluation.
    3. Atomically updates both .npz archives with hv, CUDA h_eff, height_codes,
       wavelengths (float64), legacy_cpu_h_eff_sha256, and export_device metadata.
    4. Invokes a clean CPU-only subprocess (CUDA_VISIBLE_DEVICES='') to verify q=1
       forward MSE & eta_FOV parity (< 1e-11) against step9_prospective_scaling.json
       and evaluates q in {1, 2, 3, 4} (refitted & frozen q=1 gain, plus consecutive
       operator drift 1->2, 2->3, 3->4).
    5. Writes open_suite/results_step9/step9_archived_masks_audit.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
for p in (str(HERE), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import open_optical_runner as oor  # noqa: E402
from step5_p1_grid_convergence import build_target_matrices, compute_op_diff, eval_frozen_on_grid  # noqa: E402

MASK_IDS = ("s9a_M96_W4_B8_s601", "s9d_fov6_M72_W8_B8_s601")


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _quantize_from_hv(hv_f32: np.ndarray, B: int, lam_m: float, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    h_base = 0.25 * lam_m
    h_max = 1.25 * lam_m
    levels = 2 ** B
    step = h_max / float(levels)
    hv_t = torch.from_numpy(np.ascontiguousarray(hv_f32)).to(device=device, dtype=torch.float32)
    h_eff_list = []
    code_list = []
    for i in range(hv_t.shape[0]):
        hl = (h_max / 2.0) * (torch.sin(hv_t[i]) + 1.0)
        hl_q = oor.Q_B(hl, B, h_max)
        codes = torch.clamp(torch.round(hl_q / step), 0, levels - 1).to(torch.int32).cpu().numpy()
        h_eff = (hl_q + h_base).to(torch.float64).cpu().numpy()
        code_list.append(codes)
        h_eff_list.append(h_eff)
    return np.stack(h_eff_list, axis=0).astype(np.float64), np.stack(code_list, axis=0).astype(np.int32)


def _eval_mask_q1_and_grid(
    *,
    h_eff_f64: np.ndarray,
    row: dict,
    q_levels: tuple[int, ...],
    torch_threads: int = 4,
) -> dict:
    torch.set_num_threads(torch_threads)
    cfg = row["config"]
    geo = row["derived"]
    lam = float(cfg["lambda_m"])
    dx = 0.5 * lam
    ni = int(cfg["Ni_side"])
    no = int(cfg["No_side"])
    W = int(cfg["W"])
    K = int(cfg["K"])
    M = int(cfg["M_layer"])
    wls = torch.tensor(row["per_channel"]["wavelengths"], dtype=torch.float64)
    target = build_target_matrices(W, ni * ni, no * no, int(cfg["target_seed"]), str(cfg["target_mode"])).to(torch.complex128)
    h_list = [torch.from_numpy(np.ascontiguousarray(h_eff_f64[i])).to(dtype=torch.float64, device="cpu") for i in range(K)]

    by_q: dict[int, dict] = {}
    A_by_q: dict[int, torch.Tensor] = {}
    m_q1_opt: torch.Tensor | None = None

    for q in q_levels:
        t0 = time.time()
        res = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M,
            wavelengths_f64=wls,
            dx_phys=dx,
            dil=lam * float(geo["dil_lam"]),
            dll=lam * float(geo["dll_lam"]),
            dlo=lam * float(geo["dlo_lam"]),
            Ni_side=ni,
            No_side=no,
            q=int(q),
            device=torch.device("cpu"),
        )
        A_q = res["A_est"]
        A_by_q[int(q)] = A_q
        eps_ch, _rel_ch = oor.compute_transform_errors(target, A_q)
        a_t = target.reshape(W, -1)
        a_e = A_q.reshape(W, -1)
        m_opt = (a_t * a_e.conj()).sum(dim=-1) / (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
        if int(q) == 1:
            m_q1_opt = m_opt.clone()
        assert m_q1_opt is not None
        diff_q1 = (a_t - m_q1_opt[:, None] * a_e).abs() ** 2
        eps_frozen_ch = diff_q1.sum(dim=-1).real / float(a_t.shape[-1])
        by_q[int(q)] = {
            "q_eval": int(q),
            "refit_mse_mean": float(eps_ch.mean().item()),
            "refit_mse_per_wl": [float(v) for v in eps_ch.tolist()],
            "frozen_q1_gain_mse_mean": float(eps_frozen_ch.mean().item()),
            "frozen_q1_gain_mse_per_wl": [float(v) for v in eps_frozen_ch.tolist()],
            "eta_fov_mean": float(res["eta_fov_mean"]),
            "eta_coh_mean": float(res["eta_coh_mean"]),
            "eta_fov_per_wl": list(res["eta_fov_per_ch"]),
            "eta_coh_per_wl": list(res["eta_coh_per_ch"]),
            "eval_sec_cpu": float(time.time() - t0),
        }

    consecutive_drifts = {}
    for qa, qb in zip(q_levels[:-1], q_levels[1:]):
        consecutive_drifts[f"q{qa}_to_q{qb}"] = compute_op_diff(A_by_q[int(qb)], A_by_q[int(qa)])
    if 1 in A_by_q and 4 in A_by_q:
        consecutive_drifts["q1_to_q4"] = compute_op_diff(A_by_q[4], A_by_q[1])

    rec_eps = float(row["metrics"]["eps_c128_mean"])
    rec_eta = float(row["metrics"]["eta_mean"])
    rec_eps_ch = [float(v) for v in row["per_channel"]["eps_c128"]]
    q1 = by_q[1]
    return {
        "q1_parity": {
            "recorded_mse_mean": rec_eps,
            "replayed_mse_mean": q1["refit_mse_mean"],
            "abs_mse_diff": abs(q1["refit_mse_mean"] - rec_eps),
            "max_per_wl_mse_diff": max(abs(a - b) for a, b in zip(q1["refit_mse_per_wl"], rec_eps_ch)),
            "recorded_eta_fov_mean": rec_eta,
            "replayed_eta_fov_mean": q1["eta_fov_mean"],
            "abs_eta_fov_diff": abs(q1["eta_fov_mean"] - rec_eta),
        },
        "by_q": {str(q): by_q[int(q)] for q in q_levels},
        "consecutive_op_drifts": consecutive_drifts,
        "q4_over_q1_refit_ratio": float(by_q[max(q_levels)]["refit_mse_mean"] / rec_eps),
    }


def _cpu_worker(project_root: Path, out_json: Path, torch_threads: int) -> None:
    s9_path = project_root / "open_suite" / "results_step9" / "step9_prospective_scaling.json"
    s9_data = json.loads(s9_path.read_text(encoding="utf-8"))
    by_id = {r["run_id"]: r for r in s9_data["runs"]}
    mask_dir = project_root / "open_suite" / "results_step9" / "archived_masks"

    out_masks = {}
    for mid in MASK_IDS:
        row = by_id[mid]
        cfg = row["config"]
        B = int(cfg["B"])
        lam_m = float(cfg["lambda_m"])
        h_base = 0.25 * lam_m
        step = (1.25 * lam_m) / float(2 ** B)
        npz_p = mask_dir / f"{mid}.npz"
        with np.load(npz_p) as z:
            hv_f32 = np.ascontiguousarray(z["hv"], dtype=np.float32)
            h_eff_f64 = np.ascontiguousarray(z["h_eff"], dtype=np.float64)
            codes_i32 = np.ascontiguousarray(z["height_codes"], dtype=np.int32)
            legacy_sha = str(z["legacy_cpu_h_eff_sha256"].item()) if "legacy_cpu_h_eff_sha256" in z else None

        # Verify codes match h_eff lattice cleanly
        idx_calc = np.round((h_eff_f64 - h_base) / step).astype(np.int32)
        assert np.array_equal(idx_calc, codes_i32), f"{mid}: height_codes mismatch vs h_eff"

        # Recompute legacy CPU q=1 error from hv
        h_cpu_legacy, codes_cpu_legacy = _quantize_from_hv(hv_f32, B, lam_m, torch.device("cpu"))
        changed_bins = int((codes_cpu_legacy != codes_i32).sum())
        changed_mag = np.abs(codes_cpu_legacy - codes_i32)
        max_step_delta = int(changed_mag.max()) if changed_mag.size else 0

        legacy_eval = _eval_mask_q1_and_grid(h_eff_f64=h_cpu_legacy, row=row, q_levels=(1,), torch_threads=torch_threads)
        repaired_eval = _eval_mask_q1_and_grid(h_eff_f64=h_eff_f64, row=row, q_levels=(1, 2, 3, 4), torch_threads=torch_threads)

        p1 = repaired_eval["q1_parity"]
        assert p1["abs_mse_diff"] < 1e-11, f"{mid}: q=1 MSE diff {p1['abs_mse_diff']} >= 1e-11"
        assert p1["max_per_wl_mse_diff"] < 1e-10, f"{mid}: q=1 per-wl diff >= 1e-10"
        assert p1["abs_eta_fov_diff"] < 1e-10, f"{mid}: q=1 eta_fov diff >= 1e-10"

        out_masks[mid] = {
            "run_id": mid,
            "K": int(cfg["K"]),
            "M_layer": int(cfg["M_layer"]),
            "W": int(cfg["W"]),
            "B": B,
            "fov_side": int(cfg["Ni_side"]),
            "n_cells": int(hv_f32.size),
            "changed_bins_cuda_vs_cpu": changed_bins,
            "max_bin_delta_cuda_vs_cpu": max_step_delta,
            "legacy_cpu_h_eff_sha256": legacy_sha or _sha256_bytes(h_cpu_legacy),
            "repaired_cuda_h_eff_sha256": _sha256_bytes(h_eff_f64),
            "height_codes_sha256": _sha256_bytes(codes_i32),
            "legacy_cpu_q1_mse_mean": legacy_eval["by_q"]["1"]["refit_mse_mean"],
            "legacy_cpu_over_recorded_ratio": float(legacy_eval["by_q"]["1"]["refit_mse_mean"] / float(row["metrics"]["eps_c128_mean"])),
            **repaired_eval,
        }
        print(
            f"[CPU AUDIT PASS] {mid} | changed={changed_bins}/{hv_f32.size} | "
            f"q1_diff={p1['abs_mse_diff']:.3e} | q4_refit={repaired_eval['by_q']['4']['refit_mse_mean']:.6e} "
            f"({repaired_eval['q4_over_q1_refit_ratio']:.1f}x q1)",
            flush=True,
        )

    payload = {
        "schema_version": "step9_archived_masks_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_dtype": "complex128",
        "eval_device": "cpu",
        "masks": out_masks,
    }
    _atomic_write_json(out_json, payload)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=Path, default=OPEN_DIR.parent)
    ap.add_argument("--torch_threads", type=int, default=4)
    ap.add_argument("--cpu_worker", action="store_true")
    ap.add_argument("--audit_only", action="store_true", help="Skip CUDA repair rewrite and run CPU q=1..4 audit on existing .npz files")
    args = ap.parse_args()

    root = args.project_root.resolve()
    res_dir = root / "open_suite" / "results_step9"
    audit_json = res_dir / "step9_archived_masks_audit.json"

    if args.cpu_worker:
        _cpu_worker(root, audit_json, args.torch_threads)
        return

    if not args.audit_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to repair Step-9 archived masks matching RTX 4090 scoring")
        s9_data = json.loads((res_dir / "step9_prospective_scaling.json").read_text(encoding="utf-8"))
        by_id = {r["run_id"]: r for r in s9_data["runs"]}
        dev = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        for mid in MASK_IDS:
            row = by_id[mid]
            cfg = row["config"]
            B = int(cfg["B"])
            lam_m = float(cfg["lambda_m"])
            npz_p = res_dir / "archived_masks" / f"{mid}.npz"
            with np.load(npz_p) as z:
                hv_f32 = np.ascontiguousarray(z["hv"], dtype=np.float32)
                old_h = np.ascontiguousarray(z["h_eff"], dtype=np.float64)
                legacy_sha = str(z["legacy_cpu_h_eff_sha256"].item()) if "legacy_cpu_h_eff_sha256" in z else _sha256_bytes(old_h)

            h_cuda, codes_cuda = _quantize_from_hv(hv_f32, B, lam_m, dev)
            wls = np.asarray(row["per_channel"]["wavelengths"], dtype=np.float64)

            tmp_npz = npz_p.with_name(npz_p.stem + ".tmp.npz")
            np.savez_compressed(
                tmp_npz,
                hv=hv_f32,
                h_eff=h_cuda,
                height_codes=codes_cuda,
                wavelengths=wls,
                K=np.array(int(cfg["K"])),
                M_layer=np.array(int(cfg["M_layer"])),
                W=np.array(int(cfg["W"])),
                B=np.array(B),
                seed=np.array(int(cfg["seed"])),
                Ni_side=np.array(int(cfg["Ni_side"])),
                No_side=np.array(int(cfg["No_side"])),
                band_width=np.array(float(cfg["band_width"])),
                legacy_cpu_h_eff_sha256=np.array(legacy_sha),
                export_device=np.array("cuda"),
                export_gpu_name=np.array(gpu_name),
            )
            os.replace(tmp_npz, npz_p)
            print(
                f"[CUDA REPAIR] {mid} ({gpu_name}) | legacy_sha={legacy_sha[:12]} | "
                f"cuda_sha={_sha256_bytes(h_cuda)[:12]} | codes_sha={_sha256_bytes(codes_cuda)[:12]}",
                flush=True,
            )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--project_root",
        str(root),
        "--torch_threads",
        str(args.torch_threads),
        "--cpu_worker",
    ]
    subprocess.run(cmd, env=env, check=True)

    doc = json.loads(audit_json.read_text(encoding="utf-8"))
    if not args.audit_only:
        doc["repaired_on_gpu"] = torch.cuda.get_device_name(0)
        _atomic_write_json(audit_json, doc)
    print(f"[STEP9 MASK AUDIT] Wrote {audit_json}", flush=True)


if __name__ == "__main__":
    main()
