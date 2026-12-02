#!/usr/bin/env python3
"""Step-7 Experiment 3: Same-Solver Boundary 2x2, Prospective Image Calibration Sizing,
and Narrowband Residual-to-Jacobian Left-Singular-Vector Projection.

Parts:
  --part boundary           4 runs at M=50, K=8, W=16, B=None, seed=0 across (rs_exact, asm) x (ao=0.0, 1.0)
  --part prospective_images Lock calibration-split predictions (train 60k images only) with SHA-256 BEFORE
                            training 2 held-out M=60, W=15, B=8 spatial workloads (mnist & fmnist).
  --part narrowband_proj    Matched K=8, M=36, W=6, B=None broadband (0.175) vs narrowband (0.0227) runs;
                            full float64 SVD of physical-thickness J_perp and energy distribution of the
                            gain-aligned final residual r_hat along left singular vectors U_i.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
STEP6_DIR = OPEN_DIR / "step6_experiments"
for p in (str(HERE), str(STEP6_DIR), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from step5_p5_covariance_transfer import A_N, ALPHA_B, ALPHA_N, predict_tail_aware  # noqa: E402
from step6_jacobian_null_and_common_cut import (  # noqa: E402
    forward_A_from_hlam_f32,
    project_real_block,
)
from step7_common import (  # noqa: E402
    RES_STEP7_DIR,
    TWO_PI,
    atomic_write_json,
    build_network,
    build_target_matrices,
    ensure_step7_dir,
    extract_physical_thicknesses_c64,
    make_wavelengths,
    oor,
    polite_wait,
    timestamp_utc,
)


def run_boundary_2x2(min_free_gb: float, gpu: int) -> dict:
    """Isolate exterior baffle (ao=0.0 vs 1.0) vs kernel (rs_exact vs asm) at M=50, K=8, W=16, B=None."""
    out_path = RES_STEP7_DIR / "same_solver_boundary_2x2.json"
    runner_py = OPEN_DIR / "open_optical_runner.py"
    specs = [
        ("s7_bnd_rs_ao0", "rs_exact", 0.0),
        ("s7_bnd_rs_ao1", "rs_exact", 1.0),
        ("s7_bnd_asm_ao0", "asm", 0.0),
        ("s7_bnd_asm_ao1", "asm", 1.0),
    ]
    done = {}
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for r in old.get("cells", []):
            done[r["run_id"]] = r

    output = {
        "status": "RUNNING",
        "generated_at_utc": timestamp_utc(),
        "config": {"K": 8, "M_layer": 50, "W": 16, "B": None, "pad_factor": 2, "seed": 0, "epochs": 50},
        "cells": [done[r[0]] for r in specs if r[0] in done],
    }

    for rid, prop_mode, ao in specs:
        if rid in done:
            print(f"[S7-BND] Skip completed {rid}", flush=True)
            continue
        polite_wait(gpu, min_free_gb)
        with tempfile.TemporaryDirectory(prefix=f"{rid}_", dir="/tmp" if Path("/tmp").is_dir() else None) as tmpdir:
            cmd = [
                sys.executable,
                str(runner_py),
                "--run_id", rid,
                "--out_dir", tmpdir,
                "--K", "8",
                "--M_layer", "50",
                "--W", "16",
                "--pad_factor", "2",
                "--prop_mode", prop_mode,
                "--aperture_outside", str(ao),
                "--epochs", "50",
                "--seed", "0",
                "--target_seed", "0",
            ]
            subprocess.run(cmd, check=True)
            d = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
        rec = {
            "run_id": rid,
            "prop_mode": prop_mode,
            "aperture_outside": ao,
            "pad_factor": 2,
            "eps_c128_mean": float(d["metrics"]["eps_c128_mean"]),
            "eps_c128_median": float(d["metrics"]["eps_c128_median"]),
            "eta_mean": float(d["metrics"]["eta_mean"]),
            "total_sec": float(d["timing"]["total_sec"]),
        }
        done[rid] = rec
        output["cells"] = [done[r[0]] for r in specs if r[0] in done]
        atomic_write_json(out_path, output)
        print(f"[S7-BND] {rid}: prop={prop_mode} ao={ao} -> eps={rec['eps_c128_mean']:.3e} eta={rec['eta_mean']:.3e}", flush=True)

    cmap = {r["run_id"]: r for r in output["cells"]}
    output["comparisons"] = {
        "rs_exterior_ratio_ao0_over_ao1": cmap["s7_bnd_rs_ao0"]["eps_c128_mean"] / cmap["s7_bnd_rs_ao1"]["eps_c128_mean"],
        "asm_exterior_ratio_ao0_over_ao1": cmap["s7_bnd_asm_ao0"]["eps_c128_mean"] / cmap["s7_bnd_asm_ao1"]["eps_c128_mean"],
        "ao0_solver_ratio_rs_over_asm": cmap["s7_bnd_rs_ao0"]["eps_c128_mean"] / cmap["s7_bnd_asm_ao0"]["eps_c128_mean"],
        "ao1_solver_ratio_rs_over_asm": cmap["s7_bnd_rs_ao1"]["eps_c128_mean"] / cmap["s7_bnd_asm_ao1"]["eps_c128_mean"],
    }
    output["status"] = "PASS"
    output["completed_at_utc"] = timestamp_utc()
    atomic_write_json(out_path, output)
    print(f"[S7-BND] PASS -> {out_path.name}", flush=True)
    return output


def _req_finite_float(row: dict, key: str, rid: str, positive: bool = False) -> float:
    """Extract a required finite float field from a cached observation or lock row."""
    if key not in row:
        raise RuntimeError(f"Cached observation {rid} missing required field {key!r}.")
    val = row[key]
    if val is None or isinstance(val, bool):
        raise RuntimeError(f"Cached observation {rid} has non-numeric field {key!r}={val!r}.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Cached observation {rid} field {key!r}={val!r} is not float-convertible.") from exc
    if not math.isfinite(fval):
        raise RuntimeError(f"Cached observation {rid} has non-finite field {key!r}={val!r}.")
    if positive and fval <= 0.0:
        raise RuntimeError(f"Cached observation {rid} requires positive {key!r}, got {fval!r}.")
    return fval


def verify_prospective_lock_and_cache(
    lock_path: Path,
    out_path: Path | None,
    locked_rows: list[dict],
    manifest_meta: dict,
    lock_sha256: str,
    source_runs_dir: Path | None = None,
) -> tuple[dict, str, list[dict], bool, dict]:
    """Validate an existing v1 or v2 prospective lock and any cached observations against expected rows."""
    existing_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    existing_rows = existing_lock.get("locked_prospective_predictions", [])
    stored_hash = existing_lock.get("lock_sha256")

    expected_v1_rows = [{k: v for k, v in r.items() if k != "seed"} for r in locked_rows]
    hash_v1 = hashlib.sha256(json.dumps(expected_v1_rows, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    existing_v1_hash = hashlib.sha256(
        json.dumps(existing_rows, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()

    existing_meta_v2 = {
        "manifest_version": existing_lock.get("manifest_version"),
        "calibration_split": existing_lock.get("calibration_split"),
        "coefficients": existing_lock.get("coefficients"),
        "locked_prospective_predictions": existing_rows,
    }
    hash_v2 = hashlib.sha256(json.dumps(existing_meta_v2, indent=2, sort_keys=True).encode("utf-8")).hexdigest()

    is_valid_v1 = (
        existing_lock.get("manifest_version") is None
        and stored_hash == hash_v1
        and existing_v1_hash == stored_hash
        and existing_rows == expected_v1_rows
    )
    is_valid_v2 = (
        existing_lock.get("manifest_version") == manifest_meta.get("manifest_version")
        and stored_hash == lock_sha256
        and hash_v2 == lock_sha256
    )
    if not (is_valid_v1 or is_valid_v2):
        raise RuntimeError(
            f"Existing prospective lock {lock_path} failed integrity verification! "
            f"(stored={stored_hash}, existing_v1_hash={existing_v1_hash}, expected_v1={hash_v1}, "
            f"existing_v2_hash={hash_v2}, expected_v2={lock_sha256})."
        )

    active_lock_hash = stored_hash
    active_by_id: dict[str, dict] = {}
    for lrow in existing_rows:
        lrid = lrow.get("run_id")
        if not isinstance(lrid, str) or not lrid:
            raise RuntimeError(f"Invalid run_id in locked manifest: {lrid!r}")
        if lrid in active_by_id:
            raise RuntimeError(f"Duplicate run_id={lrid!r} inside locked manifest {lock_path}.")
        active_by_id[lrid] = lrow

    existing_obs: dict[str, dict] = {}
    seen_rids: set[str] = set()
    if out_path is not None and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        top_hash = old.get("lock_sha256")
        if top_hash is None or top_hash != active_lock_hash:
            raise RuntimeError(
                f"Observation cache {out_path} has top-level lock_sha256={top_hash} != {active_lock_hash}."
            )
        for r in old.get("prospective_new_runs", []):
            if is_valid_v2:
                obs_hash = r.get("lock_sha256")
                if obs_hash != active_lock_hash:
                    raise RuntimeError(
                        f"Cached observation {r.get('run_id')} lacks matching per-row lock_sha256 "
                        f"({obs_hash} != {active_lock_hash})."
                    )
            else:
                obs_hash = r.get("lock_sha256") or top_hash
                if obs_hash != active_lock_hash:
                    raise RuntimeError(
                        f"Cached v1 observation {r.get('run_id')} has lock_sha256={obs_hash} != {active_lock_hash}."
                    )
            rid = r.get("run_id")
            if not isinstance(rid, str) or not rid:
                raise RuntimeError(f"Cached observation missing valid string run_id: {rid!r}.")
            if rid in seen_rids:
                raise RuntimeError(f"Duplicate cached observation run_id={rid!r} in {out_path}.")
            seen_rids.add(rid)
            if rid not in active_by_id:
                raise RuntimeError(f"Cached observation run_id={rid} is not in locked manifest.")
            lrow = active_by_id[rid]
            for fld in ("dataset", "M_layer", "W", "B"):
                if r.get(fld) != lrow.get(fld):
                    raise RuntimeError(f"Cached observation {rid} field {fld} mismatch ({r.get(fld)} != {lrow.get(fld)}).")

            locked_preds: dict[str, float] = {}
            for pfld in ("pred_dpr", "pred_full_d25", "pred_tail_aware"):
                locked_v = _req_finite_float(lrow, pfld, f"lock:{rid}", positive=True)
                obs_pred_v = _req_finite_float(r, pfld, rid, positive=True)
                if abs(obs_pred_v - locked_v) > max(1e-12, 1e-9 * abs(locked_v)):
                    raise RuntimeError(f"Cached observation {rid} prediction {pfld} mismatch against lock.")
                locked_preds[pfld] = locked_v

            eps_obs = _req_finite_float(r, "eps_obs", rid, positive=True)
            ratio_pairs = (
                ("obs_over_dpr", "pred_dpr"),
                ("obs_over_full_d25", "pred_full_d25"),
                ("obs_over_tail_aware", "pred_tail_aware"),
            )
            for rfld, pfld in ratio_pairs:
                stored_ratio = _req_finite_float(r, rfld, rid, positive=True)
                exp_ratio = eps_obs / locked_preds[pfld]
                if abs(stored_ratio - exp_ratio) > max(1e-12, 1e-9 * abs(exp_ratio)):
                    raise RuntimeError(
                        f"Cached observation {rid} ratio {rfld}={stored_ratio} != eps_obs/{pfld}={exp_ratio}."
                    )

            cand_paths: list[Path] = []
            if isinstance(r.get("source_result_path"), str) and r["source_result_path"]:
                srp = Path(r["source_result_path"])
                cand_paths.append(srp if srp.is_absolute() else (lock_path.parent / srp))
            if source_runs_dir is not None:
                cand_paths.append(source_runs_dir / rid / "result.json")
            cand_paths.append(out_path.parent / rid / "result.json")
            for res_p in cand_paths:
                if res_p.is_file():
                    raw_run = json.loads(res_p.read_text(encoding="utf-8"))
                    ni_side = int(raw_run["config"]["Ni_side"])
                    raw_obs = float(raw_run["metrics"]["eps_dist_c128_mean"]) / float(ni_side * ni_side)
                    if abs(eps_obs - raw_obs) > max(1e-12, 1e-9 * abs(raw_obs)):
                        raise RuntimeError(
                            f"Cached observation {rid} eps_obs={eps_obs} disagrees with {res_p} metric {raw_obs}."
                        )
                    break

            existing_obs[rid] = r

    return existing_lock, active_lock_hash, existing_rows, is_valid_v2, existing_obs


def run_prospective_images(min_free_gb: float, gpu: int) -> dict:
    """Lock calibration-split (train-only) predictions BEFORE training M=60, W=15 spatial workloads."""
    out_path = RES_STEP7_DIR / "prospective_image_sizing.json"
    lock_path = RES_STEP7_DIR / "prospective_image_predictions_locked.json"
    runner_py = OPEN_DIR / "open_optical_runner.py"

    # 1. Estimate eigenvalues strictly from the calibration (train) split ONLY before locking.
    # Evaluation-split spectra (eval_eigenvalues / eval_pr_rank) are computed AFTER locking for diagnostics.
    cal_only_stats = {}
    for dist in ("mnist_spatial", "fmnist_spatial", "fmnist_pca_complex"):
        tr_c, cal_meta = oor.build_image_train_pool_only(dist, 5)
        cal_only_stats[dist] = {
            "n_calibration": int(tr_c.shape[0]),
            "cal_pr_rank": float(cal_meta["effective_rank_pr"]),
            "cal_eigenvalues": [float(v) for v in cal_meta["eigenvalues"]],
        }

    # 2. Build expected prospective manifest & write lock ONCE (never overwrite on resume!)
    new_specs = [
        ("s7_prosp_mnist_spatial_M60_W15_B8", "mnist_spatial", 60, 15, 8, 0),
        ("s7_prosp_fmnist_spatial_M60_W15_B8", "fmnist_spatial", 60, 15, 8, 0),
    ]
    locked_rows = []
    for rid, dist, M_layer, W, B, run_seed in new_specs:
        N_p = 8 * M_layer * M_layer
        d_pr = cal_only_stats[dist]["cal_pr_rank"]
        nd_pr = N_p / (2.0 * d_pr * 25.0 * W)
        nd_full = N_p / (2.0 * 25.0 * 25.0 * W)
        pred_dpr = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_pr)))
        pred_full_d25 = min(1.0 / 3.0, 10.0 ** (A_N - ALPHA_N * math.log10(nd_full)))
        tail = predict_tail_aware(N_p, W, 25, B, cal_only_stats[dist]["cal_eigenvalues"])
        locked_rows.append({
            "run_id": rid,
            "dataset": dist,
            "M_layer": M_layer,
            "W": W,
            "B": B,
            "seed": run_seed,
            "Phi_spec_raw": 0.175 * 8.0 * M_layer / float(W),
            "cal_pr_rank": d_pr,
            "pred_dpr": pred_dpr,
            "pred_full_d25": pred_full_d25,
            **tail,
        })

    manifest_meta = {
        "manifest_version": 2,
        "calibration_split": "train_fields_disjoint_from_test_eval",
        "coefficients": {"A_N": A_N, "ALPHA_N": ALPHA_N, "ALPHA_B": ALPHA_B},
        "locked_prospective_predictions": locked_rows,
    }
    canonical_lock = json.dumps(manifest_meta, indent=2, sort_keys=True)
    lock_sha256 = hashlib.sha256(canonical_lock.encode("utf-8")).hexdigest()

    if lock_path.is_file():
        lock_doc, active_lock_hash, active_rows, _is_v2, existing_obs = verify_prospective_lock_and_cache(
            lock_path, out_path, locked_rows, manifest_meta, lock_sha256
        )
        print(f"[S7-PROSP] Verified existing immutable lock: sha256={active_lock_hash[:16]}", flush=True)
    else:
        lock_doc = {
            "locked_at_utc": timestamp_utc(),
            "lock_sha256": lock_sha256,
            "manifest_version": manifest_meta["manifest_version"],
            "calibration_split": manifest_meta["calibration_split"],
            "coefficients": manifest_meta["coefficients"],
            "calibration_stats": cal_only_stats,
            "locked_prospective_predictions": locked_rows,
        }
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(lock_doc, f, indent=2)
            f.write("\n")
        active_lock_hash = lock_sha256
        active_rows = locked_rows
        existing_obs = {}
        print(f"[S7-PROSP] Created exclusive write-once prospective lock BEFORE training: sha256={active_lock_hash[:16]}", flush=True)

    # 3. Read evaluation spectra AFTER lock creation/verification for post-lock diagnostics only
    cal_stats = {}
    for dist in ("mnist_spatial", "fmnist_spatial", "fmnist_pca_complex"):
        _tr_c, te_c, test_meta = oor.build_image_field_pools(dist, 5)
        evals_cal = cal_only_stats[dist]["cal_eigenvalues"]
        evals_test = [float(v) for v in test_meta["eigenvalues"]]
        max_rel_eig_diff = max(
            abs(a - b) / max(abs(b), 1e-12) for a, b in zip(evals_cal, evals_test)
        )
        cal_stats[dist] = {
            **cal_only_stats[dist],
            "n_evaluation": int(te_c.shape[0]),
            "eval_pr_rank": float(test_meta["effective_rank_pr"]),
            "eval_eigenvalues": evals_test,
            "max_rel_eig_diff_cal_vs_eval": max_rel_eig_diff,
        }

    # 4. Resume ONLY verified observations checked by verify_prospective_lock_and_cache above
    scored_new = []
    for lrow in active_rows:
        rid = lrow["run_id"]
        if rid in existing_obs and existing_obs[rid].get("eps_obs") is not None:
            scored_new.append(existing_obs[rid])
            print(f"[S7-PROSP] Skip verified {rid} (lock={active_lock_hash[:12]})", flush=True)
            continue
        polite_wait(gpu, min_free_gb)
        with tempfile.TemporaryDirectory(prefix=f"{rid}_", dir="/tmp" if Path("/tmp").is_dir() else None) as tmpdir:
            cmd = [
                sys.executable,
                str(runner_py),
                "--run_id", rid,
                "--out_dir", tmpdir,
                "--K", "8",
                "--M_layer", str(lrow["M_layer"]),
                "--W", str(lrow["W"]),
                "--B", str(lrow["B"]),
                "--input_dist", lrow["dataset"],
                "--seed", str(lrow.get("seed", 0)),
                "--target_seed", str(lrow.get("seed", 0)),
                "--epochs", "50",
            ]
            subprocess.run(cmd, check=True)
            d = json.loads((Path(tmpdir) / "result.json").read_text(encoding="utf-8"))
        obs = float(d["metrics"]["eps_dist_c128_mean"]) / 25.0
        scored = {
            **lrow,
            "lock_sha256": active_lock_hash,
            "eps_obs": obs,
            "eta_mean": float(d["metrics"]["eta_mean"]),
            "obs_over_dpr": obs / lrow["pred_dpr"],
            "obs_over_full_d25": obs / lrow["pred_full_d25"],
            "obs_over_tail_aware": obs / lrow["pred_tail_aware"],
            "total_sec": float(d["timing"]["total_sec"]),
        }
        scored_new.append(scored)
        print(
            f"[S7-PROSP] {rid}: obs={obs:.3e} | full={scored['pred_full_d25']:.3e} ({scored['obs_over_full_d25']:.3f}x) "
            f"| tail={scored['pred_tail_aware']:.3e} ({scored['obs_over_tail_aware']:.3f}x) | dpr={scored['obs_over_dpr']:.1f}x",
            flush=True,
        )

    output = {
        "status": "PASS",
        "generated_at_utc": lock_doc["locked_at_utc"],
        "completed_at_utc": timestamp_utc(),
        "lock_sha256": active_lock_hash,
        "calibration_stats": cal_stats,
        "prospective_new_runs": scored_new,
    }
    atomic_write_json(out_path, output)
    print(f"[S7-PROSP] PASS -> {out_path.name}", flush=True)
    return output


def run_narrowband_projection(device: torch.device, min_free_gb: float, gpu: int) -> dict:
    """Measure E=50 target residual projection onto left singular vectors U of physical J_perp."""
    out_path = RES_STEP7_DIR / "narrowband_residual_projection.json"
    K, M, W = 8, 36, 6
    Ni = No = 25
    Ni_side = No_side = 5
    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    S = 2 * M
    binning = 4
    ap = M * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap

    eye = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, Ni_side, No_side)
    fov = No_side * binning
    s_fov = (S - fov) // 2
    ups = eye.repeat_interleave(binning, dim=-2).repeat_interleave(binning, dim=-1)
    eye_embed_128 = torch.zeros(Ni, 1, S, S, dtype=torch.complex128, device=device)
    eye_embed_128[:, :, s_fov : s_fov + fov, s_fov : s_fov + fov] = ups
    eye_embed_32 = eye_embed_128.to(torch.complex64)

    runs = []
    for bw_label, bw in [("broadband", 0.175), ("narrowband", 0.0227)]:
        polite_wait(gpu, min_free_gb)
        t0 = time.time()
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)

        net = build_network(K=K, M_layer=M, W=W, B=None, band_width=bw, phase_init="zero", device=device)
        targets_A = build_target_matrices(W, Ni, No, target_seed=0, target_mode="polar").to(device)
        train_gen = torch.Generator(device=device).manual_seed(0)
        opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50 * 468)
        alpha = torch.ones(W, device=device)
        wref = W // 2

        net.train()
        for _ep in range(50):
            for _ in range(468):
                inp = torch.polar(
                    torch.rand(64, W, Ni, generator=train_gen, device=device),
                    torch.rand(64, W, Ni, generator=train_gen, device=device) * TWO_PI,
                )
                tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
                opt.zero_grad()
                out_c = net.forward_chunk(inp.reshape(64, W, Ni_side, Ni_side), 0, W).reshape(64, W, No)
                loss_w = oor.compute_mse_loss(out_c, tgt, No)
                ((alpha * loss_w).sum() / float(W)).backward()
                opt.step()
                scheduler.step()
                oor.update_alpha(alpha, loss_w.detach(), wref)

        net.eval()
        A_est128, _ = oor.probe_matrix_c128(net, W, Ni, No, 16, device)
        T128 = targets_A.to(torch.complex128)
        eps_ch, _ = oor.compute_transform_errors(T128, A_est128)

        # Construct gain-aligned final residual vector r_vec = T_w - m_opt_w * A_w
        # Notice <r_w, A_w>_R = 0 and <r_w, i A_w>_R = 0 by exact optimality of m_opt_w!
        t_flat = T128.reshape(W, -1)
        a_flat = A_est128.reshape(W, -1)
        m_opt = (t_flat * a_flat.conj()).sum(dim=-1) / (a_flat.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
        r_c = t_flat - m_opt[:, None] * a_flat
        r_real = torch.cat([r_c.real, r_c.imag], dim=-1).reshape(-1).to(torch.float64)
        r_hat = r_real / torch.linalg.vector_norm(r_real).clamp(min=1e-30)

        # Build physical-thickness J_raw & gain-projected J_perp (same coordinates as Step 6)
        h_eff = extract_physical_thicknesses_c64(net, quantized=False)
        h_lam_flat = torch.cat([(t.to(device=device, dtype=torch.float64) / lam_m).reshape(-1) for t in h_eff]).to(torch.float32)

        wl_f32 = make_wavelengths(W, band_width=bw, lambda_m=lam_m, device=device)
        wl_f64 = wl_f32.to(torch.float64)
        H_il = oor.build_transfer_c128("rs_exact", wl_f64, dil, dx, M, S).to(torch.complex64)
        H_ll = oor.build_transfer_c128("rs_exact", wl_f64, dll, dx, M, S).to(torch.complex64)
        H_lo = oor.build_transfer_c128("rs_exact", wl_f64, dlo, dx, M, S).to(torch.complex64)

        def fn_vec(hv: torch.Tensor) -> torch.Tensor:
            vec, _ = forward_A_from_hlam_f32(
                hv,
                K=K,
                M=M,
                S=S,
                Ni_side=Ni_side,
                No_side=No_side,
                binning=binning,
                n_material=1.72,
                lam_m=lam_m,
                wl_f32=wl_f32,
                H_il=H_il,
                H_ll=H_ll,
                H_lo=H_lo,
                eye_embed=eye_embed_32,
            )
            return vec

        _, A0_c64 = forward_A_from_hlam_f32(
            h_lam_flat,
            K=K,
            M=M,
            S=S,
            Ni_side=Ni_side,
            No_side=No_side,
            binning=binning,
            n_material=1.72,
            lam_m=lam_m,
            wl_f32=wl_f32,
            H_il=H_il,
            H_ll=H_ll,
            H_lo=H_lo,
            eye_embed=eye_embed_32,
        )

        n_rows = 2 * W * No * Ni
        n_cols = K * M * M
        J_raw = torch.func.jacrev(fn_vec, chunk_size=128)(h_lam_flat).detach()
        J_perp = project_real_block(A0_c64.detach(), J_raw.view(W, 2 * No * Ni, n_cols)).reshape(n_rows, n_cols)

        s_raw = torch.linalg.svdvals(J_raw.to(torch.float32)).to(torch.float64)
        smax_raw = float(s_raw[0].item())

        # Full left singular vectors U (7500 x 7500) of J_perp in float64
        J_perp_64 = J_perp.to(torch.float64)
        del J_raw, J_perp
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        U, S_perp, _ = torch.linalg.svd(J_perp_64, full_matrices=False)
        coeffs = U.T @ r_hat
        e_modes = coeffs ** 2  # sums to ~1.0 inside orthogonal complement of gain space
        rel_s = S_perp / smax_raw

        # Verify r_hat projection norm matches ~1.0 and gain tangent overlap is negligible
        r_blocks = project_real_block(a_flat, r_real.view(W, 2 * No * Ni)).reshape(-1)
        orth_frac = float((torch.linalg.vector_norm(r_blocks) / torch.linalg.vector_norm(r_real)).item())

        # Effective dimensionality outside gain tangent space (D_rows - 2*W exact zeros)
        d_eff_space = float(n_rows - 2 * W)
        buckets = {}
        for label, lo, hi in [
            ("ge_1e1", 1e-1, float("inf")),
            ("1e2_to_1e1", 1e-2, 1e-1),
            ("1e3_to_1e2", 1e-3, 1e-2),
            ("1e4_to_1e3", 1e-4, 1e-3),
            ("lt_1e4", 0.0, 1e-4),
            ("lt_1e1", 0.0, 1e-1),
            ("lt_1e2", 0.0, 1e-2),
            ("lt_1e3", 0.0, 1e-3),
            ("ge_1e2", 1e-2, float("inf")),
        ]:
            if label in ("lt_1e4", "lt_1e1", "lt_1e2", "lt_1e3"):
                # Exclude the exact 2*W zero gain-null modes at the end so comparison to D - 2W is fair
                mask_nontriv = (torch.arange(n_rows, device=device) < (n_rows - 2 * W))
                mask = (rel_s < hi) & mask_nontriv
                gain_e = float(e_modes[~mask_nontriv].sum().item())
            else:
                mask = (rel_s >= lo) & (rel_s < hi)
                gain_e = 0.0
            n_modes = int(mask.sum().item())
            e_frac = float(e_modes[mask].sum().item())
            iso_frac = float(n_modes) / d_eff_space
            buckets[label] = {
                "n_modes": n_modes,
                "residual_energy_frac": e_frac,
                "isotropic_expectation_frac": iso_frac,
                "enrichment_vs_isotropic": e_frac / max(iso_frac, 1e-30),
            }

        # Top-k / bottom-k half split (modes >= median index vs < median index among D - 2W)
        half = (n_rows - 2 * W) // 2
        e_top_half = float(e_modes[:half].sum().item())
        e_bot_half = float(e_modes[half : n_rows - 2 * W].sum().item())
        e_bot_quarter = float(e_modes[3 * (n_rows - 2 * W) // 4 : n_rows - 2 * W].sum().item())
        e_gain_2W = float(e_modes[n_rows - 2 * W :].sum().item())

        rayleigh = float(torch.linalg.vector_norm(J_perp_64.T @ r_hat).item() / smax_raw)
        weighted_rel_sigma = float(torch.sqrt((e_modes * (rel_s ** 2)).sum()).item())

        del U, S_perp, J_perp_64
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rec = {
            "bw_label": bw_label,
            "band_width": bw,
            "K": K,
            "M_layer": M,
            "W": W,
            "B": None,
            "D_rows": n_rows,
            "N_params": n_cols,
            "eps_c128_mean": float(eps_ch.mean().item()),
            "sigma_max_raw": smax_raw,
            "rank_common_1e1": int((rel_s > 1e-1).sum().item()),
            "rank_common_1e2": int((rel_s > 1e-2).sum().item()),
            "rank_common_1e3": int((rel_s > 1e-3).sum().item()),
            "r_hat_orth_to_gain_norm_frac": orth_frac,
            "gain_2W_leak_energy": e_gain_2W,
            "rayleigh_norm_grad_over_smax": rayleigh,
            "rms_weighted_rel_sigma": weighted_rel_sigma,
            "e_top_half_modes": e_top_half,
            "e_bottom_half_modes": e_bot_half,
            "e_bottom_quarter_modes": e_bot_quarter,
            "buckets": buckets,
            "total_sec": time.time() - t0,
        }
        runs.append(rec)
        print(
            f"[S7-NBPROJ] {bw_label:10s} eps={rec['eps_c128_mean']:.3e} | rank1e2={rec['rank_common_1e2']} | "
            f"bot_half={e_bot_half:.4f} (bot_qtr={e_bot_quarter:.4f}) | "
            f"lt_1e2={buckets['lt_1e2']['residual_energy_frac']:.4f} (iso={buckets['lt_1e2']['isotropic_expectation_frac']:.4f}, "
            f"{buckets['lt_1e2']['enrichment_vs_isotropic']:.2f}x) | rayleigh={rayleigh:.4e}",
            flush=True,
        )

    output = {
        "status": "PASS",
        "generated_at_utc": timestamp_utc(),
        "completed_at_utc": timestamp_utc(),
        "runs": runs,
    }
    atomic_write_json(out_path, output)
    print(f"[S7-NBPROJ] PASS -> {out_path.name}", flush=True)
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["boundary", "prospective_images", "narrowband_proj"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    args = ap.parse_args()

    ensure_step7_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.part == "boundary":
        run_boundary_2x2(args.min_free_gb, args.gpu)
    elif args.part == "prospective_images":
        run_prospective_images(args.min_free_gb, args.gpu)
    else:
        run_narrowband_projection(device, args.min_free_gb, args.gpu)


if __name__ == "__main__":
    main()
