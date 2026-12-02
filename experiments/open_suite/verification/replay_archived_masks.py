#!/usr/bin/env python3
"""Independently replay archived .npz phase-mask height maps against RS-exact quadrature JSONs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _setup_imports(root: Path) -> None:
    open_dir = root / "open_suite"
    for p in (str(open_dir), str(open_dir / "step5_experiments")):
        if p not in sys.path:
            sys.path.insert(0, p)


def eval_q_chunked(
    *,
    eval_frozen_on_grid,
    h_list: list[torch.Tensor],
    K: int,
    M_layer: int,
    wls: torch.Tensor,
    dx: float,
    dil: float,
    dll: float,
    dlo: float,
    q: int,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    """Channel-by-channel complex128 replay to keep CPU memory bounded on q=6."""
    W = int(wls.shape[0])
    A_parts, fov_list, coh_list = [], [], []
    for w in range(W):
        res = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M_layer,
            wavelengths_f64=wls[w : w + 1],
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            Ni_side=5,
            No_side=5,
            q=q,
            device=device,
        )
        A_parts.append(res["A_est"])
        fov_list.append(float(res["eta_fov_mean"]))
        coh_list.append(float(res["eta_coh_mean"]))
    return torch.cat(A_parts, dim=0), float(np.mean(fov_list)), float(np.mean(coh_list))


def verify_npz_case(case: dict, mask_path: Path, q_levels: list[int], device: torch.device, oor, build_target_matrices, eval_frozen_on_grid, compute_op_diff) -> dict:
    npz = np.load(mask_path)
    K = int(npz["K"])
    M = int(npz["M_layer"])
    W = int(npz["W"])
    B_val = int(npz["B"])
    B = None if B_val < 0 else B_val
    seed = int(npz["seed"]) if "seed" in npz else 0
    assert K == int(case["K"]) and M == int(case["M_layer"]) and W == int(case["W"])

    h_base, h_max = 0.25 * 5.5e-7, 1.25 * 5.5e-7
    h_eff = [torch.from_numpy(npz["h_eff"][i]).to(dtype=torch.float64, device=device) for i in range(K)]
    hv = [torch.from_numpy(npz["hv"][i]).to(dtype=torch.float32, device=device) for i in range(K)]

    # Verify h_eff matches quantized/continuous formula from hv bit-for-bit (allowing 1-bin float32 tie flip at k+0.5)
    max_h_err = 0.0
    max_lattice_err = 0.0
    for i in range(K):
        hl = (h_max / 2.0) * (torch.sin(hv[i]) + 1.0)
        if B is not None:
            step = h_max / float(2 ** B)
            hl = oor.Q_B(hl, B, h_max)
            hl_saved = (h_eff[i] - h_base).clamp(min=0.0, max=h_max)
            idx_frac = hl_saved / step
            lattice_err = float((idx_frac - torch.round(idx_frac)).abs().max().item())
            max_lattice_err = max(max_lattice_err, lattice_err)
            assert lattice_err < 1e-4, f"{mask_path.name}: saved h_eff not on Q_{B} lattice ({lattice_err})"
            reconstructed = (hl + h_base).to(torch.float64)
            err = float((reconstructed - h_eff[i]).abs().max().item())
            assert err <= step + 1e-12, f"{mask_path.name}: height consistency error {err} > 1 bin ({step})"
        else:
            reconstructed = (hl + h_base).to(torch.float64)
            err = float((reconstructed - h_eff[i]).abs().max().item())
            assert err < 1e-12, f"{mask_path.name}: height consistency error {err}"
        max_h_err = max(max_h_err, err)

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    ap = M * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap
    wls = torch.linspace(0.9125 * lam_m, 1.0875 * lam_m, W, dtype=torch.float32, device=device).to(torch.float64)
    tgt = build_target_matrices(W, 25, 25, seed, "polar").to(device=device, dtype=torch.complex128)

    replayed = {}
    max_abs_mse = 0.0
    max_rel_mse = 0.0
    max_rel_mse_train = 0.0
    max_rel_fov = 0.0
    max_rel_coh = 0.0
    max_rel_op_glob = 0.0
    max_rel_op_pw = 0.0

    for q in q_levels:
        A_est, efov, ecoh = eval_q_chunked(
            eval_frozen_on_grid=eval_frozen_on_grid,
            h_list=h_eff,
            K=K,
            M_layer=M,
            wls=wls,
            dx=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            q=q,
            device=device,
        )
        eps_ch, _ = oor.compute_transform_errors(tgt, A_est)
        eps_mean = float(eps_ch.mean().item())
        replayed[q] = {"A_est": A_est, "eps": eps_mean, "eta_fov": efov, "eta_coh": ecoh}

    q_train = int(case.get("q_train", 1))
    t_flat = tgt.reshape(W, -1)
    m_train = None
    if q_train in replayed:
        a_tr = replayed[q_train]["A_est"].reshape(W, -1)
        m_train = (t_flat * a_tr.conj()).sum(dim=-1) / (a_tr.abs() ** 2).sum(dim=-1).clamp(min=1e-30)

    ref_rows = {int(r.get("q_eval", r.get("q"))): r for r in case["q_levels"]}
    for q in q_levels:
        row = ref_rows[q]
        eps_key = "eps_m_opt_mean" if "eps_m_opt_mean" in row else "eps_c128_mean"
        ref_eps = float(row[eps_key])
        ref_fov = float(row["eta_fov_mean"])
        ref_coh = float(row["eta_coh_mean"])
        abs_e = abs(replayed[q]["eps"] - ref_eps)
        rel_e = abs_e / max(abs(ref_eps), 1e-30)
        rel_f = abs(replayed[q]["eta_fov"] - ref_fov) / max(abs(ref_fov), 1e-30)
        rel_c = abs(replayed[q]["eta_coh"] - ref_coh) / max(abs(ref_coh), 1e-30)
        max_abs_mse = max(max_abs_mse, abs_e)
        max_rel_mse = max(max_rel_mse, rel_e)
        max_rel_fov = max(max_rel_fov, rel_f)
        max_rel_coh = max(max_rel_coh, rel_c)
        # Allow 1e-15 absolute complex128 FFT/hardware floor when MSE itself is at ~1e-14
        assert abs_e <= max(1e-15, 1e-6 * abs(ref_eps)), f"{mask_path.name} q={q}: eps mismatch {replayed[q]['eps']} vs {ref_eps}"
        assert rel_f < 1e-6, f"{mask_path.name} q={q}: eta_fov mismatch {replayed[q]['eta_fov']} vs {ref_fov}"
        assert rel_c < 1e-6, f"{mask_path.name} q={q}: eta_coh mismatch {replayed[q]['eta_coh']} vs {ref_coh}"

        if "eps_m_train_mean" in row:
            assert m_train is not None, f"{mask_path.name}: q_train={q_train} must be in q_levels={q_levels} to verify eps_m_train_mean"
            a_e = replayed[q]["A_est"].reshape(W, -1)
            eps_tr = float((((t_flat - m_train[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(t_flat.shape[-1])).mean().item())
            ref_tr = float(row["eps_m_train_mean"])
            abs_tr = abs(eps_tr - ref_tr)
            rel_tr = abs_tr / max(abs(ref_tr), 1e-30)
            max_abs_mse = max(max_abs_mse, abs_tr)
            max_rel_mse_train = max(max_rel_mse_train, rel_tr)
            assert abs_tr <= max(1e-15, 1e-6 * abs(ref_tr)), f"{mask_path.name} q={q}: frozen-gain MSE mismatch {eps_tr} vs {ref_tr}"

        if 6 in replayed:
            d = compute_op_diff(replayed[6]["A_est"], replayed[q]["A_est"])
            ref_op = float(row["rel_op_diff_global_gain"])
            abs_o = abs(d["rel_op_diff_global_gain"] - ref_op)
            rel_o = abs_o / max(abs(ref_op), 1e-12)
            max_rel_op_glob = max(max_rel_op_glob, rel_o)
            assert abs_o <= max(1e-13, 1e-6 * abs(ref_op)), f"{mask_path.name} q={q}: op_diff_global mismatch {d['rel_op_diff_global_gain']} vs {ref_op}"

            ref_op_pw = float(row["rel_op_diff_per_wl_gain"])
            abs_opw = abs(d["rel_op_diff_per_wl_gain"] - ref_op_pw)
            rel_opw = abs_opw / max(abs(ref_op_pw), 1e-12)
            max_rel_op_pw = max(max_rel_op_pw, rel_opw)
            assert abs_opw <= max(1e-13, 1e-6 * abs(ref_op_pw)), f"{mask_path.name} q={q}: op_diff_per_wl mismatch {d['rel_op_diff_per_wl_gain']} vs {ref_op_pw}"

    return {
        "tag": case["tag"],
        "max_h_err": max_h_err,
        "max_abs_mse": max_abs_mse,
        "max_rel_mse": max_rel_mse,
        "max_rel_mse_train": max_rel_mse_train,
        "max_rel_fov": max_rel_fov,
        "max_rel_coh": max_rel_coh,
        "max_rel_op_diff_global": max_rel_op_glob,
        "max_rel_op_diff_per_wl": max_rel_op_pw,
    }


def verify_step9_or_step10_mask(
    *,
    mask_path: Path,
    run_row: dict,
    q_levels: list[int],
    oor,
    build_target_matrices,
    eval_frozen_on_grid,
    expected_codes_sha: str | None = None,
    expected_h_sha: str | None = None,
) -> dict:
    """Strict 0-bin integer code check + CPU complex128 forward replay for Step-9 / Step-10 masks."""
    import hashlib

    cfg = run_row["config"]
    geo = run_row["derived"]
    K = int(cfg["K"])
    M = int(cfg["M_layer"])
    W = int(cfg["W"])
    B = int(cfg["B"])
    ni = int(cfg["Ni_side"])
    no = int(cfg["No_side"])
    lam = float(cfg["lambda_m"])
    h_base = 0.25 * lam
    h_max = 1.25 * lam
    levels = 2 ** B
    step = h_max / float(levels)

    with np.load(mask_path) as z:
        assert "hv" in z and "h_eff" in z and "height_codes" in z and "wavelengths" in z, (
            f"{mask_path.name}: missing required strict keys (found {z.files})"
        )
        h_eff = np.ascontiguousarray(z["h_eff"], dtype=np.float64)
        codes = np.ascontiguousarray(z["height_codes"], dtype=np.int32)
        wls_npz = np.ascontiguousarray(z["wavelengths"], dtype=np.float64)
        h_sha = hashlib.sha256(h_eff.tobytes()).hexdigest()
        c_sha = hashlib.sha256(codes.tobytes()).hexdigest()
        if expected_h_sha is not None:
            assert h_sha == expected_h_sha, f"{mask_path.name}: h_eff SHA mismatch {h_sha} != {expected_h_sha}"
        if expected_codes_sha is not None:
            assert c_sha == expected_codes_sha, f"{mask_path.name}: height_codes SHA mismatch {c_sha} != {expected_codes_sha}"

        # Strict 0-bin lattice match between h_eff and int32 height_codes
        recomp = np.clip(np.rint((h_eff - h_base) / step), 0, levels - 1).astype(np.int32)
        assert np.array_equal(recomp, codes), f"{mask_path.name}: height_codes vs h_eff mismatch ({int((recomp != codes).sum())} bins)"
        max_lat_err = float(np.abs(h_eff - (h_base + codes.astype(np.float64) * step)).max())
        assert max_lat_err < 1e-12, f"{mask_path.name}: h_eff off quantized lattice ({max_lat_err})"

    wls = torch.from_numpy(wls_npz).to(device="cpu", dtype=torch.float64)
    wls_rec = np.asarray(run_row["per_channel"]["wavelengths"], dtype=np.float64)
    assert np.max(np.abs(wls_npz - wls_rec)) < 1e-15, f"{mask_path.name}: wavelength array mismatch"

    target = build_target_matrices(W, ni * ni, no * no, int(cfg["target_seed"]), str(cfg["target_mode"])).to(torch.complex128)
    h_list = [torch.from_numpy(h_eff[i]).to(device="cpu", dtype=torch.float64) for i in range(K)]

    max_abs_mse = 0.0
    max_abs_eta = 0.0
    for q in q_levels:
        res = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M,
            wavelengths_f64=wls,
            dx_phys=0.5 * lam,
            dil=lam * float(geo["dil_lam"]),
            dll=lam * float(geo["dll_lam"]),
            dlo=lam * float(geo["dlo_lam"]),
            Ni_side=ni,
            No_side=no,
            q=int(q),
            device=torch.device("cpu"),
        )
        A_q = res["A_est"]
        eps_ch, _ = oor.compute_transform_errors(target, A_q)
        mse_mean = float(eps_ch.mean().item())
        eta_mean = float(res["eta_fov_mean"])

        if "q_levels" in run_row:
            ref_row = [r for r in run_row["q_levels"] if int(r["q_eval"]) == int(q)][0]
            ref_mse = float(ref_row["eps_m_opt_mean"])
            ref_eta = float(ref_row["eta_fov_mean"])
        else:
            ref_mse = float(run_row["metrics"]["eps_c128_mean"])
            ref_eta = float(run_row["metrics"]["eta_mean"])
        dm = abs(mse_mean - ref_mse)
        de = abs(eta_mean - ref_eta)
        max_abs_mse = max(max_abs_mse, dm)
        max_abs_eta = max(max_abs_eta, de)
        assert dm <= max(1e-11, 1e-8 * abs(ref_mse)), f"{mask_path.name} q={q}: MSE mismatch {mse_mean} vs {ref_mse} (diff={dm})"
        assert de <= max(1e-10, 1e-8 * abs(ref_eta)), f"{mask_path.name} q={q}: eta_fov mismatch {eta_mean} vs {ref_eta} (diff={de})"

    return {"run_id": run_row["run_id"], "q_levels": q_levels, "max_abs_mse": max_abs_mse, "max_abs_eta": max_abs_eta}


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay archived .npz masks against Step-5/6/9/10 JSON results.")
    ap.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--q_levels", type=int, nargs="+", default=[1, 2, 4, 6])
    ap.add_argument("--include_step6", action="store_true")
    ap.add_argument("--include_step9", action="store_true")
    ap.add_argument("--include_step10", action="store_true")
    ap.add_argument("--step10_full_replay", action="store_true", help="Replay all 18 Step-10 masks across all 5 grids q=[1,2,3,4,6] (90/90 checks).")
    args = ap.parse_args()

    root = args.project_root.resolve()
    _setup_imports(root)
    import open_optical_runner as oor  # noqa: E402
    from step5_common import build_target_matrices  # noqa: E402
    from step5_p1_grid_convergence import compute_op_diff, eval_frozen_on_grid  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    all_stats = []

    s5_dir = root / "open_suite" / "results_step5"
    p1_cases = (
        json.loads((s5_dir / "p1_grid_convergence_alex.json").read_text(encoding="utf-8"))["cases"]
        + json.loads((s5_dir / "p1_grid_convergence_cagatay.json").read_text(encoding="utf-8"))["cases"]
    )
    print(f"Replaying {len(p1_cases)} Step-5 archived masks on {device} for q={args.q_levels}...")
    for case in p1_cases:
        mp = root / "open_suite" / case["archived_npz"]
        st = verify_npz_case(case, mp, args.q_levels, device, oor, build_target_matrices, eval_frozen_on_grid, compute_op_diff)
        all_stats.append(st)
        print(
            f"  [PASS] {st['tag']:24s} max_abs_mse={st['max_abs_mse']:.2e} "
            f"max_rel_fov={st['max_rel_fov']:.2e} max_rel_op_pw={st['max_rel_op_diff_per_wl']:.2e}"
        )

    s6_file = root / "open_suite" / "results_step6" / "refinement_aware_training.json"
    if args.include_step6 or s6_file.is_file():
        if s6_file.is_file():
            s6_runs = json.loads(s6_file.read_text(encoding="utf-8"))["runs"]
            print(f"Replaying {len(s6_runs)} Step-6 archived masks on {device} for q={args.q_levels}...")
            for case in s6_runs:
                mp = root / "open_suite" / case["archived_npz"]
                st = verify_npz_case(case, mp, args.q_levels, device, oor, build_target_matrices, eval_frozen_on_grid, compute_op_diff)
                all_stats.append(st)
                print(
                    f"  [PASS] {st['tag']:32s} max_abs_mse={st['max_abs_mse']:.2e} "
                    f"max_rel_tr={st['max_rel_mse_train']:.2e} max_rel_op_pw={st['max_rel_op_diff_per_wl']:.2e}"
                )

    s9_file = root / "open_suite" / "results_step9" / "step9_prospective_scaling.json"
    s9_audit_file = root / "open_suite" / "results_step9" / "step9_archived_masks_audit.json"
    if args.include_step9 or s9_file.is_file():
        if s9_file.is_file():
            s9_runs = {r["run_id"]: r for r in json.loads(s9_file.read_text(encoding="utf-8"))["runs"]}
            s9_aud = json.loads(s9_audit_file.read_text(encoding="utf-8"))["masks"] if s9_audit_file.is_file() else {}
            for mid in ("s9a_M96_W4_B8_s601", "s9d_fov6_M72_W8_B8_s601"):
                mp = root / "open_suite" / "results_step9" / "archived_masks" / f"{mid}.npz"
                aud_m = s9_aud.get(mid, {})
                st9 = verify_step9_or_step10_mask(
                    mask_path=mp,
                    run_row=s9_runs[mid],
                    q_levels=[1],
                    oor=oor,
                    build_target_matrices=build_target_matrices,
                    eval_frozen_on_grid=eval_frozen_on_grid,
                    expected_codes_sha=aud_m.get("height_codes_sha256"),
                    expected_h_sha=aud_m.get("repaired_cuda_h_eff_sha256"),
                )
                print(f"  [PASS Step-9] {mid:24s} max_abs_mse={st9['max_abs_mse']:.2e} max_abs_eta={st9['max_abs_eta']:.2e}")

    s10_file = root / "open_suite" / "results_step10" / "step10_fine_grid_scaling.json"
    if args.include_step10 or s10_file.is_file():
        if s10_file.is_file():
            s10_runs = json.loads(s10_file.read_text(encoding="utf-8"))["runs"]
            s10_mode_lbl = "all 18 masks x q=[1,2,3,4,6] (90/90)" if args.step10_full_replay else "18 height codes & seed-701 q=[1, 2] (12/90)"
            print(f"Checking {s10_mode_lbl} on cpu...")
            s10_eval_count = 0
            s10_max_mse = 0.0
            s10_max_eta = 0.0
            for r10 in s10_runs:
                mp10 = root / "open_suite" / r10["mask_archive"]["path"]
                if args.step10_full_replay:
                    q_chk = [1, 2, 3, 4, 6]
                else:
                    q_chk = [1, 2] if int(r10["config"]["seed"]) == 701 else []
                st10 = verify_step9_or_step10_mask(
                    mask_path=mp10,
                    run_row=r10,
                    q_levels=q_chk,
                    oor=oor,
                    build_target_matrices=build_target_matrices,
                    eval_frozen_on_grid=eval_frozen_on_grid,
                    expected_codes_sha=r10["mask_archive"]["height_codes_sha256"],
                    expected_h_sha=r10["mask_archive"]["h_eff_sha256"],
                )
                if q_chk:
                    s10_eval_count += len(q_chk)
                    s10_max_mse = max(s10_max_mse, float(st10["max_abs_mse"]))
                    s10_max_eta = max(s10_max_eta, float(st10["max_abs_eta"]))
                    print(f"  [PASS Step-10] {st10['run_id']:28s} q={q_chk} max_abs_mse={st10['max_abs_mse']:.2e} max_abs_eta={st10['max_abs_eta']:.2e}")
            if args.step10_full_replay:
                print(f"REPLAYED {s10_eval_count}/90 STEP-10 MASK-GRID EVALUATIONS PASS | max_abs_mse={s10_max_mse:.2e} max_abs_eta={s10_max_eta:.2e}")
            else:
                print(f"REPLAYED {s10_eval_count}/90 STEP-10 FAST-CHECK MASK-GRID EVALUATIONS PASS (pass --step10_full_replay for all 90/90) | max_abs_mse={s10_max_mse:.2e} max_abs_eta={s10_max_eta:.2e}")

    g_abs_mse = max(s["max_abs_mse"] for s in all_stats)
    g_rel_tr = max(s["max_rel_mse_train"] for s in all_stats)
    g_rel_fov = max(s["max_rel_fov"] for s in all_stats)
    g_rel_coh = max(s["max_rel_coh"] for s in all_stats)
    g_rel_op_pw = max(s["max_rel_op_diff_per_wl"] for s in all_stats)
    g_rel_op_gl = max(s["max_rel_op_diff_global"] for s in all_stats)
    print(
        f"REPLAYED {len(all_stats)} ARCHIVED MASK SWEEPS (q={args.q_levels}) WITHIN TOLERANCES "
        f"[abs<=max(1e-15,1e-6*|ref|), rel_fov/coh<1e-6, abs_op<=max(1e-13,1e-6*|ref|)] "
        f"in {time.time() - t0:.1f}s | observed max: abs_mse={g_abs_mse:.2e}, rel_train_mse={g_rel_tr:.2e}, "
        f"rel_fov={g_rel_fov:.2e}, rel_coh={g_rel_coh:.2e}, rel_op_pw={g_rel_op_pw:.2e}, rel_op_glob={g_rel_op_gl:.2e}"
    )


if __name__ == "__main__":
    main()
