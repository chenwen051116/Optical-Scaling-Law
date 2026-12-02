#!/usr/bin/env python3
"""Regression tests for evaluate_final_suite.load_run, runner agreement, and archived scorecards."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
for _p in (str(HERE), str(STEP5_DIR), str(OPEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluate_final_suite import load_run  # noqa: E402
from metric_reader import read_per_entry_metrics  # noqa: E402
from step5_p4_substitution_and_coverage import score_p4b_case  # noqa: E402
try:
    format_step3_progress_line = importlib.import_module("_".join(["sync", "step3", "finale"])).format_step3_progress_line
except ImportError:
    format_step3_progress_line = None


def _make_record(
    *,
    input_dist: str,
    input_dim: int | None,
    eps_full: float = 0.31702681,
    eps_full_med: float = 0.31000000,
    rel_full: float = 0.95108043,
    eps_dist_raw: float | None = None,
    eps_dist_raw_med: float | None = None,
    rel_dist: float | None = None,
    legacy: bool = False,
) -> dict:
    Ni = 25
    per_entry_mean = (eps_dist_raw / float(Ni)) if eps_dist_raw is not None else eps_full
    per_entry_med = (eps_dist_raw_med / float(Ni)) if eps_dist_raw_med is not None else eps_full_med
    met = {
        "eps_c128_mean": eps_full,
        "eps_c128_median": eps_full_med,
        "rel_eps_c128_mean": rel_full,
        "eta_mean": 0.12,
        "eps_dist_c128_mean": eps_dist_raw if eps_dist_raw is not None else eps_full,
        "eps_dist_c128_median": eps_dist_raw_med if eps_dist_raw_med is not None else eps_full_med,
        "rel_eps_dist_c128_mean": rel_dist if rel_dist is not None else rel_full,
    }
    if not legacy:
        met["eps_dist_per_entry_c128_mean"] = per_entry_mean
        met["eps_dist_per_entry_c128_median"] = per_entry_med
    return {
        "status": "PASS",
        "config": {
            "run_id": f"reg_{input_dist}_{input_dim}",
            "K": 1,
            "M_layer": 16,
            "W": 2,
            "Ni_side": 5,
            "No_side": 5,
            "B": None,
            "input_dist": input_dist,
            "input_dim": input_dim,
        },
        "derived": {
            "d_eff_input": float(input_dim if input_dim is not None else Ni),
            "bw_rel": 0.175,
            "N_over_D_full": (1 * 16 * 16) / (2.0 * 2 * 25 * 25),
            "N_over_D_eff": (1 * 16 * 16) / (2.0 * 2 * float(input_dim if input_dim is not None else Ni) * 25),
        },
        "metrics": met,
        "timing": {"total_sec": 1.0},
    }


def _run_case(tmp_dir: Path, name: str, rec: dict) -> dict:
    rf = tmp_dir / name / "result.json"
    rf.parent.mkdir(parents=True, exist_ok=True)
    rf.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return load_run(rf)["_derived_eval"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=Path, default=OPEN_DIR.parent)
    args = ap.parse_args()

    root = args.project_root.resolve()
    runner_py = root / "open_suite" / "open_optical_runner.py"
    stats_p = root / "open_suite" / "analysis" / "FINAL_MASTER_STATS.json"

    with tempfile.TemporaryDirectory(prefix="test_load_run_") as td_str:
        td = Path(td_str)

        # 1. Synthetic matrix covering all 4 input regimes x (modern, legacy) layouts
        cases = [
            (
                "uniform_implicit_full",
                _make_record(input_dist="uniform", input_dim=None, eps_full=0.31702681),
                False,
                0.31702681,
            ),
            (
                "uniform_explicit_full25",
                _make_record(input_dist="uniform", input_dim=25, eps_full=0.31702681),
                False,
                0.31702681,
            ),
            (
                "uniform_reduced_dim10",
                _make_record(
                    input_dist="uniform",
                    input_dim=10,
                    eps_full=0.21,
                    eps_dist_raw=25.0 * 0.0042,
                    eps_dist_raw_med=25.0 * 0.0040,
                    rel_dist=0.0126,
                ),
                True,
                0.0042,
            ),
            (
                "mnist_spatial_cov",
                _make_record(
                    input_dist="mnist_spatial",
                    input_dim=None,
                    eps_full=0.25,
                    eps_dist_raw=25.0 * 0.00010861,
                    eps_dist_raw_med=25.0 * 0.00010500,
                    rel_dist=0.0003258,
                ),
                True,
                0.00010861,
            ),
        ]

        for name, base_rec, exp_cov, exp_eps in cases:
            ev_mod = _run_case(td, f"{name}_modern", base_rec)
            leg_rec = json.loads(json.dumps(base_rec))
            leg_rec["metrics"].pop("eps_dist_per_entry_c128_mean", None)
            leg_rec["metrics"].pop("eps_dist_per_entry_c128_median", None)
            ev_leg = _run_case(td, f"{name}_legacy", leg_rec)

            pred_stub = {"eps_pred": exp_eps, "tol_band_lo": exp_eps * 0.5, "tol_band_hi": exp_eps * 2.0}
            for tag, rec_obj, ev in (("modern", base_rec, ev_mod), ("legacy", leg_rec, ev_leg)):
                assert ev["uses_cov"] is exp_cov, f"{name}/{tag}: uses_cov={ev['uses_cov']} != {exp_cov}"
                assert abs(ev["eps_dist_true"] - exp_eps) <= 1e-12, (
                    f"{name}/{tag}: eps_dist_true={ev['eps_dist_true']} != {exp_eps}"
                )
                pm_direct = read_per_entry_metrics(rec_obj)
                assert pm_direct["fallbacks_used"] == [], f"{name}/{tag}: unexpected fallbacks {pm_direct['fallbacks_used']}"
                rid = rec_obj["config"]["run_id"]
                p4b_scored = score_p4b_case(rec_obj["config"], rec_obj, pred_stub)
                assert abs(p4b_scored["eps_obs"] - exp_eps) <= 1e-12, f"{name}/{tag} P4B mismatch: {p4b_scored['eps_obs']}"
                if format_step3_progress_line is not None:
                    _s3_eps, s3_ed, s3_line = format_step3_progress_line(rid, rec_obj)
                    assert abs(s3_ed - exp_eps) <= 1e-12 and rid in s3_line, f"{name}/{tag} collector mismatch: {s3_ed}"
            print(f"[PASS] {name:24s} (all 4 paths, modern & legacy): uses_cov={exp_cov} eps_dist_true={exp_eps:.8f}")

        # 1b. Incomplete legacy fallback provenance test
        inc_rec = json.loads(json.dumps(cases[3][1]))  # mnist_spatial
        inc_rec["metrics"].pop("eps_dist_per_entry_c128_mean", None)
        inc_rec["metrics"].pop("eps_dist_per_entry_c128_median", None)
        inc_rec["metrics"].pop("eps_c128_median", None)
        inc_rec["metrics"].pop("eps_dist_c128_median", None)
        inc_rec["metrics"].pop("rel_eps_dist_c128_mean", None)
        pm_inc = read_per_entry_metrics(inc_rec)
        assert set(pm_inc["fallbacks_used"]) == {
            "eps_c128_median->eps_c128_mean",
            "eps_dist_c128_median->eps_dist_c128_mean",
            "rel_eps_dist_c128_mean->rel_eps_c128_mean",
        }, f"Unexpected fallbacks_used: {pm_inc['fallbacks_used']}"
        print(f"[PASS] legacy fallback provenance verified: {pm_inc['fallbacks_used']}")

        # 2. Live 0-epoch CPU open_optical_runner.py explicit full-rank check
        live_out = td / "live_runner"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(
            [
                sys.executable,
                str(runner_py),
                "--run_id",
                "reg_explicit_full25",
                "--out_dir",
                str(live_out),
                "--epochs",
                "0",
                "--K",
                "1",
                "--M_layer",
                "20",
                "--W",
                "2",
                "--Ni_side",
                "5",
                "--No_side",
                "5",
                "--input_dist",
                "uniform",
                "--input_dim",
                "25",
                "--seed",
                "0",
                "--target_seed",
                "0",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res.returncode == 0, f"Live runner failed ({res.returncode}):\n{res.stdout}\n{res.stderr}"
        rf_live = live_out / "result.json"
        raw_live = json.loads(rf_live.read_text(encoding="utf-8"))
        runner_per_entry = float(raw_live["metrics"]["eps_dist_per_entry_c128_mean"])
        runner_eps_full = float(raw_live["metrics"]["eps_c128_mean"])
        assert abs(runner_per_entry - runner_eps_full) <= 1e-12, (
            f"Runner full-rank mismatch: {runner_per_entry} != {runner_eps_full}"
        )

        ev_live_mod = load_run(rf_live)["_derived_eval"]
        assert ev_live_mod["uses_cov"] is False
        assert abs(ev_live_mod["eps_dist_true"] - runner_per_entry) <= 1e-12

        rf_live_leg = td / "live_legacy" / "result.json"
        rf_live_leg.parent.mkdir(parents=True, exist_ok=True)
        leg_live = json.loads(json.dumps(raw_live))
        leg_live["metrics"].pop("eps_dist_per_entry_c128_mean", None)
        leg_live["metrics"].pop("eps_dist_per_entry_c128_median", None)
        rf_live_leg.write_text(json.dumps(leg_live, indent=2), encoding="utf-8")
        ev_live_leg = load_run(rf_live_leg)["_derived_eval"]
        assert ev_live_leg["uses_cov"] is False
        assert abs(ev_live_leg["eps_dist_true"] - runner_per_entry) <= 1e-12
        print(
            f"[PASS] live open_optical_runner (0-ep uniform, M=20, input_dim=25): "
            f"runner={runner_per_entry:.8f}, modern_agg={ev_live_mod['eps_dist_true']:.8f}, "
            f"legacy_agg={ev_live_leg['eps_dist_true']:.8f}"
        )

        # Also check live reduced-rank uniform input (input_dim=10 < Ni=25) -> uses_cov=True, / 25
        live_sub_out = td / "live_sub10"
        res_sub = subprocess.run(
            [
                sys.executable,
                str(runner_py),
                "--run_id",
                "reg_reduced10",
                "--out_dir",
                str(live_sub_out),
                "--epochs",
                "0",
                "--K",
                "1",
                "--M_layer",
                "20",
                "--W",
                "2",
                "--Ni_side",
                "5",
                "--No_side",
                "5",
                "--input_dist",
                "uniform",
                "--input_dim",
                "10",
                "--seed",
                "0",
                "--target_seed",
                "0",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res_sub.returncode == 0, f"Live reduced runner failed ({res_sub.returncode}):\n{res_sub.stdout}\n{res_sub.stderr}"
        rf_sub = live_sub_out / "result.json"
        raw_sub = json.loads(rf_sub.read_text(encoding="utf-8"))
        sub_runner = float(raw_sub["metrics"]["eps_dist_per_entry_c128_mean"])
        sub_raw = float(raw_sub["metrics"]["eps_dist_c128_mean"])
        assert abs(sub_runner - sub_raw / 25.0) <= 1e-12
        ev_sub_mod = load_run(rf_sub)["_derived_eval"]
        assert ev_sub_mod["uses_cov"] is True and abs(ev_sub_mod["eps_dist_true"] - sub_runner) <= 1e-12
        rf_sub_leg = td / "live_sub_legacy" / "result.json"
        rf_sub_leg.parent.mkdir(parents=True, exist_ok=True)
        leg_sub = json.loads(json.dumps(raw_sub))
        leg_sub["metrics"].pop("eps_dist_per_entry_c128_mean", None)
        leg_sub["metrics"].pop("eps_dist_per_entry_c128_median", None)
        rf_sub_leg.write_text(json.dumps(leg_sub, indent=2), encoding="utf-8")
        ev_sub_leg = load_run(rf_sub_leg)["_derived_eval"]
        assert ev_sub_leg["uses_cov"] is True and abs(ev_sub_leg["eps_dist_true"] - sub_runner) <= 1e-12
        print(
            f"[PASS] live open_optical_runner (0-ep uniform, M=20, input_dim=10): "
            f"runner={sub_runner:.8f}, modern_agg={ev_sub_mod['eps_dist_true']:.8f}, "
            f"legacy_agg={ev_sub_leg['eps_dist_true']:.8f}"
        )

    # 3. Verify spatial fit & locked scorecards in FINAL_MASTER_STATS.json
    if stats_p.is_file():
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        sp = st["pillar1_physics_and_multiscale"]["fit_B8_spatial_regime"]
        assert abs((-sp["slope"]) - 2.754727) < 2e-6, f"Spatial slope mismatch: {-sp['slope']}"
        assert abs(sp["r2_log"] - 0.969487) < 2e-6, f"Spatial R2 mismatch: {sp['r2_log']}"
        assert abs(sp["loao_held_aperture_rms_dex"] - 0.128797) < 2e-6, f"LOAO mismatch: {sp['loao_held_aperture_rms_dex']}"

        p6 = st["pillar6_preregistered_blind_test"]
        t8 = p6["tight_overparam_summary"]
        assert t8["in_pi95_count"] == 8 and t8["n_evaluated"] == 8
        assert abs(t8["rms_dex"] - 0.092485) < 2e-6
        bridge_pass = sum(1 for c in p6["cases"] if c["regime"] == "near_cliff_bridge" and c.get("in_pi95"))
        wall_pass = sum(1 for c in p6["cases"] if c["regime"] == "underparam_wall" and c.get("in_predicted_wall_range"))
        assert bridge_pass == 1 and wall_pass == 1

        p4b = st["step5_remediation"]["p4_substitution_and_coverage"]["part_4b_summary"]
        assert p4b["p4b_in_band_count"] == 9 and p4b["p4b_total"] == 9
        assert abs(p4b["p4b_rms_dex"] - 0.100944) < 2e-6
        print(
            f"[PASS] archived fit & scorecards: alpha_N={-sp['slope']:.6f} R2={sp['r2_log']:.6f} "
            f"LOAO={sp['loao_held_aperture_rms_dex']:.6f} | Step3={t8['rms_dex']:.6f} "
            f"| Step5={p4b['p4b_rms_dex']:.6f}"
        )


if __name__ == "__main__":
    main()
