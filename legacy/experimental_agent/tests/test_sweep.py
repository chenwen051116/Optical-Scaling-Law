import numpy as np
import pytest
import sweep


def test_coarse_grid_includes_endpoints_and_step():
    assert sweep.coarse_grid(1, 33, 16) == [1, 17, 33]


def test_coarse_grid_always_includes_max():
    # max is appended even when not on the step lattice
    assert sweep.coarse_grid(1, 20, 16) == [1, 17, 20]


def test_coarse_grid_single_point():
    assert sweep.coarse_grid(5, 5, 16) == [5]


def test_crossing_linear_interp_increasing_metric():
    # metric increases with Nw; tol=0.5 crosses between Nw=10 (0.4) and 12 (0.6)
    nw = np.array([8, 10, 12, 14], float)
    metric = np.array([0.2, 0.4, 0.6, 0.8])
    assert sweep.find_threshold_crossing(nw, metric, 0.5) == pytest.approx(11.0)


def test_crossing_all_pass_returns_max():
    nw = np.array([2, 4, 6], float)
    metric = np.array([0.1, 0.2, 0.3])
    assert sweep.find_threshold_crossing(nw, metric, 0.9) == 6.0


def test_crossing_none_pass_returns_zero():
    nw = np.array([2, 4, 6], float)
    metric = np.array([1.1, 1.2, 1.3])
    assert sweep.find_threshold_crossing(nw, metric, 0.9) == 0.0


def test_crossing_drops_nan():
    nw = np.array([8, 10, 12], float)
    metric = np.array([0.4, np.nan, 0.6])
    assert sweep.find_threshold_crossing(nw, metric, 0.5) == pytest.approx(10.0)


def test_build_command_injects_sweep_controls_last():
    cmd = sweep.build_main_command(
        nw_star=8, seed=3, gpu="1",
        passthrough=["--B", "4", "--Nw", "32", "--lr", "0.06"])
    # main.py invoked via current interpreter
    assert cmd[1].endswith("main.py")
    # pass-through preserved
    assert "--B" in cmd and cmd[cmd.index("--B") + 1] == "4"
    assert "--Nw" in cmd and cmd[cmd.index("--Nw") + 1] == "32"
    # sweep-controlled flags present and injected AFTER pass-through (so they
    # win argparse's last-wins if a user accidentally duplicated them)
    assert cmd[cmd.index("--Nw_star") + 1] == "8"
    assert cmd[cmd.index("--seed") + 1] == "3"
    assert cmd[cmd.index("--matrix_seed") + 1] == "3"
    assert cmd[cmd.index("--gpu") + 1] == "1"
    assert cmd.index("--B") < cmd.index("--Nw_star")


def test_build_command_user_duplicate_loses_to_injection():
    cmd = sweep.build_main_command(
        nw_star=8, seed=3, gpu="0", passthrough=["--seed", "999"])
    # injected --seed comes after the duplicate, so argparse uses 3
    assert cmd.index("--seed", cmd.index("--seed") + 1) > cmd.index("999")
    assert cmd[-1] == "3" or "3" in cmd[cmd.index("--seed", cmd.index("999")):]


def test_parse_log_dir():
    line = "Log dir: logs/20260607_120000_Nw32_Nws8_N5000"
    assert sweep.parse_log_dir(line) == "logs/20260607_120000_Nw32_Nws8_N5000"


def test_parse_log_dir_none_for_other_lines():
    assert sweep.parse_log_dir("Epoch 1/30  train_loss=0.1  val_loss=0.2  time=1.0s") is None


def test_parse_epoch_returns_train_loss():
    line = "Epoch 7/30  train_loss=0.123456  val_loss=0.234567  time=201.3s"
    epoch, train_loss = sweep.parse_epoch(line)
    assert epoch == 7
    assert train_loss == pytest.approx(0.123456)


def test_parse_epoch_ignores_iteration_lines():
    # the per-iteration line has no "/{E}" and no train_loss= field
    assert sweep.parse_epoch("  Epoch 7 [500/937] loss=0.5 lr=0.06") is None


def _synthetic(nw):
    # monotone-increasing metric; crosses tol=0.5 near Nw*=10 (metric=(n/14.14)^2)
    return (nw / 14.142135) ** 2


def test_measure_capacity_brackets_and_bisects():
    calls = []
    def measure_fn(n):
        calls.append(n)
        return _synthetic(n)
    res = sweep.measure_capacity(
        nw_min=1, nw_max=33, tol=0.5, coarse_step=16, max_iters=10,
        measure_fn=measure_fn)
    # crossing of (n/14.14)^2 = 0.5  ->  n = 10.0
    assert res["crossing"] == pytest.approx(10.0, abs=0.5)
    # bracket is integer-tight around 10
    lo, hi = res["bracket"]
    assert hi - lo == 1 and lo <= 10 <= hi
    # never measures the same point twice (caching)
    assert len(calls) == len(set(calls))
    # status reflects an interior crossing
    assert res["status"] == "crossed"


def test_measure_capacity_all_pass():
    res = sweep.measure_capacity(
        nw_min=1, nw_max=4, tol=10.0, coarse_step=16, max_iters=10,
        measure_fn=_synthetic)
    assert res["status"] == "above_max"
    assert res["crossing"] == 4.0


def test_measure_capacity_none_pass():
    res = sweep.measure_capacity(
        nw_min=20, nw_max=40, tol=0.01, coarse_step=16, max_iters=10,
        measure_fn=_synthetic)
    assert res["status"] == "below_min"
    assert res["crossing"] == 0.0


def test_state_roundtrip(tmp_path):
    path = tmp_path / "sweep_state.json"
    st = sweep.load_state(path)            # missing file -> empty
    assert st == {}
    sweep.record_point(st, nw_star=8, seed=0,
                       metric=0.4, log_dir="logs/x")
    sweep.record_point(st, nw_star=8, seed=1,
                       metric=0.6, log_dir="logs/y")
    sweep.save_state(path, st)

    st2 = sweep.load_state(path)
    assert sweep.is_done(st2, 8, 0) and sweep.is_done(st2, 8, 1)
    assert not sweep.is_done(st2, 8, 2)
    assert sweep.get_metric(st2, 8, 0) == 0.4


def test_seed_mean_from_state():
    st = {}
    sweep.record_point(st, 8, 0, 0.4, "a")
    sweep.record_point(st, 8, 1, 0.6, "b")
    assert sweep.seed_mean(st, 8) == pytest.approx(0.5)


def test_plot_loss_seeds_writes_png(tmp_path):
    out = tmp_path / "loss_seeds.png"
    sweep.plot_loss_seeds(
        {0: np.array([1.0, 0.5, 0.2]), 1: np.array([0.9, 0.4, 0.1])},
        out, title="Nw*=8")
    assert out.exists() and out.stat().st_size > 0


def test_plot_loss_seeds_skips_empty(tmp_path):
    out = tmp_path / "loss_seeds.png"
    sweep.plot_loss_seeds({0: np.array([])}, out, title="Nw*=8")
    assert not out.exists()  # nothing to plot


def test_plot_metrics_mean_writes_png(tmp_path):
    out = tmp_path / "test_metrics_mean.png"
    per_seed = [
        {"transformation_error_per_channel": [1e-2, 2e-2, 3e-2],
         "mse_output_per_channel": [1e-3, 2e-3, 3e-3],
         "cosine_similarity_per_channel": [0.9, 0.8, 0.7]},
        {"transformation_error_per_channel": [1.2e-2, 2.2e-2, 3.2e-2],
         "mse_output_per_channel": [1.1e-3, 2.1e-3, 3.1e-3],
         "cosine_similarity_per_channel": [0.91, 0.81, 0.71]},
    ]
    sweep.plot_metrics_mean(per_seed, out, title="Nw*=3")
    assert out.exists() and out.stat().st_size > 0


def test_plot_b_summary_writes_png(tmp_path):
    out = tmp_path / "B=4.png"
    # rows = Nw*, cols = seeds
    sweep.plot_b_summary(
        nw_list=[1, 9, 11, 13],
        metric_table=np.array([[0.01, 0.012], [0.4, 0.42],
                               [0.5, 0.52], [0.6, 0.63]]),
        tol=0.5, metric_name="transformation_error_mean",
        B=4, crossing=10.8, out_path=out)
    assert out.exists() and out.stat().st_size > 0


def test_measure_point_averages_and_caches(tmp_path):
    # stub run_one: deterministic metric depending on (nw, seed); records calls
    calls = []
    def fake_run_one(nw_star, seed, gpu, passthrough, tee_path):
        calls.append((nw_star, seed))
        base = 0.4 + 0.05 * nw_star
        return {
            "metrics_all": {"x": base + 0.01 * seed},
            "loss_trace": np.array([1.0, 0.5, 0.2]) / (seed + 1),
            "per_channel": {
                "transformation_error_per_channel": [base] * nw_star,
                "mse_output_per_channel": [base / 10] * nw_star,
                "cosine_similarity_per_channel": [0.9] * nw_star,
            },
            "log_dir": f"logs/fake_nw{nw_star}_s{seed}",
        }

    state = {}
    out_dir = tmp_path
    ctx = sweep.RunContext(
        gpus=["0"], seeds=2, passthrough=["--B", "4"], metric_name="x",
        out_dir=out_dir, B=4, state=state, state_path=out_dir / "state.json",
        run_one=fake_run_one)

    mean1 = sweep.measure_point(2, ctx)
    # stub: base = 0.4 + 0.05*2 = 0.5; seed0=0.500, seed1=0.510 -> mean 0.505
    assert mean1 == pytest.approx(0.505)
    # both seeds ran once
    assert sorted(calls) == [(2, 0), (2, 1)]

    # second call is fully cached -> no new run_one calls
    mean2 = sweep.measure_point(2, ctx)
    assert mean2 == pytest.approx(mean1)
    assert sorted(calls) == [(2, 0), (2, 1)]

    # artifacts written
    diag = out_dir / "diagnostics" / "B=4" / "Nw=2"
    assert (diag / "loss_seeds.png").exists()
    assert (diag / "test_metrics_mean.png").exists()
    assert (out_dir / "state.json").exists()


def test_main_end_to_end_stubbed(tmp_path, monkeypatch):
    # replace run_one with a synthetic monotone trainer; crossing of mean
    # metric=0.03*nw+0.0005 at tol=0.5 is nw~16.7
    def fake_run_one(nw_star, seed, gpu, passthrough, tee_path):
        m = 0.03 * nw_star + 0.001 * seed
        return {"metrics_all": {"transformation_error_mean": m,
                                "mse_output_mean": m / 10},
                "loss_trace": np.array([1.0, 0.3]),
                "per_channel": {
                    "transformation_error_per_channel": [m] * nw_star,
                    "mse_output_per_channel": [m / 10] * nw_star,
                    "cosine_similarity_per_channel": [0.9] * nw_star},
                "log_dir": str(tmp_path / f"ld_nw{nw_star}_s{seed}")}
    monkeypatch.setattr(sweep, "run_one", fake_run_one)

    sweep.main([
        "--Nw_min", "1", "--Nw_max", "33", "--tolerance", "0.5",
        "--seeds", "2", "--gpus", "0", "--B", "4",
        "--out_dir", str(tmp_path / "sweepout"),
        "--coarse_step", "16",
    ])
    res = __import__("json").load(open(tmp_path / "sweepout" / "sweep_result.json"))
    assert res["status"] == "crossed"
    assert 14 <= res["Nw_star_capacity"] <= 18
    assert (tmp_path / "sweepout" / "diagnostics" / "B=4" / "B=4.png").exists()


def test_parse_sweep_args_strips_separator():
    # the conventional `--` separator must NOT leak into the main.py pass-through
    args, passthrough = sweep.parse_sweep_args(
        ["--Nw_min", "1", "--Nw_max", "9", "--tolerance", "0.1", "--B", "4",
         "--", "--Nw", "9", "--lr", "0.06"])
    assert args.Nw_min == 1 and args.Nw_max == 9 and args.B == 4
    assert passthrough == ["--Nw", "9", "--lr", "0.06"]


def test_parse_sweep_args_passthrough_without_separator():
    # works even when the user omits `--` (unknown flags fall straight through)
    args, passthrough = sweep.parse_sweep_args(
        ["--Nw_min", "1", "--Nw_max", "9", "--tolerance", "0.1", "--B", "4",
         "--Nw", "9", "--lr", "0.06"])
    assert passthrough == ["--Nw", "9", "--lr", "0.06"]
