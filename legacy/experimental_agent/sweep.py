"""Capacity sweep over task size N_w* using coarse-grid + integer bisection.

Drives main.py training runs at a FIXED architecture (--Nw) while varying the
task capacity (--Nw_star), to find the largest N_w* whose mean test metric stays
at or below a tolerance. See docs/superpowers/specs/2026-06-07-nwstar-capacity-
sweep-design.md.

USAGE
-----
    conda activate auto_d2nn
    python sweep.py --B 4 --Nw_min 1 --Nw_max 33 --tolerance 0.05 \
        --seeds 4 --gpus 0,1 --metric transformation_error_mean \
        -- --B 4 --Nw 33 --lr 6e-2 --epochs 30 --weight_decay 1e-4 \
           --dil_factor 1.5 --dlo_factor 1.5 --dll_factor 0.72

Everything after the sweep's own flags is PASSED THROUGH to main.py. Fix the
architecture with the pass-through --Nw (held constant); the sweep injects
--Nw_star, --seed, --matrix_seed, --gpu per run. Re-running with the same
--out_dir resumes from sweep_state.json (completed (Nw*,seed) points are skipped).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_LOGDIR_RE = re.compile(r"^Log dir:\s*(.+)$")
# Matches the per-epoch summary (main.py:343), capturing epoch and train_loss.
# The "/{E}" + "train_loss=" rules out the per-iteration "Epoch 7 [500/937]" line.
_EPOCH_RE = re.compile(
    r"^Epoch\s+(\d+)/\d+\s+train_loss=([\d.eE+-]+)\s+val_loss=([\d.eE+-]+)")


def build_main_command(nw_star, seed, gpu, passthrough):
    """Assemble `python main.py <passthrough> <sweep-controlled flags>`.

    Sweep-controlled flags (--Nw_star, --seed, --matrix_seed, --gpu) are
    appended LAST so that argparse's last-wins resolves any accidental
    duplicate in `passthrough` in favour of the sweep's value.
    """
    cmd = [sys.executable, "main.py"]
    cmd += list(passthrough)
    cmd += ["--Nw_star", str(nw_star),
            "--seed", str(seed),
            "--matrix_seed", str(seed),
            "--gpu", str(gpu)]
    return cmd


def coarse_grid(nw_min, nw_max, step):
    """Phase-1 grid: range(nw_min, nw_max+1, step), with nw_max always included.

    Step-`step` lattice (default 16, matching the alphav absolute-gap grid) so
    `ceil(log2(step))` bisections shrink any bracket to integer width.
    """
    grid = list(range(nw_min, nw_max + 1, step))
    if not grid or grid[-1] != nw_max:
        grid.append(nw_max)
    return grid


def find_threshold_crossing(nw, metric, tol):
    """Largest N_w* with metric <= tol, linearly interpolated between the last
    passing and first failing visited point. Drops NaN entries first.

    Returns 0.0 if nothing passes; the largest visited N_w* if all pass.
    Adapted from d2nn_capacity.capacity.find_threshold_crossing (alphav).
    """
    nw = np.asarray(nw, dtype=np.float64)
    metric = np.asarray(metric, dtype=np.float64)
    mask = np.isfinite(metric)
    nw, metric = nw[mask], metric[mask]
    if nw.size == 0:
        return 0.0
    order = np.argsort(nw)
    nw, metric = nw[order], metric[order]
    passing = metric <= tol
    if not passing.any():
        return 0.0
    if passing.all():
        return float(nw[-1])
    last = int(np.where(passing)[0].max())
    if last + 1 >= len(nw):
        return float(nw[-1])
    nw_lo, nw_hi = nw[last], nw[last + 1]
    m_lo, m_hi = metric[last], metric[last + 1]
    frac = (tol - m_lo) / (m_hi - m_lo)
    return float(nw_lo + frac * (nw_hi - nw_lo))


def parse_log_dir(line):
    """Return the log dir from a 'Log dir: ...' line, else None."""
    m = _LOGDIR_RE.match(line.strip())
    return m.group(1).strip() if m else None


def parse_epoch(line):
    """Return (epoch:int, train_loss:float) from a per-epoch summary line, else None."""
    m = _EPOCH_RE.match(line.strip())
    if not m:
        return None
    return int(m.group(1)), float(m.group(2))


def load_state(path):
    """Load the resumable cache (str(nw)->str(seed)->record); {} if absent."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save_state(path, state):
    """Atomic write: dump to a temp file then os.replace (POSIX-atomic) so a
    crash mid-write can't corrupt the resume cache on a multi-day run."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def record_point(state, nw_star, seed, metric, log_dir):
    state.setdefault(str(nw_star), {})[str(seed)] = {
        "metric": float(metric), "log_dir": log_dir}


def is_done(state, nw_star, seed):
    return str(seed) in state.get(str(nw_star), {})


def get_metric(state, nw_star, seed):
    return state[str(nw_star)][str(seed)]["metric"]


def seed_mean(state, nw_star):
    recs = state[str(nw_star)]
    return float(np.mean([r["metric"] for r in recs.values()]))


def measure_capacity(nw_min, nw_max, tol, coarse_step, max_iters, measure_fn):
    """Find the largest N_w* with mean metric <= tol via coarse grid + bisection.

    `measure_fn(nw_star) -> float` returns the seed-mean metric; this function
    caches it so no point is measured twice. Returns a dict with keys:
      visited : {nw_star: metric}
      bracket : (lo, hi) integer bracket straddling the crossing, or None
      crossing: interpolated N_w* (0.0 if none pass; nw_max if all pass)
      status  : 'crossed' | 'above_max' | 'below_min'
    """
    visited = {}

    def m(n):
        if n not in visited:
            visited[n] = float(measure_fn(n))
        return visited[n]

    # PHASE 1 — coarse grid, short-circuit at first failing point.
    for n in coarse_grid(nw_min, nw_max, coarse_step):
        if m(n) > tol:
            break

    passing = [n for n, v in visited.items() if v <= tol]
    failing = [n for n, v in visited.items() if v > tol]

    if not passing:
        return {"visited": visited, "bracket": None, "crossing": 0.0,
                "status": "below_min"}
    if not failing:
        return {"visited": visited, "bracket": None, "crossing": float(nw_max),
                "status": "above_max"}

    # PHASE 2 — integer bisection inside [lo, hi].
    lo = max(passing)
    hi = min(f for f in failing if f > lo)
    for _ in range(max_iters):
        if hi - lo <= 1:
            break
        mid = (lo + hi) // 2
        if m(mid) <= tol:
            lo = mid
        else:
            hi = mid

    nw = np.array(sorted(visited), dtype=np.float64)
    metric = np.array([visited[int(n)] for n in nw])
    crossing = find_threshold_crossing(nw, metric, tol)
    return {"visited": visited, "bracket": (lo, hi), "crossing": crossing,
            "status": "crossed"}


def plot_loss_seeds(losses, out_path, title):
    """FIG 1: log-y train-loss vs epoch, one line per seed (alphav style).

    `losses` maps seed -> per-epoch loss array. Seeds with empty arrays are
    skipped; if all are empty, no file is written.
    """
    out_path = Path(out_path)
    pairs = [(s, np.asarray(a, float)) for s, a in sorted(losses.items())
             if np.asarray(a, float).size > 0]
    if not pairs:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for seed, arr in pairs:
        ax.plot(np.arange(1, arr.size + 1), arr, lw=1.2, label=f"seed {seed}")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss (mean over channels)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_metrics_mean(per_seed, out_path, title):
    """FIG 2: per-wavelength metrics averaged over seeds (3 panels).

    `per_seed` is a list of test_results.json dicts (one per seed) sharing the
    same Nw* wavelength grid, so per-channel arrays align and can be averaged.
    """
    out_path = Path(out_path)
    def avg(key):
        return np.mean([np.asarray(d[key], float) for d in per_seed], axis=0)
    trans = avg("transformation_error_per_channel")
    mse = avg("mse_output_per_channel")
    cos = avg("cosine_similarity_per_channel")
    ch = np.arange(1, trans.size + 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(ch, trans, "o-"); ax[0].set_ylabel("Transformation Error")
    ax[0].set_title(f"Transformation Error (mean={trans.mean():.4e})")
    ax[1].plot(ch, cos, "o-"); ax[1].set_ylabel("Cosine Similarity")
    ax[1].set_title(f"Cosine Similarity (mean={cos.mean():.6f})")
    ax[2].semilogy(ch, mse, "o-"); ax[2].set_ylabel("MSE_Output")
    ax[2].set_title(f"MSE_Output (mean={mse.mean():.4e})")
    for a in ax:
        a.set_xlabel("Wavelength channel"); a.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_b_summary(nw_list, metric_table, tol, metric_name, B, crossing,
                   out_path):
    """FIG 3: 3-panel B summary adapted from alphav visualize_run.py.

    (a) metric vs N_w* across seeds + tolerance line + per-seed crossings.
    (b) metric-table heatmap (rows N_w*, cols seeds), tolerance on colorbar.
    (c) per-seed measured N_w* bars + mean +/- std band.
    No master-form prediction line; log-y / data-driven color limits.
    """
    out_path = Path(out_path)
    nw = np.asarray(nw_list, float)
    table = np.asarray(metric_table, float)   # (n_nw, S)
    n_nw, S = table.shape
    per_seed = np.array([find_threshold_crossing(nw, table[:, s], tol)
                         for s in range(S)])
    mean = float(np.mean(per_seed))
    std = float(np.std(per_seed, ddof=1)) if S > 1 else 0.0
    cmap = plt.get_cmap("tab10")

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 2, 2], hspace=0.45)

    axA = fig.add_subplot(gs[0])
    for s in range(S):
        axA.plot(nw, table[:, s], "o-", color=cmap(s % 10), alpha=0.85,
                 label=f"seed {s}")
        cx = per_seed[s]
        if 0 < cx < nw[-1] + 1e-9:
            axA.axvline(cx, color=cmap(s % 10), ls=":", alpha=0.5)
    axA.axhline(tol, color="k", ls="--", lw=1.0, label=f"tolerance = {tol:g}")
    axA.set_yscale("log")
    axA.set_xlabel(r"task capacity $N_w^*$")
    axA.set_ylabel(metric_name)
    axA.set_title(rf"{metric_name} vs $N_w^*$ across seeds  (B={B})")
    axA.legend(loc="best", fontsize=9)
    axA.grid(True, which="both", alpha=0.3)

    axB = fig.add_subplot(gs[1])
    finite = table[np.isfinite(table)]
    vmin = float(finite.min()) if finite.size else 0.0
    vmax = float(finite.max()) if finite.size else 1.0
    im = axB.imshow(table, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axB.set_yticks(range(n_nw)); axB.set_yticklabels([str(int(n)) for n in nw])
    axB.set_xticks(range(S)); axB.set_xticklabels([f"s{s}" for s in range(S)])
    axB.set_ylabel(r"$N_w^*$"); axB.set_xlabel("seed")
    axB.set_title("metric table (rows: $N_w^*$, cols: seeds)")
    cb = fig.colorbar(im, ax=axB, fraction=0.04, pad=0.02)
    if vmin <= tol <= vmax:
        cb.ax.axhline((tol - vmin) / (vmax - vmin), color="red", lw=1.5)
    cb.set_label(f"{metric_name} (tol={tol:g} red)")
    for s in range(S):
        cx = per_seed[s]
        if 0 < cx < nw[-1] + 1e-9:
            idx = float(np.interp(cx, nw, np.arange(n_nw)))
            axB.plot(s, idx, "*", color="red", ms=12,
                     markeredgecolor="white", markeredgewidth=0.7)

    axC = fig.add_subplot(gs[2])
    xs = np.arange(S)
    axC.bar(xs, per_seed, color=[cmap(s % 10) for s in range(S)], alpha=0.85,
            edgecolor="black", lw=0.5)
    axC.axhline(mean, color="k", lw=1.5, label=f"mean = {mean:.3f}")
    axC.axhspan(max(0.0, mean - std), mean + std, color="gray", alpha=0.18,
                label=f"+/-1 std = {std:.3f}")
    axC.set_xticks(xs); axC.set_xticklabels([f"s{s}" for s in xs])
    axC.set_ylabel(r"$N_w^{*,meas}$ (per seed)"); axC.set_xlabel("seed")
    axC.set_title(f"per-seed capacity (interp mean = {crossing:.3f})")
    axC.legend(loc="best", fontsize=9)
    axC.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Capacity diagnostics for B={B}", fontsize=12, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


@dataclass
class RunContext:
    gpus: list            # e.g. ["0", "1"]
    seeds: int            # replicate count
    passthrough: list     # extra args forwarded to main.py
    metric_name: str      # which test_results.json key to threshold on
    out_dir: Path
    B: int
    state: dict
    state_path: Path
    run_one: callable     # (nw_star, seed, gpu, passthrough, tee_path) -> dict
    launch_stagger_s: float = 75.0   # >=70s: main.py log dirs are second-precision


def run_one(nw_star, seed, gpu, passthrough, tee_path):
    """Run main.py once; stream+tee stdout; return metrics + loss trace + dirs.

    Returns {metrics_all: dict, loss_trace: np.ndarray, per_channel: dict,
    log_dir: str}. Raises on non-zero exit or if 'Log dir:' never appears.
    """
    cmd = build_main_command(nw_star, seed, gpu, passthrough)
    log_dir, losses = None, []
    Path(tee_path).parent.mkdir(parents=True, exist_ok=True)
    with open(tee_path, "w") as tee:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            tee.write(line); tee.flush()
            if log_dir is None:
                ld = parse_log_dir(line)
                if ld:
                    log_dir = ld
                    continue
            ep = parse_epoch(line)
            if ep:
                losses.append(ep[1])
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"main.py exited {ret}; see {tee_path}")
    if log_dir is None:
        raise RuntimeError(f"No 'Log dir:' in main.py output; see {tee_path}")
    with open(os.path.join(log_dir, "test_results.json")) as f:
        res = json.load(f)
    return {
        "metrics_all": res,
        "loss_trace": np.asarray(losses, float),
        "per_channel": {k: v for k, v in res.items()
                        if k.endswith("_per_channel")},
        "log_dir": log_dir,
    }


def _diag_dir(ctx, nw_star):
    return ctx.out_dir / "diagnostics" / f"B={ctx.B}" / f"Nw={nw_star}"


def measure_point(nw_star, ctx):
    """Run all seeds at nw_star (resume-aware), write artifacts, return seed-mean.

    Seeds already in the state cache are skipped. New seeds are dispatched across
    ctx.gpus with >=launch_stagger_s spacing (log dirs are second-precision), in
    waves of len(gpus). Artifacts (loss_seeds.png, test_metrics_mean.png) are
    (re)rendered from every seed's run, and the state cache is persisted.
    """
    diag = _diag_dir(ctx, nw_star)
    diag.mkdir(parents=True, exist_ok=True)

    todo = [s for s in range(ctx.seeds) if not is_done(ctx.state, nw_star, s)]
    failures = []
    for wave_start in range(0, len(todo), len(ctx.gpus)):
        wave = todo[wave_start:wave_start + len(ctx.gpus)]
        procs = []
        with ThreadPoolExecutor(max_workers=len(wave)) as ex:
            for i, seed in enumerate(wave):
                if i > 0:
                    time.sleep(ctx.launch_stagger_s)  # avoid log-dir collisions
                gpu = ctx.gpus[i % len(ctx.gpus)]
                tee = diag / f"run_seed{seed}.log"
                procs.append((seed, ex.submit(
                    ctx.run_one, nw_star, seed, gpu, ctx.passthrough, str(tee))))
            # Collect every seed's result; record the ones that succeeded even
            # if a sibling in the wave failed, so a crash never discards a
            # completed (and expensive) run. Surface failures after the wave.
            for seed, fut in procs:
                try:
                    out = fut.result()
                except Exception as e:  # noqa: BLE001 - report, don't swallow
                    failures.append((seed, e))
                    continue
                metric = float(out["metrics_all"][ctx.metric_name])
                record_point(ctx.state, nw_star, seed, metric, out["log_dir"])
                np.save(diag / f"loss_seed{seed}.npy", out["loss_trace"])
                # persist per-channel metrics into the diag dir so artifact
                # rendering (and resume) never depends on main.py's log_dir.
                with open(diag / f"metrics_seed{seed}.json", "w") as f:
                    json.dump(out["per_channel"], f)
                # copy main.py's raw per-seed metric figure if present
                src = os.path.join(out["log_dir"], "plots", "test_metrics.png")
                if os.path.exists(src):
                    shutil.copy(src, diag / f"test_metrics_seed{seed}.png")
                save_state(ctx.state_path, ctx.state)

    if failures:
        msgs = "; ".join(f"seed {s}: {e}" for s, e in failures)
        raise RuntimeError(
            f"[sweep] {len(failures)} seed(s) failed at Nw*={nw_star}: {msgs}")

    _render_point_artifacts(ctx, nw_star, diag)
    return seed_mean(ctx.state, nw_star)


def _render_point_artifacts(ctx, nw_star, diag):
    """Rebuild loss_seeds.png + test_metrics_mean.png from cached seed runs."""
    losses, per_seed = {}, []
    for s in range(ctx.seeds):
        npy = diag / f"loss_seed{s}.npy"
        if npy.exists():
            losses[s] = np.load(npy)
        mj = diag / f"metrics_seed{s}.json"
        if mj.exists():
            with open(mj) as f:
                per_seed.append(json.load(f))
    if losses:
        plot_loss_seeds(losses, diag / "loss_seeds.png", title=f"Nw*={nw_star}")
    if per_seed:
        plot_metrics_mean(per_seed, diag / "test_metrics_mean.png",
                          title=f"Nw*={nw_star}")


def parse_sweep_args(argv=None):
    """Split argv into sweep options (known) and main.py pass-through (rest)."""
    p = argparse.ArgumentParser(
        description="N_w* capacity sweep via coarse grid + bisection.",
        # Disable prefix abbreviation so a pass-through flag like `--Nw`
        # (architecture, for main.py) is NOT swallowed as an ambiguous
        # abbreviation of the sweep's own --Nw_min / --Nw_max.
        allow_abbrev=False)
    p.add_argument("--Nw_min", type=int, required=True)
    p.add_argument("--Nw_max", type=int, required=True)
    p.add_argument("--tolerance", type=float, required=True)
    p.add_argument("--metric", default="transformation_error_mean",
                   choices=["transformation_error_mean", "mse_output_mean"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    p.add_argument("--coarse_step", type=int, default=16)
    p.add_argument("--max_iters", type=int, default=8)
    p.add_argument("--B", type=int, required=True,
                   help="Bit-depth (for output naming); also pass --B through "
                        "to main.py via pass-through if training quantized.")
    p.add_argument("--out_dir", default=None)
    args, extra = p.parse_known_args(argv)
    # parse_known_args leaves the conventional `--` separator in the remainder;
    # drop it (and any stray `--`) so it isn't forwarded to main.py, which would
    # reject it as an unrecognized argument.
    passthrough = [a for a in extra if a != "--"]
    return args, passthrough


def main(argv=None):
    args, passthrough = parse_sweep_args(argv)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if args.out_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("logs") / "sweep" / f"{ts}_B{args.B}"
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "sweep_state.json"
    ctx = RunContext(
        gpus=gpus, seeds=args.seeds, passthrough=passthrough,
        metric_name=args.metric, out_dir=out_dir, B=args.B,
        state=load_state(state_path), state_path=state_path, run_one=run_one)

    print(f"[sweep] out_dir={out_dir}  metric={args.metric}  tol={args.tolerance}"
          f"  Nw*in[{args.Nw_min},{args.Nw_max}]  seeds={args.seeds}  gpus={gpus}")
    result = measure_capacity(
        args.Nw_min, args.Nw_max, args.tolerance, args.coarse_step,
        args.max_iters, measure_fn=lambda n: measure_point(n, ctx))

    _write_result_and_summary(args, ctx, result)
    print(f"[sweep] DONE  N_w* = {result['crossing']:.3f}  "
          f"bracket={result['bracket']}  status={result['status']}")


def _write_result_and_summary(args, ctx, result):
    """Persist sweep_result.json and render the B-summary figure."""
    state = ctx.state
    nw_list = sorted(int(n) for n in state)
    table = np.full((len(nw_list), args.seeds), np.nan)
    for i, n in enumerate(nw_list):
        for s in range(args.seeds):
            if is_done(state, n, s):
                table[i, s] = get_metric(state, n, s)
    plot_b_summary(nw_list, table, args.tolerance, args.metric, args.B,
                   result["crossing"],
                   ctx.out_dir / "diagnostics" / f"B={args.B}" / f"B={args.B}.png")
    out = {
        "Nw_star_capacity": result["crossing"],
        "bracket": list(result["bracket"]) if result["bracket"] else None,
        "status": result["status"],
        "tolerance": args.tolerance,
        "metric": args.metric,
        "B": args.B,
        "seeds": args.seeds,
        "visited_mean": {str(n): seed_mean(state, n) for n in nw_list},
        "passthrough": ctx.passthrough,
    }
    with open(ctx.out_dir / "sweep_result.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
