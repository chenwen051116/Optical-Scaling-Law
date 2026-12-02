#!/usr/bin/env python3
"""Data-collapse test for the thresh10x capacity-vs-error curves.

Question: does a function g(B) exist so that

    (Nw*/totalneurons) * g(B)  =  F(error threshold)

collapses every (Nw, B) curve onto one master curve F?

A multiplicative g(B) is a constant vertical shift in log space, so the test
is: fit, per curve, the vertical shift that best aligns it with a shared
master curve (alternating least squares on the common threshold grid), then
measure (a) how much of the cross-curve spread the shifts remove, (b) whether
the residual shift still varies with error (it shouldn't, if g(B) alone can
do it), and (c) whether shifts for the same B agree across Nw (they should,
if dividing by totalneurons already removed the size dependence).

For comparison the same machinery runs on the inverted curves (log-error as a
function of log-capacity-density), which tests the alternative collapse
error -> error / h(B), i.e. a horizontal shift.

Usage:
  python3 capacity_collapse_check.py --csv <curves.csv> [--out-dir figs]
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B_RAMP = {2: "#86b6ef", 3: "#619fe9", 4: "#3987e5", 5: "#2771ca",
          6: "#1c5cab", 7: "#14498b", 8: "#0d366b"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def load_curves(path):
    """-> curves {(nw, b): (log10_eps, log10_capdens)}, sorted by eps."""
    raw = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["status"] != "crossed" or r["B"] == "1":
                continue
            nw, b = int(r["Nw"]), int(r["B"])
            if nw not in (20, 36):
                continue
            cap = float(r["capacity"])
            if cap <= 0:
                continue
            dens = cap / int(r["totalneurons"])
            raw.setdefault((nw, b), []).append((np.log10(float(r["threshold"])),
                                                np.log10(dens)))
    return {k: tuple(np.array(sorted(v)).T) for k, v in raw.items()}


def als_collapse(xs, ys, n_grid=80, n_iter=200):
    """Vertical-shift collapse of curves y_k(x) onto a master curve.

    Interpolates every curve onto a common x grid, then alternates
    master[t] = mean_k(y + s_k), s_k = mean_t(master - y) until converged.
    Returns (grid, master, shifts {k}, rms_before, rms_after, resid {k}).
    rms_* are the mean over grid points of the std across curves, in dex.
    """
    keys = list(xs)
    lo = min(x.min() for x in xs.values())
    hi = max(x.max() for x in xs.values())
    grid = np.linspace(lo, hi, n_grid)
    Y = np.full((len(keys), n_grid), np.nan)
    for i, k in enumerate(keys):
        m = (grid >= xs[k].min()) & (grid <= xs[k].max())
        Y[i, m] = np.interp(grid[m], xs[k], ys[k])
    cover = np.sum(~np.isnan(Y), axis=0) >= 2
    s = np.zeros(len(keys))
    for _ in range(n_iter):
        M = np.nanmean(Y + s[:, None], axis=0)
        s_new = np.array([np.nanmean(M[~np.isnan(Y[i])] - Y[i, ~np.isnan(Y[i])])
                          for i in range(len(keys))])
        s_new -= s_new.mean()
        if np.allclose(s_new, s, atol=1e-12):
            s = s_new
            break
        s = s_new
    M = np.nanmean(Y + s[:, None], axis=0)
    resid = Y + s[:, None] - M[None, :]
    rms_before = np.nanmean(np.nanstd(Y[:, cover], axis=0))
    rms_after = np.nanmean(np.nanstd((Y + s[:, None])[:, cover], axis=0))
    resid_by_key = {k: (grid[~np.isnan(Y[i])], resid[i, ~np.isnan(Y[i])])
                    for i, k in enumerate(keys)}
    shifts = dict(zip(keys, s))
    return grid, M, shifts, rms_before, rms_after, resid_by_key


def build_Y(xs, ys, n_grid=80):
    """Interpolate curves onto a common grid -> (keys, grid, Y, cover)."""
    keys = list(xs)
    lo = min(x.min() for x in xs.values())
    hi = max(x.max() for x in xs.values())
    grid = np.linspace(lo, hi, n_grid)
    Y = np.full((len(keys), n_grid), np.nan)
    for i, k in enumerate(keys):
        m = (grid >= xs[k].min()) & (grid <= xs[k].max())
        Y[i, m] = np.interp(grid[m], xs[k], ys[k])
    cover = np.sum(~np.isnan(Y), axis=0) >= 2
    return keys, grid, Y, cover


def fit_user_form_direct(xs, ys, n_grid=80):
    """Directly optimise a, b so shifts log10(a+(2^B-1)^b) minimise the
    cross-curve spread. Returns (a, b, spread_dex)."""
    from scipy.optimize import minimize
    keys, grid, Y, cover = build_Y(xs, ys, n_grid)
    Bv = np.array([k[1] for k in keys], float)

    def spread(p):
        a, b = p
        g = a + (2.0 ** Bv - 1.0) ** b
        if np.any(g <= 0) or not np.all(np.isfinite(g)):
            return 1e6
        s = np.log10(g)
        return np.nanmean(np.nanstd((Y + s[:, None])[:, cover], axis=0))

    best = None
    for p0 in [(1.0, -0.7), (0.01, -1.0), (10.0, -0.5), (1.0, 2.0),
               (0.0001, 2.0), (5.0, 1.0), (1.0, -2.0)]:
        r = minimize(spread, p0, method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], best.x[1], best.fun


def fit_user_form_shifts(bs, target):
    """Least-squares fit target(B) ~ k + log10(a+(2^B-1)^b) -> (a, b, r2)."""
    from scipy.optimize import minimize
    bs = np.asarray(bs, float)
    y = np.asarray(target, float)

    def sse(p):
        a, b = p
        g = a + (2.0 ** bs - 1.0) ** b
        if np.any(g <= 0) or not np.all(np.isfinite(g)):
            return 1e6
        pred = np.log10(g)
        pred = pred - pred.mean() + y.mean()
        return np.sum((y - pred) ** 2)

    best = None
    for p0 in [(1.0, -0.7), (0.01, -1.0), (10.0, -0.5), (1.0, 2.0),
               (0.0001, 2.0), (5.0, 1.0), (1.0, -2.0)]:
        r = minimize(sse, p0, method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    r2 = 1 - best.fun / max(np.sum((y - y.mean()) ** 2), 1e-30)
    return best.x[0], best.x[1], r2


def fit_forms(bs, log_g):
    """Fit log10 g(B) against candidate forms; -> list of (name, pred, r2)."""
    bs = np.asarray(bs, float)
    y = np.asarray(log_g, float)
    out = []
    for name, xdesign in [("g(B) = B^a", np.log10(bs)),
                          ("g(B) = c^B", bs),
                          ("g(B) = a*log2(B)+d  [additive]", np.log2(bs))]:
        A = np.vstack([xdesign, np.ones_like(xdesign)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)
        out.append((name, coef, pred, ss))
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    curves = load_curves(args.csv)
    keys = sorted(curves)
    xs = {k: curves[k][0] for k in keys}
    ys = {k: curves[k][1] for k in keys}

    # ---- vertical collapse: capdens * g(B) = F(eps) --------------------
    grid, M, s, rms0, rms1, resid = als_collapse(xs, ys)
    print("== vertical collapse: (Nw*/totalneurons) * g(B) = F(eps) ==")
    print(f"cross-curve spread, no g(B):   {rms0:.3f} dex  (x{10**rms0:.2f})")
    print(f"cross-curve spread, best g(B): {rms1:.3f} dex  (x{10**rms1:.2f})")
    print(f"spread removed: {100 * (1 - rms1 / rms0):.1f}%")

    print("\nper-curve shift log10 g (mean-centred):")
    for k in keys:
        print(f"  Nw={k[0]:2d} B={k[1]}: {s[k]:+.3f}")
    bs = sorted({b for _, b in keys})
    same_b_gap = [abs(s[(20, b)] - s[(36, b)]) for b in bs
                  if (20, b) in s and (36, b) in s]
    print(f"Nw20-vs-Nw36 shift gap at same B: mean {np.mean(same_b_gap):.3f} dex"
          f" (neuron-normalisation quality)")

    # does the required shift drift with error? (it must not, for pure g(B))
    print("\nresidual vs error (after best g(B)) — per-curve drift:")
    drift = {}
    for k in keys:
        gx, gr = resid[k]
        drift[k] = gr.max() - gr.min()
        print(f"  Nw={k[0]:2d} B={k[1]}: residual range {drift[k]:.3f} dex")
    print(f"worst curve drift: {max(drift.values()):.3f} dex "
          f"(x{10**max(drift.values()):.2f} capacity)")

    # g(B) functional form, averaging shifts across Nw at each B
    log_g = [np.mean([s[k] for k in keys if k[1] == b]) for b in bs]
    fits = fit_forms(bs, log_g)
    print("\ncandidate forms for g(B) (fit to the required shifts):")
    for name, coef, pred, r2 in fits:
        print(f"  {name:34s} coef={np.round(coef, 3)}  R^2={r2:.4f}")
    a_v, b_v, r2_v = fit_user_form_shifts(bs, log_g)
    print(f"  {'g(B) = a+(2^B-1)^b':34s} a={a_v:.4g} b={b_v:.4g}  R^2={r2_v:.4f}")
    a_d, b_d, sp_d = fit_user_form_direct(xs, ys)
    print(f"direct best-collapse with g=a+(2^B-1)^b: a={a_d:.4g} b={b_d:.4g}"
          f" -> spread {sp_d:.3f} dex (nonparametric floor {rms1:.3f})")

    # ---- horizontal collapse for comparison: eps/h(B) ------------------
    xs_i = {k: ys[k] for k in keys}   # invert: eps as function of capdens
    ys_i = {k: xs[k] for k in keys}
    _, _, u, rms0h, rms1h, _ = als_collapse(xs_i, ys_i)
    print("\n== horizontal collapse (comparison): capdens = F(eps / h(B)) ==")
    print(f"spread, no h(B):   {rms0h:.3f} dex   best h(B): {rms1h:.3f} dex"
          f"   removed: {100 * (1 - rms1h / rms0h):.1f}%")
    log_h = [np.mean([u[k] for k in keys if k[1] == b]) for b in bs]
    for name, coef, pred, r2 in fit_forms(bs, log_h):
        print(f"  {name:34s} coef={np.round(coef, 3)}  R^2={r2:.4f}")
    a_h, b_h, r2_h = fit_user_form_shifts(bs, log_h)
    print(f"  {'h(B) = a+(2^B-1)^b':34s} a={a_h:.4g} b={b_h:.4g}  R^2={r2_h:.4f}")
    a_hd, b_hd, sp_hd = fit_user_form_direct(xs_i, ys_i)
    print(f"direct best-collapse with h=a+(2^B-1)^b: a={a_hd:.4g} b={b_hd:.4g}"
          f" -> spread {sp_hd:.3f} dex (nonparametric floor {rms1h:.3f})")

    # ---- combined: capdens * g(B) = F(eps / h(B)) ----------------------
    xs2 = {k: xs[k] - u[k] for k in keys}   # u = log10 shift of eps
    _, _, s2, rms0c, rms1c, _ = als_collapse(xs2, ys)
    print("\n== combined collapse: capdens * g(B) = F(eps / h(B)) ==")
    print(f"spread after h(B) only: {rms0c:.3f} dex   after h(B)+g(B): "
          f"{rms1c:.3f} dex  (x{10**rms1c:.2f})")
    log_g2 = [np.mean([s2[k] for k in keys if k[1] == b]) for b in bs]
    for name, coef, pred, r2 in fit_forms(bs, log_g2):
        print(f"  {name:34s} coef={np.round(coef, 3)}  R^2={r2:.4f}")

    # ---- figure --------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    style(ax)
    for k in keys:
        ls = "-" if k[0] == 36 else (0, (5, 2))
        ax.plot(10 ** xs[k], 10 ** (ys[k] + s[k]), linestyle=ls,
                color=B_RAMP[k[1]], linewidth=1.6)
    ax.plot(10 ** grid, 10 ** M, color=INK, linewidth=0.9, alpha=0.55,
            label="master F(eps)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("error threshold", fontsize=10, color=INK2)
    ax.set_ylabel("(Nw*/totalneurons) x g(B)", fontsize=10, color=INK2)
    ax.set_title(f"best multiplicative collapse\nspread {rms0:.2f} -> "
                 f"{rms1:.2f} dex ({100 * (1 - rms1 / rms0):.0f}% removed)",
                 fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")

    ax = axes[1]
    style(ax)
    for k in keys:
        gx, gr = resid[k]
        ls = "-" if k[0] == 36 else (0, (5, 2))
        ax.plot(10 ** gx, gr, linestyle=ls, color=B_RAMP[k[1]], linewidth=1.4)
    ax.axhline(0, color=BASELINE, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("error threshold", fontsize=10, color=INK2)
    ax.set_ylabel("residual from master (dex)", fontsize=10, color=INK2)
    ax.set_title("what g(B) cannot fix:\nresidual drift vs error",
                 fontsize=10, color=INK)

    ax = axes[2]
    style(ax)
    ax.plot(bs, log_g, "o", color=INK, markersize=6, label="required log10 g(B)")
    for (name, coef, pred, r2), style_ls in zip(fits, ["-", (0, (4, 2)), (0, (1, 2))]):
        ax.plot(bs, pred, linestyle=style_ls, linewidth=1.4,
                label=f"{name.split('  ')[0]}  R$^2$={r2:.3f}")
    ax.set_xlabel("bitdepth B", fontsize=10, color=INK2)
    ax.set_ylabel("log10 g(B)  (mean-centred)", fontsize=10, color=INK2)
    ax.set_title("shift vs B and candidate forms", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2)

    fig.suptitle("Collapse test: (Nw*/totalneurons) x g(B) = F(error)   "
                 "(solid Nw=36, dashed Nw=20; color = B)",
                 fontsize=10, color=INK2, y=1.02)
    fig.tight_layout()
    out = os.path.join(args.out_dir, "fig4_collapse_test.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
