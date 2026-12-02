#!/usr/bin/env python3
"""Fit Capacity/totalneurons = F(threshold, bitdepth) on the thresh10x data.

Model family (user-proposed, 2026-08-24): smooth doubly broken power law in a
bitdepth-scaled error variable
    x = eps * L**eta,   L = 2**B - 1
    c(eps, B) = L**gamma * A * x**a1
                * [1 + (x/x1)**p] ** ((a2 - a1)/p)
                * [1 + (x/x2)**q] ** ((a3 - a2)/q)   (+ optional floor c0)
eta = 2 is the quantization-noise scaling found by the collapse analysis
(tests/capacity_collapse_check.py); here eta is fitted to test that value.

All fits run in log10 space (capdens spans ~4 decades) with per-curve equal
weighting so every (Nw, B) curve counts the same regardless of point count.
Reported: log-space RMS (dex), R^2, BIC, and the function_agent NMSE
convention mean((y-yhat)^2)/Var(y) on linear capdens for the winner.

Usage:
  python3 fit_capacity_threshold_surface.py --csv <curves.csv> [--explore]
      [--out-dir <figs dir>] [--exclude-nw 52]
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import least_squares

LOG10E = np.log10(np.e)


def load(csv_path, exclude_nw=(), min_capacity=0.0):
    """-> dict (Nw, B) -> (eps, capdens) crossed-only, B>=2, sorted by eps."""
    rows = {}
    meta = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            nw, b = int(r["Nw"]), int(r["B"])
            meta[nw] = int(r["totalneurons"])
            if r["status"] != "crossed" or b < 2 or nw in exclude_nw:
                continue
            if float(r["capacity"]) < min_capacity:
                continue
            rows.setdefault((nw, b), []).append(
                (float(r["threshold"]), float(r["capacity"])))
    out = {}
    for k, v in rows.items():
        v = np.array(sorted(v)).T
        out[k] = (v[0], v[1] / meta[k[0]])
    return out, meta


LEVELS = "Lm1"   # 'Lm1': L = 2^B - 1 (user's form); 'pow2': L = 2^B (quantizer step)


def L_of_b(b):
    return 2.0 ** b - 1.0 if LEVELS == "Lm1" else 2.0 ** b


def stack(curves, meta):
    """-> flat arrays eps, L, N, logc, w (per-curve equal weight), curve ids."""
    eps, L, N, logc, w, cid = [], [], [], [], [], []
    for (nw, b), (e, c) in sorted(curves.items()):
        n = len(e)
        eps.append(e)
        L.append(np.full(n, L_of_b(b)))
        N.append(np.full(n, float(meta[nw])))
        logc.append(np.log10(c))
        w.append(np.full(n, 1.0 / n))
        cid += [(nw, b)] * n
    return (np.concatenate(eps), np.concatenate(L), np.concatenate(N),
            np.concatenate(logc), np.concatenate(w), cid)


def soft_log10_1p_pow(t):
    """log10(1 + 10**t), overflow-safe (t = p*(log10 x - log10 xb))."""
    return np.maximum(t, 0.0) + np.log10(1.0 + 10.0 ** (-np.abs(t)))


def make_model(n_breaks, fit_eta, fit_gamma, floor):
    """floor: None | 'invN' (parameter-free 1/totalneurons) | 'fit' (c0).

    Returns (predict(theta, eps, L, N) -> log10 c, n_params, name)."""
    # theta layout: [logA, a1, (a2, lx1, lp)*n_breaks, eta?, gamma?, lc0?]
    def predict(th, eps, L, N):
        i = 2
        logA, a1 = th[0], th[1]
        alphas, lxs, lps = [a1], [], []
        for _ in range(n_breaks):
            alphas.append(th[i]); lxs.append(th[i + 1]); lps.append(th[i + 2])
            i += 3
        eta = th[i] if fit_eta else 2.0
        i += fit_eta
        gamma = th[i] if fit_gamma else 0.0
        i += fit_gamma
        lx = np.log10(eps) + eta * np.log10(L)
        y = logA + a1 * lx + gamma * np.log10(L)
        for j in range(n_breaks):
            p = 10.0 ** lps[j]
            y = y + (alphas[j + 1] - alphas[j]) / p * soft_log10_1p_pow(
                p * (lx - lxs[j]))
        if floor == "invN":
            y = np.logaddexp(-np.log(N), y / LOG10E) * LOG10E
        elif floor == "fit":
            y = np.logaddexp(th[i] / LOG10E, y / LOG10E) * LOG10E
        return y

    n = 2 + 3 * n_breaks + fit_eta + fit_gamma + (floor == "fit")
    name = (f"{n_breaks}-break" + (" +eta" if fit_eta else " (eta=2)")
            + (" +gamma" if fit_gamma else "")
            + {"invN": " +1/N floor", "fit": " +c0", None: ""}[floor])
    return predict, n, name


def make_channel_model(f_breaks, g_breaks, fit_eta, floor=None):
    """Additive two-channel error law, inverted for capacity:

        eps(c, B) = f(c) + L**(-eta) * g(c),   c = Nw*/totalneurons
    f = training/expressivity channel (B-independent), g = quantization
    channel; each a smooth (optionally singly-broken) power law in c.
    predict() inverts eps(c) -> c(eps) by bisection (monotone in c).

    theta: [lct, sf1, (sf2, lcbf, lrf)?, lcq, sg1, (sg2, lcbg, lrg)?, eta?]
    """
    def log10_eps(th, lc, lL):
        # f branch
        lct, sf1 = th[0], th[1]
        i = 2
        yf = sf1 * (lc - lct)
        for _ in range(f_breaks):
            sf2, lcb, lr = th[i], th[i + 1], th[i + 2]
            i += 3
            r = 10.0 ** lr
            yf = yf + (sf2 - sf1) / r * soft_log10_1p_pow(r * (lc - lcb))
            sf1 = sf2
        # g branch
        lcq, sg1 = th[i], th[i + 1]
        i += 2
        yg = sg1 * (lc - lcq)
        for _ in range(g_breaks):
            sg2, lcb, lr = th[i], th[i + 1], th[i + 2]
            i += 3
            r = 10.0 ** lr
            yg = yg + (sg2 - sg1) / r * soft_log10_1p_pow(r * (lc - lcb))
            sg1 = sg2
        eta = th[i] if fit_eta else 2.0
        yg = yg - eta * lL
        return np.logaddexp(yf / LOG10E, yg / LOG10E) * LOG10E

    def predict(th, eps, L, N):
        lL = np.log10(L)
        leps = np.log10(eps)
        lo = np.full(len(eps), -7.5)
        hi = np.full(len(eps), -1.0)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            below = log10_eps(th, mid, lL) < leps
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        lc = 0.5 * (lo + hi)
        if floor == "invN":
            lc = np.logaddexp(-np.log(N), lc / LOG10E) * LOG10E
        elif floor == "fit":
            lc = np.logaddexp(th[-1] / LOG10E, lc / LOG10E) * LOG10E
        return lc

    n = 4 + 3 * f_breaks + 3 * g_breaks + fit_eta + (floor == "fit")
    name = (f"channels f:{'bPL' if f_breaks else 'PL'}"
            f" g:{'bPL' if g_breaks else 'PL'}"
            + (" +eta" if fit_eta else " (eta=2)")
            + {"invN": " +1/N floor", "fit": " +c0", None: ""}[floor])
    return predict, n, name


def channel_param_names(f_breaks, g_breaks, fit_eta, floor=None):
    names = ["log10ct", "sf1"]
    for j in range(f_breaks):
        names += [f"sf{j + 2}", f"log10cbf{j + 1}", f"log10rf{j + 1}"]
    names += ["log10cq", "sg1"]
    for j in range(g_breaks):
        names += [f"sg{j + 2}", f"log10cbg{j + 1}", f"log10rg{j + 1}"]
    if fit_eta:
        names.append("eta")
    if floor == "fit":
        names.append("log10c0")
    return names


def channel_init_grid(f_breaks, g_breaks, fit_eta, eps, L, logc, floor=None):
    """Anchor inits on the data: envelope point at the high-eps end and the
    pooled quantization-collapse level at x = eps*L**2 = 1."""
    lx = np.log10(eps) + 2.0 * np.log10(L)
    m1 = np.abs(lx) < 0.4
    lc_x1 = float(np.median(logc[m1])) if m1.sum() > 5 else -3.3
    top = eps > 0.04
    lc_top = float(np.median(logc[top])) if top.sum() > 5 else -2.75
    outs = []
    for sf in (4.0, 6.0, 9.0):
        for sg in (1.2, 1.7, 2.5):
            lct = lc_top + 1.046 / sf          # f(c_top) = 9e-2
            lcq = lc_x1                        # g(c) = 1 at x = 1
            th = [lct, sf]
            if f_breaks:
                th += [sf * 2.0, lc_top - 0.15, np.log10(3.0)]
            th += [lcq, sg]
            if g_breaks:
                th += [sg * 0.5, lcq - 1.0, np.log10(2.0)]
            if fit_eta:
                th.append(2.0)
            if floor == "fit":
                th.append(-5.0)
            outs.append(np.array(th))
    return outs


def fit_model(predict, n_params, eps, L, N, logc, w, inits):
    sw = np.sqrt(w)
    best = None
    for th0 in inits:
        try:
            res = least_squares(
                lambda th: sw * (predict(th, eps, L, N) - logc), th0,
                method="lm", max_nfev=20000)
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    return best


def metrics(predict, th, eps, L, N, logc, w, n_params):
    r = predict(th, eps, L, N) - logc
    n = len(r)
    rms_u = float(np.sqrt(np.mean(r ** 2)))                 # unweighted dex
    rms_w = float(np.sqrt(np.sum(w * r ** 2) / np.sum(w)))  # curve-weighted
    ss = float(np.sum(r ** 2))
    r2 = 1.0 - ss / float(np.sum((logc - logc.mean()) ** 2))
    bic = n * np.log(ss / n) + n_params * np.log(n)
    return rms_u, rms_w, r2, bic, r


def init_grid(n_breaks, fit_eta, fit_gamma, floor, lx_lo, lx_hi, logA0):
    """Coarse multi-start grid over exponents and break placement."""
    span = lx_hi - lx_lo
    outs = []
    if n_breaks == 0:
        slopes = [(0.2,), (0.5,), (1.0,)]
        breaks = [()]
    elif n_breaks == 1:
        slopes = [(1.0, 0.3), (0.5, 0.1), (1.5, 0.5), (0.3, 0.8)]
        breaks = [(0.33,), (0.5,), (0.66,)]
    elif n_breaks == 2:
        # data-informed (explore pass): 0.65 -> 0.22 -> ~0 with knees near
        # log10 x ~ 0.1 and ~2.0; plus a rebound variant and generic spreads
        slopes = [(0.7, 0.25, 0.02), (0.65, 0.2, 0.4), (1.5, 0.7, 0.15),
                  (0.8, 0.4, 0.1), (0.4, 1.0, 0.2), (1.0, 0.3, 0.05)]
        breaks = [(0.42, 0.72), (0.33, 0.66), (0.25, 0.8)]
    else:
        slopes = [(0.9, 0.65, 0.22, 0.02), (0.3, 0.7, 0.25, 0.05),
                  (0.65, 0.22, 0.0, 0.4), (1.5, 0.8, 0.4, 0.1)]
        breaks = [(0.2, 0.45, 0.72), (0.25, 0.5, 0.75)]
    for s in slopes:
      for br in breaks:
        s = np.atleast_1d(s)
        th = [logA0, s[0]]
        for j in range(n_breaks):
            th += [s[j + 1], lx_lo + br[j] * span, np.log10(2.0)]
        if fit_eta:
            th.append(2.0)
        if fit_gamma:
            th.append(-0.5)
        if floor == "fit":
            th.append(-6.0)
        outs.append(np.array(th))
    return outs


def explore(curves, meta):
    eps, L, N, logc, w, cid = stack(curves, meta)
    lx = np.log10(eps) + 2.0 * np.log10(L)
    print(f"pooled: {len(lx)} pts, log10(x) in [{lx.min():.2f}, {lx.max():.2f}]"
          f", log10(capdens) in [{logc.min():.2f}, {logc.max():.2f}]")
    bins = np.linspace(lx.min(), lx.max(), 14)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (lx >= lo) & (lx < hi)
        if m.sum() < 8:
            continue
        A = np.polyfit(lx[m], logc[m], 1)
        print(f"  log10 x in [{lo:6.2f},{hi:6.2f}]  n={m.sum():4d}  "
              f"local slope={A[0]:6.3f}  spread={logc[m].std():.3f} dex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--exclude-nw", type=int, nargs="*", default=[])
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--levels", choices=("Lm1", "pow2"), default="Lm1",
                    help="L = 2^B - 1 (Lm1, default) or 2^B (pow2)")
    ap.add_argument("--quick", action="store_true",
                    help="reduced ladder: champions only")
    ap.add_argument("--min-capacity", type=float, default=0.0,
                    help="drop crossed rows with capacity Nw* below this")
    args = ap.parse_args()
    global LEVELS
    LEVELS = args.levels
    print(f"levels convention: {args.levels}  "
          f"min_capacity: {args.min_capacity}")

    all_curves, meta = load(args.csv, exclude_nw=set(args.exclude_nw),
                            min_capacity=args.min_capacity)
    # headline fit: the campaign's own uniform-protocol integer walks
    # (Nw=20, 36); june-sourced Nw=52 curves are held out as validation.
    curves = {k: v for k, v in all_curves.items() if k[0] in (20, 36)}
    held = {k: v for k, v in all_curves.items() if k[0] not in (20, 36)}
    print(f"fit set: {len(curves)} curves (Nw 20/36), "
          f"{sum(len(v[0]) for v in curves.values())} pts; "
          f"held out: {len(held)} curves, "
          f"{sum(len(v[0]) for v in held.values())} pts")
    if args.explore:
        explore(all_curves, meta)
        return

    eps, L, N, logc, w, cid = stack(curves, meta)
    lx_all = np.log10(eps) + 2.0 * np.log10(L)
    lx_lo, lx_hi, logA0 = lx_all.min(), lx_all.max(), np.median(logc)

    ladder = [
        (0, False, False, "invN"), (1, False, False, "invN"),
        (2, False, False, None),                     # user's form, eta=2, no floor
        (2, False, False, "invN"),                   # + parameter-free 1/N floor
        (2, True, False, "invN"),                    # test eta
        (2, True, True, "invN"),                     # + vertical L**gamma
        (2, False, True, "fit"),                     # eta=2 fixed, gamma, c0
        (2, True, True, "fit"),                      # fitted c0 instead of 1/N
        (3, True, True, "invN"),                     # one more break, control
    ]
    channel_ladder = [
        (0, 0, False, None), (0, 0, True, None),
        (1, 0, False, None), (1, 0, True, None),
        (0, 1, True, None), (1, 1, True, None),
        (0, 0, False, "invN"), (0, 0, False, "fit"),
        (1, 0, False, "fit"), (0, 0, True, "fit"), (1, 0, True, "fit"),
    ]
    if args.quick:
        ladder = [(2, True, True, "fit")]
        channel_ladder = [(0, 0, False, None), (0, 0, False, "invN"),
                          (0, 0, False, "fit"), (0, 0, True, "fit"),
                          (1, 0, False, "fit"), (1, 0, True, "fit")]
    results = []
    for nb, fe, fg, fl in ladder:
        predict, n_par, name = make_model(nb, fe, fg, fl)
        inits = init_grid(nb, fe, fg, fl, lx_lo, lx_hi, logA0)
        res = fit_model(predict, n_par, eps, L, N, logc, w, inits)
        if res is None:
            print(f"{name}: all starts failed")
            continue
        rms_u, rms_w, r2, bic, r = metrics(predict, res.x, eps, L, N, logc, w,
                                           n_par)
        pn = param_names(nb, fe, fg, fl)
        results.append((bic, name, n_par, rms_u, rms_w, r2, res, predict, pn))
        print(f"{name:30s} k={n_par:2d}  RMS={rms_u:.4f} dex "
              f"(wtd {rms_w:.4f})  R2={r2:.5f}  BIC={bic:8.1f}")
        print("    " + "  ".join(f"{a}={v:.3f}" for a, v in zip(pn, res.x)))
    for fb, gb, fe, fl in channel_ladder:
        predict, n_par, name = make_channel_model(fb, gb, fe, fl)
        inits = channel_init_grid(fb, gb, fe, eps, L, logc, fl)
        res = fit_model(predict, n_par, eps, L, N, logc, w, inits)
        if res is None:
            print(f"{name}: all starts failed")
            continue
        rms_u, rms_w, r2, bic, r = metrics(predict, res.x, eps, L, N, logc, w,
                                           n_par)
        pn = channel_param_names(fb, gb, fe, fl)
        results.append((bic, name, n_par, rms_u, rms_w, r2, res, predict, pn))
        print(f"{name:30s} k={n_par:2d}  RMS={rms_u:.4f} dex "
              f"(wtd {rms_w:.4f})  R2={r2:.5f}  BIC={bic:8.1f}")
        print("    " + "  ".join(f"{a}={v:.3f}" for a, v in zip(pn, res.x)))

    results.sort(key=lambda t: t[0])
    bic_w, name_w, k_w, rms_w_, rmsw_w, r2_w, res_w, pred_w, names = results[0]
    print(f"\nWINNER by BIC: {name_w}")
    th = res_w.x
    # parameter uncertainties from the LM jacobian
    J = res_w.jac
    dof = max(len(logc) - k_w, 1)
    s2 = 2 * res_w.cost / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(k_w, np.nan)
    for nm, v, e in zip(names, th, err):
        print(f"  {nm:8s} = {v:10.4f} +- {e:.4f}")

    # per-curve residual summary + linear-space NMSE (function_agent convention)
    r = pred_w(th, eps, L, N) - logc
    print("\nper-curve RMS residual (dex), fit set:")
    for key in sorted(curves):
        m = np.array([c == key for c in cid])
        print(f"  Nw={key[0]:2d} B={key[1]}  n={m.sum():4d}  "
              f"RMS={np.sqrt(np.mean(r[m]**2)):.4f}  "
              f"bias={r[m].mean():+.4f}")
    chat = 10.0 ** pred_w(th, eps, L, N)
    c = 10.0 ** logc
    nmse_lin = float(np.mean((c - chat) ** 2) / np.var(c))
    nmse_log = float(np.mean((np.log10(chat) - logc) ** 2) / np.var(logc))
    print(f"\nNMSE (linear capdens, function_agent convention) = {nmse_lin:.3e}")
    print(f"NMSE (log10 capdens) = {nmse_log:.3e}")

    if held:
        eh, Lh, Nh, logch, wh, cidh = stack(held, meta)
        rh = pred_w(th, eh, Lh, Nh) - logch
        print("\nheld-out validation (june-protocol Nw=52), residual vs "
              "headline fit:")
        for key in sorted(held):
            m = np.array([c == key for c in cidh])
            print(f"  Nw={key[0]:2d} B={key[1]}  n={m.sum():4d}  "
                  f"RMS={np.sqrt(np.mean(rh[m]**2)):.4f}  "
                  f"bias={rh[m].mean():+.4f}")
        print(f"  overall: RMS={np.sqrt(np.mean(rh**2)):.4f} dex, "
              f"bias={rh.mean():+.4f} dex")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        render(all_curves, meta, pred_w, th, os.path.join(
            args.out_dir, "fig6_surface_fit.png"), name_w)


def param_names(n_breaks, fit_eta, fit_gamma, floor):
    names = ["log10A", "a1"]
    for j in range(n_breaks):
        names += [f"a{j + 2}", f"log10x{j + 1}", f"log10p{j + 1}"]
    if fit_eta:
        names.append("eta")
    if fit_gamma:
        names.append("gamma")
    if floor == "fit":
        names.append("log10c0")
    return names


def render(curves, meta, predict, th, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B_RAMP = {2: "#86b6ef", 3: "#619fe9", 4: "#3987e5", 5: "#2771ca",
              6: "#1c5cab", 7: "#14498b", 8: "#0d366b"}
    SURFACE, INK, INK2, MUTED, GRID = ("#fcfcfb", "#0b0b0b", "#52514e",
                                       "#898781", "#e1e0d9")
    nws = sorted({k[0] for k in curves})
    fig, axes = plt.subplots(2, len(nws), figsize=(4.6 * len(nws), 7.4),
                             sharex="col", height_ratios=[2.4, 1.0])
    axes = np.atleast_2d(axes.T).T if len(nws) > 1 else axes.reshape(2, 1)
    fig.patch.set_facecolor(SURFACE)
    for j, nw in enumerate(nws):
        ax, axr = axes[0, j], axes[1, j]
        for a in (ax, axr):
            a.set_facecolor(SURFACE)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            a.tick_params(colors=MUTED, labelsize=8)
            a.grid(True, color=GRID, linewidth=0.6)
            a.set_axisbelow(True)
        for b in range(2, 9):
            if (nw, b) not in curves:
                continue
            e, c = curves[(nw, b)]
            Lb = np.full(len(e), L_of_b(b))
            Nb = np.full(len(e), float(meta[nw]))
            fit = 10.0 ** predict(th, e, Lb, Nb)
            ax.plot(e, c, ".", color=B_RAMP[b], markersize=3.5,
                    label=f"B = {b}")
            ax.plot(e, fit, "-", color=B_RAMP[b], linewidth=1.1, alpha=0.75)
            axr.plot(e, np.log10(c) - np.log10(fit), "-", color=B_RAMP[b],
                     linewidth=1.0)
        axr.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        axr.set_xscale("log")
        axr.set_ylim(-0.25, 0.25)
        ax.set_title(f"Nw = {nw}  ({meta[nw]:,} neurons)", fontsize=10,
                     color=INK)
        axr.set_xlabel("error threshold", fontsize=9, color=INK2)
        if j == 0:
            ax.set_ylabel("Nw*/totalneurons  (dots = data, lines = fit)",
                          fontsize=9, color=INK2)
            axr.set_ylabel("residual (dex)", fontsize=9, color=INK2)
            leg = ax.legend(loc="upper left", fontsize=8, frameon=False,
                            labelcolor=INK2)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
