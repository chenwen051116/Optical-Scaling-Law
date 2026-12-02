#!/usr/bin/env python3
"""Finalize the thresh10x capacity-threshold-bitdepth law.

Refits the chosen models with parameter uncertainties, runs a cross-size
generalization check, renders fig6 (data vs law + residuals), and writes
the final constants to threshold_law.json.

Models finalized (see fit_capacity_threshold_surface.py for the ladder):
  LAW  (physical, 4 params):  eps(c,B) = (c/ct)**mu + L**-2 * (c/cq)**nu
  LAW+ (refined, 7 params):   f-branch singly broken (envelope steepens)
  DBPL (user's explicit form, 11 params): smooth doubly broken power law
        in x = eps*L**eta with L**gamma prefactor and floor c0

Usage: python3 finalize_threshold_law.py --csv <curves.csv> --out-dir <figs>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_capacity_threshold_surface as F


def errors(res, n, k):
    J = res.jac
    s2 = 2 * res.cost / max(n - k, 1)
    try:
        return np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def fit_and_report(tag, spec, curves, meta, family="channels"):
    eps, L, N, logc, w, cid = F.stack(curves, meta)
    if family == "channels":
        fb, gb, fe, fl = spec
        predict, k, name = F.make_channel_model(fb, gb, fe, fl)
        inits = F.channel_init_grid(fb, gb, fe, eps, L, logc, fl)
        names = F.channel_param_names(fb, gb, fe, fl)
    else:
        predict, k, name = F.make_model(*spec)
        lx = np.log10(eps) + 2.0 * np.log10(L)
        inits = F.init_grid(*spec, lx.min(), lx.max(), np.median(logc))
        names = F.param_names(*spec)
    res = F.fit_model(predict, k, eps, L, N, logc, w, inits)
    rms_u, rms_w, r2, bic, r = F.metrics(predict, res.x, eps, L, N, logc, w, k)
    err = errors(res, len(logc), k)
    print(f"\n[{tag}] {name}  k={k}  RMS={rms_u:.4f} dex  R2={r2:.5f}  "
          f"BIC={bic:.1f}")
    for nm, v, e in zip(names, res.x, err):
        print(f"    {nm:10s} = {v:10.4f} +- {e:.4f}")
    return {"tag": tag, "name": name, "k": k, "rms_dex": rms_u, "r2": r2,
            "bic": bic, "params": dict(zip(names, map(float, res.x))),
            "param_err": dict(zip(names, map(float, err)))}, predict, res.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    all_curves, meta = F.load(args.csv)                    # all points, B>=2
    cont_curves, _ = F.load(args.csv, min_capacity=2.0)    # continuum region
    fit20 = {k: v for k, v in cont_curves.items() if k[0] == 20}
    fit36 = {k: v for k, v in cont_curves.items() if k[0] == 36}
    fitset = {k: v for k, v in cont_curves.items() if k[0] in (20, 36)}
    held52 = {k: v for k, v in all_curves.items() if k[0] == 52}

    out = {"csv": args.csv, "fit_set": "Nw20+36, crossed, B>=2, Nw*>=2",
           "levels": "L = 2^B - 1", "models": []}

    # headline physical law, eta = 2 pinned
    law, pred_law, th_law = fit_and_report(
        "LAW", (0, 0, False, None), fitset, meta)
    # eta free (consistency check)
    law_eta, _, _ = fit_and_report("LAW+eta", (0, 0, True, None), fitset, meta)
    # refined envelope (broken f-branch)
    lawp, pred_lawp, th_lawp = fit_and_report(
        "LAW+", (1, 0, False, None), fitset, meta)
    # user's explicit DBPL (on the FULL fit set incl. onset, as before)
    full_fitset = {k: v for k, v in all_curves.items() if k[0] in (20, 36)}
    dbpl, pred_dbpl, th_dbpl = fit_and_report(
        "DBPL", (2, True, True, "fit"), full_fitset, meta, family="dbpl")
    out["models"] = [law, law_eta, lawp, dbpl]

    # cross-size generalization: fit LAW on Nw20 alone, score on Nw36
    m20, p20, t20 = fit_and_report("LAW@Nw20", (0, 0, False, None), fit20,
                                   meta)
    e36, L36, N36, lc36, w36, _ = F.stack(fit36, meta)
    r36 = p20(t20, e36, L36, N36) - lc36
    print(f"\ncross-size: LAW fit on Nw20 only -> Nw36: "
          f"RMS={np.sqrt(np.mean(r36**2)):.4f} dex, bias={r36.mean():+.4f}")
    out["cross_size_nw20_to_nw36"] = {
        "rms_dex": float(np.sqrt(np.mean(r36 ** 2))),
        "bias_dex": float(r36.mean())}

    # held-out june-protocol Nw52 vs the headline law
    if held52:
        e52, L52, N52, lc52, w52, _ = F.stack(held52, meta)
        r52 = pred_law(th_law, e52, L52, N52) - lc52
        print(f"held-out Nw52 (june protocol) vs LAW: "
              f"RMS={np.sqrt(np.mean(r52**2)):.4f} dex, "
              f"bias={r52.mean():+.4f}")
        out["heldout_nw52"] = {"rms_dex": float(np.sqrt(np.mean(r52 ** 2))),
                               "bias_dex": float(r52.mean())}

    with open(os.path.join(args.out_dir, "..", "threshold_law.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote threshold_law.json")

    F.render(all_curves, meta, pred_law, th_law,
             os.path.join(args.out_dir, "fig6_surface_fit.png"),
             "Surface fit: eps(c,B) = (c/ct)^mu + (2^B-1)^-2 (c/cq)^nu"
             "   [4 params]")


if __name__ == "__main__":
    main()
