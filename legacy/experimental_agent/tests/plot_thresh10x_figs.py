#!/usr/bin/env python3
"""Figures for the thresh10x capacity-vs-threshold campaign.

Reads the CSV written by capacity_vs_threshold.py and renders:
  fig1_capacity_vs_threshold_panels.png — Nw=20 (left) / Nw=36 (right),
      x = error threshold (log), y = capacity Nw*, one line per B (ordinal
      blue ramp, light→dark with B).
  fig2_capacity_surface_3d.png — x = bitdepth, y = threshold (log), z =
      capacity; one surface per Nw (orange = Nw20, blue = Nw36).

Only status == "crossed" cells are plotted (below_min / above_max are
censored or lower bounds, not capacities). B=1 is fully censored and skipped.

Usage:
  python3 plot_thresh10x_figs.py --csv thresh10x_curves.csv --out-dir logs/controls/thresh10x_20260815/figs
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ordinal single-hue ramp for B=2..8 (light->dark), validated for light surface
B_RAMP = {2: "#86b6ef", 3: "#619fe9", 4: "#3987e5", 5: "#2771ca",
          6: "#1c5cab", 7: "#14498b", 8: "#0d366b"}
NW_COLOR = {20: "#eb6834", 36: "#2a78d6"}   # 3D surface identity per Nw

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def load(csv_path):
    """-> {(Nw, B): (thresholds, capacities)} using crossed cells only."""
    data = {}
    meta = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            nw, b = int(r["Nw"]), int(r["B"])
            meta[nw] = (int(r["M_layer"]), int(r["totalneurons"]))
            if r["status"] != "crossed":
                continue
            data.setdefault((nw, b), []).append((float(r["threshold"]),
                                                 float(r["capacity"])))
    return ({k: tuple(np.array(sorted(v)).T) for k, v in data.items()}, meta)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# divisor from tests/capacity_collapse_check.py (fit 2026-08-24, R^2=0.9998):
# best a+(2^B-1)^b matching the per-B shifts of the vertical collapse
G_A, G_B = -1.022, 0.4893


def g_of_B(b):
    return G_A + (2.0 ** b - 1.0) ** G_B


def fig_panels(data, meta, out_path, per_neuron=False, divide_g=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, nw in zip(axes, (20, 36)):
        style_axes(ax)
        for b in range(2, 9):
            if (nw, b) not in data:
                continue
            th, cap = data[(nw, b)]
            if per_neuron:
                cap = cap / meta[nw][1]
            if divide_g:
                cap = cap / g_of_B(b)
            ax.plot(th, cap, color=B_RAMP[b], linewidth=1.8, label=f"B = {b}")
        ax.axvline(9e-3, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.text(9e-3 * 1.08, 0.02, "study tol 9e-3", color=MUTED, fontsize=8,
                ha="left", va="bottom", rotation=90,
                transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlabel("error threshold (transformation_error_mean)",
                      fontsize=10, color=INK2)
        m, n_tot = meta[nw]
        ax.set_title(f"Nw = {nw}   (M_layer = {m}, totalneurons = {n_tot:,})",
                     fontsize=11, color=INK)
    if divide_g:
        axes[0].set_yscale("log")
        axes[0].set_ylabel("(Nw*/totalneurons) / G(B)", fontsize=10, color=INK2)
        axes[0].text(0.03, 0.97, f"G(B) = (2$^B$-1)$^{{{G_B}}}$ - {-G_A}",
                     transform=axes[0].transAxes, fontsize=9, color=INK2,
                     ha="left", va="top")
    elif per_neuron:
        axes[0].set_ylabel("capacity per neuron  Nw*/totalneurons",
                           fontsize=10, color=INK2)
        axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axes[0].yaxis.get_offset_text().set_color(MUTED)
    else:
        axes[0].set_ylabel("capacity  Nw*", fontsize=10, color=INK2)
    leg = axes[1].legend(loc="upper left", fontsize=9, frameon=False,
                         labelcolor=INK2, title="bitdepth", title_fontsize=9)
    leg.get_title().set_color(INK2)
    fig.suptitle("Capacity vs error threshold — thresh10x_20260815"
                 "  (B = 1 censored: below_min at every threshold)",
                 fontsize=10, color=INK2, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def fig_surface(data, meta, out_path):
    fig = plt.figure(figsize=(8.5, 6.5))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(SURFACE)
    for nw in (20, 36):
        bs = sorted(b for (n, b) in data if n == nw)
        if not bs:
            continue
        # common threshold grid = union of crossed thresholds; NaN elsewhere
        all_th = sorted({t for b in bs for t in data[(nw, b)][0]})
        TH = np.array(all_th)
        Z = np.full((len(bs), len(TH)), np.nan)
        for i, b in enumerate(bs):
            th, cap = data[(nw, b)]
            idx = np.searchsorted(TH, th)
            Z[i, idx] = cap
        BB, LT = np.meshgrid(bs, np.log10(TH), indexing="ij")
        ax.plot_surface(BB, LT, Z, color=NW_COLOR[nw], alpha=0.55,
                        edgecolor=NW_COLOR[nw], linewidth=0.3,
                        rstride=1, cstride=4, shade=False)
    ax.set_xlabel("bitdepth B", fontsize=10, color=INK2, labelpad=8)
    ax.set_ylabel("error threshold", fontsize=10, color=INK2, labelpad=10)
    ax.set_zlabel("capacity  Nw*", fontsize=10, color=INK2)
    lo = min(np.log10(data[k][0][0]) for k in data)
    hi = max(np.log10(data[k][0][-1]) for k in data)
    step = 1 if hi - lo <= 6 else 2
    ticks = list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1, step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"$10^{{{t:g}}}$" for t in ticks])
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.view_init(elev=22, azim=-58)
    handles = [Line2D([], [], color=NW_COLOR[nw], linewidth=6, alpha=0.7,
                      label=f"Nw = {nw}  ({meta[nw][1]:,} neurons)")
               for nw in (20, 36) if nw in meta]
    ax.legend(handles=handles, loc="upper left", fontsize=9, frameon=False,
              labelcolor=INK2)
    ax.set_title("Capacity surface — bitdepth x threshold (B = 1 censored)",
                 fontsize=11, color=INK)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight",
                pad_inches=0.35)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data, meta = load(args.csv)
    p1 = os.path.join(args.out_dir, "fig1_capacity_vs_threshold_panels.png")
    p2 = os.path.join(args.out_dir, "fig2_capacity_surface_3d.png")
    p3 = os.path.join(args.out_dir, "fig3_capacity_per_neuron_panels.png")
    p5 = os.path.join(args.out_dir, "fig5_capacity_divided_gB_panels.png")
    fig_panels(data, meta, p1)
    fig_surface(data, meta, p2)
    fig_panels(data, meta, p3, per_neuron=True)
    fig_panels(data, meta, p5, per_neuron=True, divide_g=True)
    print("wrote", p1)
    print("wrote", p2)
    print("wrote", p3)
    print("wrote", p5)


if __name__ == "__main__":
    main()
