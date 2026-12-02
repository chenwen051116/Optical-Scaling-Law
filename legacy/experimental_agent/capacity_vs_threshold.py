#!/usr/bin/env python3
"""Capacity-vs-error-threshold curves from threshold-traversal sweep states.

For each (Nw, B) of the thresh10x campaign, load the densest available
sweep_state.json (pulled control dir first, then the June campaign cache as
fallback), and interpolate the capacity Nw* at a grid of error thresholds
using the SAME crossing rule as the study (sweep.find_threshold_crossing on
transformation_error_mean, seed-0).

Status semantics per (pair, threshold):
  crossed   - curve straddles the threshold; capacity is interpolated
  below_min - even Nw*=1 exceeds the threshold (capacity censored at 0)
  above_max - no visited point exceeds the threshold yet; capacity is only a
              LOWER bound (mid-campaign, or threshold beyond the walk stop)

Usage (from experimental_agent/):
  python3 capacity_vs_threshold.py --out thresh10x_curves.csv
  python3 capacity_vs_threshold.py --live          # scp mid-campaign states
  python3 capacity_vs_threshold.py --thresholds 0.001:0.09:90
"""
import argparse
import glob
import json
import math
import os
import subprocess
import tempfile

import numpy as np

from sweep import find_threshold_crossing

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = "thresh10x_20260815"
JUNE_ROOT = os.environ.get("D2NN_JUNE_SWEEP_ROOT", "/home/labuser/automatic_d2nn_testv/logs/sweep")  # original lab path; override via env
JUNE = {20: "20260616_Nw20", 36: "20260614_Nw36", 52: "20260622_Nw52"}
PAIRS = [(nw, b) for nw in (20, 36, 52) for b in range(1, 9)]


def totalneurons(nw):
    m = round(math.sqrt(2 * nw * 625 / 8))
    return m, 8 * m * m


def june_state(nw, b):
    if nw == 36:
        c = glob.glob(f"{JUNE_ROOT}/{JUNE[nw]}/*_B{b}/sweep_state.json")
        return c[0] if c else None
    p = f"{JUNE_ROOT}/{JUNE[nw]}/B{b}/sweep_state.json"
    return p if os.path.exists(p) else None


def live_state(nw, b, hosts):
    """scp the current work-dir state from whichever host has the newest."""
    best = None
    for addr in hosts:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        remote = (f"labuser@{addr}:~/automatic_d2nn_testv/logs/fleet_work/"
                  f"{CAMPAIGN}_thresh10x_Nw{nw}_B{b}/sweep_state.json")
        rc = subprocess.run(["scp", "-q", "-o", "ConnectTimeout=8",
                             "-o", "BatchMode=yes", remote, tmp],
                            capture_output=True).returncode
        if rc == 0:
            try:
                st = json.load(open(tmp))
                if best is None or len(st) > len(best):
                    best = st
            except (json.JSONDecodeError, OSError):
                pass
        os.unlink(tmp)
    return best


def load_points(nw, b, live_hosts):
    """-> (points {nw*: metric}, source-label). Densest source wins."""
    sources = []
    pulled = os.path.join(HERE, "logs", "controls", CAMPAIGN,
                          f"thresh10x_Nw{nw}_B{b}", "sweep_state.json")
    if os.path.exists(pulled):
        sources.append((json.load(open(pulled)), "pulled"))
    if live_hosts:
        st = live_state(nw, b, live_hosts)
        if st:
            sources.append((st, "live"))
    jp = june_state(nw, b)
    if jp:
        sources.append((json.load(open(jp)), "june"))
    if not sources:
        return None, "missing"
    st, label = max(sources, key=lambda s: len(s[0]))
    return {int(k): v["0"]["metric"] for k, v in st.items()}, label


def parse_thresholds(spec):
    parts = spec.split(":")
    if len(parts) == 4 and parts[3] == "log":
        lo, hi, n = parts[:3]
        return np.geomspace(float(lo), float(hi), int(n))
    lo, hi, n = parts
    return np.linspace(float(lo), float(hi), int(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="thresh10x_curves.csv")
    ap.add_argument("--thresholds", default="0.0009:0.09:100",
                    help="lo:hi:n grid of error thresholds")
    ap.add_argument("--live", action="store_true",
                    help="also scp current mid-campaign states from the fleet")
    args = ap.parse_args()

    hosts = []
    if args.live:
        cfg = json.load(open(os.path.join(HERE, "fleet_hosts_2host.json")))
        hosts = [h["addr"] for h in cfg["hosts"] if h.get("enabled")]

    ths = parse_thresholds(args.thresholds)
    rows = ["Nw,M_layer,totalneurons,B,threshold,capacity,status,n_points,"
            "max_visited,source"]
    for nw, b in PAIRS:
        pts, src = load_points(nw, b, hosts)
        if pts is None:
            continue
        xs = np.array(sorted(pts), float)
        ms = np.array([pts[int(x)] for x in xs], float)
        m_layer, n_tot = totalneurons(nw)
        for th in ths:
            cap = find_threshold_crossing(xs, ms, th)
            if not (ms <= th).any():
                status = "below_min"
            elif (ms <= th).all():
                status = "above_max"   # capacity is a lower bound here
            else:
                status = "crossed"
            rows.append(f"{nw},{m_layer},{n_tot},{b},{th:.6g},{cap:.4f},"
                        f"{status},{len(xs)},{int(xs.max())},{src}")
        print(f"Nw={nw} B={b}: {len(xs):>3} pts (src={src}), "
              f"max Nw*={int(xs.max())}, max err={ms.max():.3e}")
    with open(args.out, "w") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
