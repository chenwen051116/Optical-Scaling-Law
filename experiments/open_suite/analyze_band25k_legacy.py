#!/usr/bin/env python3
"""analyze_band25k_legacy.py

Read-only summary of the 36 untouched historical narrowband control runs in
legacy/band25k_20260913/ (periodic legacy simulator).
Writes the summary JSON in experiments/open_suite/.
"""

import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
LEGACY = BASE.parent / "legacy" / "band25k_20260913"
OUT = BASE / "open_suite" / "band25k_legacy_summary.json"

rows = []
for mf in sorted(LEGACY.rglob("metrics_seed*.json")):
    d = json.loads(mf.read_text(encoding="utf-8"))
    # Parse folder names like band25k_w0p011_B8 / diagnostics / B=8 / Nw=12 / metrics_seed0.json
    rel = mf.relative_to(LEGACY).parts
    arm = rel[0]
    m_bw = re.search(r"w(\d+p\d+)", arm)
    bw = float(m_bw.group(1).replace("p", ".")) if m_bw else None
    m_b = re.search(r"B=([^\\/_]+)", rel[2])
    b_str = m_b.group(1) if m_b else None
    m_nw = re.search(r"Nw=(\d+)", rel[3])
    nw = int(m_nw.group(1)) if m_nw else None
    te = d["transformation_error_per_channel"]
    te_sorted = sorted(te)
    mean_te = sum(te) / len(te)
    med_te = te_sorted[len(te) // 2]
    rows.append({
        "arm": arm,
        "bw": bw,
        "B": b_str,
        "Nw": nw,
        "eps_mean": mean_te,
        "eps_median": med_te,
        "eps_max": max(te),
    })

rows.sort(key=lambda r: (r["arm"], r["Nw"]))
print(f"Found {len(rows)} metrics_seed*.json files in band25k_20260913")
for r in rows:
    print(f"  {r['arm']:<22} B={str(r['B']):<4} Nw={r['Nw']:>2} | mean={r['eps_mean']:.3e} med={r['eps_median']:.3e} max={r['eps_max']:.3e}")

OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8", newline="\n")
print("Saved:", OUT)
