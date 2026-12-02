#!/usr/bin/env python3
"""Shared side-effect-free per-entry error reader across aggregator, figure audit, and scorecards.

Applies the exact covariance calibration branch rule from open_optical_runner.py:
  uses_cov = (input_dist != "uniform") or (input_dim is not None and int(input_dim) < Ni_side**2)
Prefers modern `eps_dist_per_entry_c128_{mean,median}` when present; on legacy records,
divides `eps_dist_c128_{mean,median}` by `Ni_side**2` strictly when `uses_cov` is True,
and returns full-space `eps_c128_{mean,median}` directly for implicit or explicit full-rank uniform runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_per_entry_metrics(rec_or_path: dict[str, Any] | Path) -> dict[str, Any]:
    """Return canonical per-entry MSE scalars for modern or legacy result.json dicts."""
    d = json.loads(Path(rec_or_path).read_text(encoding="utf-8")) if isinstance(rec_or_path, (str, Path)) else rec_or_path
    cfg = d["config"]
    met = d["metrics"]

    Ni = int(cfg["Ni_side"]) ** 2
    No = int(cfg["No_side"]) ** 2
    raw_input_dim = cfg.get("input_dim")
    is_non_uniform = cfg.get("input_dist", "uniform") != "uniform"
    is_reduced_uniform = (not is_non_uniform) and (raw_input_dim is not None) and (int(raw_input_dim) < Ni)
    uses_cov = is_non_uniform or is_reduced_uniform

    eps_full_mean = float(met["eps_c128_mean"])
    fallbacks_used: list[str] = []
    if met.get("eps_c128_median") is not None:
        eps_full_median = float(met["eps_c128_median"])
    else:
        eps_full_median = eps_full_mean
        fallbacks_used.append("eps_c128_median->eps_c128_mean")
    rel_full_mean = float(met["rel_eps_c128_mean"])

    if met.get("eps_dist_per_entry_c128_mean") is not None and met.get("eps_dist_per_entry_c128_median") is not None:
        eps_dist_mean = float(met["eps_dist_per_entry_c128_mean"])
        eps_dist_median = float(met["eps_dist_per_entry_c128_median"])
        if uses_cov:
            if met.get("rel_eps_dist_c128_mean") is not None:
                rel_dist_mean = float(met["rel_eps_dist_c128_mean"])
            else:
                rel_dist_mean = rel_full_mean
                fallbacks_used.append("rel_eps_dist_c128_mean->rel_eps_c128_mean")
        else:
            rel_dist_mean = rel_full_mean
        score_rule = "eps_dist_per_entry_c128_mean"
    elif uses_cov:
        eps_dist_mean = float(met["eps_dist_c128_mean"]) / float(Ni)
        if met.get("eps_dist_c128_median") is not None:
            raw_med = float(met["eps_dist_c128_median"])
        else:
            raw_med = float(met["eps_dist_c128_mean"])
            fallbacks_used.append("eps_dist_c128_median->eps_dist_c128_mean")
        eps_dist_median = raw_med / float(Ni)
        if met.get("rel_eps_dist_c128_mean") is not None:
            rel_dist_mean = float(met["rel_eps_dist_c128_mean"])
        else:
            rel_dist_mean = rel_full_mean
            fallbacks_used.append("rel_eps_dist_c128_mean->rel_eps_c128_mean")
        score_rule = "eps_dist_c128_mean / Ni"
    else:
        eps_dist_mean = eps_full_mean
        eps_dist_median = eps_full_median
        rel_dist_mean = rel_full_mean
        score_rule = "eps_c128_mean"

    return {
        "Ni": Ni,
        "No": No,
        "uses_cov": uses_cov,
        "eps_full_mean": eps_full_mean,
        "eps_full_median": eps_full_median,
        "eps_dist_mean": eps_dist_mean,
        "eps_dist_median": eps_dist_median,
        "rel_full_mean": rel_full_mean,
        "rel_dist_mean": rel_dist_mean,
        "score_rule": score_rule,
        "fallbacks_used": fallbacks_used,
    }
