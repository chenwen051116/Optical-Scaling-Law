"""Rebuild the experimental statistics from the run records and compare to the reference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from stats_parity import _assert_fms_parity

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_cache_dir", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled.")
    suite = ROOT / "open_suite"
    reference = json.loads((suite / "analysis/FINAL_MASTER_STATS.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="optical-stats-") as temporary:
        out = Path(temporary) / "stats.json"
        subprocess.run(
            [sys.executable, str(suite / "evaluate_final_suite.py"), "--project_root", str(ROOT),
             "--dataset_cache_dir", str(args.dataset_cache_dir.resolve()), "--require_raw_data",
             "--out_json", str(out)],
            check=True, cwd=ROOT,
        )
        rebuilt = json.loads(out.read_text(encoding="utf-8"))
    _assert_fms_parity(reference, rebuilt, has_mn=True, has_fm=True, has_km=True, require_raw=True)
    print(f"Aggregate parity passed for {rebuilt['counts']['total_all_open']} accepted runs.")

if __name__ == "__main__":
    main()
