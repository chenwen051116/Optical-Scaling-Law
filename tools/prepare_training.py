"""Prepare a separate training tree and reconstruct queues from accepted run records."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments"
STAGES = (
    ("patch_controls/results_step1", 14),
    ("open_suite/results/merged", 177),
    ("open_suite/results_step3/merged", 24),
    ("open_suite/results_step4/merged", 46),
)
# Step 5 P1 loads all four models. P6 uses the M48/W10 member again.
STEP5_PARENTS = {
    "m1_M36_W4_Bnone_s0", "m1_M36_W8_Bnone_s0",
    "m1_M48_W10_Bnone_s0", "m1_M48_W15_Bnone_s0",
}


def make_queues(folder):
    for step, (relative, expected) in enumerate(STAGES, start=1):
        records = sorted((SUITE / relative).glob("*/result.json"))
        queue = []
        for record in records:
            row = json.loads(record.read_text(encoding="utf-8"))
            config = row["config"].copy()
            if row["status"] != "PASS" or config["run_id"] != record.parent.name:
                raise ValueError(f"Unexpected run record {record}")
            del config["out_dir"]  # The worker supplies its own output directory.
            if step == 2 and config["run_id"] in STEP5_PARENTS:
                config["save_checkpoint"] = True
            queue.append(config)
        if len(queue) != expected:
            raise ValueError(f"Step {step}: found {len(queue)} accepted records, expected {expected}")
        (folder / f"step{step}.json").write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
        if step == 2:
            parents = [c for c in queue if c["run_id"] in STEP5_PARENTS]
            if len(parents) != len(STEP5_PARENTS):
                raise ValueError("Missing Step 5 parent configurations")
            (folder / "step5_parents.json").write_text(json.dumps(parents, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists() or dest.is_relative_to(ROOT):
        parser.error("Choose a new directory outside the repository.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        tree = Path(temporary) / "work"
        shutil.copytree(SUITE, tree)
        queues = tree / "training_queues"
        queues.mkdir()
        make_queues(queues)
        tree.rename(dest)
    print(f"Prepared {dest} with 14 + 177 + 24 + 46 accepted configurations and the four Step 5 parents.")


if __name__ == "__main__":
    main()
