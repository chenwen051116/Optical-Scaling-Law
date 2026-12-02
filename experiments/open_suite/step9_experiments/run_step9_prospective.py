#!/usr/bin/env python3
"""Execute Step-9 pre-locked prospective scaling runs cleanly on remote GPU shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
for p in (str(HERE), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import open_optical_runner as oor  # noqa: E402
import polite_queue_worker as pqw  # noqa: E402

RES_STEP9_DIR = OPEN_DIR / "results_step9"
LOCK_PATH = RES_STEP9_DIR / "step9_prospective_scaling_lock.json"
ARCHIVE_MASK_DIR = RES_STEP9_DIR / "archived_masks"


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def verify_lock() -> dict:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing Step-9 lock: {LOCK_PATH}")
    doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    exp = _canon_hash(doc)
    if doc.get("lock_sha256") != exp:
        raise RuntimeError(f"Step-9 lock SHA-256 mismatch: {doc.get('lock_sha256')} != {exp}")
    return doc


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _gpu_polite_wait(gpu: int, min_free_gb: float) -> None:
    """Yield if GPU free VRAM is below threshold or another GPU compute app is running."""
    while True:
        free_gb, util = pqw.query_gpu_free_gb(gpu)
        foreign_gpu_app = False
        for nvsmi in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
            try:
                out = subprocess.check_output(
                    [nvsmi, f"--id={gpu}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                ).strip()
                if out:
                    for line in out.splitlines():
                        parts = [x.strip() for x in line.split(",")]
                        if len(parts) >= 3 and "python" not in parts[1].lower():
                            foreign_gpu_app = True
                        elif len(parts) >= 1 and parts[0].isdigit():
                            pid = int(parts[0])
                            if pid != os.getpid():
                                ps_cmd = subprocess.check_output(["ps", "-p", str(pid), "-o", "args="], text=True, timeout=5).strip()
                                if "open_optical_runner.py" not in ps_cmd and "step9_" not in ps_cmd:
                                    foreign_gpu_app = True
                break
            except Exception:
                continue
        if free_gb is None and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(0)
            free_gb = float(free_b) / (1024.0 ** 3)
        busy_reason = None
        if free_gb is not None and free_gb < min_free_gb:
            busy_reason = f"low_vram({free_gb:.1f}GiB<{min_free_gb:.1f}GiB)"
        elif foreign_gpu_app:
            busy_reason = "foreign_gpu_compute_app"
        elif util is not None and util > 35.0:
            busy_reason = f"gpu_util({util:.0f}%)"
        if busy_reason is None:
            return
        print(f"[POLITE] GPU {gpu} yielding ({busy_reason}); sleeping 30s...", flush=True)
        time.sleep(30)


def _export_npz_from_checkpoint(
    pt_path: Path,
    npz_path: Path,
    cfg: dict,
    eval_device: torch.device | None = None,
    wavelengths_f64: list[float] | None = None,
) -> None:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    K = int(cfg["K"])
    B = int(cfg["B"])
    lam_m = 5.5e-7
    h_base = 0.25 * lam_m
    h_max = 1.25 * lam_m
    levels = 2 ** B
    step = h_max / float(levels)
    dev = eval_device if eval_device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    hv_list = [state[f"layers.{i}.hv"].detach().cpu().to(torch.float32) for i in range(K)]
    h_eff_list = []
    codes_list = []
    for hv_cpu in hv_list:
        hv_dev = hv_cpu.to(dev)
        hl = (h_max / 2.0) * (torch.sin(hv_dev) + 1.0)
        hl_q = oor.Q_B(hl, B, h_max)
        codes = torch.clamp(torch.round(hl_q / step), 0, levels - 1).to(torch.int32).cpu()
        h_eff = (hl_q + h_base).to(torch.float64).cpu()
        codes_list.append(codes)
        h_eff_list.append(h_eff)

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    save_kwargs = {
        "hv": np.stack([t.numpy().astype(np.float32) for t in hv_list], axis=0),
        "h_eff": np.stack([t.numpy().astype(np.float64) for t in h_eff_list], axis=0),
        "height_codes": np.stack([t.numpy().astype(np.int32) for t in codes_list], axis=0),
        "K": np.array(K),
        "M_layer": np.array(int(cfg["M_layer"])),
        "W": np.array(int(cfg["W"])),
        "B": np.array(B),
        "seed": np.array(int(cfg["seed"])),
        "Ni_side": np.array(int(cfg["Ni_side"])),
        "No_side": np.array(int(cfg["No_side"])),
        "band_width": np.array(float(cfg["band_width"])),
        "export_device": np.array(str(dev)),
    }
    if wavelengths_f64 is not None:
        save_kwargs["wavelengths"] = np.asarray(wavelengths_f64, dtype=np.float64)
    np.savez_compressed(tmp_npz, **save_kwargs)
    os.replace(tmp_npz, npz_path)


def run_shard(shard: str, out_json: Path, gpu: int, min_free_gb: float, polite_guard: bool) -> None:
    lock_doc = verify_lock()
    cases = [c for c in lock_doc["cases"] if c["shard"] == shard]
    if not cases:
        raise RuntimeError(f"No cases found for shard={shard}")

    existing_runs: dict[str, dict] = {}
    if out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for r in prev.get("runs", []):
            if r.get("status") == "PASS":
                existing_runs[r["run_id"]] = r

    runner_path = OPEN_DIR / "open_optical_runner.py"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    work_dir = Path(tempfile.mkdtemp(prefix=f"step9_{shard}_"))
    try:
        for idx, c in enumerate(cases, 1):
            rid = c["run_id"]
            if rid in existing_runs:
                print(f"[{idx}/{len(cases)}] SKIP {rid} (already PASS)", flush=True)
                continue
            if polite_guard:
                _gpu_polite_wait(0 if env.get("CUDA_VISIBLE_DEVICES") == str(gpu) else gpu, min_free_gb)

            run_tmp_dir = work_dir / rid
            run_tmp_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(runner_path),
                "--run_id", rid,
                "--out_dir", str(run_tmp_dir),
                "--prop_mode", str(c["prop_mode"]),
                "--pad_factor", str(c["pad_factor"]),
                "--aperture_outside", str(c["aperture_outside"]),
                "--K", str(c["K"]),
                "--M_layer", str(c["M_layer"]),
                "--W", str(c["W"]),
                "--Ni_side", str(c["Ni_side"]),
                "--No_side", str(c["No_side"]),
                "--B", str(c["B"]),
                "--band_width", repr(float(c["band_width"])),
                "--epochs", str(c["epochs"]),
                "--batch_size", str(c["batch_size"]),
                "--train_samples", str(c["train_samples"]),
                "--lr", str(c["lr"]),
                "--weight_decay", str(c["weight_decay"]),
                "--loss_eps", str(c["loss_eps"]),
                "--loss_precision", str(c["loss_precision"]),
                "--phase_init", str(c["phase_init"]),
                "--target_mode", str(c["target_mode"]),
                "--seed", str(c["seed"]),
                "--target_seed", str(c["target_seed"]),
            ]
            if c.get("archive_mask"):
                cmd.append("--save_checkpoint")

            t_start_utc = datetime.now(timezone.utc).isoformat()
            t0 = time.time()
            print(f"[{idx}/{len(cases)}] START {rid} ({c['group']})", flush=True)
            subprocess.run(cmd, env=env, check=True)
            elapsed = time.time() - t0
            t_end_utc = datetime.now(timezone.utc).isoformat()

            res_raw = json.loads((run_tmp_dir / "result.json").read_text(encoding="utf-8"))
            if c.get("archive_mask"):
                pt_p = run_tmp_dir / "last.pt"
                if pt_p.is_file():
                    npz_p = ARCHIVE_MASK_DIR / f"{rid}.npz"
                    eval_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                    _export_npz_from_checkpoint(
                        pt_p,
                        npz_p,
                        c,
                        eval_device=eval_dev,
                        wavelengths_f64=res_raw["per_channel"]["wavelengths"],
                    )
                    pt_p.unlink()

            rec = {
                "run_id": rid,
                "group": c["group"],
                "shard": shard,
                "status": res_raw["status"],
                "config": res_raw["config"],
                "derived": res_raw["derived"],
                "metrics": res_raw["metrics"],
                "per_channel": res_raw["per_channel"],
                "timing": res_raw["timing"],
                "provenance": res_raw["provenance"],
                "step9_telemetry": {
                    "started_at_utc": t_start_utc,
                    "finished_at_utc": t_end_utc,
                    "wrapper_elapsed_sec": elapsed,
                },
            }
            existing_runs[rid] = rec
            ordered = [existing_runs[x["run_id"]] for x in cases if x["run_id"] in existing_runs]
            _atomic_write_json(
                out_json,
                {
                    "schema_version": "step9_prospective_shard_v1",
                    "shard": shard,
                    "lock_sha256": lock_doc["lock_sha256"],
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "n_completed": len(ordered),
                    "n_expected": len(cases),
                    "runs": ordered,
                },
            )
            shutil.rmtree(run_tmp_dir, ignore_errors=True)
            print(
                f"[{idx}/{len(cases)}] DONE {rid} | eps={rec['metrics']['eps_c128_mean']:.4e} "
                f"| eta={rec['metrics']['eta_mean']:.3e} | {elapsed:.1f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def merge_shards(out_json: Path, shard_paths: list[Path]) -> None:
    lock_doc = verify_lock()
    by_id: dict[str, dict] = {}
    for sp in shard_paths:
        doc = json.loads(sp.read_text(encoding="utf-8"))
        if doc.get("lock_sha256") != lock_doc["lock_sha256"]:
            raise RuntimeError(f"Shard {sp} lock mismatch: {doc.get('lock_sha256')} != {lock_doc['lock_sha256']}")
        for r in doc["runs"]:
            rid = r["run_id"]
            if rid in by_id:
                raise RuntimeError(f"Duplicate run_id across shards: {rid}")
            by_id[rid] = r
    expected_ids = [c["run_id"] for c in lock_doc["cases"]]
    missing = [rid for rid in expected_ids if rid not in by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} runs during merge: {missing[:5]}")
    ordered = [by_id[rid] for rid in expected_ids]
    _atomic_write_json(
        out_json,
        {
            "schema_version": "step9_prospective_scaling_v1",
            "lock_sha256": lock_doc["lock_sha256"],
            "merged_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_runs": len(ordered),
            "runs": ordered,
        },
    )
    print(f"[STEP9 MERGE] Wrote {out_json} with {len(ordered)} runs (lock_sha256={lock_doc['lock_sha256']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=str, choices=["rtx5090_shard", "rtx4090_shard"], default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--polite_guard", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--shard_files", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    if args.merge:
        out_m = args.out_json or (RES_STEP9_DIR / "step9_prospective_scaling.json")
        merge_shards(out_m, args.shard_files)
    else:
        if args.shard is None:
            raise ValueError("Specify --shard or --merge")
        out_s = args.out_json or (RES_STEP9_DIR / f"step9_prospective_{args.shard}.json")
        run_shard(args.shard, out_s, args.gpu, args.min_free_gb, args.polite_guard)


if __name__ == "__main__":
    main()
