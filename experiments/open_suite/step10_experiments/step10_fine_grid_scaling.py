#!/usr/bin/env python3
"""Step-10 Pre-Locked Multi-Aperture Fine-Grid (q_train=1,2) Scaling Campaign.

Addresses Priority #1 of SCIENTIFIC_REVIEW_STEP9_757_RUNS_ZH.md:
  Tests whether high-capacity aperture scaling M in {48, 72, 96} at fixed
  bandwidth crowding margin Phi_raw = 16.8 (K=8, W=4, B=8, 5x5 FOV, rs_exact 2M)
  survives refinement-aware training (q_train=2, dx_q = lambda_m/4) and fine-grid
  complex128 propagation evaluation (q_eval in {1, 2, 3, 4, 6}).

Grid:
  - Fixed: K=8, W=4, B=8, Ni_side=No_side=5, Phi_raw = 16.8:
      * M=48 (x=3.6864,  BW=0.1750000000)
      * M=72 (x=8.2944,  BW=0.1166666667)
      * M=96 (x=14.7456, BW=0.0875000000)
  - q_train in {1, 2}
  - Fresh unseen paired seeds {701, 702, 703} (6 x 3 = 18 runs, executed seed-first)
  - Device-native mask archival (.npz with hv, CUDA h_eff, int32 height_codes, wavelengths)
    for all 18 runs, plus q_eval in {1, 2, 3, 4, 6} refit & frozen q_train-gain MSEs
    and consecutive operator drifts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint as ckpt_utils

HERE = Path(__file__).resolve().parent
OPEN_DIR = HERE.parent
STEP5_DIR = OPEN_DIR / "step5_experiments"
STEP6_DIR = OPEN_DIR / "step6_experiments"
for p in (str(HERE), str(STEP6_DIR), str(STEP5_DIR), str(OPEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import open_optical_runner as oor  # noqa: E402
import polite_queue_worker as pqw  # noqa: E402
from step5_p1_grid_convergence import compute_op_diff, eval_frozen_on_grid  # noqa: E402
from step6_common import TWO_PI, build_target_matrices, make_wavelengths  # noqa: E402

RES_STEP10_DIR = OPEN_DIR / "results_step10"
LOCK_PATH = RES_STEP10_DIR / "step10_fine_grid_scaling_lock.json"
ARCHIVE_MASK_DIR = RES_STEP10_DIR / "archived_masks"
DEFAULT_OUT_JSON = RES_STEP10_DIR / "step10_fine_grid_scaling.json"

PHI_FIXED = 16.8
K_FIXED = 8
W_FIXED = 4
B_FIXED = 8
FOV_SIDE = 5
M_GRID = (48, 72, 96)
Q_TRAIN_GRID = (1, 2)
SEEDS = (701, 702, 703)
Q_EVAL_GRID = (1, 2, 3, 4, 6)


def _canon_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _build_cases() -> list[dict]:
    cases = []
    lam_m = 5.5e-7
    for seed in SEEDS:
        for M in M_GRID:
            bw = (PHI_FIXED * W_FIXED) / float(K_FIXED * M)
            n_params = K_FIXED * M * M
            d_full = 2 * (FOV_SIDE * FOV_SIDE) * (FOV_SIDE * FOV_SIDE) * W_FIXED
            for q_tr in Q_TRAIN_GRID:
                run_id = f"s10_M{M}_W{W_FIXED}_B{B_FIXED}_qtr{q_tr}_s{seed}"
                cases.append(
                    {
                        "run_id": run_id,
                        "group": "10A_fine_grid_fixed_phi16p8",
                        "K": K_FIXED,
                        "M_layer": M,
                        "W": W_FIXED,
                        "B": B_FIXED,
                        "Ni_side": FOV_SIDE,
                        "No_side": FOV_SIDE,
                        "q_train": q_tr,
                        "seed": seed,
                        "target_seed": seed,
                        "lambda_m": lam_m,
                        "band_width": bw,
                        "phi_spec_raw": PHI_FIXED,
                        "N_params": n_params,
                        "D_full": d_full,
                        "N_over_D_full": n_params / float(d_full),
                        "dil_lam": 0.75 * M,
                        "dll_lam": 0.375 * M,
                        "dlo_lam": 0.75 * M,
                        "epochs": 50,
                        "batch_size": 64,
                        "iters_per_epoch": 468,
                        "lr": 0.02,
                        "weight_decay": 1e-4,
                        "loss_eps": 1e-10,
                        "loss_precision": "complex64",
                        "prop_mode": "rs_exact",
                        "pad_factor": 2,
                        "aperture_outside": 0.0,
                        "phase_init": "zero",
                        "target_mode": "polar",
                        "q_eval_levels": list(Q_EVAL_GRID),
                    }
                )
    return cases


def create_lock(overwrite: bool = False) -> Path:
    RES_STEP10_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists() and not overwrite:
        raise FileExistsError(f"Step-10 lock already exists (refusing overwrite): {LOCK_PATH}")
    cases = _build_cases()
    body = {
        "schema_version": "step10_fine_grid_scaling_lock_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_cases": len(cases),
        "execution_order": "seed_first_then_M_then_q_train",
        "seeds": list(SEEDS),
        "M_grid": list(M_GRID),
        "q_train_grid": list(Q_TRAIN_GRID),
        "q_eval_levels": list(Q_EVAL_GRID),
        "phi_spec_raw_fixed": PHI_FIXED,
        "predeclared_questions": {
            "primary_question": "Quantify whether fixed-Phi=16.8 aperture scaling across M in {48, 72, 96} (x in [3.6864, 14.7456]) persists under q_train=2 refinement-aware training and q_eval in {1, 2, 3, 4, 6} complex128 evaluation.",
            "secondary_metrics": [
                "Paired q_train=2 / q_train=1 refitted and frozen-gain MSE ratios at fine grid (q_eval=4, 6).",
                "Empirical fine-grid capacity slope alpha_N(q_eval) and local slopes M=48->72 and 72->96.",
                "Consecutive operator convergence drift Drift(q_a -> q_b) through q=3->4 and q=4->6.",
                "Diffraction throughput eta_FOV across q_train and q_eval.",
            ],
        },
        "cases": cases,
    }
    body["lock_sha256"] = _canon_hash(body)
    text = json.dumps(body, indent=2) + "\n"
    if overwrite:
        tmp = LOCK_PATH.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, LOCK_PATH)
    else:
        fd = os.open(str(LOCK_PATH), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(f"[STEP10 LOCK] Wrote {LOCK_PATH} ({len(cases)} cases, lock_sha256={body['lock_sha256']})")
    return LOCK_PATH


def verify_lock() -> dict:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing Step-10 lock: {LOCK_PATH}")
    doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    exp = _canon_hash(doc)
    if doc.get("lock_sha256") != exp:
        raise RuntimeError(f"Step-10 lock SHA-256 mismatch: {doc.get('lock_sha256')} != {exp}")
    return doc


def _gpu_polite_wait(gpu: int, min_free_gb: float) -> None:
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
                        if len(parts) >= 1 and parts[0].isdigit():
                            pid = int(parts[0])
                            if pid == os.getpid():
                                continue
                            ps_cmd = ""
                            try:
                                ps_cmd = subprocess.check_output(["ps", "-p", str(pid), "-o", "args="], text=True, timeout=5).strip()
                            except Exception:
                                pass
                            if "step10_" not in ps_cmd and "open_optical_runner.py" not in ps_cmd:
                                foreign_gpu_app = True
                        elif len(parts) >= 2 and "python" not in parts[1].lower():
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


class Step10RefinedNetwork(torch.nn.Module):
    """Differentiable Rayleigh-Sommerfeld open-boundary D2NN at q_train >= 1 with optional checkpointing."""

    def __init__(
        self,
        *,
        K: int,
        M_layer: int,
        W: int,
        B: int | None,
        band_width: float,
        q_train: int,
        device: torch.device,
        use_grad_checkpoint: bool = False,
        phase_init: str = "zero",
        lam_m: float = 5.5e-7,
    ):
        super().__init__()
        self.K = K
        self.M_layer = M_layer
        self.W = W
        self.B = B
        self.band_width = float(band_width)
        self.q_train = int(q_train)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.Ni_side = FOV_SIDE
        self.No_side = FOV_SIDE
        self.n_material = 1.72
        self.kappa = 0.0
        self.h_base = 0.25 * lam_m
        self.h_max = 1.25 * lam_m

        dx_phys = 0.5 * lam_m
        ap = M_layer * dx_phys
        dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap

        dx_q = dx_phys / float(self.q_train)
        self.M_q = self.q_train * M_layer
        self.S_q = 2 * self.M_q
        self.binning_q = 4 * self.q_train
        self.fov_q = self.Ni_side * self.binning_q
        self.s_ap_q = (self.S_q - self.M_q) // 2
        self.s_fov_q = (self.S_q - self.fov_q) // 2

        wl32 = make_wavelengths(W, band_width=band_width, lambda_m=lam_m, device=device)
        wl64 = wl32.to(torch.float64)
        self.register_buffer("wavelengths", wl32)
        self.register_buffer("H_il", oor.build_transfer_c128("rs_exact", wl64, dil, dx_q, self.M_q, self.S_q).to(torch.complex64))
        self.register_buffer("H_ll", oor.build_transfer_c128("rs_exact", wl64, dll, dx_q, self.M_q, self.S_q).to(torch.complex64))
        self.register_buffer("H_lo", oor.build_transfer_c128("rs_exact", wl64, dlo, dx_q, self.M_q, self.S_q).to(torch.complex64))

        self.layers = torch.nn.ModuleList(
            [oor.DiffractiveLayer(M_layer, self.h_base, self.h_max, phase_init=phase_init, B=B) for _ in range(K)]
        )

    def set_quant_mode(self, mode: str) -> None:
        for layer in self.layers:
            layer.quant_mode = mode

    def _layer_step(self, field: torch.Tensor, H_prop: torch.Tensor, layer: oor.DiffractiveLayer, hv: torch.Tensor) -> torch.Tensor:
        del hv  # passed explicitly so torch.utils.checkpoint tracks parameter grad cleanly
        field = torch.fft.ifft2(torch.fft.fft2(field) * H_prop[None])
        mod_coarse = layer.get_modulation(self.wavelengths, self.n_material, self.kappa)
        q = self.q_train
        mod_q = mod_coarse if q == 1 else mod_coarse.repeat_interleave(q, dim=-2).repeat_interleave(q, dim=-1)
        s_ap = self.s_ap_q
        cropped = field[:, :, s_ap : s_ap + self.M_q, s_ap : s_ap + self.M_q] * mod_q[None]
        nxt = torch.zeros_like(field)
        nxt[:, :, s_ap : s_ap + self.M_q, s_ap : s_ap + self.M_q] = cropped
        return nxt

    def forward_chunk(self, inp: torch.Tensor) -> torch.Tensor:
        bs = inp.shape[0]
        up = inp.repeat_interleave(self.binning_q, dim=-2).repeat_interleave(self.binning_q, dim=-1)
        field = torch.zeros(bs, self.W, self.S_q, self.S_q, dtype=inp.dtype, device=inp.device)
        s_fov = self.s_fov_q
        field[:, :, s_fov : s_fov + self.fov_q, s_fov : s_fov + self.fov_q] = up

        for i, layer in enumerate(self.layers):
            H_prop = self.H_il if i == 0 else self.H_ll
            if self.use_grad_checkpoint and torch.is_grad_enabled():
                field = ckpt_utils.checkpoint(
                    lambda f, hv, idx=i, hp=H_prop: self._layer_step(f, hp, self.layers[idx], hv),
                    field,
                    layer.hv,
                    use_reentrant=False,
                )
            else:
                field = self._layer_step(field, H_prop, layer, layer.hv)

        field = torch.fft.ifft2(torch.fft.fft2(field) * self.H_lo[None])
        crop = field[:, :, s_fov : s_fov + self.fov_q, s_fov : s_fov + self.fov_q]
        out = crop.view(bs, self.W, self.No_side, self.binning_q, self.No_side, self.binning_q).mean(dim=(-3, -1))
        return out.reshape(bs, self.W, FOV_SIDE * FOV_SIDE)


def _eval_with_fixed_and_refit(A_true: torch.Tensor, A_est: torch.Tensor, m_train: torch.Tensor) -> dict:
    W = int(A_true.shape[0])
    a_t = A_true.reshape(W, -1)
    a_e = A_est.reshape(W, -1)
    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-30)
    m_opt = num / den
    eps_opt = (((a_t - m_opt[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1]))
    eps_frozen = (((a_t - m_train[:, None] * a_e).abs() ** 2).sum(dim=-1).real / float(a_t.shape[-1]))
    return {
        "eps_m_opt_mean": float(eps_opt.mean().item()),
        "eps_m_opt_per_wl": [float(v) for v in eps_opt.tolist()],
        "eps_m_train_mean": float(eps_frozen.mean().item()),
        "eps_m_train_per_wl": [float(v) for v in eps_frozen.tolist()],
        "m_opt": m_opt,
    }


def smoke_vram(device: torch.device) -> tuple[bool, dict]:
    """Measure peak VRAM and step latency for M=96, q_train=2 with and without grad checkpointing."""
    if device.type != "cuda":
        return False, {"note": "CPU smoke only"}
    report = {}
    for use_ckpt in (False, True):
        torch.cuda.empty_cache()
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        try:
            net = Step10RefinedNetwork(
                K=K_FIXED,
                M_layer=96,
                W=W_FIXED,
                B=B_FIXED,
                band_width=(PHI_FIXED * W_FIXED) / float(K_FIXED * 96),
                q_train=2,
                device=device,
                use_grad_checkpoint=use_ckpt,
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=1e-4)
            targets_A = build_target_matrices(W_FIXED, 25, 25, 701, "polar").to(device)
            gen = torch.Generator(device=device).manual_seed(701)
            for step_i in range(4):
                if step_i == 1:
                    torch.cuda.synchronize()
                    t0 = time.time()
                inp = torch.polar(
                    torch.rand(64, W_FIXED, 25, generator=gen, device=device),
                    torch.rand(64, W_FIXED, 25, generator=gen, device=device) * TWO_PI,
                )
                tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
                opt.zero_grad()
                out_c = net.forward_chunk(inp.reshape(64, W_FIXED, 5, 5))
                loss_w = oor.compute_mse_loss(out_c, tgt, 25)
                loss_w.mean().backward()
                opt.step()
            torch.cuda.synchronize()
            elapsed_3 = time.time() - t0
            peak_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
            report[f"ckpt_{use_ckpt}"] = {"peak_vram_gb": peak_gb, "sec_per_step": elapsed_3 / 3.0, "est_50ep_min": (elapsed_3 / 3.0) * 23400.0 / 60.0}
            print(f"[SMOKE M96 q_train=2] use_grad_checkpoint={use_ckpt} | peak={peak_gb:.2f} GiB | {elapsed_3/3.0*1000:.1f} ms/step (~{(elapsed_3/3.0)*23400.0/60.0:.1f} min/run)", flush=True)
            del net, opt, targets_A, inp, tgt, out_c, loss_w
        except RuntimeError as ex:
            report[f"ckpt_{use_ckpt}"] = {"oom_or_error": str(ex), "peak_vram_gb": 999.0}
            print(f"[SMOKE M96 q_train=2] use_grad_checkpoint={use_ckpt} | ERROR: {ex}", flush=True)
        torch.cuda.empty_cache()
    use_ckpt_auto = report["ckpt_False"]["peak_vram_gb"] >= 18.0
    return use_ckpt_auto, report


def run_one(case: dict, device: torch.device, grad_ckpt_mode: str, polite_guard: bool, gpu: int, min_free_gb: float) -> dict:
    if polite_guard:
        _gpu_polite_wait(0 if os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) else gpu, min_free_gb)

    t0 = time.time()
    t_start_utc = datetime.now(timezone.utc).isoformat()
    seed = int(case["seed"])
    K = int(case["K"])
    M = int(case["M_layer"])
    W = int(case["W"])
    B = int(case["B"])
    q_tr = int(case["q_train"])
    bw = float(case["band_width"])
    epochs = int(case["epochs"])
    bs = int(case["batch_size"])
    iters_per_epoch = int(case["iters_per_epoch"])
    total_steps = epochs * iters_per_epoch
    Ni = No = FOV_SIDE * FOV_SIDE

    use_ckpt = False
    if grad_ckpt_mode == "on":
        use_ckpt = True
    elif grad_ckpt_mode == "auto" and q_tr == 2 and M >= 96:
        if device.type == "cuda":
            _unused_auto, rep = smoke_vram(device)
            use_ckpt = bool(_unused_auto)
            del rep

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net = Step10RefinedNetwork(
        K=K,
        M_layer=M,
        W=W,
        B=B,
        band_width=bw,
        q_train=q_tr,
        device=device,
        use_grad_checkpoint=use_ckpt,
        phase_init=str(case["phase_init"]),
        lam_m=float(case["lambda_m"]),
    ).to(device)

    targets_A = build_target_matrices(W, Ni, No, target_seed=int(case["target_seed"]), target_mode=str(case["target_mode"])).to(device)
    train_gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=float(case["lr"]), weight_decay=float(case["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    alpha = torch.ones(W, device=device)
    wref = W // 2

    train_t0 = time.time()
    net.train()
    for _ep in range(epochs):
        for _ in range(iters_per_epoch):
            inp = torch.polar(
                torch.rand(bs, W, Ni, generator=train_gen, device=device),
                torch.rand(bs, W, Ni, generator=train_gen, device=device) * TWO_PI,
            )
            tgt = torch.einsum("woi,bwi->bwo", targets_A, inp)
            opt.zero_grad()
            out_c = net.forward_chunk(inp.reshape(bs, W, FOV_SIDE, FOV_SIDE))
            loss_w = oor.compute_mse_loss(out_c, tgt, No)
            ((alpha * loss_w).sum() / float(W)).backward()
            opt.step()
            scheduler.step()
            oor.update_alpha(alpha, loss_w.detach(), wref)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.time() - train_t0

    # Device-native quantization + archival (matching exact CUDA scoring tensor)
    eval_t0 = time.time()
    net.eval()
    net.set_quant_mode("hard")

    lam_m = float(case["lambda_m"])
    dx = 0.5 * lam_m
    ap = M * dx
    dil, dll, dlo = 1.5 * ap, 0.75 * ap, 1.5 * ap
    wls_f64 = net.wavelengths.to(torch.float64)
    wls_f64_np = wls_f64.detach().cpu().numpy().astype(np.float64)
    levels = 2 ** B
    step = net.h_max / float(levels)

    hv_cpu_list = []
    h_list = []
    codes_list = []
    with torch.no_grad():
        for layer in net.layers:
            hv_dev = layer.hv.detach().to(torch.float32)
            hl = (layer.h_max / 2.0) * (torch.sin(hv_dev) + 1.0)
            hl_q = oor.Q_B(hl, B, layer.h_max)
            codes = torch.clamp(torch.round(hl_q / step), 0, levels - 1).to(torch.int32)
            h_eff = (hl_q + layer.h_base).to(torch.float64)
            hv_cpu_list.append(hv_dev.cpu().numpy().astype(np.float32))
            h_list.append(h_eff)
            codes_list.append(codes.cpu().numpy().astype(np.int32))

    hv_arr = np.stack(hv_cpu_list, axis=0).astype(np.float32)
    h_eff_arr = np.stack([h.detach().cpu().numpy().astype(np.float64) for h in h_list], axis=0)
    codes_arr = np.stack(codes_list, axis=0).astype(np.int32)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    ARCHIVE_MASK_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = ARCHIVE_MASK_DIR / f"{case['run_id']}.npz"
    tmp_npz = npz_p.with_name(npz_p.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        hv=hv_arr,
        h_eff=h_eff_arr,
        height_codes=codes_arr,
        wavelengths=wls_f64_np,
        K=np.array(K),
        M_layer=np.array(M),
        W=np.array(W),
        B=np.array(B),
        q_train=np.array(q_tr),
        seed=np.array(seed),
        Ni_side=np.array(FOV_SIDE),
        No_side=np.array(FOV_SIDE),
        band_width=np.array(bw),
        export_device=np.array(str(device)),
        export_gpu_name=np.array(gpu_name),
    )
    os.replace(tmp_npz, npz_p)

    tgt_128 = targets_A.to(torch.complex128)
    by_q: dict[int, dict] = {}
    for q_eval in Q_EVAL_GRID:
        tq0 = time.time()
        res_q = eval_frozen_on_grid(
            h_list=h_list,
            K=K,
            M_layer=M,
            wavelengths_f64=wls_f64,
            dx_phys=dx,
            dil=dil,
            dll=dll,
            dlo=dlo,
            Ni_side=FOV_SIDE,
            No_side=FOV_SIDE,
            q=int(q_eval),
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        by_q[int(q_eval)] = {**res_q, "eval_sec": float(time.time() - tq0)}
        if device.type == "cuda":
            torch.cuda.empty_cache()

    train_scores = _eval_with_fixed_and_refit(tgt_128, by_q[q_tr]["A_est"], torch.ones(W, dtype=torch.complex128, device=device))
    m_train = train_scores["m_opt"]
    A_ref = by_q[max(Q_EVAL_GRID)]["A_est"]

    q_levels = []
    for q_eval in Q_EVAL_GRID:
        scores = _eval_with_fixed_and_refit(tgt_128, by_q[q_eval]["A_est"], m_train)
        diff_q6 = compute_op_diff(A_ref, by_q[q_eval]["A_est"])
        q_levels.append(
            {
                "q_eval": int(q_eval),
                "eps_m_opt_mean": scores["eps_m_opt_mean"],
                "eps_m_opt_per_wl": scores["eps_m_opt_per_wl"],
                "eps_m_train_mean": scores["eps_m_train_mean"],
                "eps_m_train_per_wl": scores["eps_m_train_per_wl"],
                "eta_fov_mean": by_q[q_eval]["eta_fov_mean"],
                "eta_coh_mean": by_q[q_eval]["eta_coh_mean"],
                "eta_fov_per_wl": by_q[q_eval]["eta_fov_per_ch"],
                "eval_sec": by_q[q_eval]["eval_sec"],
                **diff_q6,
            }
        )

    consecutive_drifts = {}
    for qa, qb in zip(Q_EVAL_GRID[:-1], Q_EVAL_GRID[1:]):
        consecutive_drifts[f"q{qa}_to_q{qb}"] = compute_op_diff(by_q[qb]["A_est"], by_q[qa]["A_est"])

    eval_sec = time.time() - eval_t0
    total_sec = time.time() - t0
    t_end_utc = datetime.now(timezone.utc).isoformat()

    q_native = [q for q in q_levels if q["q_eval"] == q_tr][0]
    q6_rec = [q for q in q_levels if q["q_eval"] == 6][0]

    return {
        "run_id": case["run_id"],
        "group": case["group"],
        "status": "PASS",
        "config": case,
        "derived": {
            "N_params": case["N_params"],
            "D_full": case["D_full"],
            "N_over_D_full": case["N_over_D_full"],
            "phi_spec_raw": case["phi_spec_raw"],
            "dil_lam": case["dil_lam"],
            "dll_lam": case["dll_lam"],
            "dlo_lam": case["dlo_lam"],
        },
        "metrics": {
            "eps_native_mean": q_native["eps_m_opt_mean"],
            "eta_native_mean": q_native["eta_fov_mean"],
            "eps_q6_refit_mean": q6_rec["eps_m_opt_mean"],
            "eps_q6_frozen_mean": q6_rec["eps_m_train_mean"],
            "eta_q6_fov_mean": q6_rec["eta_fov_mean"],
            "opdiff_native_to_q6_global": q_native["rel_op_diff_global_gain"],
        },
        "per_channel": {
            "wavelengths": [float(v) for v in wls_f64_np.tolist()],
        },
        "q_levels": q_levels,
        "consecutive_op_drifts": consecutive_drifts,
        "mask_archive": {
            "path": str(npz_p.relative_to(OPEN_DIR)).replace("\\", "/"),
            "h_eff_sha256": _sha256_bytes(h_eff_arr),
            "height_codes_sha256": _sha256_bytes(codes_arr),
        },
        "timing": {
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "total_sec": total_sec,
        },
        "provenance": {
            "hostname": socket.gethostname(),
            "device": str(device),
            "device_name": gpu_name,
            "torch_version": torch.__version__,
            "use_grad_checkpoint": use_ckpt,
        },
        "step10_telemetry": {
            "started_at_utc": t_start_utc,
            "finished_at_utc": t_end_utc,
        },
    }


def run_all(out_json: Path, gpu: int, min_free_gb: float, polite_guard: bool, grad_ckpt: str) -> None:
    lock_doc = verify_lock()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    existing: dict[str, dict] = {}
    if out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        if prev.get("lock_sha256") != lock_doc["lock_sha256"]:
            raise RuntimeError(f"Existing {out_json} lock mismatch!")
        for r in prev.get("runs", []):
            if r.get("status") == "PASS":
                existing[r["run_id"]] = r

    cases = lock_doc["cases"]
    for idx, c in enumerate(cases, 1):
        rid = c["run_id"]
        if rid in existing:
            print(f"[{idx}/{len(cases)}] SKIP {rid} (already PASS)", flush=True)
            continue
        print(f"[{idx}/{len(cases)}] START {rid} (M={c['M_layer']}, q_tr={c['q_train']}, seed={c['seed']})", flush=True)
        rec = run_one(c, device, grad_ckpt, polite_guard, gpu, min_free_gb)
        existing[rid] = rec
        ordered = [existing[x["run_id"]] for x in cases if x["run_id"] in existing]
        status = "PASS" if len(ordered) == len(cases) else "RUNNING"
        _atomic_write_json(
            out_json,
            {
                "schema_version": "step10_fine_grid_scaling_v1",
                "status": status,
                "lock_sha256": lock_doc["lock_sha256"],
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_completed": len(ordered),
                "n_expected": len(cases),
                "n_runs": len(ordered),
                "runs": ordered,
            },
        )
        print(
            f"[{idx}/{len(cases)}] DONE {rid} | native={rec['metrics']['eps_native_mean']:.3e} | "
            f"q6_refit={rec['metrics']['eps_q6_refit_mean']:.3e} | q6_frozen={rec['metrics']['eps_q6_frozen_mean']:.3e} | "
            f"{rec['timing']['total_sec']:.1f}s",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create_lock", action="store_true")
    ap.add_argument("--overwrite_lock", action="store_true")
    ap.add_argument("--smoke_vram", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out_json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=14.0)
    ap.add_argument("--polite_guard", action="store_true")
    ap.add_argument("--grad_checkpoint", choices=["auto", "on", "off"], default="auto")
    args = ap.parse_args()

    if args.create_lock:
        create_lock(overwrite=args.overwrite_lock)
    if args.smoke_vram:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        smoke_vram(dev)
    if args.run:
        run_all(args.out_json, args.gpu, args.min_free_gb, args.polite_guard, args.grad_checkpoint)


if __name__ == "__main__":
    main()
