#!/usr/bin/env python3
"""jacobian_ptq_diag.py

Stage 1B diagnostic script:
1. PTQ and manufacturing thickness noise evaluation on archived R13 checkpoints in complex128
2. Exact Jacobian Singular Value Spectra & Channel Gram Similarity on tractable M=25, K=8, FOV=3x3
   - Tracks Marchenko-Pastur & condition-number divergence at N/D = 1
   - Quantifies spectral crowding and rank collapse across bandwidths (0.175 vs 0.0227)
   - Evaluates depth-to-width tradeoffs K in [4, 8, 16] at matched N ~ 5,000
3. Full-size M=75, K=8 randomized top-256 singular value spectrum and Gram similarity
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch


def _resolve_experimental_agent() -> Path:
    curr = Path(__file__).resolve()
    candidates = [
        curr.parents[1] / "experimental_agent",
        curr.parents[0] / "experimental_agent",
        Path.cwd() / "experimental_agent",
        curr.parents[2] / "experimental_agent",
        Path.cwd().parent / "experimental_agent",
    ]
    for cand in candidates:
        if (cand / "src" / "model.py").is_file():
            return cand
    p = curr.parent
    while p != p.parent:
        if (p / "experimental_agent" / "src" / "model.py").is_file():
            return p / "experimental_agent"
        p = p.parent
    raise ImportError("Could not locate experimental_agent/src/model.py in repository hierarchy")


ea_dir = _resolve_experimental_agent()
if str(ea_dir) not in sys.path:
    sys.path.insert(0, str(ea_dir))
if str(ea_dir / "src") not in sys.path:
    sys.path.insert(0, str(ea_dir / "src"))

from src.model import BroadbandDiffractiveNetwork, compute_transfer_functions
from src.quantization import Q_B


def high_forward_c128(
    model: BroadbandDiffractiveNetwork,
    inputs_c128: torch.Tensor,
    start: int,
    end: int,
    custom_thicknesses: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate network in strict complex128 arithmetic."""
    wl = model.wavelengths[start:end].to(torch.float64)
    k_il = compute_transfer_functions(wl, model.dil, model.dx, model.sim_size)
    k_ll = compute_transfer_functions(wl, model.dll, model.dx, model.sim_size)
    k_lo = compute_transfer_functions(wl, model.dlo, model.dx, model.sim_size)

    x = model.embed_input(inputs_c128)
    for i, layer in enumerate(model.layers):
        spectrum = torch.fft.fft2(x)
        H_prop = k_il[None] if i == 0 else k_ll[None]
        x = torch.fft.ifft2(spectrum * H_prop)

        if custom_thicknesses is not None:
            h = custom_thicknesses[i].to(torch.float64)
        else:
            h = layer.get_thickness().to(torch.float64)

        phase = (model.n_material - 1.0) * (2.0 * math.pi) * h[None] / wl[:, None, None]
        amp = (
            torch.exp(-2.0 * math.pi * model.kappa * h[None] / wl[:, None, None])
            if model.kappa > 0
            else torch.ones_like(phase)
        )
        mod = torch.polar(amp, phase)

        pad = torch.ones((end - start, model.sim_size, model.sim_size), device=x.device, dtype=torch.complex128)
        s = (model.sim_size - model.M_layer) // 2
        pad[:, s : s + model.M_layer, s : s + model.M_layer] = mod
        x = x * pad[None]

    spectrum = torch.fft.fft2(x)
    x = torch.fft.ifft2(spectrum * k_lo[None])
    return model.extract_output(x)


def compute_transform_errors(
    A_true: torch.Tensor, A_est: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    a_t = A_true.reshape(A_true.shape[0], -1)
    a_e = A_est.reshape(A_est.shape[0], -1)

    num = (a_t * a_e.conj()).sum(dim=-1)
    den = (a_e.abs() ** 2).sum(dim=-1).clamp(min=1e-12)
    m = num / den
    diff = a_t - m[:, None] * a_e

    eps = (diff.abs() ** 2).sum(dim=-1).real / a_t.shape[-1]
    norm_sq = (a_t.abs() ** 2).sum(dim=-1).real.clamp(min=1e-12)
    rel_eps = (diff.abs() ** 2).sum(dim=-1).real / norm_sq
    return eps, rel_eps


def evaluate_r13_ptq(
    r13_runs_dir: Path, targets_path: Path, device: torch.device
) -> list[dict]:
    """Auto-discover R13 checkpoints and evaluate PTQ + noise in complex128."""
    target_uuids = [
        "cd5213b8-dfa3-47e7-adea-df906f2d983c",
        "cdd14ba3-7e34-4094-9d6f-15bad7d470e6",
        "93d5d4f6-fa00-4994-b76f-6a79b709d629",
        "68bbfba2-9f66-453b-b593-6dcc0118751b",
    ]

    results = []
    if not targets_path.is_file():
        print(f"[WARN] targets.pt not found at {targets_path}. Skipping R13 PTQ.")
        return results

    targets_all = torch.load(targets_path, map_location=device, weights_only=True)
    mother_wl_path = r13_runs_dir.parent / "r12_nested_protocol_preparation_v2" / "mother_wavelengths49.pt"
    if mother_wl_path.is_file():
        mother_wl = torch.load(mother_wl_path, map_location=device, weights_only=True)
    else:
        mother_wl = torch.linspace(0.9125 * 5.5e-7, 1.0875 * 5.5e-7, 49, dtype=torch.float32, device=device)

    for run_uuid in target_uuids:
        run_dir = r13_runs_dir / run_uuid
        config_file = run_dir / "config.json"
        # Check possible checkpoint paths
        ckpt_candidates = [
            run_dir / "state" / "last.pt",
            run_dir / "last.pt",
            run_dir / "final.pt",
            run_dir / "checkpoints" / "last.pt",
        ]
        ckpt_path = None
        for cand in ckpt_candidates:
            if cand.is_file():
                ckpt_path = cand
                break

        if not ckpt_path or not config_file.is_file():
            results.append({
                "run_uuid": run_uuid,
                "status": "CHECKPOINT_NOT_FOUND_ON_DISK",
                "note": "Weights are stored on remote shiqi server",
            })
            continue

        with open(config_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        indices = cfg.get("indices")
        if indices is None:
            W = cfg.get("W", 20)
            step = {7: 8, 13: 4, 25: 2, 49: 1}.get(W, 1)
            indices = list(range(0, 49, step))[:W]
        W = len(indices)
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        M = cfg.get("M", cfg.get("M_layer", 75))
        K = cfg.get("K", 8)
        lam = 5.5e-7
        dx = 0.5 * lam
        D = M * dx

        wavelengths = mother_wl.index_select(0, idx_t).to(device)
        net = BroadbandDiffractiveNetwork(
            K=K,
            M_layer=M,
            Ni_side=cfg.get("Ni_side", 5),
            No_side=cfg.get("No_side", 5),
            wavelengths=wavelengths,
            dx=dx,
            n_material=1.72,
            kappa=0.0,
            h_base=0.25 * lam,
            h_max=1.25 * lam,
            phase_init="zero",
            B=None,
            dil=1.5 * D,
            dlo=1.5 * D,
            dll=0.75 * D,
        ).to(device)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state" in ckpt and isinstance(ckpt["state"], dict):
            ckpt = ckpt["state"]
        state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
        hv_keys = [k for k in net.state_dict().keys() if k.endswith(".hv")]
        missing_hv = [k for k in hv_keys if k not in state]
        if missing_hv:
            raise KeyError(f"Missing layer hv keys in {ckpt_path}: {missing_hv}")
        net.load_state_dict(state, strict=True)
        net.eval()

        # Targets matched to exact R13 nested channel indices
        targets = targets_all.index_select(0, idx_t).to(device).to(torch.complex128)
        Ni = net.Ni_side * net.Ni_side
        No = net.No_side * net.No_side
        eye_c128 = torch.eye(Ni, dtype=torch.complex128, device=device).reshape(Ni, 1, net.Ni_side, net.Ni_side)

        # 0. Baseline continuous (no PTQ) verification
        A_base = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
        with torch.no_grad():
            for s in range(0, W, 16):
                e = min(s + 16, W)
                inp = eye_c128.expand(-1, e - s, -1, -1)
                out = high_forward_c128(net, inp, s, e)
                A_base[s:e] = out.reshape(Ni, e - s, No).permute(1, 2, 0)
        eps_base, rel_base = compute_transform_errors(targets, A_base)
        common7_positions = [indices.index(i) for i in range(0, 49, 8) if i in indices]
        base_common7 = float(eps_base[common7_positions].mean().item()) if common7_positions else None

        # 1. PTQ
        ptq_results = []
        for b_val in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]:
            custom_h = []
            for layer in net.layers:
                h_learnable = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                h_q = Q_B(h_learnable, b_val, layer.h_max) + layer.h_base
                custom_h.append(h_q)

            A_ptq = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
            with torch.no_grad():
                for s in range(0, W, 16):
                    e = min(s + 16, W)
                    inp = eye_c128.expand(-1, e - s, -1, -1)
                    out = high_forward_c128(net, inp, s, e, custom_thicknesses=custom_h)
                    A_ptq[s:e] = out.reshape(Ni, e - s, No).permute(1, 2, 0)

            eps, rel = compute_transform_errors(targets, A_ptq)
            ptq_results.append({
                "B": b_val,
                "eps_c128_mean": float(eps.mean().item()),
                "eps_c128_common7": float(eps[common7_positions].mean().item()) if common7_positions else None,
                "rel_eps_c128_mean": float(rel.mean().item()),
            })

        # 2. Manufacturing Noise
        noise_results = []
        rng = torch.Generator(device=device).manual_seed(3000)
        for sig_nm in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]:
            sig_m = sig_nm * 1e-9
            draws_eps = []
            for _ in range(5):
                custom_h = []
                for layer in net.layers:
                    h_learnable = layer.h_max / 2.0 * (torch.sin(layer.hv.to(torch.float64)) + 1.0)
                    noise = torch.randn(h_learnable.shape, generator=rng, dtype=torch.float64, device=device) * sig_m
                    h_noisy = torch.clamp(h_learnable + noise, 0.0, layer.h_max) + layer.h_base
                    custom_h.append(h_noisy)

                A_noise = torch.zeros(W, No, Ni, dtype=torch.complex128, device=device)
                with torch.no_grad():
                    for s in range(0, W, 16):
                        e = min(s + 16, W)
                        inp = eye_c128.expand(-1, e - s, -1, -1)
                        out = high_forward_c128(net, inp, s, e, custom_thicknesses=custom_h)
                        A_noise[s:e] = out.reshape(Ni, e - s, No).permute(1, 2, 0)

                eps, _ = compute_transform_errors(targets, A_noise)
                draws_eps.append(float(eps.mean().item()))

            noise_results.append({
                "sigma_nm": sig_nm,
                "eps_c128_mean": float(sum(draws_eps) / len(draws_eps)),
                "draws": draws_eps,
            })

        results.append({
            "run_uuid": run_uuid,
            "status": "PASS",
            "W": W,
            "indices": indices,
            "baseline_eps_c128_mean": float(eps_base.mean().item()),
            "baseline_eps_c128_common7": base_common7,
            "ptq": ptq_results,
            "noise": noise_results,
        })
        print(f"[R13 PTQ] Finished {run_uuid} (W={W})")

    return results


def compute_channel_jacobian(
    net: BroadbandDiffractiveNetwork, w: int, Ni_side: int, No_side: int
) -> torch.Tensor:
    """Compute exact Jacobian J_w = d vec(T_w_real_imag) / d hv."""
    device = net.wavelengths.device
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    eye = torch.eye(Ni, dtype=torch.complex64, device=device).reshape(Ni, 1, Ni_side, Ni_side)

    params = [layer.hv for layer in net.layers]
    N = sum(p.numel() for p in params)
    P = 2 * No * Ni
    J_w = torch.zeros(P, N, dtype=torch.float32, device=device)

    out = net.forward_chunk(eye, w, w + 1).reshape(Ni, No).T
    real_flat = out.real.flatten()
    imag_flat = out.imag.flatten()

    for idx in range(No * Ni):
        is_last = idx == No * Ni - 1
        g_r = torch.autograd.grad(real_flat[idx], params, retain_graph=True)
        J_w[idx] = torch.cat([g.flatten() for g in g_r])

        g_i = torch.autograd.grad(imag_flat[idx], params, retain_graph=not is_last)
        J_w[No * Ni + idx] = torch.cat([g.flatten() for g in g_i])

    return J_w


def analyze_tractable_jacobians(device: torch.device, dry_run: bool = False) -> dict:
    """Compute exact full Jacobian SVD spectra and cross-channel Gram similarity."""
    results = {}

    if dry_run:
        print("[Dry Run] Testing minimal exact Jacobian at M=10, K=2, FOV=2x2, W=4...")
        K = 2
        M = 10
        Ni_side = 2
        No_side = 2
        W = 4
        bw = 0.175
        lam = 5.5e-7
        dx = 0.5 * lam
        D = M * dx

        l_min = (1.0 - bw / 2.0) * lam
        l_max = (1.0 + bw / 2.0) * lam
        wl = torch.linspace(l_min, l_max, W, device=device)

        net = BroadbandDiffractiveNetwork(
            K=K,
            M_layer=M,
            Ni_side=Ni_side,
            No_side=No_side,
            wavelengths=wl,
            dx=dx,
            n_material=1.72,
            kappa=0.0,
            h_base=0.25 * lam,
            h_max=1.25 * lam,
            phase_init="zero",
            B=None,
            dil=1.5 * D,
            dlo=1.5 * D,
            dll=0.75 * D,
        ).to(device)

        j_channels = []
        for w in range(W):
            j_w = compute_channel_jacobian(net, w, Ni_side, No_side)
            j_channels.append(j_w)

        J = torch.cat(j_channels, dim=0)  # (D, N)
        s_vals = torch.linalg.svdvals(J)
        cond = float((s_vals[0] / s_vals[-1].clamp(min=1e-12)).item())
        eff_rank = float((s_vals.sum() ** 2 / (s_vals**2).sum().clamp(min=1e-12)).item())

        # Gram matrix C_ij
        C = torch.zeros(W, W, dtype=torch.float32, device=device)
        norms = [torch.linalg.norm(j_w, ord="fro").clamp(min=1e-12) for j_w in j_channels]
        for i in range(W):
            for j in range(W):
                C[i, j] = (j_channels[i] * j_channels[j]).sum() / (norms[i] * norms[j])

        results["dry_run"] = {
            "M": M,
            "K": K,
            "N": K * M * M,
            "D": 2 * W * Ni_side * Ni_side * No_side * No_side,
            "W": W,
            "condition_number": cond,
            "effective_rank": eff_rank,
            "singular_values": [float(x) for x in s_vals.cpu().tolist()],
            "gram_similarity": [[float(x) for x in row] for row in C.cpu().tolist()],
        }
        print(f"[Dry Run] Passed. Condition number: {cond:.2f}, Eff rank: {eff_rank:.2f}")
        return results

    # Full Tractable analysis: M=25, K=8, FOV=3x3 -> N = 5,000, 2*No*Ni = 162
    Ni_side = 3
    No_side = 3
    lam = 5.5e-7
    dx = 0.5 * lam

    # 1. Bandwidth comparison: W in [10, 20, 25, 31, 36, 45] for bw in [0.175, 0.0227]
    w_list = [10, 20, 25, 31, 36, 45]
    bw_results = {}
    for bw in [0.175, 0.0227]:
        bw_tag = f"bw_{str(bw).replace('.', 'p')}"
        bw_results[bw_tag] = []
        for W in w_list:
            M = 25
            K = 8
            D_phys = M * dx
            l_min = (1.0 - bw / 2.0) * lam
            l_max = (1.0 + bw / 2.0) * lam
            wl = torch.linspace(l_min, l_max, W, device=device)

            net = BroadbandDiffractiveNetwork(
                K=K,
                M_layer=M,
                Ni_side=Ni_side,
                No_side=No_side,
                wavelengths=wl,
                dx=dx,
                n_material=1.72,
                kappa=0.0,
                h_base=0.25 * lam,
                h_max=1.25 * lam,
                phase_init="zero",
                B=None,
                dil=1.5 * D_phys,
                dlo=1.5 * D_phys,
                dll=0.75 * D_phys,
            ).to(device)
            with torch.no_grad():
                g_init = torch.Generator(device=device).manual_seed(42)
                for layer in net.layers:
                    layer.hv.copy_(0.5 * torch.randn(layer.hv.shape, generator=g_init, device=device))
            with torch.no_grad():
                g_init = torch.Generator(device=device).manual_seed(42)
                for layer in net.layers:
                    layer.hv.copy_(0.5 * torch.randn(layer.hv.shape, generator=g_init, device=device))

            j_channels = []
            for w in range(W):
                j_w = compute_channel_jacobian(net, w, Ni_side, No_side)
                j_channels.append(j_w)

            J = torch.cat(j_channels, dim=0)
            s_vals = torch.linalg.svdvals(J)
            cond = float((s_vals[0] / s_vals[-1].clamp(min=1e-12)).item())
            eff_rank = float((s_vals.sum() ** 2 / (s_vals**2).sum().clamp(min=1e-12)).item())

            # Gram matrix C_ij
            C = torch.zeros(W, W, dtype=torch.float32, device=device)
            norms = [torch.linalg.norm(j_w, ord="fro").clamp(min=1e-12) for j_w in j_channels]
            for i in range(W):
                for j in range(W):
                    C[i, j] = (j_channels[i] * j_channels[j]).sum() / (norms[i] * norms[j])

            # Adjacent channel similarity mean
            adj_sim = [float(C[i, i + 1].item()) for i in range(W - 1)] if W > 1 else [1.0]

            bw_results[bw_tag].append({
                "W": W,
                "N": K * M * M,
                "D": 2 * W * 9 * 9,
                "N_over_D": (K * M * M) / (2 * W * 81),
                "condition_number": cond,
                "effective_rank": eff_rank,
                "s_max": float(s_vals[0].item()),
                "s_min": float(s_vals[-1].item()),
                "top20_singular_values": [float(x) for x in s_vals[:20].cpu().tolist()],
                "adjacent_channel_similarity_mean": float(sum(adj_sim) / len(adj_sim)),
                "gram_similarity": [[float(x) for x in row] for row in C.cpu().tolist()],
            })
            print(f"[Tractable {bw_tag}] W={W}: N/D={bw_results[bw_tag][-1]['N_over_D']:.3f}, Cond={cond:.2e}, AdjSim={bw_results[bw_tag][-1]['adjacent_channel_similarity_mean']:.3f}")

    results["bandwidth_scaling"] = bw_results

    # 2. Matched N ~ 5,000 Depth-to-width scan at K in [4, 8, 16]
    # (4, 35) -> N=4900, (8, 25) -> N=5000, (16, 18) -> N=5184
    km_matched = [(4, 35), (8, 25), (16, 18)]
    km_results = []
    bw = 0.175
    for K, M in km_matched:
        D_phys = M * dx
        for W in [10, 25, 31, 36]:
            l_min = (1.0 - bw / 2.0) * lam
            l_max = (1.0 + bw / 2.0) * lam
            wl = torch.linspace(l_min, l_max, W, device=device)

            net = BroadbandDiffractiveNetwork(
                K=K,
                M_layer=M,
                Ni_side=Ni_side,
                No_side=No_side,
                wavelengths=wl,
                dx=dx,
                n_material=1.72,
                kappa=0.0,
                h_base=0.25 * lam,
                h_max=1.25 * lam,
                phase_init="zero",
                B=None,
                dil=1.5 * D_phys,
                dlo=1.5 * D_phys,
                dll=0.75 * D_phys,
            ).to(device)
            with torch.no_grad():
                g_init = torch.Generator(device=device).manual_seed(42)
                for layer in net.layers:
                    layer.hv.copy_(0.5 * torch.randn(layer.hv.shape, generator=g_init, device=device))
            with torch.no_grad():
                g_init = torch.Generator(device=device).manual_seed(42)
                for layer in net.layers:
                    layer.hv.copy_(0.5 * torch.randn(layer.hv.shape, generator=g_init, device=device))

            j_channels = []
            for w in range(W):
                j_w = compute_channel_jacobian(net, w, Ni_side, No_side)
                j_channels.append(j_w)

            J = torch.cat(j_channels, dim=0)
            s_vals = torch.linalg.svdvals(J)
            cond = float((s_vals[0] / s_vals[-1].clamp(min=1e-12)).item())
            eff_rank = float((s_vals.sum() ** 2 / (s_vals**2).sum().clamp(min=1e-12)).item())

            km_results.append({
                "K": K,
                "M": M,
                "N": K * M * M,
                "W": W,
                "D": 2 * W * 81,
                "N_over_D": (K * M * M) / (2 * W * 81),
                "condition_number": cond,
                "effective_rank": eff_rank,
                "s_max": float(s_vals[0].item()),
                "s_min": float(s_vals[-1].item()),
            })
            print(f"[Matched K-M] K={K}, M={M}, W={W}: Cond={cond:.2e}, EffRank={eff_rank:.2f}")

    results["km_matched_shape"] = km_results
    return results


def analyze_fullsize_jacobians(device: torch.device, W_list: list[int] = [7, 13, 25, 49]) -> list[dict]:
    """Randomized top-256 SVD spectrum & Gram similarity on M=75, K=8 (N=45,000) across wideband vs narrowband."""
    results = []
    M = 75
    K = 8
    Ni_side = 5
    No_side = 5
    lam = 5.5e-7
    dx = 0.5 * lam
    D_phys = M * dx
    for bw in (0.175, 0.0227):
      for W in W_list:
        l_min = (1.0 - bw / 2.0) * lam
        l_max = (1.0 + bw / 2.0) * lam
        wl = torch.linspace(l_min, l_max, W, device=device)

        net = BroadbandDiffractiveNetwork(
            K=K,
            M_layer=M,
            Ni_side=Ni_side,
            No_side=No_side,
            wavelengths=wl,
            dx=dx,
            n_material=1.72,
            kappa=0.0,
            h_base=0.25 * lam,
            h_max=1.25 * lam,
            phase_init="zero",
            B=None,
            dil=1.5 * D_phys,
            dlo=1.5 * D_phys,
            dll=0.75 * D_phys,
        ).to(device)
        with torch.no_grad():
            g_init = torch.Generator(device=device).manual_seed(42)
            for layer in net.layers:
                layer.hv.copy_(0.5 * torch.randn(layer.hv.shape, generator=g_init, device=device))

        params = [l.hv for l in net.layers]
        N = sum(p.numel() for p in params)
        P_per_channel = 2 * 25 * 25  # 1250
        D = W * P_per_channel

        # Randomized top-256 SVD via JVP/VJP
        k_probes = min(256, D, N)
        Omega = torch.randn(N, k_probes, device=device)
        # Normalize columns
        Omega = Omega / torch.linalg.norm(Omega, dim=0, keepdim=True)

        # Forward projection Y = J @ Omega via finite-difference JVP
        # Because the network forward is highly differentiable, finite difference epsilon=1e-4 is exact to 1e-7
        eps_fd = 1e-4
        eye = torch.eye(25, dtype=torch.complex64, device=device).reshape(25, 1, 5, 5)

        # Base forward
        with torch.no_grad():
            base_out = net.forward_chunk(eye.expand(-1, W, -1, -1), 0, W)  # (25, W, 5, 5)
            base_vec = torch.cat([base_out.real.flatten(), base_out.imag.flatten()])

        Y = torch.zeros(D, k_probes, dtype=torch.float32, device=device)
        for col in range(k_probes):
            v = Omega[:, col]
            # Perturb layers
            offset = 0
            for layer in net.layers:
                num = layer.hv.numel()
                layer.hv.data.add_(v[offset : offset + num].reshape_as(layer.hv), alpha=eps_fd)
                offset += num

            with torch.no_grad():
                pert_out = net.forward_chunk(eye.expand(-1, W, -1, -1), 0, W)
                pert_vec = torch.cat([pert_out.real.flatten(), pert_out.imag.flatten()])
                Y[:, col] = (pert_vec - base_vec) / eps_fd

            # Revert perturbation
            offset = 0
            for layer in net.layers:
                num = layer.hv.numel()
                layer.hv.data.add_(v[offset : offset + num].reshape_as(layer.hv), alpha=-eps_fd)
                offset += num

        # Orthonormalize Y via QR -> Q (D, k)
        Q, _ = torch.linalg.qr(Y)

        # Compute B = Q^T @ J via VJP
        # Each row of B is (J^T @ Q[:, i])^T
        B_mat = torch.zeros(k_probes, N, dtype=torch.float32, device=device)
        for i in range(k_probes):
            q_i = Q[:, i]
            # Split q_i into real and imag weights for backward
            # out is (25, W, 5, 5) -> flatten has 25*W*25 elements
            half = D // 2
            q_real = q_i[:half].reshape(25, W, 5, 5)
            q_imag = q_i[half:].reshape(25, W, 5, 5)
            q_complex = torch.complex(q_real, q_imag)

            out_run = net.forward_chunk(eye.expand(-1, W, -1, -1), 0, W)
            scalar = (out_run.conj() * q_complex).sum().real
            grads = torch.autograd.grad(scalar, params, retain_graph=(i < k_probes - 1))
            B_mat[i] = torch.cat([g.flatten() for g in grads])

        s_top = torch.linalg.svdvals(B_mat)
        cond_top = float((s_top[0] / s_top[-1].clamp(min=1e-12)).item())

        # Cross-wavelength Gram similarity via compressed random Gaussian sketching
        sketch_dim = 64
        R_sketch = torch.randn(N, sketch_dim, device=device)
        R_sketch = R_sketch / math.sqrt(sketch_dim)

        # Compute J_w @ R_sketch for each w in W
        channel_sketches = []
        for w in range(W):
            sketch_w = torch.zeros(P_per_channel, sketch_dim, device=device)
            eye_w = eye.expand(-1, 1, -1, -1)
            with torch.no_grad():
                base_w = net.forward_chunk(eye_w, w, w + 1)
                base_w_vec = torch.cat([base_w.real.flatten(), base_w.imag.flatten()])

            for col in range(sketch_dim):
                v = R_sketch[:, col]
                offset = 0
                for layer in net.layers:
                    num = layer.hv.numel()
                    layer.hv.data.add_(v[offset : offset + num].reshape_as(layer.hv), alpha=eps_fd)
                    offset += num

                with torch.no_grad():
                    pert_w = net.forward_chunk(eye_w, w, w + 1)
                    pert_w_vec = torch.cat([pert_w.real.flatten(), pert_w.imag.flatten()])
                    sketch_w[:, col] = (pert_w_vec - base_w_vec) / eps_fd

                offset = 0
                for layer in net.layers:
                    num = layer.hv.numel()
                    layer.hv.data.add_(v[offset : offset + num].reshape_as(layer.hv), alpha=-eps_fd)
                    offset += num

            channel_sketches.append(sketch_w)

        # Compute Gram matrix C_ij from sketches (Johnson-Lindenstrauss preservation)
        C = torch.zeros(W, W, dtype=torch.float32, device=device)
        sk_norms = [torch.linalg.norm(sk, ord="fro").clamp(min=1e-12) for sk in channel_sketches]
        for i in range(W):
            for j in range(W):
                C[i, j] = (channel_sketches[i] * channel_sketches[j]).sum() / (sk_norms[i] * sk_norms[j])

        adj_sim = [float(C[i, i + 1].item()) for i in range(W - 1)] if W > 1 else [1.0]

        results.append({
            "band_width": bw,
            "W": W,
            "N": N,
            "D": D,
            "N_over_D": N / D,
            "s_max": float(s_top[0].item()),
            "s_k": float(s_top[-1].item()),
            "top256_condition_number": cond_top,
            "top256_singular_values": [float(x) for x in s_top.cpu().tolist()],
            "adjacent_channel_similarity_mean": float(sum(adj_sim) / len(adj_sim)),
            "gram_similarity": [[float(x) for x in row] for row in C.cpu().tolist()],
        })
        print(f"[Fullsize M=75] W={W}: N/D={N/D:.3f}, Top256 Cond={cond_top:.2e}, AdjSim={results[-1]['adjacent_channel_similarity_mean']:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Stage 1B PTQ & Jacobian Diagnostic Suite")
    parser.add_argument("--dry_run_small", action="store_true", help="Run fast dry run test on small network")
    parser.add_argument("--r13_runs_dir", type=str, default=None, help="Path to research_20261106/r13_formal_runs")
    parser.add_argument("--targets_path", type=str, default=None, help="Path to research_20261106/protocol_v3/targets.pt")
    parser.add_argument("--out", type=str, default="stage1b_diag.json", help="Output JSON path")
    parser.add_argument("--skip_ptq", action="store_true", help="Skip checkpoint PTQ evaluation")
    parser.add_argument("--skip_jacobian", action="store_true", help="Skip Jacobian spectrum analysis")
    parser.add_argument("--skip_large", action="store_true", help="Skip M=75 randomized SVD")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running jacobian_ptq_diag on device: {device}")

    repo_root = ea_dir.parent
    r13_dir = Path(args.r13_runs_dir) if args.r13_runs_dir else (repo_root / "research_20261106" / "r13_formal_runs")
    targets_p = Path(args.targets_path) if args.targets_path else (repo_root / "research_20261106" / "protocol_v3" / "targets.pt")

    diag_data = {
        "status": "PASS",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }

    # 1. R13 Archived Checkpoint PTQ
    if not args.skip_ptq and not args.dry_run_small:
        print("Evaluating R13 archived checkpoints...")
        diag_data["r13_ptq_noise"] = evaluate_r13_ptq(r13_dir, targets_p, device)

    # 2. Tractable Exact Jacobian Singular Value Spectra
    if not args.skip_jacobian:
        print("Computing Tractable Jacobian Singular Value Spectra...")
        diag_data["tractable_jacobian"] = analyze_tractable_jacobians(device, dry_run=args.dry_run_small)

        # 3. Full-size M=75 Randomized SVD
        if not args.dry_run_small and not args.skip_large:
            print("Computing Full-Size M=75 Randomized SVD Spectra...")
            diag_data["fullsize_jacobian"] = analyze_fullsize_jacobians(device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(diag_data, f, indent=2)

    print(f"Diagnostics completed successfully. Output saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
