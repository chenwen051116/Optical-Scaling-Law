#!/usr/bin/env python3
"""run_jacobian_5x5.py

Computes the exact real-valued Jacobian singular value spectrum, condition number,
and effective rank of the broadband open-boundary D2NN mapping
    h_v in R^N  -->  vec(A_est(h_v)) in R^{2 * Ni * No * W}
directly on the TRUE 5x5 FOV (Ni=No=25, matching the main scaling law!) under
exact Rayleigh-Sommerfeld open boundaries (rs_exact, 2M, pad=0).

For M=36, K=8 (N = 10,368), W in {4, 6, 7, 8, 9, 10, 12, 16}:
  rows = 2 * 625 * W = 1250 * W <= 20,000, cols = 10,368
  Matrix size <= 800 MB in float32 -> exact GPU SVD in seconds!
Also compares Broadband (BW=0.175) vs Narrowband (BW=0.0227) at random initialization
and (if a trained checkpoint is supplied) at the trained optimum.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from open_optical_runner import OpenBoundaryDiffractiveNetwork, TWO_PI


def compute_exact_jacobian_svd(
    K: int,
    M_layer: int,
    W: int,
    band_width: float,
    *,
    Ni_side: int = 5,
    No_side: int = 5,
    seed: int = 0,
    ckpt_path: str | None = None,
    device: torch.device | None = None,
) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    lam_m = 5.5e-7
    dx = 0.5 * lam_m
    D_ap = M_layer * dx
    dil = 1.5 * D_ap
    dlo = 1.5 * D_ap
    dll = 0.75 * D_ap
    Ni = Ni_side * Ni_side
    No = No_side * No_side
    N_params = K * M_layer * M_layer
    D_rows = 2 * Ni * No * W

    wls = torch.linspace(
        (1.0 - band_width / 2.0) * lam_m,
        (1.0 + band_width / 2.0) * lam_m,
        W,
        dtype=torch.float32,
        device=device,
    )
    net = OpenBoundaryDiffractiveNetwork(
        K=K,
        M_layer=M_layer,
        Ni_side=Ni_side,
        No_side=No_side,
        wavelengths=wls,
        dx=dx,
        n_material=1.72,
        kappa=0.0,
        h_base=0.25 * lam_m,
        h_max=1.25 * lam_m,
        phase_init="random",
        B=None,
        dil=dil,
        dlo=dlo,
        dll=dll,
        prop_mode="rs_exact",
        pad_factor=2,
        aperture_outside=0.0,
    ).to(device)
    if ckpt_path is not None:
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(st["model"], strict=False)
    net.eval()

    # Probe basis eye(Ni): output A_est has shape (W, No, Ni) complex64
    eye_in = torch.eye(Ni, dtype=torch.complex64, device=device).reshape(Ni, 1, Ni_side, Ni_side)

    # Build Jacobian row-by-row in vectorized chunks per wavelength via autograd.grad
    # Actually: per wavelength w, we have 2*No*Ni = 1250 real outputs; computing J_w (1250, N)
    # via functorch jacrev on a single wavelength forward pass is ultra fast!
    params_flat = torch.cat([layer.hv.detach().reshape(-1) for layer in net.layers]).requires_grad_(True)
    H_il = net.H_il
    H_ll = net.H
    H_lo = net.H_lo
    s_ap = net._ap_start
    h_base = 0.25 * lam_m
    h_max = 1.25 * lam_m

    def single_wl_real_vec(p_flat: torch.Tensor, w_idx: int) -> torch.Tensor:
        # Compute real & imag parts of A_est[w_idx] (shape 2*No*Ni,)
        wl_w = wls[w_idx : w_idx + 1]
        x = net.embed_input(eye_in)  # (Ni, 1, S, S)
        offset = 0
        layer_sz = M_layer * M_layer
        for i in range(K):
            H_p = H_il[w_idx : w_idx + 1] if i == 0 else H_ll[w_idx : w_idx + 1]
            x = torch.fft.ifft2(torch.fft.fft2(x) * H_p[None])
            hv_i = p_flat[offset : offset + layer_sz].reshape(M_layer, M_layer)
            offset += layer_sz
            h = h_base + 0.5 * h_max * (torch.sin(hv_i) + 1.0)
            phase = (1.72 - 1.0) * TWO_PI * h[None] / wl_w[:, None, None]
            mod = torch.polar(torch.ones_like(phase), phase)
            cropped = x[..., s_ap : s_ap + M_layer, s_ap : s_ap + M_layer] * mod[None]
            x_next = torch.zeros_like(x)
            x_next[..., s_ap : s_ap + M_layer, s_ap : s_ap + M_layer] = cropped
            x = x_next
        x = torch.fft.ifft2(torch.fft.fft2(x) * H_lo[w_idx : w_idx + 1][None])
        out = net.extract_output(x).reshape(Ni, No).T  # (No, Ni)
        return torch.cat([out.real.reshape(-1), out.imag.reshape(-1)], dim=0)

    # Assemble J in float32 on GPU (or CPU if huge)
    J_blocks = []
    t0 = time.time()
    for w_idx in range(W):
        # jacrev over single wavelength (1250 outputs -> N params)
        jw = torch.func.jacrev(lambda pf: single_wl_real_vec(pf, w_idx))(params_flat).detach()
        # Normalize each wavelength block by its Frobenius norm (mirrors scale-invariant loss m_w!)
        jw = jw / jw.norm().clamp(min=1e-12)
        J_blocks.append(jw)
    J = torch.cat(J_blocks, dim=0)  # (D_rows, N_params)
    t_jac = time.time() - t0

    t1 = time.time()
    svals = torch.linalg.svdvals(J).cpu().to(torch.float64)
    t_svd = time.time() - t1

    s_max = float(svals[0].item())
    s_min = float(svals[-1].item())
    cond = float(s_max / max(s_min, 1e-30))
    # Participation ratio effective rank and 99%-energy rank
    e2 = svals ** 2
    eff_rank_pr = float((e2.sum().item() ** 2) / max(float((e2 ** 2).sum().item()), 1e-30))
    s_norm = svals / max(s_max, 1e-30)
    num_rank_1e3 = int((s_norm > 1e-3).sum().item())
    num_rank_1e2 = int((s_norm > 1e-2).sum().item())

    return {
        "K": K,
        "M_layer": M_layer,
        "Ni_side": Ni_side,
        "No_side": No_side,
        "W": W,
        "band_width": band_width,
        "N_params": N_params,
        "D_rows": D_rows,
        "N_over_D": N_params / D_rows,
        "s_max": s_max,
        "s_min": s_min,
        "cond_number": cond,
        "eff_rank_pr": eff_rank_pr,
        "num_rank_1e3": num_rank_1e3,
        "num_rank_1e2": num_rank_1e2,
        "svals_sampled": [float(v) for v in svals[:: max(1, len(svals) // 64)].tolist()],
        "svals_tail10": [float(v) for v in svals[-10:].tolist()],
        "t_jac_sec": t_jac,
        "t_svd_sec": t_svd,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--M_layer", type=int, default=36)
    ap.add_argument("--K", type=int, default=8)
    args = ap.parse_args()

    out = {"M_layer": args.M_layer, "K": args.K, "Ni_side": 5, "No_side": 5, "prop_mode": "rs_exact_2M_pad0", "runs": []}
    # M=36, K=8 -> N = 10,368 -> W_cap = 10,368 / 1250 = 8.294!
    for bw_label, bw in [("broadband", 0.175), ("narrowband", 0.0227)]:
        for W in [4, 6, 7, 8, 9, 10, 12, 16]:
            rec = compute_exact_jacobian_svd(args.K, args.M_layer, W, bw, seed=0)
            rec["bw_label"] = bw_label
            out["runs"].append(rec)
            print(
                f"[{bw_label:<10}] W={W:>2} N/D={rec['N_over_D']:.3f} | "
                f"cond={rec['cond_number']:.2e} | eff_rank={rec['eff_rank_pr']:.0f} | "
                f"rank(>1e-2)={rec['num_rank_1e2']} | t={rec['t_jac_sec']+rec['t_svd_sec']:.1f}s",
                flush=True,
            )

    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print("Saved:", p)


if __name__ == "__main__":
    main()
