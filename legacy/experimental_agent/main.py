"""Train a wavelength-multiplexed broadband diffractive network.

Replicates one data point from Figure 6 of:
  Li et al., "Massively parallel universal linear transformations using a
  wavelength-multiplexed diffractive optical network," Advanced Photonics, 2023.

Target configuration: Nw=32, N=2*Nw*Ni*No, Ni=No=5x5.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.model import BroadbandDiffractiveNetwork
from src.data import generate_target_matrices, generate_fields, generate_batch
from src.utils import (compute_mse_loss, update_alpha,
                       estimate_transform_matrices,
                       compute_mse_transformation,
                       compute_cosine_similarity,
                       evaluate_mse_output)


def parse_args():
    p = argparse.ArgumentParser()

    # --- Physical parameters ---
    p.add_argument('--lambda_m', type=float, default=5.5e-7,
                   help='Reference wavelength in meters (default: 550 nm)')
    p.add_argument('--n_material', type=float, default=1.72,
                   help='Refractive index of diffractive layer material')
    p.add_argument('--kappa', type=float, default=0.0,
                   help='Extinction coefficient (0 = lossless)')
    p.add_argument('--lambda_min_factor', type=float, default=0.9125,
                   help='lambda_min = factor * lambda_m (paper: 0.9125)')
    p.add_argument('--lambda_max_factor', type=float, default=1.0875,
                   help='lambda_max = factor * lambda_m (paper: 1.0875)')

    # --- Architecture ---
    p.add_argument('--Nw', type=int, default=32,
                   help='Number of wavelength channels')
    p.add_argument('--Nw_star', type=int, default=None,
                   help='Task capacity: number of multiplexed wavelength '
                        'channels / target matrices to train on. Drives the '
                        'DATA pipeline only (wavelengths, targets, loss, eval) '
                        'and NOT the architecture (M_layer stays from --Nw). '
                        'Defaults to --Nw (backward compatible).')
    p.add_argument('--Ni_side', type=int, default=5,
                   help='Input FOV side length (pixels)')
    p.add_argument('--No_side', type=int, default=5,
                   help='Output FOV side length (pixels)')
    p.add_argument('--K', type=int, default=8,
                   help='Number of diffractive layers (paper: 8)')
    p.add_argument('--M_layer', type=int, default=None,
                   help='Diffractive layer side length (neurons). '
                        'If omitted, auto-derived as round(sqrt(2*Nw*Ni*No/K)) '
                        'so N_total = K*M_layer^2 ~= 2*Nw*Ni*No.')
    p.add_argument('--B', type=int, default=None,
                   help='Thickness quantization bit-depth: each layer is '
                        'restricted to 2^B uniform levels in [0, h_max]. '
                        'If omitted, no quantization (continuous thickness). '
                        'When set, training uses STE forward = Q_B / backward '
                        '= identity; the final test eval is run with hard '
                        'rounding to report the deployed-network metrics.')
    p.add_argument('--dil_factor', type=float, default=None,
                   help='Input -> first-layer distance as a factor of '
                        'D_layer = M_layer * dx. Default None -> 1.5 '
                        '(matches inter-layer spacing).')
    p.add_argument('--dlo_factor', type=float, default=None,
                   help='Last-layer -> output distance as a factor of '
                        'D_layer = M_layer * dx. Default None -> 1.5 '
                        '(matches inter-layer spacing).')
    p.add_argument('--dll_factor', type=float, default=None,
                   help='Inter-layer (layer -> layer) distance as a factor of '
                        'D_layer = M_layer * dx. Default None -> 0.72 '
                        '(swept optimum at dil=dlo=1.5).')

    # --- Training ---
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--lr_step', type=int, default=10,
                   help='LR decay every N epochs')
    p.add_argument('--lr_gamma', type=float, default=0.5,
                   help='LR decay factor')
    p.add_argument('--weight_decay', type=float, default=0.0,
                   help='AdamW weight decay (default: 0.0)')
    p.add_argument('--scheduler', type=str, default='cosine',
                   choices=['step', 'cosine'],
                   help='LR scheduler: step (StepLR) or cosine (CosineAnnealingLR)')
    p.add_argument('--phase_init', type=str, default='zero',
                   choices=['random', 'zero'],
                   help='Diffractive layer phase init: random (randn) or zero')
    p.add_argument('--train_samples', type=int, default=30000,
                   help='Training samples per channel per epoch')
    p.add_argument('--val_samples', type=int, default=5000)
    p.add_argument('--test_samples', type=int, default=10000)
    p.add_argument('--chunk_size', type=int, default=32,
                   help='Wavelength channels processed per forward pass')

    # --- Misc ---
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--matrix_seed', type=int, default=0,
                   help='Seed for target transformation matrices')
    p.add_argument('--matrix_mode', type=str, default='polar',
                   choices=['polar', 'cartesian', 'gaussian'],
                   help='Target matrix sampling: polar (amp,phase), cartesian (real,imag U[-1,1]), or gaussian (real,imag N(0,1))')
    p.add_argument('--resume', type=str, default=None,
                   help='Path to log_dir to resume training from last checkpoint')
    p.add_argument('--init_from', type=str, default=None,
                   help='Path to a checkpoint .pth file. Loads only model '
                        'weights (state_dict) at start. Optimizer, scheduler, '
                        'alpha, and log dir are all fresh. Mutually exclusive '
                        'with --resume.')

    return p.parse_args()


def setup(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = True


def main():
    args = parse_args()
    setup(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    Ni = args.Ni_side ** 2
    No = args.No_side ** 2
    if args.M_layer is None:
        args.M_layer = round(math.sqrt(2 * args.Nw * Ni * No / args.K))
    N_total = args.K * args.M_layer ** 2
    # Task capacity (data/task size) — decoupled from architecture (M_layer,
    # N_total) which stay derived from args.Nw above. Defaults to args.Nw.
    Nw_star = args.Nw_star if args.Nw_star is not None else args.Nw
    iters_per_epoch = args.train_samples // args.batch_size

    # --- Derived physical parameters ---
    dx = args.lambda_m / 2.0
    h_base = 0.25 * args.lambda_m
    h_max = 1.25 * args.lambda_m
    lambda_min = args.lambda_min_factor * args.lambda_m
    lambda_max = args.lambda_max_factor * args.lambda_m
    wavelengths = torch.linspace(lambda_min, lambda_max, Nw_star,
                                 device=device)
    D_layer = args.M_layer * dx
    dil = (args.dil_factor if args.dil_factor is not None else 1.5) * D_layer
    dlo = (args.dlo_factor if args.dlo_factor is not None else 1.5) * D_layer
    dll = (args.dll_factor if args.dll_factor is not None else 0.75) * D_layer

    # --- Logging setup ---
    if args.resume:
        log_dir = args.resume
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        tag = f'Nw{args.Nw}_Nws{Nw_star}_N{N_total}'
        log_dir = os.path.join('logs', 'runs', f'{timestamp}_{tag}')
    os.makedirs(os.path.join(log_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(log_dir, 'plots'), exist_ok=True)

    log_file = open(os.path.join(log_dir, 'console.txt'), 'a' if args.resume else 'w')

    def log(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()

    config = vars(args)
    config['N_total'] = N_total
    config['Nw_star_resolved'] = Nw_star
    config['Ni'] = Ni
    config['No'] = No
    config['dx'] = dx
    config['h_base'] = h_base
    config['h_max'] = h_max
    config['lambda_min'] = lambda_min
    config['lambda_max'] = lambda_max
    config['iters_per_epoch'] = iters_per_epoch
    config['D_layer'] = D_layer
    config['dil'] = dil
    config['dlo'] = dlo
    config['dll'] = dll
    config['dil_factor_resolved'] = dil / D_layer
    config['dlo_factor_resolved'] = dlo / D_layer
    config['dll_factor_resolved'] = dll / D_layer
    with open(os.path.join(log_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    log(f'Config: Nw={args.Nw}, Nw_star={Nw_star}, Ni={Ni}, No={No}, K={args.K}, '
        f'M_layer={args.M_layer}, N={N_total}')
    log(f'Device: {device}')
    log(f'Log dir: {log_dir}')
    log(f'Wavelength range: [{lambda_min*1e3:.4f}, {lambda_max*1e3:.4f}] mm')
    log(f'D_layer = {D_layer*1e6:.4f} um; '
        f'dil = {config["dil"]*1e6:.4f} um (factor={config["dil_factor_resolved"]:.4f}); '
        f'dlo = {config["dlo"]*1e6:.4f} um (factor={config["dlo_factor_resolved"]:.4f}); '
        f'dll = {config["dll"]*1e6:.4f} um (factor={config["dll_factor_resolved"]:.4f})')
    log(f'Iters per epoch: {iters_per_epoch}')

    # --- Target matrices ---
    matrices = generate_target_matrices(Nw_star, Ni, No, seed=args.matrix_seed,
                                        mode=args.matrix_mode)
    matrices = matrices.to(device)
    log(f'Generated {Nw_star} target matrices of shape ({No}, {Ni})')

    # --- Validation data (pre-generated, fixed) ---
    log('Generating validation data...')
    val_inputs, val_targets = generate_fields(
        matrices, args.val_samples, seed=1000, device=device)
    log(f'Validation data: {val_inputs.shape}')

    # --- Model ---
    model = BroadbandDiffractiveNetwork(
        K=args.K, M_layer=args.M_layer,
        Ni_side=args.Ni_side, No_side=args.No_side,
        wavelengths=wavelengths, dx=dx,
        n_material=args.n_material, kappa=args.kappa,
        h_base=h_base, h_max=h_max,
        phase_init=args.phase_init,
        B=args.B,
        dil=dil, dlo=dlo, dll=dll,
    ).to(device)
    if args.B is not None:
        log(f'Thickness quantization: B={args.B} ({2**args.B} levels in [0, h_max]); '
            f'training mode=STE, final test mode=hard.')

    n_params = sum(p.numel() for p in model.parameters())
    log(f'Model parameters: {n_params:,} (target N={N_total:,})')

    # --- Optimizer & scheduler ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    # --- Adaptive spectral weights ---
    alpha = torch.ones(Nw_star, device=device)
    wref = Nw_star // 2

    # --- Resume from checkpoint ---
    start_epoch = 1
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    alpha_history = []

    if args.init_from and not args.resume:
        if not os.path.exists(args.init_from):
            raise FileNotFoundError(f'--init_from path not found: {args.init_from}')
        ckpt = torch.load(args.init_from, weights_only=False, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        log(f'Loaded model weights from {args.init_from} '
            f'(source epoch={ckpt.get("epoch","?")}, '
            f'val_loss={ckpt.get("val_loss",float("nan")):.6e}). '
            f'Optimizer/scheduler/alpha are fresh.')

    if args.resume:
        ckpt_path = os.path.join(log_dir, 'checkpoints', 'last.pth')
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if 'scheduler_state_dict' in ckpt:
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            else:
                for _ in range(ckpt['epoch']):
                    scheduler.step()
            alpha = ckpt['alpha'].to(device)
            start_epoch = ckpt['epoch'] + 1
            best_val_loss = ckpt.get('best_val_loss', ckpt['val_loss'])
            train_losses = ckpt.get('train_losses', [])
            val_losses = ckpt.get('val_losses', [])
            alpha_history = ckpt.get('alpha_history', [])
            log(f'\nResumed from epoch {ckpt["epoch"]} '
                f'(val_loss={ckpt["val_loss"]:.6f}, '
                f'lr={optimizer.param_groups[0]["lr"]:.6f})')
        else:
            log(f'WARNING: no checkpoint found at {ckpt_path}, starting fresh')

    log(f'\n=== Training: epochs {start_epoch}-{args.epochs} x {iters_per_epoch} iters ===')

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        epoch_loss = 0.0

        for it in range(1, iters_per_epoch + 1):
            inputs, targets = generate_batch(matrices, args.batch_size, device)

            optimizer.zero_grad()
            step_loss = 0.0
            all_ch_losses = []

            for w_start in range(0, Nw_star, args.chunk_size):
                w_end = min(w_start + args.chunk_size, Nw_star)
                inp_chunk = inputs[:, w_start:w_end].reshape(
                    args.batch_size, w_end - w_start, args.Ni_side, args.Ni_side)
                tgt_chunk = targets[:, w_start:w_end]

                out_chunk = model.forward_chunk(inp_chunk, w_start, w_end)
                out_flat = out_chunk.reshape(
                    args.batch_size, w_end - w_start, No)

                ch_losses = compute_mse_loss(out_flat, tgt_chunk, No)
                weighted = (alpha[w_start:w_end] * ch_losses).sum() / Nw_star
                weighted.backward()

                step_loss += weighted.item()
                all_ch_losses.append(ch_losses.detach())

            optimizer.step()

            all_ch_losses = torch.cat(all_ch_losses)
            update_alpha(alpha, all_ch_losses, wref)

            epoch_loss += step_loss

            if it % 500 == 0 or it == iters_per_epoch:
                log(f'  Epoch {epoch} [{it}/{iters_per_epoch}] '
                    f'loss={step_loss:.6f} lr={optimizer.param_groups[0]["lr"]:.6f}')

        epoch_loss /= iters_per_epoch
        train_losses.append(epoch_loss)

        # --- Validation ---
        val_loss_per_ch = evaluate_mse_output(
            model, val_inputs, val_targets, Nw_star, No,
            args.Ni_side, args.No_side,
            chunk_size=args.chunk_size, batch_size=64)
        val_loss = val_loss_per_ch.mean().item()
        val_losses.append(val_loss)

        alpha_history.append(alpha.cpu().tolist())

        epoch_time = time.time() - epoch_start
        log(f'Epoch {epoch}/{args.epochs}  train_loss={epoch_loss:.6f}  '
            f'val_loss={val_loss:.6f}  time={epoch_time:.1f}s')

        # --- Plot alpha weights vs epoch ---
        fig_alpha, ax_alpha = plt.subplots(figsize=(10, 5))
        alpha_arr = torch.tensor(alpha_history)
        for w in range(Nw_star):
            ax_alpha.plot(range(start_epoch, start_epoch + len(alpha_history)),
                          alpha_arr[:, w], label=f'ch {w+1}')
        ax_alpha.set_xlabel('Epoch')
        ax_alpha.set_ylabel('Alpha weight')
        ax_alpha.set_title('Adaptive spectral weights per wavelength channel')
        ax_alpha.legend(fontsize='small', ncol=4, loc='upper right')
        ax_alpha.grid(True, alpha=0.3)
        fig_alpha.tight_layout()
        fig_alpha.savefig(os.path.join(log_dir, 'plots', 'alpha_weights.png'), dpi=150)
        plt.close(fig_alpha)

        # --- Plot loss curve ---
        epochs_so_far = range(start_epoch, start_epoch + len(train_losses))
        fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
        ax_loss.semilogy(epochs_so_far, train_losses, label='Train')
        ax_loss.semilogy(epochs_so_far, val_losses, label='Validation')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss (MSE)')
        ax_loss.set_title('Training Curve')
        ax_loss.legend()
        ax_loss.grid(True, alpha=0.3)
        fig_loss.tight_layout()
        fig_loss.savefig(os.path.join(log_dir, 'plots', 'loss_curve.png'), dpi=150)
        plt.close(fig_loss)

        # --- Save best ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
                'alpha': alpha,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'alpha_history': alpha_history,
            }, os.path.join(log_dir, 'checkpoints', 'best.pth'))
            log(f'  -> New best model saved (val_loss={val_loss:.6f})')

        scheduler.step()

        # --- Save last ---
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'alpha': alpha,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'alpha_history': alpha_history,
        }, os.path.join(log_dir, 'checkpoints', 'last.pth'))

    # --- Save training curves ---
    with open(os.path.join(log_dir, 'training_log.csv'), 'w') as f:
        f.write('epoch,train_loss,val_loss\n')
        for i, (tl, vl) in enumerate(zip(train_losses, val_losses), 1):
            f.write(f'{i},{tl:.8f},{vl:.8f}\n')

    # ===================================================================
    # Testing phase: load best model and compute Fig 6 metrics
    # ===================================================================
    log('\n=== Testing: loading best model ===')
    ckpt = torch.load(os.path.join(log_dir, 'checkpoints', 'best.pth'),
                      weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    log(f'Loaded best model from epoch {ckpt["epoch"]} '
        f'(val_loss={ckpt["val_loss"]:.6f})')
    if args.B is not None:
        model.set_quant_mode('hard')
        log(f'Switched to hard quantization (B={args.B}) for final eval.')

    # --- Test data ---
    log('Generating test data...')
    test_inputs, test_targets = generate_fields(
        matrices, args.test_samples, seed=2000, device=device)

    # --- MSE_Output ---
    mse_output = evaluate_mse_output(
        model, test_inputs, test_targets, Nw_star, No,
        args.Ni_side, args.No_side,
        chunk_size=args.chunk_size, batch_size=64)
    mean_mse_output = mse_output.mean().item()
    log(f'MSE_Output (mean): {mean_mse_output:.6e}')

    # --- Estimate transformation matrices ---
    log('Estimating all-optical transformation matrices...')
    A_est = estimate_transform_matrices(
        model, Nw_star, Ni, No, args.Ni_side, args.No_side,
        device, chunk_size=args.chunk_size)

    # --- Transformation Error ---
    mse_trans = compute_mse_transformation(matrices, A_est)
    mean_mse_trans = mse_trans.mean().item()
    log(f'Transformation Error (mean): {mean_mse_trans:.6e}')

    # --- Cosine Similarity ---
    cos_sim = compute_cosine_similarity(matrices, A_est)
    mean_cos_sim = cos_sim.mean().item()
    log(f'Cosine Similarity (mean): {mean_cos_sim:.6f}')

    # --- Per-channel results ---
    results = {
        'Nw_star': Nw_star,
        'mse_output_mean': mean_mse_output,
        'transformation_error_mean': mean_mse_trans,
        'cosine_similarity_mean': mean_cos_sim,
        'mse_output_per_channel': mse_output.cpu().tolist(),
        'transformation_error_per_channel': mse_trans.cpu().tolist(),
        'cosine_similarity_per_channel': cos_sim.cpu().tolist(),
    }
    with open(os.path.join(log_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # --- Plot per-channel metrics ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ch = range(1, Nw_star + 1)

    axes[0].semilogy(ch, mse_trans.cpu().numpy())
    axes[0].set_xlabel('Wavelength channel')
    axes[0].set_ylabel('Transformation Error')
    axes[0].set_title(f'Transformation Error (mean={mean_mse_trans:.4e})')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ch, cos_sim.cpu().numpy())
    axes[1].set_xlabel('Wavelength channel')
    axes[1].set_ylabel('Cosine Similarity')
    axes[1].set_title(f'Cosine Similarity (mean={mean_cos_sim:.6f})')
    axes[1].grid(True, alpha=0.3)

    axes[2].semilogy(ch, mse_output.cpu().numpy())
    axes[2].set_xlabel('Wavelength channel')
    axes[2].set_ylabel('MSE_Output')
    axes[2].set_title(f'MSE_Output (mean={mean_mse_output:.4e})')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'plots', 'test_metrics.png'), dpi=150)
    plt.close()

    log('\n=== Summary ===')
    log(f'Nw = {args.Nw}  (Nw_star = {Nw_star})')
    log(f'N  = {N_total} (= {args.K} layers x {args.M_layer}^2 neurons)')
    log(f'Transformation Error = {mean_mse_trans:.6e}')
    log(f'Cosine Similarity  = {mean_cos_sim:.6f}')
    log(f'MSE_Output         = {mean_mse_output:.6e}')
    log(f'Results saved to: {log_dir}')

    log_file.close()


if __name__ == '__main__':
    main()
