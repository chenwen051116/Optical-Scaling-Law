import math
import torch


def compute_mse_loss(output, target, No):
    """Normalized MSE loss with optimal complex scaling (Li et al. eq 8-10).

    For each (sample, wavelength), the network output is scaled by an
    optimal complex scalar sigma'_w that minimizes the MSE against the
    energy-normalized ground truth.

    Args:
        output: (B, Nw, No) complex - network output fields
        target: (B, Nw, No) complex - ground-truth output fields
        No: int - number of output pixels
    Returns:
        (Nw,) float - per-channel MSE averaged over the batch
    """
    eps = 1e-10

    target_energy = (target.abs() ** 2).sum(dim=-1, keepdim=True)
    sigma = 1.0 / torch.sqrt(target_energy.clamp(min=eps))

    numerator = (sigma * target * output.conj()).sum(dim=-1, keepdim=True)
    denominator = (output.abs() ** 2).sum(dim=-1, keepdim=True).clamp(min=eps)
    sigma_prime = numerator / denominator

    diff = sigma * target - sigma_prime * output
    mse = (diff.abs() ** 2).sum(dim=-1) / No
    return mse.mean(dim=0)


def update_alpha(alpha, losses, wref):
    """Update adaptive spectral weights (Li et al. eq 12).

    alpha_w <- max(0.1 * (L_w - L_wref) + alpha_w, 0)

    Args:
        alpha: (Nw,) tensor - current weights (modified in-place)
        losses: (Nw,) tensor - detached per-channel losses
        wref: int - reference channel index (middle channel)
    """
    delta = losses - losses[wref]
    alpha.copy_(torch.clamp(0.1 * delta + alpha, min=0))


@torch.no_grad()
def estimate_transform_matrices(model, Nw, Ni, No, Ni_side, No_side,
                                device, chunk_size=32):
    """Estimate all-optical transformation matrices by probing with basis vectors.

    Sends each standard basis vector e_i through the network at every
    wavelength. The j-th output at wavelength w gives A'_w[j, i].

    Returns:
        (Nw, No, Ni) complex tensor
    """
    model.eval()
    eye = torch.eye(Ni, dtype=torch.complex64, device=device)
    matrices = torch.zeros(Nw, No, Ni, dtype=torch.complex64, device=device)

    for i in range(Ni):
        inp = eye[i].reshape(Ni_side, Ni_side)
        inp = inp.unsqueeze(0).unsqueeze(0).expand(1, Nw, -1, -1)

        for w_start in range(0, Nw, chunk_size):
            w_end = min(w_start + chunk_size, Nw)
            out = model.forward_chunk(inp[:, w_start:w_end], w_start, w_end)
            matrices[w_start:w_end, :, i] = out.squeeze(0).reshape(w_end - w_start, No)

    model.train()
    return matrices


def compute_mse_transformation(A_true, A_est):
    """Transformation error (Li et al. eq 16-17).

    After optimal complex scaling m_w, computes per-element MSE between
    ground-truth and estimated transformation matrices.

    Returns:
        (Nw,) float tensor - per-channel transformation error
    """
    Ni_No = A_true.shape[-1] * A_true.shape[-2]
    a_true = A_true.reshape(A_true.shape[0], -1)
    a_est = A_est.reshape(A_est.shape[0], -1)

    m = (a_true * a_est.conj()).sum(dim=-1) / \
        (a_est.abs() ** 2).sum(dim=-1).clamp(min=1e-10)
    a_est_scaled = m[:, None] * a_est

    mse = ((a_true - a_est_scaled).abs() ** 2).sum(dim=-1) / Ni_No
    return mse.real


def compute_cosine_similarity(A_true, A_est):
    """Cosine similarity between ground-truth and estimated transforms (eq 18).

    Scale-invariant: independent of any scaling applied to A_est.

    Returns:
        (Nw,) float tensor - per-channel cosine similarity
    """
    a_true = A_true.reshape(A_true.shape[0], -1)
    a_est = A_est.reshape(A_est.shape[0], -1)

    numerator = (a_true.conj() * a_est).sum(dim=-1).abs()
    denom = torch.sqrt(
        (a_true.abs() ** 2).sum(dim=-1) * (a_est.abs() ** 2).sum(dim=-1)
    )
    return numerator / denom.clamp(min=1e-10)


@torch.no_grad()
def evaluate_mse_output(model, inputs, targets, Nw, No, Ni_side, No_side,
                        chunk_size=32, batch_size=64):
    """Compute MSE_Output on a dataset (eq 8 over the full test set).

    Returns:
        (Nw,) float tensor - per-channel MSE_Output
    """
    model.eval()
    B = inputs.shape[0]
    total_loss = torch.zeros(Nw, device=inputs.device)
    total_samples = 0

    for b_start in range(0, B, batch_size):
        b_end = min(b_start + batch_size, B)
        bs = b_end - b_start
        batch_loss = torch.zeros(Nw, device=inputs.device)

        for w_start in range(0, Nw, chunk_size):
            w_end = min(w_start + chunk_size, Nw)
            inp = inputs[b_start:b_end, w_start:w_end]
            inp = inp.reshape(bs, w_end - w_start, Ni_side, Ni_side)
            tgt = targets[b_start:b_end, w_start:w_end]

            out = model.forward_chunk(inp, w_start, w_end)
            out_flat = out.reshape(bs, w_end - w_start, No)
            batch_loss[w_start:w_end] = compute_mse_loss(out_flat, tgt, No)

        total_loss += batch_loss * bs
        total_samples += bs

    model.train()
    return total_loss / total_samples
