import math
import torch


def generate_target_matrices(Nw, Ni, No, seed=42, mode='polar'):
    """Generate Nw random complex-valued transformation matrices.

    Args:
        mode: 'polar'     - amp ~ U[0,1], phase ~ U[0,2*pi]  (Li et al. Sec 4.2)
              'cartesian' - real ~ U[-1,1], imag ~ U[-1,1]
              'gaussian'  - real ~ N(0,1),  imag ~ N(0,1)

    Returns:
        (Nw, No, Ni) complex64 tensor
    """
    rng = torch.Generator()
    rng.manual_seed(seed)
    if mode == 'polar':
        amp = torch.rand(Nw, No, Ni, generator=rng)
        phase = torch.rand(Nw, No, Ni, generator=rng) * 2 * math.pi
        return torch.polar(amp, phase)
    elif mode == 'cartesian':
        real = torch.rand(Nw, No, Ni, generator=rng) * 2 - 1
        imag = torch.rand(Nw, No, Ni, generator=rng) * 2 - 1
        return torch.complex(real, imag)
    elif mode == 'gaussian':
        real = torch.randn(Nw, No, Ni, generator=rng)
        imag = torch.randn(Nw, No, Ni, generator=rng)
        return torch.complex(real, imag)
    else:
        raise ValueError(f'Unknown matrix mode: {mode}')


def generate_fields(matrices, num_samples, seed, device='cpu'):
    """Generate input-output complex field pairs for all wavelength channels.

    Input fields: amplitude ~ U[0,1], phase ~ U[0,2*pi].
    Output fields: o_w = A_w @ i_w   (Li et al. Sec 4.2)

    Args:
        matrices: (Nw, No, Ni) complex on device
        num_samples: number of samples per channel
        seed: random seed
        device: target device
    Returns:
        inputs:  (num_samples, Nw, Ni) complex
        targets: (num_samples, Nw, No) complex
    """
    Nw, No, Ni = matrices.shape
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    amp = torch.rand(num_samples, Nw, Ni, generator=rng, device=device)
    phase = torch.rand(num_samples, Nw, Ni, generator=rng, device=device) * 2 * math.pi
    inputs = torch.polar(amp, phase)
    targets = torch.einsum('woi,bwi->bwo', matrices, inputs)
    return inputs, targets


def generate_batch(matrices, batch_size, device):
    """Generate a random training batch on-the-fly.

    Returns:
        inputs:  (B, Nw, Ni) complex on device
        targets: (B, Nw, No) complex on device
    """
    Nw, No, Ni = matrices.shape
    amp = torch.rand(batch_size, Nw, Ni, device=device)
    phase = torch.rand(batch_size, Nw, Ni, device=device) * 2 * math.pi
    inputs = torch.polar(amp, phase)
    targets = torch.einsum('woi,bwi->bwo', matrices, inputs)
    return inputs, targets
