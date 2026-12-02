import math
import torch
import torch.nn as nn

from .quantization import Q_B, Q_B_ste


TWO_PI = 2.0 * math.pi

QUANT_MODES = ('none', 'ste', 'hard')


def compute_transfer_functions(wavelengths, d, dx, sim_size):
    """Precompute angular spectrum transfer functions for all wavelengths.

    Args:
        wavelengths: (Nw,) tensor in meters
        d: propagation distance in meters
        dx: grid spacing in meters
        sim_size: simulation grid side length (pixels)
    Returns:
        H: (Nw, sim_size, sim_size) complex64 tensor (in FFT-shifted order for fft2)
    """
    freq = torch.fft.fftfreq(sim_size, d=dx, device=wavelengths.device,
                              dtype=wavelengths.dtype)
    fx, fy = torch.meshgrid(freq, freq, indexing='ij')
    f_sq = fx ** 2 + fy ** 2

    lam = wavelengths[:, None, None]
    f_cutoff_sq = 1.0 / lam ** 2
    mask = f_sq[None] < f_cutoff_sq

    arg = (1.0 / lam ** 2 - f_sq[None]).clamp(min=0)
    phase = TWO_PI * d * torch.sqrt(arg)

    H = torch.where(mask,
                    torch.polar(torch.ones_like(phase), phase),
                    torch.zeros_like(phase, dtype=torch.complex64))
    return H


class DiffractiveLayer(nn.Module):
    """Single diffractive layer with learnable neuron thicknesses.

    Thickness parameterization (Li et al. eq 4-5):
        h = h_base + h_max/2 * (sin(h_v) + 1)
    where h_v is the unconstrained learnable latent variable.
    h_learnable = h_max/2 * (sin(h_v) + 1) is in [0, h_max].
    Total h is in [h_base, h_base + h_max].

    Modulation at wavelength lambda (eq 6-7):
        amplitude = exp(-2*pi*kappa*h / lambda)
        phase     = (n - n_air) * 2*pi*h / lambda
        t(lambda) = amplitude * exp(j * phase)
    """

    def __init__(self, M_layer, h_base, h_max, phase_init='zero', B=None):
        super().__init__()
        self.h_base = h_base
        self.h_max = h_max
        self.M_layer = M_layer
        self.B = B
        self.quant_mode = 'ste' if B is not None else 'none'
        if phase_init == 'zero':
            self.hv = nn.Parameter(torch.zeros(M_layer, M_layer))
        else:
            self.hv = nn.Parameter(torch.randn(M_layer, M_layer))

    def get_thickness(self):
        h_learnable = self.h_max / 2.0 * (torch.sin(self.hv) + 1.0)
        if self.B is not None and self.quant_mode != 'none':
            if self.quant_mode == 'ste':
                h_learnable = Q_B_ste(h_learnable, self.B, self.h_max)
            elif self.quant_mode == 'hard':
                h_learnable = Q_B(h_learnable, self.B, self.h_max)
            else:
                raise ValueError(
                    f"quant_mode must be one of {QUANT_MODES}; "
                    f"got {self.quant_mode!r}")
        return h_learnable + self.h_base

    def get_modulation(self, wavelengths, n_material, kappa):
        """Compute complex transmission for each wavelength.

        Args:
            wavelengths: (Nw_chunk,) tensor
            n_material: refractive index (float)
            kappa: extinction coefficient (float)
        Returns:
            (Nw_chunk, M_layer, M_layer) complex tensor
        """
        h = self.get_thickness()
        lam = wavelengths[:, None, None]
        phase = (n_material - 1.0) * TWO_PI * h[None] / lam
        if kappa > 0:
            amp = torch.exp(-TWO_PI * kappa * h[None] / lam)
        else:
            amp = torch.ones_like(phase)
        return torch.polar(amp, phase)


class BroadbandDiffractiveNetwork(nn.Module):
    """Wavelength-multiplexed broadband diffractive optical network.

    Architecture: input_plane -> [prop -> layer_k] x K -> prop -> output_plane
    Each diffractive layer shares its physical thickness across all wavelengths
    but produces wavelength-dependent modulation via material dispersion.
    """

    def __init__(self, K, M_layer, Ni_side, No_side, wavelengths,
                 dx, n_material, kappa, h_base, h_max, phase_init='random',
                 B=None, *, dil, dlo, dll):
        super().__init__()
        self.K = K
        self.M_layer = M_layer
        self.Ni_side = Ni_side
        self.No_side = No_side
        self.dx = dx
        self.n_material = n_material
        self.kappa = kappa
        self.binning = 4
        self.sim_size = 2 * M_layer
        self.B = B

        self.register_buffer('wavelengths', wavelengths)

        self.dil = dil
        self.dlo = dlo
        self.dll = dll

        H = compute_transfer_functions(wavelengths, dll, dx, self.sim_size)
        self.register_buffer('H', H)
        H_il = compute_transfer_functions(wavelengths, dil, dx, self.sim_size)
        self.register_buffer('H_il', H_il)
        H_lo = compute_transfer_functions(wavelengths, dlo, dx, self.sim_size)
        self.register_buffer('H_lo', H_lo)

        self.layers = nn.ModuleList([
            DiffractiveLayer(M_layer, h_base, h_max, phase_init=phase_init, B=B)
            for _ in range(K)
        ])

        self._fov = Ni_side * self.binning
        self._fov_start = (self.sim_size - self._fov) // 2

    def set_quant_mode(self, mode):
        """Set thickness-quantization mode across all diffractive layers.

        mode in {'ste','hard','none'}. Use 'ste' during training (STE
        backward, hard rounding on the forward), 'hard' for deployed
        evaluation, 'none' to bypass quantization entirely. Has no effect
        when self.B is None.
        """
        if mode not in QUANT_MODES:
            raise ValueError(f"mode must be one of {QUANT_MODES}; got {mode!r}")
        for layer in self.layers:
            layer.quant_mode = mode

    def embed_input(self, field):
        """Place 2D input field into simulation grid with 4x4 upsampling.

        Args:
            field: (..., Ni_side, Ni_side) complex
        Returns:
            (..., sim_size, sim_size) complex
        """
        upsampled = field.repeat_interleave(self.binning, dim=-2) \
                         .repeat_interleave(self.binning, dim=-1)
        result = torch.zeros(*field.shape[:-2], self.sim_size, self.sim_size,
                             dtype=field.dtype, device=field.device)
        s = self._fov_start
        result[..., s:s + self._fov, s:s + self._fov] = upsampled
        return result

    def extract_output(self, field):
        """Extract output field from simulation grid with 4x4 binning (averaging).

        Args:
            field: (..., sim_size, sim_size) complex
        Returns:
            (..., No_side, No_side) complex
        """
        s = self._fov_start
        cropped = field[..., s:s + self._fov, s:s + self._fov]
        shape_prefix = cropped.shape[:-2]
        cropped = cropped.view(*shape_prefix,
                               self.No_side, self.binning,
                               self.No_side, self.binning)
        return cropped.mean(dim=(-3, -1))

    def _propagate(self, field, H_chunk):
        """Angular spectrum propagation for a chunk of wavelengths."""
        return torch.fft.ifft2(torch.fft.fft2(field) * H_chunk[None])

    def _modulate(self, field, layer, wl_chunk):
        """Apply wavelength-dependent diffractive layer modulation."""
        mod = layer.get_modulation(wl_chunk, self.n_material, self.kappa)
        mod_padded = torch.ones(mod.shape[0], self.sim_size, self.sim_size,
                                dtype=mod.dtype, device=mod.device)
        s = (self.sim_size - self.M_layer) // 2
        mod_padded[:, s:s + self.M_layer, s:s + self.M_layer] = mod
        return field * mod_padded[None]

    def forward_chunk(self, input_fields, w_start, w_end):
        """Forward pass for a chunk of wavelength channels.

        Propagation order: input --(H_il)--> layer_1 --(H)--> layer_2 ...
        --(H)--> layer_K --(H_lo)--> output. The K-1 inter-layer propagations
        all use the layer-to-layer distance dll (a required constructor arg, no default).

        Args:
            input_fields: (B, chunk_Nw, Ni_side, Ni_side) complex
            w_start, w_end: wavelength indices into self.H and self.wavelengths
        Returns:
            (B, chunk_Nw, No_side, No_side) complex
        """
        H_chunk = self.H[w_start:w_end]
        H_il_chunk = self.H_il[w_start:w_end]
        H_lo_chunk = self.H_lo[w_start:w_end]
        wl_chunk = self.wavelengths[w_start:w_end]

        field = self.embed_input(input_fields)

        for i, layer in enumerate(self.layers):
            H_prop = H_il_chunk if i == 0 else H_chunk
            field = self._propagate(field, H_prop)
            field = self._modulate(field, layer, wl_chunk)

        field = self._propagate(field, H_lo_chunk)
        return self.extract_output(field)
