'''

1. Physics-Safe On-the-Fly Augmentation (Step 2-A & 2-C)

Includes IVAR noise injection, low-order Legendre continuum warping, sub-pixel RV jitter, 
non-diagnostic masking, and cross-telescope resolution/edge-cropping simulation.

'''


import torch
import torch.nn as nn
import torch.nn.functional as F

class DESISpectralAugmentor(nn.Module):
    def __init__(
        self,
        noise_scale_range=(0.5, 1.5),
        poly_degree=3,
        poly_amp=0.15,
        max_rv_shift_px=1.5,
        mask_prob=0.3,
        mask_width=40,
        blur_prob=0.2,
        edge_crop_prob=0.2,
    ):
        super().__init__()
        self.noise_scale_range = noise_scale_range
        self.poly_degree = poly_degree
        self.poly_amp = poly_amp
        self.max_rv_shift_px = max_rv_shift_px
        self.mask_prob = mask_prob
        self.mask_width = mask_width
        self.blur_prob = blur_prob
        self.edge_crop_prob = edge_crop_prob

    def forward(self, flux: torch.Tensor, ivar: torch.Tensor, line_mask: torch.Tensor = None):
        """
        flux: [B, L] calibrated flux
        ivar: [B, L] DESI inverse variance (1 / sigma^2)
        line_mask: [B, L] boolean tensor (True where key diagnostic lines like H-alpha/Swan sit)
        """
        B, L = flux.shape
        device = flux.device
        aug_flux = flux.clone()

        # 1. Inverse-Variance Noise Injection
        sigma = torch.rsqrt(torch.clamp(ivar, min=1e-8))
        alpha = torch.empty((B, 1), device=device).uniform_(*self.noise_scale_range)
        aug_flux = aug_flux + torch.randn_like(aug_flux) * sigma * alpha

        # 2. Low-Order Polynomial Continuum Warping (breaks Teff memorization)
        x = torch.linspace(-1, 1, L, device=device).unsqueeze(0)  # [1, L]
        tilt = torch.ones((B, L), device=device)
        for deg in range(1, self.poly_degree + 1):
            coeff = torch.empty((B, 1), device=device).uniform_(-self.poly_amp / deg, self.poly_amp / deg)
            tilt = tilt + coeff * (x ** deg)
        aug_flux = aug_flux * tilt

        # 3. Sub-pixel Radial Velocity Jitter (1D linear grid interpolation)
        shifts = torch.empty((B, 1), device=device).uniform_(-self.max_rv_shift_px, self.max_rv_shift_px)
        base_grid = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0) + shifts
        norm_grid = 2.0 * (base_grid / (L - 1)) - 1.0  # [-1, 1]
        grid = torch.stack([norm_grid, torch.zeros_like(norm_grid)], dim=-1).unsqueeze(1)  # [B, 1, L, 2]
        aug_flux = F.grid_sample(
            aug_flux.unsqueeze(1).unsqueeze(2), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(1).squeeze(1)

        # 4. Non-Diagnostic Continuum Masking (preserves diagnostic lines if line_mask is given)
        for b in range(B):
            if torch.rand(1).item() < self.mask_prob:
                start = torch.randint(0, L - self.mask_width, (1,)).item()
                patch = torch.zeros(L, dtype=torch.bool, device=device)
                patch[start : start + self.mask_width] = True
                if line_mask is not None:
                    patch = patch & (~line_mask[b])  # Never mask diagnostic line cores
                aug_flux[b, patch] = 0.0

        # 5. Cross-Telescope Simulation: Random Gaussian Resolution Degradation
        if torch.rand(1).item() < self.blur_prob:
            kernel = torch.tensor([0.1, 0.25, 0.3, 0.25, 0.1], device=device).view(1, 1, 5)
            aug_flux = F.conv1d(aug_flux.unsqueeze(1), kernel, padding=2).squeeze(1)

        # 6. Cross-Telescope Simulation: Blue/Red Edge Cropping
        if torch.rand(1).item() < self.edge_crop_prob:
            crop_len = torch.randint(50, 250, (1,)).item()
            if torch.rand(1).item() < 0.5:
                aug_flux[:, :crop_len] = 0.0
            else:
                aug_flux[:, -crop_len:] = 0.0

        return aug_flux
