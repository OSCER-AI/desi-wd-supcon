'''

3. Self-Supervised Pretraining: Masked Spectral Modeling (Step 2-A)

Pretrains DualBranchSpectralEncoder across all 47,000 spectra without labels before running SupCon.
'''


class MaskedSpectralPretrainer(nn.Module):
    def __init__(self, encoder: DualBranchSpectralEncoder, seq_len=4000, mask_ratio=0.18, patch_size=25):
        super().__init__()
        self.encoder = encoder
        self.seq_len = seq_len
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, seq_len),
        )

    def forward(self, flux: torch.Tensor, ivar: torch.Tensor):
        B, L = flux.shape
        masked_flux = flux.clone()
        mask = torch.zeros((B, L), dtype=torch.bool, device=flux.device)

        num_patches = int((L * self.mask_ratio) / self.patch_size)
        for b in range(B):
            starts = torch.randint(0, L - self.patch_size, (num_patches,))
            for s in starts:
                mask[b, s : s + self.patch_size] = True
        masked_flux[mask] = 0.0

        h, _ = self.encoder(masked_flux, ivar)
        pred_flux = self.decoder(h)

        # Inverse-variance weighted reconstruction loss ONLY on masked pixels
        diff_sq = (pred_flux - flux) ** 2
        weighted_loss = (diff_sq * torch.clamp(ivar, max=100.0))[mask].mean()
        return weighted_loss
