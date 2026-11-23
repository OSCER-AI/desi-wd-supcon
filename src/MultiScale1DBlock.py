'''

2. Continuum-Normalized Dual-Branch + Multi-Scale 1D Backbone (Step 2-A & 2-B)

Computes the high-frequency continuum-normalized residual branch on-the-fly, 
pairs narrow kernels (for Zeeman triplets) with wide kernels (for Stark wings), 
and outputs embeddings + projection + optional physical parameter regression.

'''


class MultiScale1DBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 3
        rem = out_ch - 2 * mid
        # Narrow (Zeeman triplets), Medium (metal/C lines), Wide (Stark Balmer wings)
        self.b_narrow = nn.Conv1d(in_ch, mid, kernel_size=3, padding=1)
        self.b_med = nn.Conv1d(in_ch, mid, kernel_size=9, padding=4)
        self.b_wide = nn.Conv1d(in_ch, rem, kernel_size=25, padding=12)
        self.norm = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = torch.cat([self.b_narrow(x), self.b_med(x), self.b_wide(x)], dim=1)
        return self.act(self.norm(out) + self.shortcut(x))


class DualBranchSpectralEncoder(nn.Module):
    def __init__(self, continuum_kernel=151, emb_dim=256, proj_dim=128):
        super().__init__()
        self.continuum_kernel = continuum_kernel

        # Branch 1: Global calibrated flux + IVAR confidence channel
        self.global_stem = nn.Sequential(
            MultiScale1DBlock(2, 64),
            nn.MaxPool1d(4),
            MultiScale1DBlock(64, 128),
            nn.MaxPool1d(4),
        )

        # Branch 2: High-frequency continuum-normalized residual (isolates DAH/DQ cores)
        self.local_stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(4),
            MultiScale1DBlock(64, 128),
            nn.MaxPool1d(4),
        )

        # Shared upper encoder
        self.upper_encoder = nn.Sequential(
            MultiScale1DBlock(256, emb_dim),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        # SupCon Projection Head
        self.proj_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, proj_dim),
        )

    def extract_continuum_residual(self, flux: torch.Tensor):
        # Smooth continuum approximation via large average pool (fast & differentiable)
        pad = self.continuum_kernel // 2
        smooth_cont = F.avg_pool1d(
            F.pad(flux.unsqueeze(1), (pad, pad), mode="replicate"),
            kernel_size=self.continuum_kernel,
            stride=1,
        ).squeeze(1)
        residual = (flux / (smooth_cont.abs() + 1e-5)) - 1.0
        return residual.unsqueeze(1)  # [B, 1, L]

    def forward(self, flux: torch.Tensor, ivar: torch.Tensor):
        # Log-scaled confidence weight from IVAR
        conf = torch.log1p(torch.clamp(ivar, min=0.0)).unsqueeze(1)
        global_in = torch.cat([flux.unsqueeze(1), conf], dim=1)  # [B, 2, L]
        local_in = self.extract_continuum_residual(flux)        # [B, 1, L]

        f_global = self.global_stem(global_in)
        f_local = self.local_stem(local_in)

        h = self.upper_encoder(torch.cat([f_global, f_local], dim=1))  # [B, emb_dim] (use for k-NN)
        z = F.normalize(self.proj_head(h), dim=-1)                     # [B, proj_dim] (use for SupCon)
        return h, z
