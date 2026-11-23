'''

6. Multi-Modal Physical Parameter Head + Gaussian NLL (Step 2-C)

Fuses Gaia parallax & broadband colors with spectral embeddings to predict \(T_{\text{eff}}, \log g, \text{mass}\) and calibrated uncertainties (μ, σ²).
python

'''

class MultiModalParameterHead(nn.Module):
    def __init__(self, emb_dim=256, tabular_dim=4, num_targets=3):
        """
        tabular_dim: e.g., [Gaia parallax, G-BP, BP-RP, absolute G mag]
        num_targets: [Teff, log_g, mass]
        """
        super().__init__()
        self.tab_net = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(emb_dim + 64, 128),
            nn.GELU(),
            nn.Linear(128, num_targets * 2),  # Outputs mean (mu) and log_var for each target
        )

    def forward(self, spectral_emb: torch.Tensor, tabular_feats: torch.Tensor):
        t_emb = self.tab_net(tabular_feats)
        fused = torch.cat([spectral_emb, t_emb], dim=-1)
        out = self.regressor(fused)
        mu, log_var = torch.chunk(out, 2, dim=-1)
        var = F.softplus(log_var) + 1e-6  # Ensures strictly positive variance
        return mu, var


def masked_gaussian_nll_loss(mu, var, targets, valid_mask):
    """
    valid_mask: [B, num_targets] boolean mask (True only where DR1 catalog parameters are reliable)
    """
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=mu.device)
    nll = 0.5 * (torch.log(var) + ((targets - mu) ** 2) / var)
    return nll[valid_mask].mean()
