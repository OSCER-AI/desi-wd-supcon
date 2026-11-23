'''

4. Hard-Negative SupCon + Decoupled Fine-Tuning (Step 2-A)

Up-weights repulsion between look-alike confusion pairs (DAH vs. DA and DQ vs. DC) and freezes early convolutional stems during fine-tuning.

'''


class HardNegativeSupConLoss(nn.Module):
    def __init__(self, temperature=0.07, hard_pairs=None, hard_weight=2.5):
        """
        hard_pairs: list of tuples of class indices, e.g. [(DA_idx, DAH_idx), (DC_idx, DQ_idx)]
        """
        super().__init__()
        self.temperature = temperature
        self.hard_pairs = hard_pairs or []
        self.hard_weight = hard_weight

    def forward(self, features: torch.Tensor, labels: torch.Tensor):
        """
        features: [2*B, proj_dim] normalized embeddings from 2 augmented views
        labels: [2*B] class indices
        """
        device = features.device
        N = features.shape[0]
        sim = torch.matmul(features, features.T) / self.temperature

        # Mask self-contrast
        logits_mask = ~torch.eye(N, dtype=torch.bool, device=device)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & logits_mask

        # Build pairwise repulsion weight matrix for hard-negative pairs
        neg_weights = torch.ones((N, N), device=device)
        for c1, c2 in self.hard_pairs:
            pair_mask = ((labels.unsqueeze(1) == c1) & (labels.unsqueeze(0) == c2)) | (
                (labels.unsqueeze(1) == c2) & (labels.unsqueeze(0) == c1)
            )
            neg_weights[pair_mask] = self.hard_weight

        # Log-sum-exp denominator with hard-negative weighting
        exp_sim = torch.exp(sim) * logits_mask.float() * neg_weights
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Mean log-likelihood over positive pairs
        pos_per_row = pos_mask.sum(dim=1)
        valid = pos_per_row > 0
        loss = -(log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_per_row[valid]
        return loss.mean()


def freeze_lower_branches_for_finetuning(model: DualBranchSpectralEncoder):
    """Call after Epoch ~12 to fine-tune upper encoder + projection head without overfitting."""
    for param in model.global_stem.parameters():
        param.requires_grad = False
    for param in model.local_stem.parameters():
        param.requires_grad = False
