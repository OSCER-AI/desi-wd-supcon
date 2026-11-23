import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, classification_report
from copy import deepcopy
import numpy as np


# =====================================================================
# 1. Dataset Wrapper (Replace with your DESI FITS/HDF5 loader)
# =====================================================================
class DESIWhiteDwarfDataset(Dataset):
    def __init__(self, flux, ivar, labels, line_mask=None):
        """
        flux: [N, L] float32 array
        ivar: [N, L] float32 array
        labels: [N] int64 array (-1 for unlabeled spectra during SSL pretraining)
        line_mask: optional [N, L] bool array protecting diagnostic line cores
        """
        self.flux = torch.as_tensor(flux, dtype=torch.float32)
        self.ivar = torch.as_tensor(ivar, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.line_mask = torch.as_tensor(line_mask, dtype=torch.bool) if line_mask is not None else None

    def __len__(self):
        return len(self.flux)

    def __getitem__(self, idx):
        item = {
            "flux": self.flux[idx],
            "ivar": self.ivar[idx],
            "label": self.labels[idx],
        }
        if self.line_mask is not None:
            item["line_mask"] = self.line_mask[idx]
        return item


# =====================================================================
# 2. Physics-Safe On-the-Fly Augmentor
# =====================================================================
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
        B, L = flux.shape
        device = flux.device
        aug_flux = flux.clone()

        # 1. Inverse-variance noise injection
        sigma = torch.rsqrt(torch.clamp(ivar, min=1e-8))
        alpha = torch.empty((B, 1), device=device).uniform_(*self.noise_scale_range)
        aug_flux = aug_flux + torch.randn_like(aug_flux) * sigma * alpha

        # 2. Low-order polynomial continuum tilt
        x = torch.linspace(-1, 1, L, device=device).unsqueeze(0)
        tilt = torch.ones((B, L), device=device)
        for deg in range(1, self.poly_degree + 1):
            coeff = torch.empty((B, 1), device=device).uniform_(-self.poly_amp / deg, self.poly_amp / deg)
            tilt = tilt + coeff * (x ** deg)
        aug_flux = aug_flux * tilt

        # 3. Sub-pixel RV jitter
        shifts = torch.empty((B, 1), device=device).uniform_(-self.max_rv_shift_px, self.max_rv_shift_px)
        base_grid = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0) + shifts
        norm_grid = 2.0 * (base_grid / (L - 1)) - 1.0
        grid = torch.stack([norm_grid, torch.zeros_like(norm_grid)], dim=-1).unsqueeze(1)
        aug_flux = F.grid_sample(
            aug_flux.unsqueeze(1).unsqueeze(2), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(1).squeeze(1)

        # 4. Non-diagnostic continuum masking
        for b in range(B):
            if torch.rand(1).item()  0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        loss = -(log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_per_row[valid]
        return loss.mean()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema_model = deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        for ema_b, model_b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(model_b.data)
# =====================================================================
# 5. k-NN Validation Evaluator (Matching Your Macro-F1 Protocol)
# =====================================================================
@torch.no_grad()
def evaluate_knn(
    encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    k: int = 15,
    class_names=None,
):
    encoder.eval()

    def extract(loader):
        embs, lbls = [], []
        for batch in loader:
            flux = batch["flux"].to(device)
            ivar = batch["ivar"].to(device)
            h, _ = encoder(flux, ivar)
            h = F.normalize(h, dim=-1)
            embs.append(h.cpu().numpy())
            lbls.append(batch["label"].numpy())
        return np.concatenate(embs, axis=0), np.concatenate(lbls, axis=0)

    X_tr, y_tr = extract(train_loader)
    X_va, y_va = extract(val_loader)
    knn = KNeighborsClassifier(
        n_neighbors=k, metric="cosine", weights="distance", n_jobs=-1
    )
    knn.fit(X_tr, y_tr)
    preds = knn.predict(X_va)
    macro_f1 = f1_score(y_va, preds, average="macro")
    per_class = f1_score(y_va, preds, average=None)
    return (
        macro_f1,
        per_class,
        classification_report(y_va, preds, target_names=class_names, digits=4),
    )


# =====================================================================
# 6. Unified Training Loop
# =====================================================================
def train_supcon_pipeline(
    train_dataset: DESIWhiteDwarfDataset,
    val_dataset: DESIWhiteDwarfDataset,
    class_names=("DA", "DB", "DC", "DO", "DQ", "DZ", "DAH", "Other"),
    hard_pairs=((0, 6), (2, 4)),  # (DA, DAH) and (DC, DQ)
    epochs=25,
    freeze_epoch=12,
    ema_start_epoch=8,
    batch_size=256,
    lr=1e-3,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )
    eval_train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    augmentor = DESISpectralAugmentor().to(device)
    encoder = DualBranchSpectralEncoder(
        continuum_kernel=151, emb_dim=256, proj_dim=128
    ).to(device)
    ema = ModelEMA(encoder, decay=0.995)

    # Start with standard SupCon (hard_weight=1.0), then activate hard-negative repulsion at freeze_epoch
    criterion = HardNegativeSupConLoss(
        temperature=0.07, hard_pairs=hard_pairs, hard_weight=1.0
    )
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    for epoch in range(1, epochs + 1):
        # Decoupled Fine-Tuning Trigger at Epoch 12
        if epoch == freeze_epoch:
            print(
                f"\n[Epoch {epoch}] Freezing lower stems & activating hard-negative repulsion (DAH/DQ)..."
            )
            for p in encoder.global_stem.parameters():
                p.requires_grad = False
            for p in encoder.local_stem.parameters():
                p.requires_grad = False
            criterion.hard_weight = 2.5
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, encoder.parameters()),
                lr=lr * 0.3,
                weight_decay=1e-2,
            )

        encoder.train()
        total_loss = 0.0
        for batch in train_loader:
            flux = batch["flux"].to(device)
            ivar = batch["ivar"].to(device)
            labels = batch["label"].to(device)
            line_mask = (
                batch["line_mask"].to(device) if "line_mask" in batch else None
            )

            # Generate 2 physics-safe augmented views
            v1 = augmentor(flux, ivar, line_mask)
            v2 = augmentor(flux, ivar, line_mask)
            _, z1 = encoder(v1, ivar)
            _, z2 = encoder(v2, ivar)
            features = torch.cat([z1, z2], dim=0)
            targets = torch.cat([labels, labels], dim=0)
            loss = criterion(features, targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=2.0)
            optimizer.step()

            if epoch >= ema_start_epoch:
                ema.update(encoder)
            total_loss += loss.item()

        if epoch < freeze_epoch:
            scheduler.step()

        avg_loss = total_loss / len(train_loader)

        # Evaluate using EMA weights once active
        eval_model = ema.ema_model if epoch >= ema_start_epoch else encoder
        val_macro_f1, per_class_f1, _ = evaluate_knn(
            eval_model,
            eval_train_loader,
            val_loader,
            device=device,
            class_names=class_names,
        )
        dah_f1 = per_class_f1[class_names.index("DAH")]
        dq_f1 = per_class_f1[class_names.index("DQ")]
        tag = "EMA" if epoch >= ema_start_epoch else "RAW"
        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{tag}] | Loss: {avg_loss:.4f} | "
            f"Val Macro-F1: {val_macro_f1:.4f} | DAH F1: {dah_f1:.4f} | DQ F1: {dq_f1:.4f}"
        )

    # Final detailed report using EMA weights
    _, _, final_report = evaluate_knn(
        ema.ema_model,
        eval_train_loader,
        val_loader,
        device=device,
        class_names=class_names,
    )
    print("\n=== Final EMA Validation Classification Report ===")
    print(final_report)
    return ema.ema_model
