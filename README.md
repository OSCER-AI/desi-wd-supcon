# DESI White Dwarf Spectral Classification & Parameter Estimation

A Supervised Contrastive Learning (**SupCon**) and Self-Supervised Pretraining pipeline for classifying ~47,000 1D white dwarf spectra from the **Dark Energy Spectroscopic Instrument (DESI)** across spectral subtypes (`DA`, `DB`, `DC`, `DO`, `DQ`, `DZ`, `DAH`, `Other`), with downstream support for physical parameter estimation ($T_{\text{eff}}$, $\log g$, mass) and cross-telescope generalization.

## Motivation & Key Architecture Decisions

Standard contrastive training on imbalanced white dwarf catalogs (~70% `DA`) suffers from early representation overfitting and difficulty isolating subtle rare-class morphologies—specifically **Zeeman-split Balmer cores in magnetic `DAH` stars** and **shallow carbon Swan bands in `DQ` stars**.

This repository addresses those bottlenecks without synthetic model grids or naive minority oversampling:
1. **Continuum-Normalized Dual-Branch Encoder:** Splits calibrated flux into a global continuum+IVAR branch and a high-frequency continuum-normalized residual branch so temperature ($T_{\text{eff}}$) variance does not drown out fine-scale line cores.
2. **Physics-Safe On-the-Fly Augmentation:** Perturbs spectra using empirical DESI per-pixel inverse variance ($\sigma = 1/\sqrt{\text{ivar}}$), low-order polynomial continuum tilts, sub-pixel radial velocity jitter, and non-diagnostic continuum masking.
3. **Decoupled Hard-Negative Fine-Tuning:** Freezes lower convolutional stems after initial convergence and applies up-weighted contrastive repulsion between look-alike confusion pairs (`DAH` vs. `DA` and `DQ` vs. `DC`).
4. **Exponential Moving Average (EMA):** Smooths encoder weights across the validation plateau window to eliminate single-checkpoint selection bias.

## Repository Structure

* `src/DESISpectralAugmentor.py` — Physics-Safe On-the-Fly Augmentation (Step 2-A & 2-C)
* `src/HardNegativeSupConLoss.py` — Hard-Negative SupCon + Decoupled Fine-Tuning (Step 2-A)
* `src/MaskedSpectralPretrainer.py` — Self-Supervised Pretraining: Masked Spectral Modeling (Step 2-A)
* `src/ModelEMA.py` — Exponential Moving Average (EMA) Weight Averaging (Step 2-B)
* `src/MultiScale1DBlock.py` — Continuum-Normalized Dual-Branch + Multi-Scale 1D Backbone (Step 2-A & 2-B)
* `src/MultiModalParameterHead.py` — Multi-Modal Physical Parameter Head + Gaussian NLL (Step 2-C)
* `src/run_minirocket_baseline.py` —  Fast Non-Deep-Learning Baseline: MiniRocket + Ridge/XGBoost (Step 2-B & 3)
* `src/train_pipeline.py` —  full pipeline usgae example 
* `slurm/run_oscar.sh` — SLURM batch script example for Oscar GPU nodes.

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com<your-username>/desi-wd-supcon.git
cd desi-wd-supcon
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Baseline Stabilization & SupCon Training
```bash
python scripts/train_supcon.py \
  --data_path /path/to/desi_wd_47k.h5 \
  --epochs 25 \
  --freeze_epoch 12 \
  --ema_start 8
```

### 3. Submit to Oscar GPU Cluster
```bash
mkdir -p logs
sbatch slurm/run_oscar.sh
```

## Evaluation Protocol
Models are evaluated via distance-weighted cosine **$k$-NN ($k=15$)** on frozen L2-normalized embeddings across 5 random seeds, tracking overall **Macro-F1** alongside per-class F1 on minority bottlenecks (`DAH` and `DQ`).

