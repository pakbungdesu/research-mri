# Comparing RadImageNet ResNet-50 with BioMedCLIP

The default training backbone is a ResNet-50 pretrained on RadImageNet, a
medical-imaging dataset that includes CT, MRI, and ultrasound images. The
official PyTorch weights are distributed separately from this repository:

## Version 1.0: 12/12/2026

| File | Key Improvements Applied |
|---|---|
| **`model.py`** | 1. **Frozen BatchNorm Protection:** Overrode `.train()` in `OrdinalResNet18` and `OrdinalRadImageNetResNet50` so frozen early `BatchNorm2d` layers stay in `.eval()` mode and do not corrupt running statistics on small batches.<br>2. **Threshold-Level `pos_weight` in `CoralOrdinalLoss`:** Added `pos_weights` support directly into `F.binary_cross_entropy_with_logits` to prevent the first threshold ($y > 0$) from collapsing.<br>3. **Reduced Bottleneck Dropout:** Lowered `OrdinalBiomedCLIP` head dropout from `0.5` to `0.25` (and ResNet dropout to `0.3`) so the 1D CORAL projection retains sufficient signal variance. |
| **`dataset.py`** | 1. **Pre-Normalization Foreground Augmentation:** Moved `ForegroundGaussianNoise` before `norm_step` (while background pixels are strictly near `0.0` in `[0, 1]`), preventing background noise injection.<br>2. **Replaced `ColorJitter` with `RandomGamma`:** Removed linear brightness/contrast jitter (which gets canceled or clipped by `ZScoreNormalize`) and added non-linear `RandomGamma` on brain foreground.<br>3. **Composite Hemisphere Stratification:** Stratified splits on `strat_key = f"{min_stage}_{max_stage}"` (with automatic fallback for rare combinations) so Left and Right hemispheres have balanced class distributions in train, validation, and test sets. |
| **`train.py`** | 1. **Threshold `pos_weights` + Milder Sample Weights:** Added `compute_threshold_pos_weights()` alongside smoothed `class_weights`.<br>2. **Linear Warmup + Cosine Annealing + Gradient Clipping:** Added a 3-epoch linear warmup before `CosineAnnealingLR` and `clip_grad_norm_(max_norm=2.0)` to stabilize early ViT/ResNet fine-tuning.<br>3. **Out-of-Fold (OOF) Threshold Optimization:** Added `optimize_ordinal_thresholds()` using Nelder-Mead optimization to automatically tune the 3 continuous score cutoffs $[t_0, t_1, t_2]$ on validation folds and apply them during `evaluate_test_ensemble()`. |

[Report Version 1.0](https://github.com/pakbungdesu/research-mri/tree/main/report/1.0)
