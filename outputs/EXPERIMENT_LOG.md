# Experiment & Iteration Log

All v1 and v2 experiments evaluate on the **exact same untouched Held-Out Test set (`2,235` profiles, `851` unseen rescuers; zero rescuer overlap with training/validation)**. Every design, hyperparameter, threshold, and blend-weight decision was made strictly on Validation / Dev OOF without Test peeking.

---

## Phase 1 — v1 Baseline Iteration (Colab L4, Single 224×224 Photo, GloVe 100d)

| Round | Experiment | Val QWK / Signal | Key Finding & Next Decision |
| :--- | :--- | :---: | :--- |
| 0 | LightGBM Tabular Reference (`Nelder-Mead` raw init) | `0.3745` Val / `0.3146` Test | Raw `[0.5..3.5]` init collapsed class 3 band on narrow regression outputs. |
| 0b | LightGBM Tabular Reference (prior-quantile init) | **`0.4046` Val / `0.3583` Test** | Prior-quantile threshold initialization jumped Test QWK by **+0.0437** and Macro-F1 by **+0.0703**. |
| 1 | Loss Shootout (`Softmax CE` vs. `CORAL BCE` vs. `CORAL+MSE`) | Softmax `0.4202` vs. **CORAL `0.4268`** | Monotonic `CoralOrdinalHead` beat Softmax and LightGBM on Stage 1 alone; caught empty-mask cuDNN crash on punctuation-only descriptions → fixed via `EnsureNonEmptyTokens`. |
| 2A–2C | Regularization + Bigram TF-IDF + `EfficientNetV2B0` Stage 2 | `0.4298` Val | Double L2+AdamW underfit; removing redundant dense L2 and unfreezing top 32 non-BN layers improved Val QWK cleanly. |
| 3–4 | Pretrained `GloVe 100d` + `Powell` Rounder + `EfficientNetV2S` | `0.4434` Val (`0.4466` r) | Freezing pretrained GloVe 100d weights cured Epoch-3 text memorization (`+0.0534` Text QWK); Powell line searches beat Nelder-Mead (`+0.0056`). |
| 5–6 | v1 Hyperband (10 trials) & Final 4-Way Ablation | **Val `0.4468` / Test `0.4066`** | Beat v1 LightGBM (`0.3583`) by `+0.0483` Test QWK; `CORAL Cumulative Mean AUC = 0.686`. |

---

## Phase 2 — v2 Diagnostic Review & Architecture Overhaul (Colab A100)

### Key Issues Identified & Resolved in v2
1. **1D-CORAL Uncertainty Artifact:** v1's fixed-scale `CoralOrdinalHead` forced `Corr(entropy, |E[y]-2.08|) = -0.9366` (93.1% of flagged pets were predicted Tier 2; Flagged MAE `0.8958` was actually *lower* than Confident MAE `0.9266`, and `epistemic_mi` correlated `-0.0256` with error). Fixed via **heteroscedastic `CoralOrdinalHead`** (learned positive sharpness $\tau(x) > 0$) + **multi-layer `MCDropout`** across all branches + **`CoralHybridLoss`** (Tier-0-weighted BCE + Huber + Lin's Concordance/Soft-QWK).
2. **Data Underutilization:** v1 discarded 74.9% of photos (`14,652 / 58,311`), squashed 89.2% non-square images, and dropped `Name` / `Color3` / `VideoAmt`. Upgraded to **up to 3 aspect-preserved `288×288` letterboxed photos/pet (`35,288` total)** pooled via batched CNN + mask-aware `AdditiveAttention`, 7 offline PIL/NumPy image quality stats, `GloVe 6B 300d` (`80.2%` vocab hit), `SublinearUnitNorm` TF-IDF, and 22 structured + `Name` engineered features.
3. **Evaluation & Explainability Integrity:** Eliminated unseeded plot-vs-JSON MC drift (single-source-of-truth `test_predictions.npz` with exact `0.0000` parity), replaced flickering middle-tier Grad-CAM with **deterministic directional ordinal Grad-CAM** (`+/- E[y]`, `MCDropout` off, letterbox padding cropped out), added **`DeterministicEvalCallback`** for noise-free validation/checkpointing in `model.fit()` and Hyperband, and ensured 100% fair Tabular-only vs LightGBM feature parity.

### v2 A100 Experiment Rounds (`notebooks/colab_train_v2.ipynb`)

| Round | Experiment (Fold 4 unless noted) | Key Metrics | Finding & Engineering Decision |
| :--- | :--- | :---: | :--- |
| 7 | **v2 LightGBM Baselines (5-Fold Dev CV)** | Fair Tabular `0.3711` Test (`0.3483` 1-Fold) / Rich `0.3909` Test (`r=0.4048`) | Established both a 100% fair pure-tabular benchmark and a serving-safe Rich LightGBM bundle (`lgbm_blend.pkl`, `20.26 MB`) for cross-paradigm ensembling. |
| 8 | **Loss & Uncertainty Shootout (`outputs/loss_comparison.json`)** | **`coral_het_hybrid`:** Val QWK `0.4131`, F1 **`0.3107`**, AUC **`0.7131`**, ConfQWK **`0.4394` (`+0.0263`)**, ConfMAE `0.8771` vs FlagMAE `0.9948` (`-0.1177`) | `coral_het_hybrid` was the **only** candidate with positive error correlation across all 3 uncertainty metrics (`+0.1361 / +0.1006 / +0.0392`). Standard 1D CORAL+BCE (`0.4154`) had negative `epistemic_mi` correlation (`-0.0159`) and *degraded* ConfQWK (`0.4154 → 0.3859`). `softmax_emd` trailed at `0.4016` QWK. |
| 9 | **Backbone Shootout (`outputs/backbone_comparison.json`)** | **`EfficientNetV2S`:** `925s`, `162 MB`, Val r `0.4184–0.4257`, MAE **`0.8854`** vs `ConvNeXtSmall`: `2225s`, `412 MB`, Val r `0.4195`, MAE `0.9101` | Statistically tied on ranking (`±0.001` Pearson); locked **`EfficientNetV2S`** on clear Pareto grounds (2.4× faster, 2.5× smaller, sharper selective MAE gap, zero Keras 3 depthwise-conv eager retracing). |
| 10 | **21-Trial `KerasTuner` Hyperband (`outputs/hyperband_summary.json`)** | Best deterministic Val Pearson **`0.4284`** (`max_epochs=6, factor=2`, 3 brackets) | Found optimal regularized widths (`tab=128`, `vis=160`, `fus=256`, `dropout=0.35`, `mc_dropout=0.35`, `lr=0.000606`, `unfreeze=0` in Stage 1) with `DeterministicEvalCallback`. |
| 11 | **Fair 3-Way Unimodal Ablations (Fold 4 → Untouched Test)** | Tabular **`0.3515`**, Vision **`0.3322`** (`+0.0951` vs v1!), Text **`0.1525`** (2× v1!) | Every single branch improved dramatically; pure-tabular Keras Sequential beat single-fold Fair LightGBM (`0.3483`) on identical features. |
| 12 | **5-Fold `StratifiedGroupKFold` Dev CV (`outputs/cv5_summary.json`)** | Mean Fold Test QWK `0.3988 ± 0.0073`; Best Fold 1: Val `0.4652` / **Test `0.4075`** (`F1=0.3086`, `AUC=0.7016`, `ConfMAE 0.9075 vs FlagMAE 0.9700`, `ConfQWK 0.4287`) | Stage 2 selective fine-tuning (`unfreeze=40`, `lr=3e-5`, backbone BN frozen) improved **all 5 folds**; Best Fold 1 selected strictly by Val Pearson (`0.4775`) and exported to `multimodal_best.keras` (`155.53 MB`). |
| 13 | **5-Fold Ensembles & LightGBM Hybrid Stack** | **Served Single + LGB Blend ($\alpha=0.59$):** Test **`0.4144` QWK**, **`0.8877` MAE**, **`0.3691` Acc**; **5-Fold MM Ensemble:** Test **`0.4140` QWK** (`AUC=0.7030`); **5-Fold + LGB Stack ($\alpha=0.61$):** OOF `0.4307` / **Test `0.4171` QWK** | Clean variance reduction across 5 folds (`0.3988 → 0.4140`) and genuine complementary cross-paradigm lift combining multimodal neural representations with gradient boosted trees (`0.4140 → 0.4171` Test QWK). |
