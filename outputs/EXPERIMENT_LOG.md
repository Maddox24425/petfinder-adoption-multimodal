# Experiment & Iteration Log

All experiments ran on the identical `RescuerID`-grouped stratified split (`10,523` Train / `2,235` Validation / `2,235` Held-Out Test; zero rescuer overlap). Validation was used for all design decisions; Held-Out Test remained untouched until the final ablation evaluation.

## Summary of Iterative Discoveries

| Round | Experiment | Val QWK / Signal | Key Finding & Next Decision |
| :--- | :--- | :---: | :--- |
| 0 | LightGBM Tabular Reference (`Nelder-Mead` raw init) | `0.3745` Val / `0.3146` Test | Raw `[0.5..3.5]` init collapsed class 3 band on narrow regression outputs. |
| 0b | LightGBM Tabular Reference (prior-quantile init) | **`0.4046` Val / `0.3583` Test** | Prior-quantile threshold initialization jumped Test QWK by **+0.0437** and Macro-F1 by **+0.0703**. |
| 1 | Loss Shootout (`Softmax CE` vs. `CORAL BCE` vs. `CORAL+MSE`) | Softmax `0.4202` vs. **CORAL `0.4268`** | Monotonic `CoralOrdinalHead` beat Softmax and beat LightGBM (`0.4046`) on Stage 1 alone. All 3 runs overfit sharply after Epoch 2 due to 15k×64 scratch word embeddings. Also caught a cuDNN empty-mask crash on punctuation-only descriptions → fixed cleanly via `EnsureNonEmptyTokens`. |
| 2A | Heavy L2 (`2e-4`) + AdamW (`2e-3`) + 0.45 Dropout everywhere | `0.4065` Val | Cured overfitting (`val_loss` fell smoothly) but double weight penalties underfit Tabular & Vision (`-0.0203` vs. Round 1). Removed redundant dense L2. |
| 2B | Unimodal Branch Diagnostics (Tabular & Text) | Tab `0.3912`, Text `0.1783 → 0.1835` | Adding `TextVectorization(ngrams=2, output_mode="tf_idf")` alongside BiLSTM+Attention stabilized text convergence from Epoch 3 → Epoch 8. |
| 2C | Multimodal V3 (`EfficientNetV2B0`, Stage 1 → Stage 2 unfreeze 32 non-BN layers) | `0.4251` → **`0.4298`** | Stage 2 selective unfreezing (`lr=3e-5`, backbone BN kept frozen) improved validation QWK cleanly. |
| 3 | Pretrained GloVe 6B 100d in `keras.layers.Embedding` (80.3% vocab hit) | Text-only `0.1835` → **`0.2317`** | Freezing pretrained GloVe 100d weights (baked into `.keras`) eliminated Epoch-3 text memorization and boosted Text-only QWK by **+0.0534** (`+0.0482` over TF-IDF scratch). |
| 3B | Thresholding Diagnostic (`Nelder-Mead` vs. `Powell`) | `+0.0056` QWK for Powell | Step-function QWK plateaus trap Nelder-Mead; Powell's 1D line searches consistently found sharper thresholds. Upgraded `OptimizedRounder` to search both. |
| 4 | Vision Backbone Upgrade (`EfficientNetV2S` Stage 1 & Stage 2) | **`0.4434`** Val QWK (`0.4466` Pearson) | Stronger pretrained visual features improved Stage 1+2 Pearson from `0.4365` (`V2B0`) → `0.4466` (`V2S`). |
| 5 | `KerasTuner` Hyperband (`10` trials, `max_epochs=5, factor=3`) | Best single-pass `0.4361` Pearson in 5 ep | Replaced non-deepcopyable callback with native streaming `OrdinalPearson` Keras metric. Hyperband confirmed frozen backbone in Stage 1 (`unfreeze=0`, `lr=1.26e-3`, `dropout=0.45`, `mc_dropout=0.40`, `tab=128`, `vis=160`, `fus=128`) before Stage 2 unfreezing. |
| 6 | **Final 4-Way Ablation + Untouched Held-Out Test** | **Val `0.4468` / Test `0.4066`** | Multimodal beat LightGBM by **+0.0483 Test QWK** and every unimodal baseline; MC Dropout 85% confident predictions hit **`0.4165` Test QWK** vs. **`0.0109`** on the flagged 15%. |
