# Multimodal Pet Adoption Speed Prediction System (v2)

End-to-end multimodal deep learning & ensemble system predicting shelter pet adoption speed (`AdoptionSpeed` ordinal tiers `0`–`4`) on the Kaggle **PetFinder.my Adoption Prediction** dataset (`14,993` profiles, `35,288` multi-photo images), combining structured tabular attributes, up to 3 aspect-preserved profile photos, and free-text rescue descriptions with **heteroscedastic monotonic CORAL**, calibrated **Multi-Layer Monte Carlo Dropout** uncertainty estimation, **deterministic directional ordinal Grad-CAM**, and a decoupled Docker microservice stack.

---

## Highlights & Final Results (v2)

Evaluated on a strictly leakage-free **`RescuerID`-grouped** split (`5-fold StratifiedGroupKFold` over the `12,758`-profile Dev pool + the **exact same untouched 15% Held-Out Test set** of `2,235` profiles / `851` unseen rescuers as v1 — zero shelter overlap across folds or splits):

| Model | Val / OOF QWK | **Held-Out Test QWK** | Test Macro-F1 | Test Accuracy | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM Fair Tabular (Single Fold) | `0.3895` | `0.3483` | `0.2921` | `0.3387` | `1.0501` |
| LightGBM Fair Tabular (5-Fold CV) | `0.3755` | `0.3711` | `0.2894` | `0.3602` | `0.9588` |
| LightGBM Rich Serving-Safe (5-Fold CV) | `0.3875` | `0.3909` | `0.3001` | `0.3324` | `0.9512` |
| Tabular-only (Keras Sequential API) | `0.3814` | `0.3515` | `0.3014` | `0.3418` | `0.9875` |
| Vision-only (Multi-Photo `EfficientNetV2S` + Attn) | `0.3440` | `0.3322` | `0.2716` | `0.3092` | `0.9973` |
| Text-only (`GloVe 300d + BiLSTM + NormTFIDF`) | `0.2139` | `0.1525` | `0.1761` | `0.2394` | `1.2040` |
| **Full Multimodal v2 (Best Fold 1, Standalone `.keras`)** | **`0.4652`** | **`0.4075`** | **`0.3086`** | `0.3588` | `0.9159` |
| **Full Multimodal + LightGBM Blend (Served, $\alpha=0.59$)** | **`0.4824`** | **`0.4144`** | `0.3013` | **`0.3691`** | **`0.8877`** |
| **5-Fold Multimodal Keras Ensemble** | `0.4187` | **`0.4140`** | `0.3034` | `0.3602` | `0.9092` |
| **5-Fold Multimodal + LightGBM Stack ($\alpha=0.61$)** | **`0.4307`** | **`0.4171`** | `0.3029` | `0.3566` | **`0.8908`** |

- **Multimodal & Ensemble Lift:** **+0.0460 Held-Out Test QWK** over 5-fold Fair Tabular LightGBM (`0.3711 → 0.4171`), **+0.0262** over 5-fold Rich Serving-Safe LightGBM (`0.3909 → 0.4171`), and **+0.0105** over v1 (`0.4066 → 0.4171`). Across all 5 Dev folds, individual multimodal models stayed tightly clustered at **`0.3988 ± 0.0073` Test QWK** (`CORAL Cumulative Mean AUC = 0.7030` for the 5-fold ensemble vs `0.686` in v1).
- **Major Unimodal Breakthroughs over v1:**
  - **Vision-only:** Multi-photo (up to 3 photos/pet, `35,288` total) `288×288` letterbox resize + mask-aware `AdditiveAttention` + 7 offline PIL/NumPy image quality stats lifted Vision-only Test QWK by **+0.0951** (`0.2371 → 0.3322`).
  - **Text-only:** `GloVe 6B 300d` (`80.2%` vocab hit rate) + `SpatialDropout1D` + BiLSTM + `AdditiveAttention` + `SublinearUnitNorm` TF-IDF bigrams + 6 lexical stats doubled Text-only Test QWK (`0.0757 → 0.1525`).
  - **Tabular-only:** Fair pure-tabular Keras Sequential (`0.3515` Test QWK) outperformed single-fold Fair Tabular LightGBM (`0.3483`) on identical features.
- **Honest, Calibrated Multi-Layer MC Dropout Uncertainty (40 seeded passes on untouched Held-Out Test):**
  - Heteroscedastic `CoralOrdinalHead` (learned positive sharpness $\tau(x) > 0$) + multi-branch `MCDropout` produced positive error correlation across **all three** uncertainty metrics on Validation (`entropy +0.1175`, `score_std +0.0926`, `epistemic_mi +0.0397`) and genuine selective prediction gains on unseen Held-Out Test:
  - Full Test (`100%`): **`0.4075` QWK**, **`0.9159` Tier MAE** (`0.8904` continuous score MAE), **`0.7016` CORAL Cumulative AUC**
  - Confident Predictions (`86.6%` kept, `entropy <= 1.5245`): **`0.4287` QWK**, **`0.9075` Tier MAE**
  - Flagged High-Uncertainty (`13.4%` routed for manual shelter review): **`0.0304` QWK**, **`0.9700` Tier MAE** (**`-0.0625` real MAE reduction**; continuous score MAE drops monotonically from `0.8904` at 100% coverage to `0.8712` at 50% coverage)

<p align="center">
  <img src="outputs/plots/ablation_and_progression.png" width="96%" alt="Ablation Study Benchmark and v1 to v2 Held-Out Test Progression" />
</p>

---

## Evaluation & Visual Diagnostics

All 7 unified charts are generated from a **single seeded source-of-truth run** (`outputs/test_predictions.npz` + `outputs/ablation_results.json` + `artifacts/multimodal_best.keras`) on the untouched **Held-Out Test (`N = 2,235`, 851 unseen rescuers)** via `python -m src.training.generate_eval_charts`:

### Classification & Ordinal Ranking Performance
<p align="center">
  <img src="outputs/plots/confusion_matrix_detailed.png" width="96%" alt="Held-Out Test Confusion Matrix and Per-Class Precision Recall F1" />
</p>
<p align="center">
  <img src="outputs/plots/roc_curves.png" width="96%" alt="One-vs-Rest and CORAL Cumulative Ordinal ROC Curves" />
</p>

### Multi-Layer MC Dropout Uncertainty & Calibration Diagnostics
<p align="center">
  <img src="outputs/plots/mc_uncertainty_diagnostics.png" width="96%" alt="MC Dropout Uncertainty, Dual QWK and MAE Risk-Coverage, Ordinal Alignment, and Reliability Dashboard" />
</p>

### Two-Stage Fine-Tuning & 21-Trial KerasTuner Hyperband Search
<p align="center">
  <img src="outputs/plots/training_curves.png" width="96%" alt="Two-Stage Fine-Tuning and Cross-Modality Learning Curves" />
</p>
<p align="center">
  <img src="outputs/plots/hyperband_trials.png" width="96%" alt="KerasTuner Hyperband 21 Trials Ranked and Effective LR Analysis" />
</p>

### Deterministic Directional Ordinal Grad-CAM Gallery
<p align="center">
  <img src="outputs/plots/gradcam_gallery.png" width="94%" alt="Deterministic Directional Ordinal Grad-CAM Visual Explanations Across Fast, Slow, Cat, and Flagged High-Uncertainty Test Profiles" />
</p>

---

## System Architecture

```text
Raw Pet Profile (Structured Tabular + Name + 0–3 Photos + Shelter Description)
   │
   ├─► Branch 1 (Tabular — Pure In-Graph Keras Preprocessing)
   │     Normalization + Discretization(Age) + IntegerLookup/CategoryEncoding
   │     + StringLookup(Breed/State) + Hashing(Breed1_Breed2_Color1)
   │     + EngineeredTabularFeatures (22 serving-safe domain & Name cues)
   │
   ├─► Branch 2 (Vision — Multi-Photo Transfer Learning + Ordinal Grad-CAM)
   │     Up to 3 aspect-preserved 288×288 letterboxed photos ─► FlattenPhotos
   │     ─► Single batched EfficientNetV2S (Stage 1 frozen ─► Stage 2 top 40 non-BN layers at 3e-5)
   │     ─► primary_conv_features (Grad-CAM hook) ─► GAP ─► UnflattenPhotoVectors
   │     ─► Dropout(0.35) ─► Mask-Aware AdditiveAttention(64) + 7 offline PIL/NumPy image quality stats
   │     ─► Gated cleanly by has_image mask
   │
   └─► Branch 3 (Text — Sequence + Normalized Bigram TF-IDF + Lexical Stats)
         TextVectorization ─► EnsureNonEmptyTokens ─► Pretrained GloVe 6B 300d (80.2% vocab hit)
         ─► SpatialDropout1D ─► Bidirectional LSTM (cuDNN, recurrent_dropout=0.0) ─► AdditiveAttention
         + Parallel Bigram TF-IDF ─► SublinearUnitNorm (log1p + L2) + EngineeredTextStats (6 lexical cues)
   │
   ▼ Stochastic Multi-Branch MLP & Wide-and-Deep Fusion Head (nested stochastic_mlp_head)
   Multi-layer MCDropout across Tabular (128), Vision (160), Text, and Fusion (256)
   ─► Heteroscedastic Monotonic CoralOrdinalHead [strictly ordered b_1 > b_2 > b_3 > b_4 × learned tau(x) > 0]
   ─► CoralHybridLoss (Tier-0-weighted BCE + Huber expected score + Lin's Concordance / Soft-QWK)
   ─► 40-Pass Vectorized MC Dropout + Optional LightGBM Rich Blend (alpha=0.59) + OptimizedRounder
```

---

## Key Engineering & MLOps Decisions

1. **100% Offline Train-Serving Parity:** Deliberately excluded Kaggle's precomputed GCP Vision (`train_metadata/`) and GCP NLP (`train_sentiment/`) JSONs so FastAPI + Docker requires zero external cloud APIs at inference time.
2. **Zero-Extraction Local MySQL ETL & Multi-Photo TFRecords:** `src/etl/load_mysql.py` ingests CSVs and lookups directly from `data/petfinder-adoption-prediction.zip` via Python `zipfile` into MySQL 8.0, exports a clean `petfinder_splits.parquet` with 5 `RescuerID`-disjoint Dev folds + 7 offline image stats, and packs `35,288` letterboxed `288×288` photos into 12 sharded `.tfrecord` files (`561.62 MB`, `0` corrupted images).
3. **All Three Keras 3 APIs (Consistent TF `2.21.0` / Keras `3.15.1` Parity):**
   - **Sequential API:** Pure-tabular baseline (`src/models/baselines.py`).
   - **Functional API:** 3-branch Wide-and-Deep multimodal network with batched multi-photo CNN encoding (`src/models/multimodal.py`).
   - **Subclassing API:** `@register_keras_serializable` `MCDropout` (with deterministic toggle for `DeterministicEvalCallback` & Grad-CAM), `SublinearUnitNorm`, `FlattenPhotos`, `UnflattenPhotoVectors`, `SafePhotoMask`, `EngineeredTabularFeatures`, `EngineeredTextStats`, `AdditiveAttention`, heteroscedastic `CoralOrdinalHead`, `CoralHybridLoss`, `SoftmaxOrdinalLoss`, and streaming `OrdinalPearson` (`src/models/layers.py`).
4. **Controlled Empirical Shootouts Before Final Training (Colab A100):**
   - **Loss & Uncertainty Shootout (`outputs/loss_comparison.json`):** `coral_het_hybrid` beat `coral_bce_std` and `softmax_emd` on Macro-F1 (`0.3107`), CORAL AUC (`0.7131`), and was the **only** candidate with all-3 positive uncertainty-error correlations and positive selective QWK + MAE gains.
   - **Backbone Pareto Shootout (`outputs/backbone_comparison.json`):** `EfficientNetV2S` and `ConvNeXtSmall` tied statistically on Val Pearson (`0.4184–0.4257` vs `0.4195`), so `EfficientNetV2S` won on **2.4× faster training**, **2.5× smaller artifact**, lower MAE, and zero Keras 3 depthwise-conv eager retracing during serving.
   - **21-Trial `KerasTuner` Hyperband (`outputs/hyperband_summary.json`):** With `DeterministicEvalCallback`, Hyperband reached `0.4284` deterministic Val Pearson across 3 brackets (`128 / 160 / 256` widths, `dropout=0.35`, `mc_dropout=0.35`, `lr=0.000606`).
5. **Fast CPU Serving & Deterministic Ordinal Grad-CAM:** `PetAdoptionPredictor` slices the loaded `.keras` graph via public layer outputs (`slice_encoder_and_head`), runs `EfficientNetV2S` + `BiLSTM` **once**, tiles embeddings across 40 vectorized `stochastic_mlp_head` passes, optionally blends with `lgbm_blend.pkl` (`alpha=0.59`), and computes deterministic directional Grad-CAM (`+/- E[y]`) with `MCDropout` toggled off and letterbox padding cropped out.
6. **Full Reproducibility Trail:** See [outputs/EXPERIMENT_LOG.md](outputs/EXPERIMENT_LOG.md) and the full executed Colab A100 notebook ([notebooks/colab_train_v2.ipynb](notebooks/colab_train_v2.ipynb)).

---

## Repository Structure

```text
├── configs/config.yaml              # Central v2 hyperparameters & feature definitions
├── frontend/                        # Decoupled Web UI (Vanilla HTML/CSS/ES6 JS + Nginx)
│   ├── index.html                   # 3-tab Studio (Multi-Photo Predictor + Insights + History)
│   ├── css/styles.css               # Responsive editorial shelter-analytics styling
│   ├── js/{api.js,app.js}           # Versioned API client + Grad-CAM/CI/uncertainty UI
│   ├── nginx.conf                   # Reverse proxy (/api/, /health, /docs -> ml-service)
│   └── Dockerfile                   # Lightweight nginx:1.27-alpine container
├── scripts/
│   └── fetch_artifacts.py           # Optional GitHub Releases / HF Hub model downloader
├── sql/schema.sql                   # Relational MySQL DDL (pets + breed/color/state lookups)
├── src/
│   ├── config.py                    # YAML & .env configuration helpers
│   ├── etl/                         # Zero-extraction zipfile -> MySQL -> Parquet + EDA + Drive sync
│   ├── data/                        # Letterbox image utils, 5-fold RescuerID splits, TFRecords, tf.data
│   ├── models/                      # Custom Keras 3 layers, in-graph preprocessing, baselines, multimodal
│   ├── training/                    # QWK/CORAL/MC metrics, LightGBM ref & blend, trainer, Hyperband, plots
│   ├── inference/                   # Vectorized MC Dropout + LightGBM blend + directional Grad-CAM
│   └── api/                         # Production FastAPI ML microservice (/api/v1/* + MySQL/SQLite history)
├── notebooks/
│   ├── colab_train_v2.ipynb         # Executed Colab A100 v2 notebook (shootouts, 21-trial Hyperband, 5-fold CV)
│   └── colab_train.ipynb            # Original v1 Colab L4 baseline notebook (archived for reference)
├── outputs/                         # Experiment log, ablation table, JSON/NPZ metrics, 7 unified plots
├── tests/                           # Pipeline smoke + live FastAPI microservice test suite (11 tests)
├── Dockerfile                       # Lean Python 3.12-slim ML serving container (requirements-serving.txt)
└── docker-compose.yml               # Multi-service stack: frontend (3000) + ml-service (8000) + mysql (3306)
```

---

## Quickstart

### 1. Environment Setup (Pinned TF 2.21 / Keras 3.15 Parity)
```bash
uv venv .venv --python 3.12
.venv\Scripts\activate            # or: source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

### 2. Data Pipeline — Local MySQL ETL, 5-Fold Splits, Multi-Photo TFRecords & LightGBM
```bash
docker compose up -d mysql
python -m src.etl.load_mysql
python -m src.etl.export_parquet
python -m src.data.splits
python -m src.data.tfrecords
python -m src.training.lightgbm_baseline
```

### 3. Verify End-to-End Pipeline & Live Microservice Locally
```bash
pytest -v tests/
```

### 4. Launch Multi-Service Docker Stack (Recommended)
With `artifacts/multimodal_best.keras`, `artifacts/calibration.json`, `artifacts/lookups.json`, and optional `artifacts/lgbm_blend.pkl` in `./artifacts/` (or remote URLs set in `.env` via `MODEL_DOWNLOAD_URL` / `LGBM_BLEND_DOWNLOAD_URL` for GitHub Releases):
```bash
docker compose up -d --build
```
- **Decoupled Web UI (Nginx):** `http://localhost:3000` (Multi-photo Live Predictor + 4 real Held-Out Test sample pets + interactive Grad-CAM opacity slider + Model Evaluation Insights + MySQL/SQLite Prediction History)
- **FastAPI ML Microservice:** `http://localhost:8000` (Interactive OpenAPI docs at `http://localhost:8000/docs` or `http://localhost:3000/docs`)

Or run locally without Docker:
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
