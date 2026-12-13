# Multimodal Pet Adoption Speed Prediction System

End-to-end multimodal deep learning system predicting shelter pet adoption speed (`AdoptionSpeed` ordinal tiers `0`–`4`) on the Kaggle **PetFinder.my Adoption Prediction** dataset (`14,993` profiles), combining structured tabular attributes, profile photos, and free-text rescue descriptions with calibrated **Monte Carlo Dropout** uncertainty estimation and **Grad-CAM** visual explanations.

---

## Highlights & Final Results

Evaluated on a strictly leakage-free **70% Train / 15% Validation / 15% Held-Out Test** split grouped by `RescuerID` (`3,891` / `853` / `851` disjoint rescuers—zero shelter overlap across splits, since Kaggle's `test.csv` is unlabeled):

| Model | Val QWK | Held-Out Test QWK | Test Macro-F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| LightGBM (Tabular Reference) | `0.4046` | `0.3583` | `0.2902` | `0.3472` |
| Tabular-only (Keras Sequential API) | `0.4016` | `0.3523` | `0.2805` | `0.3369` |
| Vision-only (`EfficientNetV2S`, Stage 1 + 2) | `0.3582` | `0.3119` | `0.2639` | `0.3060` |
| Text-only (`GloVe 100d + BiLSTM + Attention + TF-IDF`) | `0.2128` | `0.1542` | `0.1974` | `0.2309` |
| **Full Multimodal (`CORAL + Stage 2`, Hyperband-Tuned)** | **`0.4468`** | **`0.4066`** | **`0.2908`** | **`0.3494`** |

- **Multimodal lift:** **+0.0483 Held-Out Test QWK** over the LightGBM tabular benchmark (`+13.5%` relative improvement) and **+0.0543** over the Keras Tabular-only baseline.
- **Calibrated MC Dropout Selective Prediction (40 passes on untouched Held-Out Test):**
  - Full Test Set (`100%` coverage): **`0.4066` QWK** (CORAL Cumulative Mean ROC AUC **`0.686`**, OvR Macro AUC **`0.627`**)
  - Confident Predictions (`85%` coverage, entropy $\le 1.5977$): **`0.4165` QWK**
  - Flagged High-Uncertainty Predictions (`15%` routed for manual shelter review): **`0.0109` QWK**

<p align="center">
  <img src="outputs/plots/ablation_and_progression.png" width="96%" alt="Ablation Study Benchmark & Iterative Validation QWK Progression" />
</p>

---

## Evaluation & Visual Diagnostics

All plots below are generated directly from the saved production artifact (`multimodal_best.keras`) and untouched **Held-Out Test (`N = 2,235`, 851 unseen rescuers)** via `python -m src.training.generate_eval_charts`:

### Classification & Ordinal Ranking Performance
<p align="center">
  <img src="outputs/plots/confusion_matrix_detailed.png" width="96%" alt="Held-Out Test Confusion Matrix and Per-Class Precision Recall F1" />
</p>
<p align="center">
  <img src="outputs/plots/roc_curves.png" width="96%" alt="One-vs-Rest and CORAL Cumulative Ordinal ROC Curves" />
</p>

### MC Dropout Uncertainty Quantification & Calibration
<p align="center">
  <img src="outputs/plots/mc_uncertainty_diagnostics.png" width="96%" alt="MC Dropout Uncertainty, Risk-Coverage, Ordinal Alignment, and Calibration Dashboard" />
</p>

### Training Dynamics & KerasTuner Hyperband Search
<p align="center">
  <img src="outputs/plots/training_curves.png" width="96%" alt="Two-Stage Fine-Tuning and Cross-Modality Learning Curves" />
</p>
<p align="center">
  <img src="outputs/plots/hyperband_trials.png" width="96%" alt="KerasTuner Hyperband Trials Ranked and Unfreezing Depth Analysis" />
</p>

### Held-Out Test Grad-CAM Visual Explanations
<p align="center">
  <img src="outputs/plots/gradcam_gallery.png" width="94%" alt="Grad-CAM Visual Explanations Across Fast, Slow, Cat, and High-Uncertainty Held-Out Test Profiles" />
</p>

---

## System Architecture

```text
Raw Pet Profile (Tabular + Optional Photo + Shelter Description)
   │
   ├─► Branch 1 (Tabular — In-Graph Keras Preprocessing)
   │     Normalization + Discretization(Age) + IntegerLookup/CategoryEncoding
   │     + StringLookup(Breed/State) + Hashing(Breed1_Breed2_Color1)
   │     + EngineeredPetFeatures (log1p Age/Fee/Photos/DescLen, is_free, life-stage)
   │     ─► Dense + BatchNorm + ReLU + Dropout
   │
   ├─► Branch 2 (Vision — Transfer Learning + Grad-CAM)
   │     EfficientNetV2S (Stage 1 frozen ─► Stage 2 top non-BN layers unfrozen at 3e-5)
   │     ─► GlobalAveragePooling2D ─► Dense + BatchNorm + Dropout
   │     ─► Multiply(has_image)   [cleanly masks CNN activations when no photo exists]
   │
   └─► Branch 3 (Text — Sequence + Lexical Fusion)
         TextVectorization ─► EnsureNonEmptyTokens ─► Pretrained GloVe 100d Embedding (mask_zero=True)
         ─► Bidirectional LSTM (cuDNN, recurrent_dropout=0.0) ─► Mask-Aware AdditiveAttention
         + Parallel TextVectorization (bigrams, TF-IDF) ─► Dense + BatchNorm + Dropout
   │
   ▼ Wide-and-Deep Fusion Head
   Concatenate([tab_emb, eng_norm, vision_emb, text_emb, has_image])
   ─► Dense + BatchNorm + ReLU ─► Custom MCDropout (active at training=False)
   ─► Monotonic CoralOrdinalHead  [P(y>=1)..P(y>=4) with strictly ordered biases]
   ─► OptimizedRounder (Powell + Nelder-Mead) + 40-Pass MC Dropout Uncertainty
```

---

## Key Engineering & MLOps Decisions

1. **100% Offline Train-Serving Parity:** Deliberately excluded Kaggle's precomputed GCP Vision (`train_metadata/`) and GCP NLP (`train_sentiment/`) JSONs so FastAPI + Docker requires zero external paid cloud APIs at inference time.
2. **Zero-Extraction Local MySQL ETL:** `src/etl/load_mysql.py` reads raw CSVs and lookup tables directly from `data/petfinder-adoption-prediction.zip` via Python `zipfile` into MySQL 8.0 (`docker-compose.yml`), runs parameterized `PyMySQL` SQL joins (`src/etl/export_parquet.py`), and exports a single ~4 MB Parquet snapshot plus `212 MB` of resized sharded `.tfrecord` files (`0` corrupted images, zero extracted image clutter on disk).
3. **Leakage-Free Splitting & Serving-Safe Hashing:** Grouped splits by `RescuerID` using 20-fold `StratifiedGroupKFold` (`70/15/15`). Rather than hashing raw `RescuerID` (which is unseen in validation and unavailable for new web uploads), Keras `Hashing` is applied to the generalizable `Breed1_Breed2_Color1` composite cross.
4. **All Three Keras APIs (Consistent Keras 3.15 / TF 2.21 Parity):**
   - **Sequential API:** Tabular-only baseline classifier (`src/models/baselines.py`).
   - **Functional API:** Multi-input 3-branch Wide-and-Deep multimodal network (`src/models/multimodal.py`).
   - **Subclassing API:** `@register_keras_serializable` `MCDropout`, mask-aware `AdditiveAttention`, monotonic `CoralOrdinalHead`, `EngineeredPetFeatures`, `EnsureNonEmptyTokens`, and streaming `OrdinalPearson` metric (`src/models/layers.py`).
5. **Fast CPU Serving for 40-Pass MC Dropout:** Calling `model(x, training=False)` keeps `BatchNormalization` frozen on single-sample API requests while `MCDropout` remains stochastic. `PetAdoptionPredictor` slices the loaded `.keras` graph at `fused_embedding`, runs the heavy `EfficientNetV2S` + `BiLSTM` encoders **once**, and tiles the embedding across 40 vectorized fusion-head passes in a single batch matmul.
6. **Iterative Tuning Documented Transparently:** See [outputs/EXPERIMENT_LOG.md](outputs/EXPERIMENT_LOG.md) and the full executed Colab L4 notebook ([notebooks/colab_train.ipynb](notebooks/colab_train.ipynb)) for every experiment round (including what underfit and how we fixed it).

---

## Repository Structure

```text
├── configs/config.yaml              # Central hyperparameters & feature definitions
├── frontend/                        # Decoupled Web UI (Vanilla HTML/CSS/ES6 JS + Nginx)
│   ├── index.html                   # 3-tab Studio (Predictor + Insights + History)
│   ├── css/styles.css               # Responsive editorial shelter-analytics styling
│   ├── js/{api.js,app.js}           # Versioned API client + interactive Grad-CAM/CI UI
│   ├── nginx.conf                   # Reverse proxy (/api/, /health, /docs -> ml-service)
│   └── Dockerfile                   # Lightweight nginx:1.27-alpine container
├── scripts/
│   └── fetch_artifacts.py           # Optional GitHub Releases / HF Hub model downloader
├── sql/schema.sql                   # Relational MySQL DDL (pets + breed/color/state lookups)
├── src/
│   ├── config.py                    # YAML & .env configuration helpers
│   ├── etl/                         # Zero-extraction zipfile -> MySQL -> Parquet + EDA + Drive sync
│   ├── data/                        # RescuerID 3-way splits, TFRecord writer, tf.data loader
│   ├── models/                      # Custom Keras layers, in-graph preprocessing, baselines, multimodal
│   ├── training/                    # QWK/CORAL/MC metrics, LightGBM ref, trainer, Hyperband, plots
│   ├── inference/                   # Vectorized MC Dropout predictor + pure-NumPy Grad-CAM
│   └── api/                         # Production FastAPI ML microservice (/api/v1/* + MySQL/SQLite history)
├── notebooks/colab_train.ipynb      # Executed 29-cell Colab L4 training, Hyperband & ablation notebook
├── outputs/                         # Experiment log, ablation table, JSON metrics, 12 plots
├── tests/                           # Pipeline smoke + FastAPI microservice test suite (10 tests)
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

### 2. Data Pipeline — Local MySQL ETL, Splits & Sharded TFRecords
```bash
docker compose up -d mysql
python -m src.etl.load_mysql
python -m src.etl.export_parquet
python -m src.data.splits
python -m src.data.tfrecords
python -m src.training.lightgbm_baseline
```

### 3. Verify End-to-End Pipeline & Microservice Locally
```bash
pytest -v tests/
```

### 4. Launch Multi-Service Docker Stack (Recommended)
With `artifacts/multimodal_best.keras`, `artifacts/calibration.json`, and `artifacts/lookups.json` in `./artifacts/` (or remote URLs set in `.env` via `MODEL_DOWNLOAD_URL` for GitHub Releases / Hugging Face Hub):
```bash
docker compose up -d --build
```
- **Decoupled Web UI (Nginx):** `http://localhost:3000` (Live Predictor + 4 real Held-Out Test sample pets + interactive Grad-CAM opacity slider + Model Evaluation Insights + MySQL/SQLite Prediction History)
- **FastAPI ML Microservice:** `http://localhost:8000` (Interactive OpenAPI docs at `http://localhost:8000/docs` or `http://localhost:3000/docs`)

Or run locally without Docker:
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
