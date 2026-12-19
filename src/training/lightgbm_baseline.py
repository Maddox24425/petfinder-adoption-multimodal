import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import load_config, resolve_path
from src.data.image_utils import IMAGE_STAT_NAMES
from src.models.preprocessing import (
    compute_engineered_tabular_numpy,
    compute_engineered_text_numpy,
)
from src.training.metrics import OptimizedRounder, classification_metrics

ENG_TAB_NAMES = [
    "log_age",
    "log_fee",
    "is_free",
    "is_baby",
    "is_senior",
    "age_exact_year",
    "log_photo_amt",
    "has_video",
    "log_qty",
    "is_group",
    "log_fee_per_pet",
    "has_second_breed",
    "is_mixed_breed",
    "is_purebred",
    "num_colors",
    "care_score",
    "care_unknown",
    "name_missing",
    "log_name_bytes",
    "name_is_generic",
    "name_has_digit",
    "eng_has_image",
]

ENG_TXT_NAMES = [
    "log_desc_bytes",
    "log_desc_words",
    "desc_has_excl",
    "desc_has_digit",
    "desc_has_contact",
    "desc_has_urgent",
]


def prepare_tabular_frame(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Exact same serving-safe structured tabular + Name features given to Keras Tabular-only."""
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"]) + ["BreedColorCross"]
    feature_cols = cont_cols + cat_int_cols + cat_str_cols + ["has_image"]

    x = df[feature_cols].copy()
    eng_tab = compute_engineered_tabular_numpy(df)
    for j, name in enumerate(ENG_TAB_NAMES):
        x[name] = eng_tab[:, j]

    cat_cols = cat_int_cols + cat_str_cols
    for col in cat_cols:
        x[col] = x[col].astype("category")
    return x, cat_cols


def _fit_lgb_fold(x_tr, y_tr, x_va, y_va, cat_cols, seed):
    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1500,
        learning_rate=0.025,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.75,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_samples=30,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        x_tr,
        y_tr.astype(np.float32),
        eval_set=[(x_va, y_va.astype(np.float32))],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    return model


def _append_rich_features(
    x_base: pd.DataFrame,
    df: pd.DataFrame,
    tfidf: TfidfVectorizer,
    svd: TruncatedSVD,
) -> pd.DataFrame:
    x = x_base.copy()
    eng_txt = compute_engineered_text_numpy(df)
    for j, name in enumerate(ENG_TXT_NAMES):
        x[name] = eng_txt[:, j]
    for col in IMAGE_STAT_NAMES:
        x[col] = df[col].to_numpy(dtype=np.float32) if col in df.columns else 0.0

    tf_mat = tfidf.transform(df["Description"].fillna("").astype(str))
    svd_feats = svd.transform(tf_mat).astype(np.float32)
    for j in range(svd_feats.shape[1]):
        x[f"tfidf_svd_{j}"] = svd_feats[:, j]
    return x


def run_lightgbm_benchmark(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(splits_path)
    seed = int(cfg["project"]["seed"])
    n_folds = int(cfg["splits"].get("dev_folds", 5))
    default_val_fold = int(cfg["splits"].get("default_val_fold", 0))

    x_tab, cat_cols = prepare_tabular_frame(df, cfg)
    y_all = df["AdoptionSpeed"].to_numpy(dtype=np.int32)
    dev_mask = (df["dev_fold"] >= 0).to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    # 1. Fair LightGBM Tabular Reference (5-fold Dev CV + Fold 0 + Held-Out Test)
    oof_tab = np.zeros(len(df), dtype=np.float64)
    test_tab_folds = []
    fold0_tab_val = None
    fold0_tab_test = None
    fold_tab_pearsons = []

    for fold in range(n_folds):
        tr_m = dev_mask & (df["dev_fold"].to_numpy() != fold)
        va_m = (df["dev_fold"].to_numpy() == fold)
        model = _fit_lgb_fold(x_tab[tr_m], y_all[tr_m], x_tab[va_m], y_all[va_m], cat_cols, seed + fold)
        va_pred = model.predict(x_tab[va_m])
        te_pred = model.predict(x_tab[test_mask])
        oof_tab[va_m] = va_pred
        test_tab_folds.append(te_pred)
        fold_tab_pearsons.append(round(float(np.corrcoef(y_all[va_m], va_pred)[0, 1]), 4))
        if fold == default_val_fold:
            fold0_tab_val = (y_all[va_m], va_pred)
            fold0_tab_test = te_pred

    # Single-fold (Fold 0) metrics for apples-to-apples unimodal ablation
    r_f0 = OptimizedRounder().fit(fold0_tab_val[1], fold0_tab_val[0])
    f0_val_m = classification_metrics(fold0_tab_val[0], r_f0.predict(fold0_tab_val[1]))
    f0_test_m = classification_metrics(y_all[test_mask], r_f0.predict(fold0_tab_test))

    # 5-fold OOF & Test ensemble metrics
    r_oof = OptimizedRounder().fit(oof_tab[dev_mask], y_all[dev_mask])
    oof_tab_m = classification_metrics(y_all[dev_mask], r_oof.predict(oof_tab[dev_mask]))
    test_tab_ens = np.mean(test_tab_folds, axis=0)
    test_tab_ens_m = classification_metrics(y_all[test_mask], r_oof.predict(test_tab_ens))

    # 2. Rich Serving-Safe LightGBM (Tabular + Name + Text Lexical/SVD + Image Quality Stats)
    # Used for cross-paradigm ensemble blending with the Keras Multimodal NN.
    oof_rich = np.zeros(len(df), dtype=np.float64)
    test_rich_folds = []
    rich_models = []
    rich_pipelines = []
    fold_rich_pearsons = []

    for fold in range(n_folds):
        tr_m = dev_mask & (df["dev_fold"].to_numpy() != fold)
        va_m = (df["dev_fold"].to_numpy() == fold)

        tfidf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        tr_tf = tfidf.fit_transform(df.loc[tr_m, "Description"].fillna("").astype(str))
        svd = TruncatedSVD(n_components=32, random_state=seed)
        svd.fit(tr_tf)

        x_tr = _append_rich_features(x_tab[tr_m], df.loc[tr_m], tfidf, svd)
        x_va = _append_rich_features(x_tab[va_m], df.loc[va_m], tfidf, svd)
        x_te = _append_rich_features(x_tab[test_mask], df.loc[test_mask], tfidf, svd)

        model = _fit_lgb_fold(x_tr, y_all[tr_m], x_va, y_all[va_m], cat_cols, seed + 100 + fold)
        va_pred = model.predict(x_va)
        te_pred = model.predict(x_te)
        oof_rich[va_m] = va_pred
        test_rich_folds.append(te_pred)
        rich_models.append(model)
        rich_pipelines.append((tfidf, svd))
        fold_rich_pearsons.append(round(float(np.corrcoef(y_all[va_m], va_pred)[0, 1]), 4))

    r_rich = OptimizedRounder().fit(oof_rich[dev_mask], y_all[dev_mask])
    oof_rich_m = classification_metrics(y_all[dev_mask], r_rich.predict(oof_rich[dev_mask]))
    test_rich_ens = np.mean(test_rich_folds, axis=0)
    test_rich_ens_m = classification_metrics(y_all[test_mask], r_rich.predict(test_rich_ens))

    # Save compact Ch 7 blend bundle (5 lightweight LightGBM boosters + fold TF-IDF/SVD + OOF/test scores)
    bundle = {
        "cat_cols": cat_cols,
        "categories": {col: x_tab[col].cat.categories.tolist() for col in cat_cols},
        "models": rich_models,
        "pipelines": rich_pipelines,
        "thresholds": [float(t) for t in r_rich.thresholds],
    }
    with (artifacts_dir / "lgbm_blend.pkl").open("wb") as fh:
        pickle.dump(bundle, fh)

    np.savez_compressed(
        outputs_dir / "lgbm_oof_and_test.npz",
        dev_pet_ids=df.loc[dev_mask, "PetID"].astype(str).to_numpy(),
        test_pet_ids=df.loc[test_mask, "PetID"].astype(str).to_numpy(),
        dev_y=y_all[dev_mask],
        test_y=y_all[test_mask],
        oof_tab=oof_tab[dev_mask].astype(np.float32),
        test_tab=test_tab_ens.astype(np.float32),
        oof_rich=oof_rich[dev_mask].astype(np.float32),
        test_rich=test_rich_ens.astype(np.float32),
    )

    result = {
        "model": "LightGBM_Tabular_Reference_Fair",
        "single_fold": {
            "val_fold": default_val_fold,
            "thresholds": [round(float(t), 4) for t in r_f0.thresholds],
            "val": {**f0_val_m, "pearson": fold_tab_pearsons[default_val_fold]},
            "test": {
                **f0_test_m,
                "pearson": round(float(np.corrcoef(y_all[test_mask], fold0_tab_test)[0, 1]), 4),
            },
        },
        "cv_5fold_tabular": {
            "fold_pearsons": fold_tab_pearsons,
            "thresholds": [round(float(t), 4) for t in r_oof.thresholds],
            "oof": {
                **oof_tab_m,
                "pearson": round(float(np.corrcoef(y_all[dev_mask], oof_tab[dev_mask])[0, 1]), 4),
            },
            "test": {
                **test_tab_ens_m,
                "pearson": round(float(np.corrcoef(y_all[test_mask], test_tab_ens)[0, 1]), 4),
            },
        },
        "cv_5fold_rich": {
            "fold_pearsons": fold_rich_pearsons,
            "thresholds": [round(float(t), 4) for t in r_rich.thresholds],
            "oof": {
                **oof_rich_m,
                "pearson": round(float(np.corrcoef(y_all[dev_mask], oof_rich[dev_mask])[0, 1]), 4),
            },
            "test": {
                **test_rich_ens_m,
                "pearson": round(float(np.corrcoef(y_all[test_mask], test_rich_ens)[0, 1]), 4),
            },
        },
        # Backwards-compatible top-level summary fields pointing to 5-fold fair tabular reference
        "val": {
            **oof_tab_m,
            "pearson": round(float(np.corrcoef(y_all[dev_mask], oof_tab[dev_mask])[0, 1]), 4),
        },
        "test": {
            **test_tab_ens_m,
            "pearson": round(float(np.corrcoef(y_all[test_mask], test_tab_ens)[0, 1]), 4),
        },
    }

    (outputs_dir / "lightgbm_baseline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_lightgbm_benchmark()
    print(json.dumps(report, indent=2))
