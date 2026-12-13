import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.training.metrics import OptimizedRounder, classification_metrics


def _prepare_lgb_frame(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"]) + ["BreedColorCross"]
    feature_cols = cont_cols + cat_int_cols + cat_str_cols + ["has_image"]

    x = df[feature_cols].copy()
    cat_cols = cat_int_cols + cat_str_cols
    for col in cat_cols:
        x[col] = x[col].astype("category")
    return x, cat_cols


def run_lightgbm_benchmark(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(splits_path)
    x_all, cat_cols = _prepare_lgb_frame(df, cfg)
    y_all = df["AdoptionSpeed"].to_numpy(dtype=np.int32)

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_samples=25,
        random_state=int(cfg["project"]["seed"]),
        verbose=-1,
    )
    model.fit(
        x_all[train_mask],
        y_all[train_mask].astype(np.float32),
        eval_set=[(x_all[val_mask], y_all[val_mask].astype(np.float32))],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_scores = model.predict(x_all[val_mask])
    test_scores = model.predict(x_all[test_mask])

    rounder = OptimizedRounder().fit(val_scores, y_all[val_mask])
    val_preds = rounder.predict(val_scores)
    test_preds = rounder.predict(test_scores)

    result = {
        "model": "LightGBM_Tabular_Reference",
        "best_iteration": int(model.best_iteration_),
        "thresholds": [round(float(t), 4) for t in rounder.thresholds],
        "val": classification_metrics(y_all[val_mask], val_preds),
        "test": classification_metrics(y_all[test_mask], test_preds),
    }

    out_file = outputs_dir / "lightgbm_baseline.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_lightgbm_benchmark()
    print(json.dumps(report, indent=2))
