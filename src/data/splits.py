import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import load_config, resolve_path


def create_grouped_splits(cfg: dict | None = None) -> tuple[Path, dict]:
    cfg = cfg or load_config()
    parquet_path = resolve_path(cfg["paths"]["parquet_path"])
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path).copy()
    seed = int(cfg["project"]["seed"])
    group_col = cfg["splits"]["group_col"]
    target_col = cfg["splits"]["target_col"]

    # 20 grouped stratified folds let us carve out exact 70/15/15 partitions
    # with zero RescuerID overlap across train, val, and held-out test.
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_ids = pd.Series(-1, index=df.index, dtype="int32")
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df[target_col], groups=df[group_col])):
        fold_ids.iloc[val_idx] = fold

    split_labels = pd.Series("train", index=df.index, dtype="object")
    split_labels[fold_ids.isin([14, 15, 16])] = "val"
    split_labels[fold_ids.isin([17, 18, 19])] = "test"
    df["split"] = split_labels

    train_groups = set(df.loc[df["split"] == "train", group_col])
    val_groups = set(df.loc[df["split"] == "val", group_col])
    test_groups = set(df.loc[df["split"] == "test", group_col])
    assert train_groups.isdisjoint(val_groups), "RescuerID leakage between train and val"
    assert train_groups.isdisjoint(test_groups), "RescuerID leakage between train and test"
    assert val_groups.isdisjoint(test_groups), "RescuerID leakage between val and test"

    df.to_parquet(splits_path, index=False)

    summary = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        dist = {str(k): int(v) for k, v in sub[target_col].value_counts().sort_index().items()}
        summary[split_name] = {
            "rows": int(len(sub)),
            "fraction": round(len(sub) / len(df), 4),
            "unique_rescuers": int(sub[group_col].nunique()),
            "has_image_rate": round(float(sub["has_image"].mean()), 4),
            "target_distribution": dist,
        }

    (outputs_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return splits_path, summary


if __name__ == "__main__":
    out_path, report = create_grouped_splits()
    print(f"Saved leakage-free splits -> {out_path}")
    print(json.dumps(report, indent=2))
