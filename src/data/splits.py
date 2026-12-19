import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import load_config, resolve_path
from src.data.image_utils import IMAGE_STAT_NAMES, NUM_IMAGE_STATS, compute_image_stats


def _extract_primary_image_stats(df: pd.DataFrame, zip_path: Path) -> pd.DataFrame:
    """Compute offline serving-safe quality stats for each pet's primary (-1.jpg) photo."""
    stats = np.zeros((len(df), NUM_IMAGE_STATS), dtype=np.float32)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = set(zf.namelist())
        for idx, pet_id in enumerate(df["PetID"].astype(str)):
            member = f"train_images/{pet_id}-1.jpg"
            if member in members:
                try:
                    stats[idx] = compute_image_stats(zf.read(member))
                except Exception:
                    stats[idx] = 0.0
    out = df.copy()
    for j, col in enumerate(IMAGE_STAT_NAMES):
        out[col] = stats[:, j]
    return out


def create_grouped_splits(cfg: dict | None = None) -> tuple[Path, dict]:
    cfg = cfg or load_config()
    parquet_path = resolve_path(cfg["paths"]["parquet_path"])
    zip_path = resolve_path(cfg["paths"]["zip_path"])
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path).copy()
    seed = int(cfg["project"]["seed"])
    group_col = cfg["splits"]["group_col"]
    target_col = cfg["splits"]["target_col"]
    n_dev_folds = int(cfg["splits"].get("dev_folds", 5))

    # Keep the exact 20-fold RescuerID-grouped partition so Held-Out Test (folds 17..19, N=2,235)
    # remains 100% identical across v1 and v2 for strict apples-to-apples comparisons.
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_ids = pd.Series(-1, index=df.index, dtype="int32")
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df[target_col], groups=df[group_col])):
        fold_ids.iloc[val_idx] = fold

    split_labels = pd.Series("train", index=df.index, dtype="object")
    split_labels[fold_ids.isin([14, 15, 16])] = "val"
    split_labels[fold_ids.isin([17, 18, 19])] = "test"
    df["split"] = split_labels

    # Carve the 85% Dev pool (train + val, N=12,758) into 5 strictly RescuerID-disjoint CV folds.
    dev_mask = df["split"] != "test"
    dev_df = df.loc[dev_mask]
    dev_folds = pd.Series(-1, index=df.index, dtype="int32")
    sgkf_dev = StratifiedGroupKFold(n_splits=n_dev_folds, shuffle=True, random_state=seed)
    dev_positions = df.index[dev_mask].to_numpy()
    for fold, (_, val_pos) in enumerate(
        sgkf_dev.split(dev_df, dev_df[target_col], groups=dev_df[group_col])
    ):
        dev_folds.loc[dev_positions[val_pos]] = fold
    df["dev_fold"] = dev_folds

    # Verify zero RescuerID leakage across train/val/test and across all 5 Dev CV folds.
    train_groups = set(df.loc[df["split"] == "train", group_col])
    val_groups = set(df.loc[df["split"] == "val", group_col])
    test_groups = set(df.loc[df["split"] == "test", group_col])
    assert train_groups.isdisjoint(val_groups), "RescuerID leakage between train and val"
    assert train_groups.isdisjoint(test_groups), "RescuerID leakage between train and test"
    assert val_groups.isdisjoint(test_groups), "RescuerID leakage between val and test"

    fold_group_sets = [
        set(df.loc[df["dev_fold"] == k, group_col]) for k in range(n_dev_folds)
    ]
    for i in range(n_dev_folds):
        assert fold_group_sets[i].isdisjoint(test_groups), f"RescuerID leakage dev_fold {i} vs test"
        for j in range(i + 1, n_dev_folds):
            assert fold_group_sets[i].isdisjoint(fold_group_sets[j]), (
                f"RescuerID leakage dev_fold {i} vs {j}"
            )

    df = _extract_primary_image_stats(df, zip_path)
    df.to_parquet(splits_path, index=False)

    summary: dict = {"splits": {}, "dev_folds": {}}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        dist = {str(k): int(v) for k, v in sub[target_col].value_counts().sort_index().items()}
        summary["splits"][split_name] = {
            "rows": int(len(sub)),
            "fraction": round(len(sub) / len(df), 4),
            "unique_rescuers": int(sub[group_col].nunique()),
            "has_image_rate": round(float(sub["has_image"].mean()), 4),
            "target_distribution": dist,
        }
    for k in range(n_dev_folds):
        sub = df[df["dev_fold"] == k]
        rc = sub[group_col].value_counts()
        summary["dev_folds"][f"fold_{k}"] = {
            "rows": int(len(sub)),
            "unique_rescuers": int(sub[group_col].nunique()),
            "max_rescuer_rows": int(rc.iloc[0]),
            "has_image_rate": round(float(sub["has_image"].mean()), 4),
        }

    (outputs_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return splits_path, summary


if __name__ == "__main__":
    out_path, report = create_grouped_splits()
    print(f"Saved leakage-free splits + 5 dev folds + image stats -> {out_path}")
    print(json.dumps(report, indent=2))
