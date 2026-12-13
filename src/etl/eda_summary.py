import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, resolve_path


def generate_eda_artifacts(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    plots_dir = outputs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(splits_path)
    desc_lens = df["Description"].fillna("").str.split().str.len()

    summary = {
        "total_rows": int(len(df)),
        "unique_rescuers": int(df["RescuerID"].nunique()),
        "species_counts": {str(k): int(v) for k, v in df["Type"].value_counts().sort_index().items()},
        "has_image_counts": {str(int(k)): int(v) for k, v in df["has_image"].value_counts().sort_index().items()},
        "age_median_months": float(df["Age"].median()),
        "fee_zero_rate": round(float((df["Fee"] == 0).mean()), 4),
        "description_word_count": {
            "median": float(desc_lens.median()),
            "p90": float(desc_lens.quantile(0.90)),
            "max": int(desc_lens.max()),
        },
        "target_distribution": {
            str(k): int(v) for k, v in df["AdoptionSpeed"].value_counts().sort_index().items()
        },
    }
    (outputs_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    counts = df["AdoptionSpeed"].value_counts().sort_index()
    axes[0].bar(counts.index.astype(str), counts.values, color="#0f766e")
    axes[0].set_title("AdoptionSpeed Class Distribution")
    axes[0].set_xlabel("AdoptionSpeed Tier (0 = Same Day, 4 = >100 Days)")
    axes[0].set_ylabel("Profiles")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    clipped_words = desc_lens.clip(upper=250)
    axes[1].hist(clipped_words, bins=35, color="#d97706", alpha=0.85)
    axes[1].set_title("Description Length Distribution (Capped at 250 Words)")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Profiles")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(plots_dir / "eda_overview.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(generate_eda_artifacts(), indent=2))
