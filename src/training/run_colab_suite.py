import argparse
import json
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data.dataset import build_dataset, list_split_shards
from src.models.baselines import (
    build_tabular_baseline,
    build_text_baseline,
    build_vision_baseline,
)
from src.models.multimodal import build_multimodal_model
from src.models.preprocessing import load_glove_index
from src.training.trainer import train_and_evaluate
from src.training.tuner import run_hyperband_search


def _save_plots(ablation_rows: list[dict], best_multimodal: dict, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    names = [r["model"] for r in ablation_rows]
    val_qwks = [r["val_qwk"] for r in ablation_rows]
    test_qwks = [r["test_qwk"] for r in ablation_rows]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, val_qwks, width, label="Validation QWK", color="#0f766e")
    ax.bar(x + width / 2, test_qwks, width, label="Held-out Test QWK", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Quadratic Weighted Kappa")
    ax.set_title("Multimodal Ablation Study (Identical RescuerID-Grouped Split)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "ablation_qwk.png", dpi=160)
    plt.close(fig)

    rc = best_multimodal.get("test", {}).get("risk_coverage", [])
    if rc:
        covs = [p["coverage"] * 100 for p in rc]
        qwks = [p["qwk"] for p in rc]
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.plot(covs, qwks, marker="o", linewidth=2, color="#0f766e")
        ax.invert_xaxis()
        ax.set_xlabel("Coverage (% of Most Confident Predictions Retained)")
        ax.set_ylabel("Held-out Test QWK")
        ax.set_title("MC Dropout Selective Prediction (Risk-Coverage Curve)")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(plots_dir / "risk_coverage.png", dpi=160)
        plt.close(fig)

    cm = best_multimodal.get("test", {}).get("confusion_matrix")
    if cm:
        arr = np.array(cm)
        fig, ax = plt.subplots(figsize=(6, 5.2))
        im = ax.imshow(arr, cmap="YlGnBu")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("Predicted AdoptionSpeed")
        ax.set_ylabel("True AdoptionSpeed")
        ax.set_title("Held-out Test Confusion Matrix (Multimodal)")
        for i in range(5):
            for j in range(5):
                color = "white" if arr[i, j] > arr.max() * 0.55 else "black"
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color)
        fig.tight_layout()
        fig.savefig(plots_dir / "confusion_matrix.png", dpi=160)
        plt.close(fig)


def _format_ablation_markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Val QWK | Test QWK | Test Macro-F1 | Test Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['val_qwk']:.4f} | {r['test_qwk']:.4f} | "
            f"{r['test_macro_f1']:.4f} | {r['test_accuracy']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _make_datasets(tfrecords_dir: Path, cfg: dict, modality: str, target_mode: str, smoke: bool = False):
    train_shards = list_split_shards(tfrecords_dir, "train")
    val_shards = list_split_shards(tfrecords_dir, "val")
    test_shards = list_split_shards(tfrecords_dir, "test")

    train_ds = build_dataset(train_shards, cfg, modality=modality, target_mode=target_mode, training=True)
    val_ds = build_dataset(val_shards, cfg, modality=modality, target_mode=target_mode, training=False)
    test_ds = build_dataset(test_shards, cfg, modality=modality, target_mode=target_mode, training=False)
    if smoke:
        train_ds = train_ds.take(4)
        val_ds = val_ds.take(2)
        test_ds = test_ds.take(2)
    return train_ds, val_ds, test_ds


def run_suite(
    mode: str,
    tfrecords_dir: Path,
    splits_path: Path,
    artifacts_dir: Path,
    outputs_dir: Path,
    tuner_dir: Path,
    cfg: dict,
    weights: str | None = "imagenet",
) -> dict:
    keras.utils.set_random_seed(int(cfg["project"]["seed"]))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(splits_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)

    if mode == "smoke":
        train_ds, val_ds, test_ds = _make_datasets(tfrecords_dir, cfg, "multimodal", "coral", smoke=True)
        model, backbone_names = build_multimodal_model(cfg, train_df, target_mode="coral", weights=weights)
        report = train_and_evaluate(
            model,
            train_ds,
            val_ds,
            test_ds,
            cfg=cfg,
            run_name="multimodal_smoke",
            target_mode="coral",
            checkpoint_dir=artifacts_dir,
            backbone_layer_names=backbone_names,
            stage1_epochs=1,
            stage2_epochs=1,
            unfreeze_top_layers=10,
            mc_passes=5,
        )
        (outputs_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    loss_reports: dict[str, dict] = {}
    if mode in ("loss_compare", "all"):
        for loss_mode in ("softmax", "coral"):
            keras.backend.clear_session()
            train_ds, val_ds, _ = _make_datasets(tfrecords_dir, cfg, "multimodal", loss_mode)
            model, backbone_names = build_multimodal_model(cfg, train_df, target_mode=loss_mode, weights=weights)
            loss_reports[loss_mode] = train_and_evaluate(
                model,
                train_ds,
                val_ds,
                test_ds=None,
                cfg=cfg,
                run_name=f"multimodal_compare_{loss_mode}",
                target_mode=loss_mode,
                checkpoint_dir=artifacts_dir,
                backbone_layer_names=backbone_names,
                stage1_epochs=8,
                stage2_epochs=0,
                mc_passes=20,
            )
        winner = max(loss_reports, key=lambda m: loss_reports[m]["val"]["qwk"])
        comp_out = {"winner": winner, "results": loss_reports}
        (outputs_dir / "loss_comparison.json").write_text(json.dumps(comp_out, indent=2), encoding="utf-8")
        if mode == "loss_compare":
            return comp_out
    else:
        comp_file = outputs_dir / "loss_comparison.json"
        winner = json.loads(comp_file.read_text(encoding="utf-8"))["winner"] if comp_file.exists() else "coral"

    best_hp: dict = {}
    hp_file = tuner_dir / "petfinder_hyperband" / "best_hyperparameters.json"
    if mode in ("hyperband", "all"):
        keras.backend.clear_session()
        train_ds, val_ds, _ = _make_datasets(tfrecords_dir, cfg, "multimodal", winner)
        hp_summary = run_hyperband_search(
            cfg=cfg,
            train_df=train_df,
            train_ds=train_ds,
            val_ds=val_ds,
            target_mode=winner,
            directory=tuner_dir,
            project_name="petfinder_hyperband",
            max_epochs=6,
            factor=3,
            weights=weights,
        )
        best_hp = hp_summary["best_hyperparameters"]
        (outputs_dir / "hyperband_summary.json").write_text(json.dumps(hp_summary, indent=2), encoding="utf-8")
        if mode == "hyperband":
            return hp_summary
    elif hp_file.exists():
        best_hp = json.loads(hp_file.read_text(encoding="utf-8"))["best_hyperparameters"]

    ablation_details: dict[str, dict] = {}
    ablation_table: list[dict] = []

    lgb_file = outputs_dir / "lightgbm_baseline.json"
    if lgb_file.exists():
        lgb_res = json.loads(lgb_file.read_text(encoding="utf-8"))
        ablation_table.append(
            {
                "model": "LightGBM (Tabular Ref)",
                "val_qwk": lgb_res["val"]["qwk"],
                "test_qwk": lgb_res["test"]["qwk"],
                "test_macro_f1": lgb_res["test"]["macro_f1"],
                "test_accuracy": lgb_res["test"]["accuracy"],
            }
        )

    keras.backend.clear_session()
    tr_tab, va_tab, te_tab = _make_datasets(tfrecords_dir, cfg, "tabular", winner)
    tab_model = build_tabular_baseline(
        cfg,
        train_df,
        target_mode=winner,
        hidden_units=int(best_hp.get("tabular_units", 128)),
        dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
        mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
    )
    tab_rep = train_and_evaluate(
        tab_model, tr_tab, va_tab, te_tab, cfg, run_name="ablation_tabular",
        target_mode=winner, checkpoint_dir=artifacts_dir, stage2_epochs=0,
    )
    ablation_details["tabular"] = tab_rep
    ablation_table.append({
        "model": "Tabular-only (Sequential)",
        "val_qwk": tab_rep["val"]["qwk"],
        "test_qwk": tab_rep["test"]["qwk"],
        "test_macro_f1": tab_rep["test"]["macro_f1"],
        "test_accuracy": tab_rep["test"]["accuracy"],
    })

    keras.backend.clear_session()
    tr_vis, va_vis, te_vis = _make_datasets(tfrecords_dir, cfg, "vision", winner)
    vis_model, vis_backbone_names = build_vision_baseline(cfg, target_mode=winner, weights=weights)
    vis_rep = train_and_evaluate(
        vis_model, tr_vis, va_vis, te_vis, cfg, run_name="ablation_vision",
        target_mode=winner, checkpoint_dir=artifacts_dir,
        backbone_layer_names=vis_backbone_names,
        stage1_epochs=8, stage2_epochs=6,
    )
    ablation_details["vision"] = vis_rep
    ablation_table.append({
        "model": f"Vision-only ({cfg['vision']['backbone']})",
        "val_qwk": vis_rep["val"]["qwk"],
        "test_qwk": vis_rep["test"]["qwk"],
        "test_macro_f1": vis_rep["test"]["macro_f1"],
        "test_accuracy": vis_rep["test"]["accuracy"],
    })

    keras.backend.clear_session()
    tr_txt, va_txt, te_txt = _make_datasets(tfrecords_dir, cfg, "text", winner)
    txt_model = build_text_baseline(cfg, train_df, target_mode=winner)
    txt_rep = train_and_evaluate(
        txt_model, tr_txt, va_txt, te_txt, cfg, run_name="ablation_text",
        target_mode=winner, checkpoint_dir=artifacts_dir, stage2_epochs=0,
    )
    ablation_details["text"] = txt_rep
    ablation_table.append({
        "model": "Text-only (BiLSTM+Attention)",
        "val_qwk": txt_rep["val"]["qwk"],
        "test_qwk": txt_rep["test"]["qwk"],
        "test_macro_f1": txt_rep["test"]["macro_f1"],
        "test_accuracy": txt_rep["test"]["accuracy"],
    })

    keras.backend.clear_session()
    tr_mm, va_mm, te_mm = _make_datasets(tfrecords_dir, cfg, "multimodal", winner)
    mm_model, mm_backbone_names = build_multimodal_model(
        cfg,
        train_df,
        target_mode=winner,
        weights=weights,
        tabular_units=int(best_hp.get("tabular_units", 128)),
        fusion_units=int(best_hp.get("fusion_units", cfg["training"]["fusion_units"])),
        dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
        mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
    )
    mm_rep = train_and_evaluate(
        mm_model,
        tr_mm,
        va_mm,
        te_mm,
        cfg,
        run_name="multimodal_best",
        target_mode=winner,
        checkpoint_dir=artifacts_dir,
        backbone_layer_names=mm_backbone_names,
        stage1_lr=float(best_hp.get("learning_rate", cfg["training"]["stage1_lr"])),
        unfreeze_top_layers=max(15, int(best_hp.get("unfreeze_top_layers", cfg["training"]["unfreeze_top_layers"]))),
    )
    ablation_details["multimodal"] = mm_rep
    ablation_table.append({
        "model": f"Full Multimodal ({winner.upper()})",
        "val_qwk": mm_rep["val"]["qwk"],
        "test_qwk": mm_rep["test"]["qwk"],
        "test_macro_f1": mm_rep["test"]["macro_f1"],
        "test_accuracy": mm_rep["test"]["accuracy"],
    })

    calibration = {
        "target_mode": winner,
        "thresholds": mm_rep["thresholds"],
        **mm_rep["calibration"],
    }
    (artifacts_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    full_summary = {
        "winning_loss_mode": winner,
        "best_hyperparameters": best_hp,
        "table": ablation_table,
        "details": ablation_details,
    }
    (outputs_dir / "ablation_results.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    (outputs_dir / "ablation_table.md").write_text(_format_ablation_markdown(ablation_table), encoding="utf-8")
    _save_plots(ablation_table, mm_rep, outputs_dir / "plots")
    return full_summary


def main():
    parser = argparse.ArgumentParser(description="Run PetFinder training, Hyperband tuning, and ablations.")
    parser.add_argument("--mode", choices=["smoke", "loss_compare", "hyperband", "ablations", "all"], default="smoke")
    parser.add_argument("--tfrecords-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--outputs-dir", type=str, default=None)
    parser.add_argument("--tuner-dir", type=str, default="tuner_dir")
    parser.add_argument("--no-imagenet", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    result = run_suite(
        mode=args.mode,
        tfrecords_dir=Path(args.tfrecords_dir) if args.tfrecords_dir else resolve_path(cfg["paths"]["tfrecords_dir"]),
        splits_path=Path(args.splits_path) if args.splits_path else resolve_path(cfg["paths"]["splits_path"]),
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else resolve_path(cfg["paths"]["artifacts_dir"]),
        outputs_dir=Path(args.outputs_dir) if args.outputs_dir else resolve_path(cfg["paths"]["outputs_dir"]),
        tuner_dir=Path(args.tuner_dir),
        cfg=cfg,
        weights=None if args.no_imagenet else "imagenet",
    )
    print(json.dumps(result.get("table", result), indent=2))


if __name__ == "__main__":
    main()
