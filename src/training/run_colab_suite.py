import argparse
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data.dataset import build_dataset, list_fold_shards, list_split_shards
from src.models.baselines import (
    build_tabular_baseline,
    build_text_baseline,
    build_vision_baseline,
)
from src.models.multimodal import build_multimodal_model
from src.models.preprocessing import load_glove_index
from src.training.metrics import (
    OptimizedRounder,
    class_probs_to_cum_probs,
    classification_metrics,
    evaluate_uncertainty_split,
    ordinal_roc_metrics,
    selective_prediction_curve,
)
from src.training.trainer import train_and_evaluate
from src.training.tuner import run_hyperband_search


def _format_ablation_markdown(rows: list[dict]) -> str:
    lines = [
        "| Model | Val / OOF QWK | Test QWK | Test Macro-F1 | Test Accuracy | Test MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        mae = r.get("test_mae", float("nan"))
        mae_str = f"{mae:.4f}" if isinstance(mae, (int, float)) and not np.isnan(mae) else "—"
        lines.append(
            f"| {r['model']} | {r['val_qwk']:.4f} | {r['test_qwk']:.4f} | "
            f"{r['test_macro_f1']:.4f} | {r['test_accuracy']:.4f} | {mae_str} |"
        )
    return "\n".join(lines) + "\n"


def _make_fold_datasets(
    tfrecords_dir: Path,
    cfg: dict,
    modality: str,
    target_mode: str,
    val_fold: int = 0,
    smoke: bool = False,
    cache: bool = False,
):
    n_folds = int(cfg["splits"].get("dev_folds", 5))
    tr_shards, va_shards = list_fold_shards(tfrecords_dir, val_fold=val_fold, n_folds=n_folds)
    te_shards = list_split_shards(tfrecords_dir, "test")

    train_ds = build_dataset(tr_shards, cfg, modality=modality, target_mode=target_mode, training=True, cache=cache)
    val_ds = build_dataset(va_shards, cfg, modality=modality, target_mode=target_mode, training=False, cache=cache)
    test_ds = build_dataset(te_shards, cfg, modality=modality, target_mode=target_mode, training=False, cache=cache)
    if smoke:
        train_ds = train_ds.take(4)
        val_ds = val_ds.take(2)
        test_ds = test_ds.take(2)
    return train_ds, val_ds, test_ds


def _save_test_npz(out_path: Path, test_arr: dict) -> None:
    np.savez_compressed(
        out_path,
        y_true=test_arr["y_true"].astype(np.int32),
        y_pred=test_arr["y_pred"].astype(np.int32),
        mean_probs=test_arr["mean_probs"].astype(np.float32),
        mean_cum_probs=test_arr["mean_cum_probs"].astype(np.float32),
        expected_score=test_arr["expected_score"].astype(np.float32),
        score_std=test_arr["score_std"].astype(np.float32),
        ci_low=test_arr["ci_low"].astype(np.float32),
        ci_high=test_arr["ci_high"].astype(np.float32),
        entropy=test_arr["entropy"].astype(np.float32),
        epistemic_mi=test_arr["epistemic_mi"].astype(np.float32),
    )


def _fit_hybrid_blend_alpha(oof_nn, oof_lgb, y_dev):
    """Find optimal convex blend alpha * NN + (1 - alpha) * LightGBM on OOF predictions."""
    best_alpha = 1.0
    best_pearson = -1.0
    for alpha in np.linspace(0.4, 1.0, 61):
        score = alpha * oof_nn + (1.0 - alpha) * oof_lgb
        r = float(np.corrcoef(y_dev, score)[0, 1])
        if r > best_pearson:
            best_pearson = r
            best_alpha = float(alpha)
    return round(best_alpha, 3), round(best_pearson, 4)


def run_suite(
    mode: str,
    tfrecords_dir: Path,
    splits_path: Path,
    artifacts_dir: Path,
    outputs_dir: Path,
    tuner_dir: Path,
    cfg: dict,
    weights: str | None = "imagenet",
    glove_path: Path | None = None,
    cache_datasets: bool = False,
) -> dict:
    keras.utils.set_random_seed(int(cfg["project"]["seed"]))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(splits_path)
    n_folds = int(cfg["splits"].get("dev_folds", 5))
    val_fold = int(cfg["splits"].get("default_val_fold", 0))
    train_df = df[(df["dev_fold"] >= 0) & (df["dev_fold"] != val_fold)].reset_index(drop=True)
    glove_index = load_glove_index(glove_path) if glove_path and glove_path.exists() else None

    if mode == "smoke":
        train_ds, val_ds, test_ds = _make_fold_datasets(
            tfrecords_dir, cfg, "multimodal", "coral", val_fold=val_fold, smoke=True
        )
        model, backbone_ref = build_multimodal_model(
            cfg, train_df, target_mode="coral", weights=weights, glove_index=glove_index
        )
        report = train_and_evaluate(
            model,
            train_ds,
            val_ds,
            test_ds,
            cfg=cfg,
            run_name="multimodal_smoke",
            target_mode="coral",
            checkpoint_dir=artifacts_dir,
            backbone_ref=backbone_ref,
            stage1_epochs=1,
            stage2_epochs=1,
            unfreeze_top_layers=10,
            mc_passes=5,
        )
        (outputs_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    loss_reports: dict[str, dict] = {}
    if mode in ("loss_compare", "all"):
        candidates = [
            ("coral_bce", "coral", "bce", False),
            ("coral_het_hybrid", "coral", "hybrid", True),
            ("softmax_emd", "softmax", "hybrid", False),
        ]
        for tag, t_mode, l_var, het in candidates:
            keras.backend.clear_session()
            tr_ds, va_ds, _ = _make_fold_datasets(
                tfrecords_dir, cfg, "multimodal", t_mode, val_fold=val_fold, cache=cache_datasets
            )
            model, backbone_ref = build_multimodal_model(
                cfg,
                train_df,
                target_mode=t_mode,
                heteroscedastic=het,
                weights=weights,
                glove_index=glove_index,
            )
            loss_reports[tag] = train_and_evaluate(
                model,
                tr_ds,
                va_ds,
                test_ds=None,
                cfg=cfg,
                run_name=f"compare_{tag}",
                target_mode=t_mode,
                loss_variant=l_var,
                checkpoint_dir=artifacts_dir,
                backbone_ref=backbone_ref,
                stage1_epochs=8,
                stage2_epochs=0,
                mc_passes=25,
            )
        winner_tag = max(loss_reports, key=lambda k: loss_reports[k]["val"]["qwk"])
        winner_mode = loss_reports[winner_tag]["target_mode"]
        winner_loss = loss_reports[winner_tag]["loss_variant"]
        winner_het = winner_tag == "coral_het_hybrid"
        comp_out = {
            "winner_tag": winner_tag,
            "winner_target_mode": winner_mode,
            "winner_loss_variant": winner_loss,
            "winner_heteroscedastic": winner_het,
            "results": loss_reports,
        }
        (outputs_dir / "loss_comparison.json").write_text(json.dumps(comp_out, indent=2), encoding="utf-8")
        if mode == "loss_compare":
            return comp_out
    else:
        comp_file = outputs_dir / "loss_comparison.json"
        if comp_file.exists():
            comp = json.loads(comp_file.read_text(encoding="utf-8"))
            winner_mode = comp.get("winner_target_mode", "coral")
            winner_loss = comp.get("winner_loss_variant", "hybrid")
            winner_het = bool(comp.get("winner_heteroscedastic", True))
        else:
            winner_mode, winner_loss, winner_het = "coral", "hybrid", True

    best_hp: dict = {}
    hp_file = outputs_dir / "hyperband_summary.json"
    if mode in ("hyperband", "all"):
        keras.backend.clear_session()
        tr_ds, va_ds, _ = _make_fold_datasets(
            tfrecords_dir, cfg, "multimodal", winner_mode, val_fold=val_fold, cache=cache_datasets
        )
        hp_summary = run_hyperband_search(
            cfg=cfg,
            train_df=train_df,
            train_ds=tr_ds,
            val_ds=va_ds,
            target_mode=winner_mode,
            loss_variant=winner_loss,
            heteroscedastic=winner_het,
            glove_index=glove_index,
            directory=tuner_dir,
            project_name="petfinder_v2_hyperband",
            max_epochs=8,
            factor=3,
            weights=weights,
        )
        best_hp = hp_summary["best_hyperparameters"]
        hp_file.write_text(json.dumps(hp_summary, indent=2), encoding="utf-8")
        if mode == "hyperband":
            return hp_summary
    elif hp_file.exists():
        best_hp = json.loads(hp_file.read_text(encoding="utf-8")).get("best_hyperparameters", {})

    ablation_details: dict[str, dict] = {}
    ablation_table: list[dict] = []

    lgb_file = outputs_dir / "lightgbm_baseline.json"
    if lgb_file.exists():
        lgb_res = json.loads(lgb_file.read_text(encoding="utf-8"))
        sf = lgb_res.get("single_fold", lgb_res)
        ablation_table.append(
            {
                "model": "LightGBM (Fair Tabular Ref)",
                "val_qwk": sf["val"]["qwk"],
                "test_qwk": sf["test"]["qwk"],
                "test_macro_f1": sf["test"]["macro_f1"],
                "test_accuracy": sf["test"]["accuracy"],
                "test_mae": sf["test"].get("mae"),
            }
        )

    if mode in ("ablations", "all"):
        # 1. Tabular-only (Keras Sequential, identical feature set to LightGBM Tabular Ref)
        keras.backend.clear_session()
        tr_tab, va_tab, te_tab = _make_fold_datasets(
            tfrecords_dir, cfg, "tabular", winner_mode, val_fold=val_fold, cache=cache_datasets
        )
        tab_model = build_tabular_baseline(
            cfg,
            train_df,
            target_mode=winner_mode,
            heteroscedastic=winner_het,
            hidden_units=int(best_hp.get("tabular_units", cfg["training"]["tabular_units"])),
            dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
            mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
        )
        tab_rep = train_and_evaluate(
            tab_model,
            tr_tab,
            va_tab,
            te_tab,
            cfg,
            run_name="ablation_tabular",
            target_mode=winner_mode,
            loss_variant=winner_loss,
            checkpoint_dir=artifacts_dir,
            stage1_epochs=15,
            stage2_epochs=0,
        )
        ablation_details["tabular"] = tab_rep
        ablation_table.append(
            {
                "model": "Tabular-only (Keras Sequential)",
                "val_qwk": tab_rep["val"]["qwk"],
                "test_qwk": tab_rep["test"]["qwk"],
                "test_macro_f1": tab_rep["test"]["macro_f1"],
                "test_accuracy": tab_rep["test"]["accuracy"],
                "test_mae": tab_rep["test"]["mae"],
            }
        )

        # 2. Vision-only (Multi-Photo CNN + AdditiveAttention)
        keras.backend.clear_session()
        tr_vis, va_vis, te_vis = _make_fold_datasets(
            tfrecords_dir, cfg, "vision", winner_mode, val_fold=val_fold, cache=cache_datasets
        )
        vis_model, vis_bb = build_vision_baseline(
            cfg,
            train_df=train_df,
            target_mode=winner_mode,
            heteroscedastic=winner_het,
            weights=weights,
            projection_dim=int(best_hp.get("vision_proj_dim", cfg["vision"]["projection_dim"])),
            dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
            mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
        )
        vis_rep = train_and_evaluate(
            vis_model,
            tr_vis,
            va_vis,
            te_vis,
            cfg,
            run_name="ablation_vision",
            target_mode=winner_mode,
            loss_variant=winner_loss,
            checkpoint_dir=artifacts_dir,
            backbone_ref=vis_bb,
            stage1_epochs=8,
            stage2_epochs=6,
        )
        ablation_details["vision"] = vis_rep
        ablation_table.append(
            {
                "model": f"Vision-only (Multi-Photo {cfg['vision']['backbone']})",
                "val_qwk": vis_rep["val"]["qwk"],
                "test_qwk": vis_rep["test"]["qwk"],
                "test_macro_f1": vis_rep["test"]["macro_f1"],
                "test_accuracy": vis_rep["test"]["accuracy"],
                "test_mae": vis_rep["test"]["mae"],
            }
        )

        # 3. Text-only (GloVe 300d + BiLSTM + Attention + Normalized TF-IDF)
        keras.backend.clear_session()
        tr_txt, va_txt, te_txt = _make_fold_datasets(
            tfrecords_dir, cfg, "text", winner_mode, val_fold=val_fold, cache=cache_datasets
        )
        txt_model = build_text_baseline(
            cfg,
            train_df,
            target_mode=winner_mode,
            heteroscedastic=winner_het,
            glove_index=glove_index,
            dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
            mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
        )
        txt_rep = train_and_evaluate(
            txt_model,
            tr_txt,
            va_txt,
            te_txt,
            cfg,
            run_name="ablation_text",
            target_mode=winner_mode,
            loss_variant=winner_loss,
            checkpoint_dir=artifacts_dir,
            stage1_epochs=18,
            stage2_epochs=0,
        )
        ablation_details["text"] = txt_rep
        ablation_table.append(
            {
                "model": "Text-only (GloVe300+BiLSTM+NormTFIDF)",
                "val_qwk": txt_rep["val"]["qwk"],
                "test_qwk": txt_rep["test"]["qwk"],
                "test_macro_f1": txt_rep["test"]["macro_f1"],
                "test_accuracy": txt_rep["test"]["accuracy"],
                "test_mae": txt_rep["test"]["mae"],
            }
        )

        # 4. Full Multimodal (Single-fold serving candidate, tuned hyperparameters)
        keras.backend.clear_session()
        tr_mm, va_mm, te_mm = _make_fold_datasets(
            tfrecords_dir, cfg, "multimodal", winner_mode, val_fold=val_fold, cache=cache_datasets
        )
        mm_model, mm_bb = build_multimodal_model(
            cfg,
            train_df,
            target_mode=winner_mode,
            heteroscedastic=winner_het,
            weights=weights,
            glove_index=glove_index,
            tabular_units=int(best_hp.get("tabular_units", cfg["training"]["tabular_units"])),
            vision_proj_dim=int(best_hp.get("vision_proj_dim", cfg["vision"]["projection_dim"])),
            fusion_units=int(best_hp.get("fusion_units", cfg["training"]["fusion_units"])),
            dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
            mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
        )
        mm_rep, mm_arrs = train_and_evaluate(
            mm_model,
            tr_mm,
            va_mm,
            te_mm,
            cfg,
            run_name="multimodal_best",
            target_mode=winner_mode,
            loss_variant=winner_loss,
            checkpoint_dir=artifacts_dir,
            backbone_ref=mm_bb,
            stage1_lr=float(best_hp.get("learning_rate", cfg["training"]["stage1_lr"])),
            unfreeze_top_layers=int(cfg["training"]["unfreeze_top_layers"]),
            return_arrays=True,
        )
        ablation_details["multimodal"] = mm_rep
        ablation_table.append(
            {
                "model": f"Full Multimodal (Single Fold, {winner_mode.upper()})",
                "val_qwk": mm_rep["val"]["qwk"],
                "test_qwk": mm_rep["test"]["qwk"],
                "test_macro_f1": mm_rep["test"]["macro_f1"],
                "test_accuracy": mm_rep["test"]["accuracy"],
                "test_mae": mm_rep["test"]["mae"],
            }
        )
        _save_test_npz(outputs_dir / "test_predictions.npz", mm_arrs["test"])

        calibration = {
            "version": 2,
            "target_mode": winner_mode,
            "backbone": cfg["vision"]["backbone"],
            "image_size": int(cfg["vision"]["image_size"]),
            "max_photos": int(cfg["vision"].get("max_photos", 3)),
            "thresholds": mm_rep["thresholds"],
            "blend_alpha": 1.0,
            **mm_rep["calibration"],
        }
        (artifacts_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    # 5. Optional 5-Fold Dev CV + Ensemble & LightGBM Hybrid Blend
    cv5_summary = None
    if mode in ("cv5", "all"):
        oof_scores_list, oof_y_list, oof_probs_list, oof_ent_list, oof_std_list = [], [], [], [], []
        test_fold_scores, test_fold_probs = [], []
        fold_reports = []
        test_y = None
        best_fold_idx = 0
        best_fold_pearson = -1.0

        for fold in range(n_folds):
            keras.backend.clear_session()
            tr_df_f = df[(df["dev_fold"] >= 0) & (df["dev_fold"] != fold)].reset_index(drop=True)
            tr_ds, va_ds, te_ds = _make_fold_datasets(
                tfrecords_dir, cfg, "multimodal", winner_mode, val_fold=fold, cache=cache_datasets
            )
            m_f, bb_f = build_multimodal_model(
                cfg,
                tr_df_f,
                target_mode=winner_mode,
                heteroscedastic=winner_het,
                weights=weights,
                glove_index=glove_index,
                tabular_units=int(best_hp.get("tabular_units", cfg["training"]["tabular_units"])),
                vision_proj_dim=int(best_hp.get("vision_proj_dim", cfg["vision"]["projection_dim"])),
                fusion_units=int(best_hp.get("fusion_units", cfg["training"]["fusion_units"])),
                dropout_rate=float(best_hp.get("dropout_rate", cfg["training"]["dropout_rate"])),
                mc_dropout_rate=float(best_hp.get("mc_dropout_rate", cfg["training"]["mc_dropout_rate"])),
            )
            rep_f, arr_f = train_and_evaluate(
                m_f,
                tr_ds,
                va_ds,
                te_ds,
                cfg,
                run_name=f"multimodal_fold{fold}",
                target_mode=winner_mode,
                loss_variant=winner_loss,
                checkpoint_dir=artifacts_dir / "cv_folds",
                backbone_ref=bb_f,
                stage1_lr=float(best_hp.get("learning_rate", cfg["training"]["stage1_lr"])),
                unfreeze_top_layers=int(cfg["training"]["unfreeze_top_layers"]),
                return_arrays=True,
            )
            fold_reports.append(rep_f)
            if rep_f["val"]["pearson"] > best_fold_pearson:
                best_fold_pearson = rep_f["val"]["pearson"]
                best_fold_idx = fold

            oof_scores_list.append(arr_f["val"]["expected_score"])
            oof_y_list.append(arr_f["val"]["y_true"])
            oof_probs_list.append(arr_f["val"]["mean_probs"])
            oof_ent_list.append(arr_f["val"]["entropy"])
            oof_std_list.append(arr_f["val"]["score_std"])
            test_fold_scores.append(arr_f["test"]["expected_score"])
            test_fold_probs.append(arr_f["test"]["mean_probs"])
            test_y = arr_f["test"]["y_true"]

        oof_scores = np.concatenate(oof_scores_list, axis=0)
        oof_y = np.concatenate(oof_y_list, axis=0)
        ens_test_scores = np.mean(test_fold_scores, axis=0)
        ens_test_std = np.std(test_fold_scores, axis=0)
        ens_test_probs = np.mean(test_fold_probs, axis=0)
        ens_test_cum = class_probs_to_cum_probs(ens_test_probs)

        r_ens = OptimizedRounder().fit(oof_scores, oof_y)
        ens_oof_m = classification_metrics(oof_y, r_ens.predict(oof_scores))
        ens_test_preds = r_ens.predict(ens_test_scores)
        ens_test_m = classification_metrics(test_y, ens_test_preds)
        ens_test_roc = ordinal_roc_metrics(test_y, ens_test_probs, ens_test_cum)

        cv5_summary = {
            "n_folds": n_folds,
            "best_single_fold": best_fold_idx,
            "fold_val_qwks": [r["val"]["qwk"] for r in fold_reports],
            "fold_test_qwks": [r["test"]["qwk"] for r in fold_reports],
            "oof_ensemble": {**ens_oof_m, "pearson": round(float(np.corrcoef(oof_y, oof_scores)[0, 1]), 4)},
            "test_ensemble": {
                **ens_test_m,
                **ens_test_roc,
                "pearson": round(float(np.corrcoef(test_y, ens_test_scores)[0, 1]), 4),
                "mean_fold_disagreement_std": round(float(ens_test_std.mean()), 4),
                "ensemble_uncertainty_audit": evaluate_uncertainty_split(
                    test_y,
                    ens_test_preds,
                    ens_test_scores,
                    ens_test_std,
                    float(np.quantile(ens_test_std, 0.85)),
                ),
            },
            "thresholds": [round(float(t), 4) for t in r_ens.thresholds],
        }
        ablation_table.append(
            {
                "model": "5-Fold Multimodal Ensemble",
                "val_qwk": ens_oof_m["qwk"],
                "test_qwk": ens_test_m["qwk"],
                "test_macro_f1": ens_test_m["macro_f1"],
                "test_accuracy": ens_test_m["accuracy"],
                "test_mae": ens_test_m["mae"],
            }
        )
        (outputs_dir / "cv5_summary.json").write_text(json.dumps(cv5_summary, indent=2), encoding="utf-8")

    full_summary = {
        "version": 2,
        "winning_loss_mode": winner_mode,
        "winning_loss_variant": winner_loss,
        "heteroscedastic_coral": winner_het,
        "backbone": cfg["vision"]["backbone"],
        "best_hyperparameters": best_hp,
        "table": ablation_table,
        "details": ablation_details,
        "cv5": cv5_summary,
    }
    (outputs_dir / "ablation_results.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    (outputs_dir / "ablation_table.md").write_text(_format_ablation_markdown(ablation_table), encoding="utf-8")
    return full_summary


def main():
    parser = argparse.ArgumentParser(description="Run PetFinder v2 training, Hyperband, ablations, and 5-fold CV.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "loss_compare", "hyperband", "ablations", "cv5", "all"],
        default="smoke",
    )
    parser.add_argument("--tfrecords-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--outputs-dir", type=str, default=None)
    parser.add_argument("--tuner-dir", type=str, default="tuner_dir")
    parser.add_argument("--glove-path", type=str, default=None)
    parser.add_argument("--no-imagenet", action="store_true")
    parser.add_argument("--cache", action="store_true")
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
        glove_path=Path(args.glove_path) if args.glove_path else None,
        cache_datasets=args.cache,
    )
    print(json.dumps(result.get("table", result), indent=2))


if __name__ == "__main__":
    main()
