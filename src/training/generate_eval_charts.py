import base64
import io
import json
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve

from src.config import load_config, resolve_path
from src.inference.predictor import PetAdoptionPredictor, SPEED_LABELS
from src.training.metrics import quadratic_weighted_kappa

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfaf8",
        "axes.edgecolor": "#d4cfc6",
        "axes.grid": True,
        "grid.color": "#e4dfd7",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    }
)

TEAL = "#0f766e"
AMBER = "#d97706"
SLATE = "#334155"
CORAL = "#dc2626"
INDIGO = "#4f46e5"
TIER_SHORT = ["0: Same Day", "1: 1-7d", "2: 8-30d", "3: 31-90d", "4: >100d"]


def plot_training_curves(ablation_data: dict, out_path: Path) -> None:
    details = ablation_data["details"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    mm_hist = details["multimodal"]["history"]
    s1 = mm_hist.get("stage1_val_ordinal_pearson", [])
    s2 = mm_hist.get("stage2_val_ordinal_pearson", [])
    s1_x = list(range(1, len(s1) + 1))
    s2_x = list(range(len(s1) + 1, len(s1) + len(s2) + 1))

    axes[0].plot(s1_x, s1, marker="o", linewidth=2.2, color=TEAL, label="Stage 1 (Frozen Backbone)")
    best_s1 = max(s1) if s1 else 0.0
    best_s1_ep = (s1.index(best_s1) + 1) if s1 else 1

    if s2:
        # Show the actual restored Stage-1 best checkpoint explicitly instead of misconnecting Epoch N -> N+1.
        axes[0].scatter([best_s1_ep], [best_s1], s=110, color=TEAL, edgecolor="black", zorder=5)
        axes[0].plot(
            [best_s1_ep, s2_x[0]],
            [best_s1, s2[0]],
            linestyle="--",
            linewidth=1.3,
            color="#64748b",
            label=f"Restore Best Stage-1 (Ep {best_s1_ep})",
        )
        axes[0].plot(
            s2_x,
            s2,
            marker="s",
            linewidth=2.2,
            color=AMBER,
            label="Stage 2 (Top Non-BN Unfrozen, lr=3e-5)",
        )
        axes[0].axvline(len(s1) + 0.5, color=SLATE, linestyle=":", linewidth=1.3)

    all_vals = s1 + s2
    best_all = max(all_vals)
    best_ep = all_vals.index(best_all) + 1
    axes[0].annotate(
        f"Peak: {best_all:.4f}\n(Epoch {best_ep})",
        xy=(best_ep, best_all),
        xytext=(min(best_ep - 1.7, max(1.5, len(s1) + 0.8)), best_all - 0.028),
        arrowprops={"arrowstyle": "->", "color": SLATE},
        fontsize=9,
        fontweight="bold",
        color=SLATE,
    )
    axes[0].set_title("Full Multimodal Two-Stage Fine-Tuning Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Ordinal Pearson r")
    axes[0].legend(loc="lower right", fontsize=8.3, frameon=True)

    series = [
        ("Full Multimodal", details["multimodal"]["history"], TEAL, "-"),
        ("Tabular-only (Sequential)", details["tabular"]["history"], INDIGO, "--"),
        ("Vision-only (Multi-Photo CNN)", details["vision"]["history"], AMBER, "-."),
        ("Text-only (GloVe+BiLSTM+TFIDF)", details["text"]["history"], CORAL, ":"),
    ]
    for label, hist, color, ls in series:
        vals = hist.get("stage1_val_ordinal_pearson", []) + hist.get("stage2_val_ordinal_pearson", [])
        if vals:
            axes[1].plot(range(1, len(vals) + 1), vals, marker=".", linewidth=2.0, linestyle=ls, color=color, label=label)
    axes[1].set_title("Validation Learning Curves Across All 4 Modalities")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Ordinal Pearson r")
    axes[1].legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_hyperband_trials(hb_data: dict, out_path: Path) -> None:
    trials = sorted(
        [t for t in hb_data.get("trials", []) if t.get("score") is not None],
        key=lambda t: t["score"],
    )
    fig_h = max(5.2, 0.28 * len(trials) + 1.4)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, fig_h))

    labels = [
        f"T{t['trial_id']} (ep={t['hp'].get('tuner/epochs')}, unf={t['hp'].get('unfreeze_top_layers')})"
        for t in trials
    ]
    scores = [t["score"] for t in trials]
    colors = [TEAL if i == len(trials) - 1 else "#94a3b8" for i in range(len(trials))]
    bars = axes[0].barh(labels, scores, color=colors)
    for bar, s in zip(bars, scores):
        axes[0].text(s + 0.0025, bar.get_y() + bar.get_height() / 2, f"{s:.4f}", va="center", fontsize=8.0)
    axes[0].set_xlim(max(0.0, min(scores) - 0.03), max(scores) + 0.032)
    axes[0].set_xlabel("Validation Ordinal Pearson r")
    axes[0].set_title(f"KerasTuner Hyperband: All {len(trials)} Trials Ranked")

    # Plot actual effective LR (accounting for 0.25x scaling when unfreeze > 0) and separate epoch brackets.
    max_ep = max(int(t["hp"].get("tuner/epochs", 1)) for t in trials)
    for unf, color in [(0, TEAL), (20, AMBER), (25, AMBER), (40, CORAL), (50, CORAL)]:
        sub = [t for t in trials if int(t["hp"].get("unfreeze_top_layers", 0)) == unf]
        if not sub:
            continue
        full_sub = [t for t in sub if int(t["hp"].get("tuner/epochs", 1)) == max_ep]
        short_sub = [t for t in sub if int(t["hp"].get("tuner/epochs", 1)) < max_ep]

        def _eff_lr(tr):
            if "effective_learning_rate" in tr["hp"]:
                return float(tr["hp"]["effective_learning_rate"])
            raw = float(tr["hp"]["learning_rate"])
            return raw * 0.25 if int(tr["hp"].get("unfreeze_top_layers", 0)) > 0 else raw

        if full_sub:
            axes[1].scatter(
                [_eff_lr(t) for t in full_sub],
                [t["score"] for t in full_sub],
                s=105,
                marker="o",
                color=color,
                edgecolor="black",
                linewidth=0.8,
                label=f"Unf={unf} ({max_ep} ep)",
            )
        if short_sub:
            axes[1].scatter(
                [_eff_lr(t) for t in short_sub],
                [t["score"] for t in short_sub],
                s=65,
                marker="^",
                color=color,
                alpha=0.55,
                label=f"Unf={unf} (short bracket)",
            )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Effective Learning Rate (log scale)")
    axes[1].set_ylabel("Validation Ordinal Pearson r")
    axes[1].set_title("Hyperband Effect: Effective LR, Unfreeze & Bracket")
    axes[1].legend(fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_and_per_class(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(5)), average=None, zero_division=0
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    im = axes[0].imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=0.7)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Row-Normalized Recall")
    axes[0].set_xticks(range(5))
    axes[0].set_yticks(range(5))
    axes[0].set_xticklabels(TIER_SHORT, rotation=20, ha="right")
    axes[0].set_yticklabels(TIER_SHORT)
    axes[0].set_xlabel("Predicted Tier")
    axes[0].set_ylabel("True Tier")
    axes[0].set_title(
        f"Held-Out Test Confusion Matrix (QWK={quadratic_weighted_kappa(y_true, y_pred):.4f})"
    )
    axes[0].grid(False)
    for i in range(5):
        for j in range(5):
            color = "white" if cm_norm[i, j] > 0.38 else "#1e293b"
            axes[0].text(j, i, f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})", ha="center", va="center", color=color, fontsize=8.5)

    x = np.arange(5)
    w = 0.26
    axes[1].bar(x - w, prec, w, label="Precision", color=TEAL)
    axes[1].bar(x, rec, w, label="Recall", color=AMBER)
    axes[1].bar(x + w, f1, w, label="F1 Score", color=INDIGO)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Tier {i}\n(n={support[i]})" for i in range(5)])
    axes[1].set_ylim(0.0, 0.72)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Per-Class Precision, Recall & F1 (Held-Out Test)")
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, mean_probs: np.ndarray, cum_probs: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    palette = [CORAL, AMBER, TEAL, INDIGO, SLATE]

    aucs_ovr = []
    for k in range(5):
        y_bin = (y_true == k).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, mean_probs[:, k])
        score = auc(fpr, tpr)
        aucs_ovr.append(score)
        axes[0].plot(fpr, tpr, linewidth=1.9, color=palette[k], label=f"{TIER_SHORT[k]} (AUC={score:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.0)
    axes[0].set_title(f"One-vs-Rest ROC Curves (Macro AUC = {np.mean(aucs_ovr):.3f})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    ord_labels = ["y >= 1 (Not Same Day)", "y >= 2 (> 7 Days)", "y >= 3 (> 30 Days)", "y >= 4 (> 100 Days)"]
    aucs_ord = []
    for k in range(4):
        y_bin = (y_true >= (k + 1)).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, cum_probs[:, k])
        score = auc(fpr, tpr)
        aucs_ord.append(score)
        axes[1].plot(fpr, tpr, linewidth=2.1, color=palette[k], label=f"{ord_labels[k]} (AUC={score:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.0)
    axes[1].set_title(f"Cumulative Ordinal ROC (Mean AUC = {np.mean(aucs_ord):.3f})")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_mc_uncertainty_diagnostics(npz: dict, cal: dict, out_path: Path) -> None:
    y_true = npz["y_true"]
    y_pred = npz["y_pred"]
    exp_score = npz["expected_score"]
    entropy = npz["entropy"]
    score_std = npz["score_std"]
    epistemic_mi = npz["epistemic_mi"]
    cum_probs = npz["mean_cum_probs"]
    ci_low = npz["ci_low"]
    ci_high = npz["ci_high"]

    primary_key = str(cal.get("primary_uncertainty_metric", "entropy"))
    primary_map = {"entropy": entropy, "score_std": score_std, "epistemic_mi": epistemic_mi}
    primary_unc = primary_map.get(primary_key, entropy)
    primary_cut = float(cal.get("primary_uncertainty_threshold", cal.get("entropy_threshold", 1.5)))
    actual_conf_pct = float((primary_unc <= primary_cut).mean() * 100.0)
    label_map = {
        "entropy": "Predictive Entropy H(p)",
        "score_std": "MC Expected-Score Std",
        "epistemic_mi": "Epistemic MI (BALD)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.8))

    # Panel A: Primary uncertainty distribution by error magnitude
    err = np.abs(y_true - y_pred)
    groups = [
        ("Exact Match (err = 0)", primary_unc[err == 0], TEAL),
        ("Adjacent Tier (err = 1)", primary_unc[err == 1], AMBER),
        ("Large Error (err >= 2)", primary_unc[err >= 2], CORAL),
    ]
    bins = np.linspace(float(np.percentile(primary_unc, 1)), float(np.percentile(primary_unc, 99.5)), 26)
    for label, vals, color in groups:
        if len(vals) > 0:
            axes[0, 0].hist(vals, bins=bins, density=True, alpha=0.42, color=color, label=f"{label} (mean={vals.mean():.3f})")
    axes[0, 0].axvline(
        primary_cut,
        color=SLATE,
        linestyle="--",
        linewidth=1.5,
        label=f"Review Cutoff ({primary_cut:.4f}, {actual_conf_pct:.1f}% kept)",
    )
    axes[0, 0].set_title(f"A. {label_map.get(primary_key, primary_key)} vs. Error Severity")
    axes[0, 0].set_xlabel(label_map.get(primary_key, primary_key))
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8.1, frameon=True)

    # Panel B: Dual Selective Prediction Risk-Coverage Curve (QWK + Honest Continuous MAE!)
    cov_grid = np.linspace(1.0, 0.50, 11)
    qwk_pri, mae_pri = [], []
    order_pri = np.argsort(primary_unc)
    full_qwk = quadratic_weighted_kappa(y_true, y_pred)
    full_mae = float(np.abs(y_true - exp_score).mean())
    for cov in cov_grid:
        k = int(round(cov * len(y_true)))
        keep = order_pri[:k]
        qwk_pri.append(quadratic_weighted_kappa(y_true[keep], y_pred[keep]))
        mae_pri.append(float(np.abs(y_true[keep] - exp_score[keep]).mean()))

    ax_l = axes[0, 1]
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(cov_grid * 100, qwk_pri, marker="o", linewidth=2.2, color=TEAL, label="Selective QWK (left ↑)")
    l2 = ax_r.plot(cov_grid * 100, mae_pri, marker="s", linewidth=2.0, linestyle="--", color=CORAL, label="Selective Score MAE (right ↓)")
    ax_l.axhline(full_qwk, color="#94a3b8", linestyle=":", linewidth=1.3)
    ax_l.axvline(actual_conf_pct, color=AMBER, linestyle="--", linewidth=1.3)
    ax_l.invert_xaxis()
    ax_l.set_title(f"B. Risk-Coverage (Full QWK={full_qwk:.4f}, Full MAE={full_mae:.4f})")
    ax_l.set_xlabel("Coverage (% Most Confident Profiles Retained)")
    ax_l.set_ylabel("Held-Out Test QWK", color=TEAL)
    ax_r.set_ylabel("Continuous Score MAE |y - E[y]|", color=CORAL)
    ax_r.grid(False)
    lines = l1 + l2
    ax_l.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=8.3, frameon=True)

    # Panel C: Predicted Expected Ordinal Score vs True Tier + 95% MC Epistemic CI width
    tier_scores = [exp_score[y_true == k] for k in range(5)]
    bp = axes[1, 0].boxplot(
        tier_scores,
        positions=range(5),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 2.0},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(TEAL)
        patch.set_alpha(0.75)
    means = [s.mean() for s in tier_scores]
    axes[1, 0].plot(range(5), means, marker="D", color=AMBER, linewidth=2.0, label="Tier Mean Expected Score")
    ci_width = float(np.mean(ci_high - ci_low))
    axes[1, 0].set_xticks(range(5))
    axes[1, 0].set_xticklabels(TIER_SHORT, rotation=15, ha="right")
    axes[1, 0].set_ylabel("Predicted Expected Score E[y]")
    axes[1, 0].set_title(f"C. Ordinal Alignment (Mean 95% MC Epistemic CI Width = {ci_width:.2f})")
    axes[1, 0].legend(frameon=True)

    # Panel D: Cumulative Ordinal Calibration (Reliability Diagram)
    palette = [CORAL, AMBER, TEAL, INDIGO]
    for k, label in enumerate(["P(y >= 1)", "P(y >= 2)", "P(y >= 3)", "P(y >= 4)"]):
        y_bin = (y_true >= (k + 1)).astype(int)
        frac_pos, mean_pred = calibration_curve(y_bin, np.clip(cum_probs[:, k], 0.0, 1.0), n_bins=10, strategy="quantile")
        axes[1, 1].plot(mean_pred, frac_pos, marker="o", linewidth=1.9, color=palette[k], label=label)
    axes[1, 1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[1, 1].set_title("D. Cumulative Probability Calibration (Reliability)")
    axes[1, 1].set_xlabel("Mean Predicted Cumulative Probability")
    axes[1, 1].set_ylabel("Observed Positive Fraction")
    axes[1, 1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ablation_and_progression(ablation_data: dict, out_path: Path) -> None:
    rows = ablation_data["table"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))

    def _short_label(name: str) -> str:
        replacements = [
            ("LightGBM Fair Tabular (Single Fold)", "LGBM Fair\n(1-Fold)"),
            ("LightGBM Fair Tabular (5-Fold CV)", "LGBM Fair\n(5-Fold CV)"),
            ("LightGBM Rich Serving-Safe (5-Fold CV)", "LGBM Rich\n(5-Fold CV)"),
            ("Tabular-only (Keras Sequential)", "Tabular\n(Keras Seq)"),
            ("Vision-only (Multi-Photo EfficientNetV2S)", "Vision\n(Multi-Photo)"),
            ("Text-only (GloVe 300d + BiLSTM + NormTFIDF)", "Text\n(GloVe300+BiLSTM)"),
            ("5-Fold Multimodal Keras Ensemble", "5-Fold MM\nEnsemble"),
            ("5-Fold Multimodal Keras Ensemble (HOML Ch 7)", "5-Fold MM\nEnsemble"),
        ]
        for old, new in replacements:
            if name == old:
                return new
        if "Served .keras" in name:
            return "Full MM v2\n(1-Fold .keras)"
        if "LightGBM Blend" in name:
            return "MM + LGBM\n(Served Blend)"
        if "LightGBM Stack" in name:
            return "5-Fold MM +\nLGBM Stack"
        return name

    names = [_short_label(r["model"]) for r in rows]
    x = np.arange(len(rows))
    w = 0.20
    axes[0].bar(x - 1.5 * w, [r["val_qwk"] for r in rows], w, label="Val / OOF QWK", color="#0f766e")
    axes[0].bar(x - 0.5 * w, [r["test_qwk"] for r in rows], w, label="Test QWK", color="#d97706")
    axes[0].bar(x + 0.5 * w, [r["test_macro_f1"] for r in rows], w, label="Test Macro-F1", color="#4f46e5")
    axes[0].bar(x + 1.5 * w, [r["test_accuracy"] for r in rows], w, label="Test Accuracy", color="#64748b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=24, ha="right", fontsize=8.1)
    axes[0].set_ylim(0.0, 0.56)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Ablation Study & Ensemble Benchmark (Same Held-Out Test)")
    axes[0].legend(ncol=2, fontsize=8.1, frameon=True)

    cv5 = ablation_data.get("cv5", {})
    mm_single = ablation_data["details"]["multimodal"]["test"]["qwk"]
    milestones = [
        ("v1 LGBM\nRef", 0.3583),
        ("v1 MM\n(Single)", 0.4066),
        ("v2 MM\n(.keras)", mm_single),
    ]
    if "single_plus_lgb_blend" in cv5:
        milestones.append(("v2 Served\nBlend", cv5["single_plus_lgb_blend"]["test"]["qwk"]))
    if "cv5_plus_lgb_stack" in cv5:
        milestones.append(("v2 5-Fold\n+LGBM Stack", cv5["cv5_plus_lgb_stack"]["test"]["qwk"]))

    mx = np.arange(len(milestones))
    my = [m[1] for m in milestones]
    axes[1].plot(mx, my, marker="o", linewidth=2.4, markersize=8, color=TEAL)
    ymin = max(0.30, min(my) - 0.025)
    axes[1].fill_between(mx, ymin, my, color=TEAL, alpha=0.10)
    for i, val in enumerate(my):
        axes[1].text(i, val + 0.0052, f"{val:.4f}", ha="center", fontsize=8.6, fontweight="bold", color=SLATE)
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels([m[0] for m in milestones], fontsize=8.3)
    axes[1].set_ylim(ymin, max(my) + 0.024)
    axes[1].set_ylabel("Untouched Held-Out Test QWK (N = 2,235)")
    axes[1].set_title("Held-Out Test Progression (v1 → v2)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_gradcam_gallery(cfg: dict, npz: dict, cal: dict, out_path: Path) -> None:
    splits_df = pd.read_parquet(resolve_path(cfg["paths"]["splits_path"]))
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    n_test_shards = int(cfg["tfrecords"].get("test_shards", 2))
    ordered_idx = []
    for s in range(n_test_shards):
        ordered_idx.extend(range(s, len(test_df), n_test_shards))
    test_ordered = test_df.iloc[ordered_idx].reset_index(drop=True)
    assert len(test_ordered) == len(npz["y_true"])

    primary_key = str(cal.get("primary_uncertainty_metric", "entropy"))
    test_ordered["pred"] = npz["y_pred"]
    test_ordered["unc"] = npz[primary_key] if primary_key in npz else npz["entropy"]
    has_img = test_ordered["has_image"] == 1.0

    picks = []
    queries = [
        (
            "Fast Adoption Dog",
            has_img
            & (test_ordered["Type"] == 1)
            & (test_ordered["AdoptionSpeed"] <= 1)
            & (test_ordered["pred"] <= 1)
            & (npz["expected_score"] <= 1.75),
        ),
        ("Slow Adoption Dog", has_img & (test_ordered["Type"] == 1) & (test_ordered["AdoptionSpeed"] == 4) & (test_ordered["pred"] == 4)),
        ("Cat Profile", has_img & (test_ordered["Type"] == 2) & (test_ordered["AdoptionSpeed"] == test_ordered["pred"])),
        ("Flagged High-Uncertainty", has_img & (test_ordered["unc"] >= np.quantile(test_ordered["unc"], 0.90))),
    ]
    used_ids = set()
    for title, mask in queries:
        sub = test_ordered[mask & (~test_ordered["PetID"].isin(used_ids))]
        if len(sub) == 0:
            sub = test_ordered[has_img & (~test_ordered["PetID"].isin(used_ids))]
        row = sub.iloc[0]
        used_ids.add(row["PetID"])
        picks.append((title, row))

    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    predictor = PetAdoptionPredictor(
        artifacts_dir / "multimodal_best.keras",
        artifacts_dir / "calibration.json",
    )
    zip_path = resolve_path(cfg["paths"]["zip_path"])

    fig, axes = plt.subplots(4, 2, figsize=(9.6, 14.4))
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = set(zf.namelist())
        for r_idx, (case_title, row) in enumerate(picks):
            pet_id = str(row["PetID"])
            photos = [
                zf.read(f"train_images/{pet_id}-{slot}.jpg")
                for slot in range(1, predictor.max_photos + 1)
                if f"train_images/{pet_id}-{slot}.jpg" in members
            ]
            payload = row.to_dict()
            res = predictor.predict(
                payload,
                image_bytes=photos[0],
                extra_images=photos[1:],
                include_gradcam=True,
            )

            orig = Image.open(io.BytesIO(photos[0])).convert("RGB")
            overlay = Image.open(io.BytesIO(base64.b64decode(res["gradcam_overlay_base64"]))).convert("RGB")

            axes[r_idx, 0].imshow(orig)
            axes[r_idx, 0].axis("off")
            species = "Dog" if int(row["Type"]) == 1 else "Cat"
            axes[r_idx, 0].set_title(
                f"{case_title} · {species}, {int(row['Age'])}m ({row['Breed1Name']})\n"
                f"True: Tier {int(row['AdoptionSpeed'])} ({SPEED_LABELS[int(row['AdoptionSpeed'])]}) · {len(photos)} photo(s)",
                fontsize=9.3,
            )

            flag_txt = "FLAGGED REVIEW" if res["uncertainty"]["low_confidence_flag"] else "Confident"
            dir_txt = f"cues -> {res.get('gradcam_direction', 'ordinal')} adoption"
            axes[r_idx, 1].imshow(overlay)
            axes[r_idx, 1].axis("off")
            axes[r_idx, 1].set_title(
                f"Pred: Tier {res['predicted_tier']} ({res['predicted_label']}) | E[y]={res['expected_score']:.2f} "
                f"CI [{res['confidence_interval_95'][0]:.2f}, {res['confidence_interval_95'][1]:.2f}]\n"
                f"H={res['uncertainty']['predictive_entropy']:.4f}, std={res['uncertainty']['score_std']:.3f} · {dir_txt} · {flag_txt}",
                fontsize=8.9,
                color=CORAL if res["uncertainty"]["low_confidence_flag"] else TEAL,
            )

    fig.suptitle(
        "Held-Out Test Deterministic Ordinal Grad-CAM & MC Uncertainty Gallery",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def generate_all_charts(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    plots_dir = outputs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy duplicate plots that contradicted the unified test_predictions.npz run.
    for stale in ("ablation_qwk.png", "risk_coverage.png", "confusion_matrix.png", "sample_gradcam.png"):
        p = plots_dir / stale
        if p.exists():
            p.unlink()

    ablation_data = json.loads((outputs_dir / "ablation_results.json").read_text(encoding="utf-8"))
    hb_data = json.loads((outputs_dir / "hyperband_summary.json").read_text(encoding="utf-8"))
    cal = json.loads((artifacts_dir / "calibration.json").read_text(encoding="utf-8"))
    npz = dict(np.load(outputs_dir / "test_predictions.npz"))

    generated = []
    targets = [
        ("training_curves.png", lambda p: plot_training_curves(ablation_data, p)),
        ("hyperband_trials.png", lambda p: plot_hyperband_trials(hb_data, p)),
        ("confusion_matrix_detailed.png", lambda p: plot_confusion_and_per_class(npz["y_true"], npz["y_pred"], p)),
        ("roc_curves.png", lambda p: plot_roc_curves(npz["y_true"], npz["mean_probs"], npz["mean_cum_probs"], p)),
        ("mc_uncertainty_diagnostics.png", lambda p: plot_mc_uncertainty_diagnostics(npz, cal, p)),
        ("ablation_and_progression.png", lambda p: plot_ablation_and_progression(ablation_data, p)),
        ("gradcam_gallery.png", lambda p: plot_gradcam_gallery(cfg, npz, cal, p)),
    ]
    for fname, fn in targets:
        out_path = plots_dir / fname
        fn(out_path)
        generated.append(str(out_path))
        print(f"Generated {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")
    return generated


if __name__ == "__main__":
    generate_all_charts()
