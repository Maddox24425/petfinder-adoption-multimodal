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
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    mm_hist = details["multimodal"]["history"]
    s1 = mm_hist.get("stage1_val_ordinal_pearson", [])
    s2 = mm_hist.get("stage2_val_ordinal_pearson", [])
    s1_x = list(range(1, len(s1) + 1))
    s2_x = list(range(len(s1) + 1, len(s1) + len(s2) + 1))

    axes[0].plot(s1_x, s1, marker="o", linewidth=2.2, color=TEAL, label="Stage 1 (Frozen Backbone)")
    if s2:
        axes[0].plot(
            [s1_x[-1]] + s2_x,
            [s1[-1]] + s2,
            marker="s",
            linewidth=2.2,
            color=AMBER,
            label="Stage 2 (Top Non-BN Unfrozen, lr=3e-5)",
        )
        axes[0].axvline(len(s1) + 0.5, color=SLATE, linestyle=":", linewidth=1.4, label="Unfreeze Transition")
    best_all = max(s1 + s2)
    best_ep = (s1 + s2).index(best_all) + 1
    axes[0].annotate(
        f"Peak: {best_all:.4f}\n(Epoch {best_ep})",
        xy=(best_ep, best_all),
        xytext=(best_ep - 0.3, best_all - 0.042),
        arrowprops={"arrowstyle": "->", "color": SLATE},
        fontsize=9,
        fontweight="bold",
        color=SLATE,
    )
    axes[0].set_title("Full Multimodal Two-Stage Fine-Tuning Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Ordinal Pearson r")
    axes[0].legend(loc="lower right", frameon=True)

    series = [
        ("Full Multimodal", details["multimodal"]["history"], TEAL, "-"),
        ("Tabular-only (Sequential)", details["tabular"]["history"], INDIGO, "--"),
        ("Vision-only (EffNetV2S)", details["vision"]["history"], AMBER, "-."),
        ("Text-only (GloVe+BiLSTM)", details["text"]["history"], CORAL, ":"),
    ]
    for label, hist, color, ls in series:
        vals = hist.get("stage1_val_ordinal_pearson", []) + hist.get("stage2_val_ordinal_pearson", [])
        if vals:
            axes[1].plot(range(1, len(vals) + 1), vals, marker=".", linewidth=2.0, linestyle=ls, color=color, label=label)
    axes[1].set_title("Validation Learning Curves Across All 4 Modalities")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Ordinal Pearson r")
    axes[1].legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_hyperband_trials(hb_data: dict, out_path: Path) -> None:
    trials = sorted(
        [t for t in hb_data.get("trials", []) if t.get("score") is not None],
        key=lambda t: t["score"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    labels = [
        f"T{t['trial_id']} (ep={t['hp'].get('tuner/epochs')}, unf={t['hp'].get('unfreeze_top_layers')})"
        for t in trials
    ]
    scores = [t["score"] for t in trials]
    colors = [TEAL if i == len(trials) - 1 else "#94a3b8" for i in range(len(trials))]
    bars = axes[0].barh(labels, scores, color=colors)
    for bar, s in zip(bars, scores):
        axes[0].text(s + 0.004, bar.get_y() + bar.get_height() / 2, f"{s:.4f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0.25, max(scores) + 0.045)
    axes[0].set_xlabel("Validation Ordinal Pearson r")
    axes[0].set_title("KerasTuner Hyperband: All 10 Trials Ranked")

    for unf, marker, color in [(0, "o", TEAL), (20, "s", AMBER), (40, "^", CORAL)]:
        sub = [t for t in trials if int(t["hp"].get("unfreeze_top_layers", 0)) == unf]
        if sub:
            lrs = [t["hp"]["learning_rate"] for t in sub]
            sc = [t["score"] for t in sub]
            axes[1].scatter(lrs, sc, s=95, marker=marker, color=color, edgecolor="white", linewidth=0.8, label=f"Stage-1 Unfreeze={unf}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Initial Learning Rate (log scale)")
    axes[1].set_ylabel("Validation Ordinal Pearson r")
    axes[1].set_title("Hyperparameter Effect: LR & Unfreezing Depth")
    axes[1].legend(frameon=True)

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
    axes[0].set_title("Held-Out Test Confusion Matrix (Recall % + Raw Counts)")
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
    axes[1].set_title(f"CORAL Cumulative Ordinal ROC (Mean AUC = {np.mean(aucs_ord):.3f})")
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
    epistemic_mi = npz["epistemic_mi"]
    cum_probs = npz["mean_cum_probs"]
    ci_low = npz["ci_low"]
    ci_high = npz["ci_high"]
    ent_cut = float(cal["entropy_threshold"])

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6))

    # Panel A: Entropy distribution by error magnitude
    err = np.abs(y_true - y_pred)
    groups = [
        ("Exact Match (err = 0)", entropy[err == 0], TEAL),
        ("Adjacent Tier (err = 1)", entropy[err == 1], AMBER),
        ("Large Error (err >= 2)", entropy[err >= 2], CORAL),
    ]
    bins = np.linspace(float(np.percentile(entropy, 1)), float(np.percentile(entropy, 99.5)), 26)
    for label, vals, color in groups:
        axes[0, 0].hist(vals, bins=bins, density=True, alpha=0.42, color=color, label=f"{label} (mean={vals.mean():.2f})")
    axes[0, 0].axvline(ent_cut, color=SLATE, linestyle="--", linewidth=1.5, label=f"85% Shelter Flag ({ent_cut:.2f})")
    axes[0, 0].set_title("A. Predictive Entropy vs. Prediction Error Severity")
    axes[0, 0].set_xlabel("MC Dropout Predictive Entropy H(p)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8.3, frameon=True)

    # Panel B: Risk-Coverage Curve (Entropy vs Epistemic MI vs Random)
    cov_grid = np.linspace(1.0, 0.50, 11)
    qwk_ent, qwk_mi = [], []
    order_ent = np.argsort(entropy)
    order_mi = np.argsort(epistemic_mi)
    full_qwk = quadratic_weighted_kappa(y_true, y_pred)
    for cov in cov_grid:
        k = int(round(cov * len(y_true)))
        qwk_ent.append(quadratic_weighted_kappa(y_true[order_ent[:k]], y_pred[order_ent[:k]]))
        qwk_mi.append(quadratic_weighted_kappa(y_true[order_mi[:k]], y_pred[order_mi[:k]]))
    axes[0, 1].plot(cov_grid * 100, qwk_ent, marker="o", linewidth=2.2, color=TEAL, label="Ranked by Predictive Entropy")
    axes[0, 1].plot(cov_grid * 100, qwk_mi, marker="s", linewidth=1.8, linestyle="--", color=INDIGO, label="Ranked by Epistemic MI (BALD)")
    axes[0, 1].axhline(full_qwk, color="#94a3b8", linestyle=":", linewidth=1.5, label=f"Random / 100% Baseline ({full_qwk:.4f})")
    axes[0, 1].axvline(85.0, color=AMBER, linestyle="--", linewidth=1.4, label="Operating Point (85% Cov)")
    axes[0, 1].invert_xaxis()
    axes[0, 1].set_title("B. Selective Prediction Risk-Coverage Curve (Held-Out Test)")
    axes[0, 1].set_xlabel("Coverage (% Most Confident Profiles Retained)")
    axes[0, 1].set_ylabel("Held-Out Test QWK")
    axes[0, 1].legend(fontsize=8.2, frameon=True)

    # Panel C: Predicted Expected Ordinal Score vs True Tier + 95% CI width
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
    axes[1, 0].set_title(f"C. Ordinal Alignment Across True Tiers (Mean 95% CI Width = {ci_width:.2f})")
    axes[1, 0].legend(frameon=True)

    # Panel D: Cumulative CORAL Probability Calibration (Reliability Diagram)
    palette = [CORAL, AMBER, TEAL, INDIGO]
    for k, label in enumerate(["P(y >= 1)", "P(y >= 2)", "P(y >= 3)", "P(y >= 4)"]):
        y_bin = (y_true >= (k + 1)).astype(int)
        frac_pos, mean_pred = calibration_curve(y_bin, np.clip(cum_probs[:, k], 0.0, 1.0), n_bins=10, strategy="quantile")
        axes[1, 1].plot(mean_pred, frac_pos, marker="o", linewidth=1.9, color=palette[k], label=label)
    axes[1, 1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[1, 1].set_title("D. CORAL Cumulative Probability Calibration (Reliability)")
    axes[1, 1].set_xlabel("Mean Predicted Cumulative Probability")
    axes[1, 1].set_ylabel("Observed Positive Fraction")
    axes[1, 1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ablation_and_progression(ablation_data: dict, out_path: Path) -> None:
    rows = ablation_data["table"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    names = [r["model"].replace(" (GloVe+BiLSTM+Attn+TFIDF)", "\n(GloVe+BiLSTM+TFIDF)").replace(" (CORAL + Stage 2)", "\n(CORAL + Stage 2)") for r in rows]
    x = np.arange(len(rows))
    w = 0.21
    axes[0].bar(x - 1.5 * w, [r["val_qwk"] for r in rows], w, label="Val QWK", color="#0f766e")
    axes[0].bar(x - 0.5 * w, [r["test_qwk"] for r in rows], w, label="Test QWK", color="#d97706")
    axes[0].bar(x + 0.5 * w, [r["test_macro_f1"] for r in rows], w, label="Test Macro-F1", color="#4f46e5")
    axes[0].bar(x + 1.5 * w, [r["test_accuracy"] for r in rows], w, label="Test Accuracy", color="#64748b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=16, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.0, 0.52)
    axes[0].set_ylabel("Score")
    axes[0].set_title("4-Way Ablation + LightGBM Benchmark (Identical Split)")
    axes[0].legend(ncol=2, fontsize=8.2, frameon=True)

    milestones = [
        ("LGBM\n(Raw Init)", 0.3745),
        ("LGBM\n(Prior Init)", 0.4046),
        ("MM R1\nSoftmax", 0.4202),
        ("MM R1\nCORAL", 0.4268),
        ("MM V3\nStage 2 B0", 0.4298),
        ("MM V4\nGloVe+V2S", 0.4434),
        ("Final Tuned\nHyperband+S2", 0.4468),
    ]
    mx = np.arange(len(milestones))
    my = [m[1] for m in milestones]
    axes[1].plot(mx, my, marker="o", linewidth=2.4, markersize=8, color=TEAL)
    axes[1].fill_between(mx, 0.35, my, color=TEAL, alpha=0.10)
    for i, val in enumerate(my):
        axes[1].text(i, val + 0.0045, f"{val:.4f}", ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels([m[0] for m in milestones], fontsize=8.2)
    axes[1].set_ylim(0.35, 0.472)
    axes[1].set_ylabel("Validation QWK")
    axes[1].set_title("Iterative Engineering Progression on Validation Split")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_gradcam_gallery(cfg: dict, npz: dict, out_path: Path) -> None:
    splits_df = pd.read_parquet(resolve_path(cfg["paths"]["splits_path"]))
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    # Match TFRecord deterministic shard order (test_00 then test_01, written via idx % 2).
    n_test_shards = int(cfg["tfrecords"]["test_shards"])
    ordered_idx = []
    for s in range(n_test_shards):
        ordered_idx.extend(range(s, len(test_df), n_test_shards))
    test_ordered = test_df.iloc[ordered_idx].reset_index(drop=True)
    assert len(test_ordered) == len(npz["y_true"])

    test_ordered["pred"] = npz["y_pred"]
    test_ordered["entropy"] = npz["entropy"]
    has_img = test_ordered["has_image"] == 1.0

    # Pick 4 diverse real Held-Out Test cases: fast dog, slow dog, cat, and a high-uncertainty flagged case.
    picks = []
    queries = [
        ("Fast Adoption Dog", has_img & (test_ordered["Type"] == 1) & (test_ordered["AdoptionSpeed"] <= 1) & (test_ordered["pred"] <= 1)),
        ("Slow Adoption Dog", has_img & (test_ordered["Type"] == 1) & (test_ordered["AdoptionSpeed"] == 4) & (test_ordered["pred"] == 4)),
        ("Cat Profile", has_img & (test_ordered["Type"] == 2) & (test_ordered["AdoptionSpeed"] == test_ordered["pred"])),
        ("Flagged High-Uncertainty", has_img & (test_ordered["entropy"] >= np.quantile(npz["entropy"], 0.90))),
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

    fig, axes = plt.subplots(4, 2, figsize=(9.4, 14.2))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for r_idx, (case_title, row) in enumerate(picks):
            img_bytes = zf.read(f"train_images/{row['PetID']}-1.jpg")
            payload = row.to_dict()
            res = predictor.predict(payload, image_bytes=img_bytes, include_gradcam=True)

            orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            overlay = Image.open(io.BytesIO(base64.b64decode(res["gradcam_overlay_base64"]))).convert("RGB")

            axes[r_idx, 0].imshow(orig)
            axes[r_idx, 0].axis("off")
            species = "Dog" if int(row["Type"]) == 1 else "Cat"
            axes[r_idx, 0].set_title(
                f"{case_title} · {species}, {int(row['Age'])}m ({row['Breed1Name']})\n"
                f"True: Tier {int(row['AdoptionSpeed'])} ({SPEED_LABELS[int(row['AdoptionSpeed'])]})",
                fontsize=9.5,
            )

            flag_txt = "FLAGGED REVIEW" if res["uncertainty"]["low_confidence_flag"] else "Confident"
            axes[r_idx, 1].imshow(overlay)
            axes[r_idx, 1].axis("off")
            axes[r_idx, 1].set_title(
                f"Pred: Tier {res['predicted_tier']} ({res['predicted_label']}) | Score {res['expected_score']:.2f} "
                f"CI [{res['confidence_interval_95'][0]:.2f}, {res['confidence_interval_95'][1]:.2f}]\n"
                f"Entropy={res['uncertainty']['predictive_entropy']:.2f}, MI={res['uncertainty']['epistemic_mi']:.4f} · {flag_txt}",
                fontsize=9.2,
                color=CORAL if res["uncertainty"]["low_confidence_flag"] else TEAL,
            )

    fig.suptitle("Held-Out Test Grad-CAM Attribution & MC Dropout Uncertainty Gallery", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def generate_all_charts(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    plots_dir = outputs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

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
        ("gradcam_gallery.png", lambda p: plot_gradcam_gallery(cfg, npz, p)),
    ]
    for fname, fn in targets:
        out_path = plots_dir / fname
        fn(out_path)
        generated.append(str(out_path))
        print(f"Generated {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")
    return generated


if __name__ == "__main__":
    generate_all_charts()
