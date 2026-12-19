import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score


def coral_to_class_probs(cum_probs):
    p = np.clip(np.asarray(cum_probs, dtype=np.float64), 0.0, 1.0)
    p = np.minimum.accumulate(p, axis=-1)
    ones = np.ones((*p.shape[:-1], 1), dtype=np.float64)
    zeros = np.zeros((*p.shape[:-1], 1), dtype=np.float64)
    padded = np.concatenate([ones, p, zeros], axis=-1)
    probs = np.clip(padded[..., :-1] - padded[..., 1:], 0.0, 1.0)
    denom = np.clip(probs.sum(axis=-1, keepdims=True), 1e-12, None)
    return (probs / denom).astype(np.float32)


def outputs_to_class_probs(raw_outputs, target_mode):
    arr = np.asarray(raw_outputs, dtype=np.float32)
    if target_mode == "coral":
        return coral_to_class_probs(arr)
    if target_mode == "softmax":
        denom = np.clip(arr.sum(axis=-1, keepdims=True), 1e-12, None)
        return (arr / denom).astype(np.float32)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def class_probs_to_cum_probs(class_probs):
    """Derive cumulative probabilities P(y >= 1..K-1) from (N, K) class probabilities."""
    p = np.asarray(class_probs, dtype=np.float64)
    # P(y >= k) = 1 - sum_{j < k} p_j
    cdf = np.cumsum(p, axis=-1)[..., :-1]
    return np.clip(1.0 - cdf, 0.0, 1.0).astype(np.float32)


def expected_ordinal_score(class_probs):
    weights = np.arange(class_probs.shape[-1], dtype=np.float32)
    return np.sum(class_probs * weights, axis=-1)


def quadratic_weighted_kappa(y_true, y_pred):
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


class OptimizedRounder:
    """Fits monotonic thresholds via Powell + Nelder-Mead with gentle prior regularization."""

    def __init__(self, initial_thresholds=None, prior_reg=0.04):
        self.thresholds = np.array(
            initial_thresholds if initial_thresholds is not None else [0.5, 1.5, 2.5, 3.5],
            dtype=np.float64,
        )
        self.prior_reg = float(prior_reg)

    def _apply(self, scores, coef):
        return np.digitize(scores, np.sort(coef)).astype(np.int32)

    def fit(self, scores, y_true):
        scores_arr = np.asarray(scores, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int32)

        counts = np.bincount(y_arr, minlength=5).astype(np.float64)
        true_priors = counts / max(1.0, counts.sum())
        cum_priors = np.cumsum(true_priors)[:-1]
        quantile_init = np.quantile(scores_arr, np.clip(cum_priors, 0.01, 0.99))

        lo, hi = float(np.quantile(scores_arr, 0.005)), float(np.quantile(scores_arr, 0.995))

        def objective(coef):
            c = np.sort(np.clip(coef, lo, hi))
            preds = self._apply(scores_arr, c)
            qwk = quadratic_weighted_kappa(y_arr, preds)
            if self.prior_reg <= 0.0:
                return -qwk
            pred_priors = np.bincount(preds, minlength=5).astype(np.float64) / max(1, len(preds))
            # Gentle L2 drift penalty stops Optimizer from collapsing Tier 3 into Tier 2.
            drift = float(np.sum((pred_priors - true_priors) ** 2))
            return -(qwk - self.prior_reg * drift)

        best_coef = quantile_init
        best_val = objective(best_coef)
        for init in (quantile_init, self.thresholds):
            for method in ("Powell", "Nelder-Mead"):
                res = minimize(objective, init, method=method, options={"maxiter": 600})
                cand = np.sort(np.clip(res.x, lo, hi))
                val = objective(cand)
                if val < best_val:
                    best_val = val
                    best_coef = cand

        self.thresholds = best_coef
        return self

    def predict(self, scores):
        return self._apply(np.asarray(scores, dtype=np.float64), self.thresholds)


def classification_metrics(y_true, y_pred, num_classes=5):
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    labels = list(range(num_classes))
    return {
        "qwk": round(quadratic_weighted_kappa(y_t, y_p), 4),
        "macro_f1": round(float(f1_score(y_t, y_p, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
        "mae": round(float(np.abs(y_t - y_p).mean()), 4),
        "rmse": round(float(np.sqrt(np.mean((y_t - y_p) ** 2))), 4),
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=labels).tolist(),
    }


def ordinal_roc_metrics(y_true, mean_probs, cum_probs=None):
    y_t = np.asarray(y_true, dtype=np.int32)
    probs = np.asarray(mean_probs, dtype=np.float64)
    c_probs = (
        np.asarray(cum_probs, dtype=np.float64)
        if cum_probs is not None
        else class_probs_to_cum_probs(probs)
    )
    ovr = []
    for k in range(probs.shape[-1]):
        yb = (y_t == k).astype(int)
        if 0 < yb.sum() < len(yb):
            ovr.append(float(roc_auc_score(yb, probs[:, k])))
    ord_aucs = []
    for k in range(c_probs.shape[-1]):
        yb = (y_t >= (k + 1)).astype(int)
        if 0 < yb.sum() < len(yb):
            ord_aucs.append(float(roc_auc_score(yb, c_probs[:, k])))
    return {
        "ovr_macro_roc_auc": round(float(np.mean(ovr)), 4) if ovr else None,
        "coral_mean_roc_auc": round(float(np.mean(ord_aucs)), 4) if ord_aucs else None,
        "ovr_per_class_auc": [round(x, 4) for x in ovr],
        "coral_per_threshold_auc": [round(x, 4) for x in ord_aucs],
    }


def mc_uncertainty_stats(mc_class_probs):
    """Compute predictive entropy, epistemic MI (BALD), score std, and 95% CI from (T, N, K) passes."""
    eps = 1e-12
    probs = np.clip(np.asarray(mc_class_probs, dtype=np.float64), eps, 1.0)
    mean_probs = probs.mean(axis=0)
    total_entropy = -np.sum(mean_probs * np.log(np.clip(mean_probs, eps, 1.0)), axis=-1)
    expected_entropy = -np.sum(probs * np.log(probs), axis=-1).mean(axis=0)
    epistemic_mi = np.maximum(0.0, total_entropy - expected_entropy)

    pass_scores = expected_ordinal_score(probs)
    return {
        "mean_probs": mean_probs.astype(np.float32),
        "entropy": total_entropy.astype(np.float32),
        "epistemic_mi": epistemic_mi.astype(np.float32),
        "expected_score": pass_scores.mean(axis=0).astype(np.float32),
        "score_std": pass_scores.std(axis=0).astype(np.float32),
        "ci_low": np.percentile(pass_scores, 2.5, axis=0).astype(np.float32),
        "ci_high": np.percentile(pass_scores, 97.5, axis=0).astype(np.float32),
    }


def selective_prediction_curve(
    y_true,
    y_pred,
    uncertainty,
    expected_score=None,
    coverages=(1.0, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5),
):
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    unc = np.asarray(uncertainty, dtype=np.float64)
    exp_s = np.asarray(expected_score, dtype=np.float64) if expected_score is not None else y_p.astype(np.float64)

    order = np.argsort(unc)
    n = len(y_t)
    points = []
    for cov in coverages:
        k = max(2, int(round(cov * n)))
        keep = order[:k]
        points.append(
            {
                "coverage": round(k / n, 4),
                "n_samples": k,
                "qwk": round(quadratic_weighted_kappa(y_t[keep], y_p[keep]), 4),
                "accuracy": round(float(accuracy_score(y_t[keep], y_p[keep])), 4),
                "mae": round(float(np.abs(y_t[keep] - y_p[keep]).mean()), 4),
                "rmse": round(float(np.sqrt(np.mean((y_t[keep] - y_p[keep]) ** 2))), 4),
                "score_mae": round(float(np.abs(y_t[keep] - exp_s[keep]).mean()), 4),
                "uncertainty_cutoff": round(float(unc[keep[-1]]), 4),
            }
        )
    return points


def evaluate_uncertainty_split(y_true, y_pred, expected_score, uncertainty, threshold):
    """Honest uncertainty audit: checks MAE, RMSE, accuracy, and error correlation alongside QWK."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    exp_s = np.asarray(expected_score, dtype=np.float64)
    unc = np.asarray(uncertainty, dtype=np.float64)

    confident = unc <= float(threshold)
    flagged = ~confident
    abs_err = np.abs(y_t - exp_s)
    corr_err = float(np.corrcoef(unc, abs_err)[0, 1]) if np.std(unc) > 1e-12 else 0.0

    def _slice_stats(mask):
        if mask.sum() < 2:
            return {"n": int(mask.sum()), "qwk": None, "accuracy": None, "mae": None, "rmse": None}
        return {
            "n": int(mask.sum()),
            "qwk": round(quadratic_weighted_kappa(y_t[mask], y_p[mask]), 4),
            "accuracy": round(float(accuracy_score(y_t[mask], y_p[mask])), 4),
            "mae": round(float(np.abs(y_t[mask] - y_p[mask]).mean()), 4),
            "rmse": round(float(np.sqrt(np.mean((y_t[mask] - y_p[mask]) ** 2))), 4),
        }

    c_stats = _slice_stats(confident)
    f_stats = _slice_stats(flagged)
    return {
        "confident_fraction": round(float(confident.mean()), 4),
        "flagged_fraction": round(float(flagged.mean()), 4),
        "corr_uncertainty_abs_error": round(corr_err, 4),
        "confident_qwk": c_stats["qwk"],
        "flagged_qwk": f_stats["qwk"],
        "confident_mae": c_stats["mae"],
        "flagged_mae": f_stats["mae"],
        "confident_rmse": c_stats["rmse"],
        "flagged_rmse": f_stats["rmse"],
        "confident_accuracy": c_stats["accuracy"],
        "flagged_accuracy": f_stats["accuracy"],
    }
