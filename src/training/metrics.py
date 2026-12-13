import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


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


def expected_ordinal_score(class_probs):
    weights = np.arange(class_probs.shape[-1], dtype=np.float32)
    return np.sum(class_probs * weights, axis=-1)


def quadratic_weighted_kappa(y_true, y_pred):
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


class OptimizedRounder:
    """Fits monotonic thresholds on validation scores using Powell + Nelder-Mead to maximize QWK."""

    def __init__(self, initial_thresholds=None):
        self.thresholds = np.array(
            initial_thresholds if initial_thresholds is not None else [0.5, 1.5, 2.5, 3.5],
            dtype=np.float64,
        )

    def _apply(self, scores, coef):
        return np.digitize(scores, np.sort(coef)).astype(np.int32)

    def fit(self, scores, y_true):
        scores_arr = np.asarray(scores, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int32)

        def loss(coef):
            return -quadratic_weighted_kappa(y_arr, self._apply(scores_arr, coef))

        counts = np.bincount(y_arr, minlength=5).astype(np.float64)
        cum_priors = np.cumsum(counts)[:-1] / max(1.0, counts.sum())
        quantile_init = np.quantile(scores_arr, np.clip(cum_priors, 0.01, 0.99))

        best_coef = quantile_init
        best_score = -loss(best_coef)
        for init in (quantile_init, self.thresholds):
            for method in ("Powell", "Nelder-Mead"):
                res = minimize(loss, init, method=method, options={"maxiter": 600})
                cand = np.sort(res.x)
                cand_score = -loss(cand)
                if cand_score > best_score:
                    best_score = cand_score
                    best_coef = cand

        self.thresholds = best_coef
        return self

    def predict(self, scores):
        return self._apply(np.asarray(scores, dtype=np.float64), self.thresholds)


def classification_metrics(y_true, y_pred, num_classes=5):
    labels = list(range(num_classes))
    return {
        "qwk": round(quadratic_weighted_kappa(y_true, y_pred), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def mc_uncertainty_stats(mc_class_probs):
    """Compute predictive entropy, epistemic MI (BALD), and 95% ordinal CI from (T, N, K) passes."""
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
    coverages=(1.0, 0.9, 0.85, 0.8, 0.7, 0.6),
):
    order = np.argsort(uncertainty)
    n = len(y_true)
    points = []
    for cov in coverages:
        k = max(2, int(round(cov * n)))
        keep = order[:k]
        points.append(
            {
                "coverage": round(k / n, 4),
                "n_samples": k,
                "qwk": round(quadratic_weighted_kappa(y_true[keep], y_pred[keep]), 4),
                "accuracy": round(float(accuracy_score(y_true[keep], y_pred[keep])), 4),
                "uncertainty_cutoff": round(float(uncertainty[keep[-1]]), 4),
            }
        )
    return points
