import gc
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src.models.layers import CoralHybridLoss, OrdinalPearson, SoftmaxOrdinalLoss
from src.models.multimodal import (
    set_backbone_unfreeze,
    set_mc_dropout_enabled,
    slice_encoder_and_head,
)
from src.training.metrics import (
    OptimizedRounder,
    class_probs_to_cum_probs,
    classification_metrics,
    evaluate_uncertainty_split,
    mc_uncertainty_stats,
    ordinal_roc_metrics,
    outputs_to_class_probs,
    selective_prediction_curve,
)


class DeterministicEvalCallback(keras.callbacks.Callback):
    """Disable MCDropout during validation in model.fit() so checkpointing is noise-free."""

    def on_test_begin(self, logs=None):
        set_mc_dropout_enabled(self.model, False)

    def on_test_end(self, logs=None):
        set_mc_dropout_enabled(self.model, True)


def build_optimizer(initial_lr, total_steps, weight_decay=1e-3, clipnorm=1.0):
    decay_steps = max(10, int(total_steps))
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=float(initial_lr),
        decay_steps=decay_steps,
        alpha=0.05,
    )
    return keras.optimizers.AdamW(
        learning_rate=schedule,
        weight_decay=float(weight_decay),
        clipnorm=float(clipnorm),
    )


def build_loss_fn(target_mode, cfg=None, loss_variant="hybrid"):
    tr = (cfg or {}).get("training", {})
    if target_mode == "coral":
        if loss_variant == "bce":
            return keras.losses.BinaryCrossentropy(from_logits=False)
        return CoralHybridLoss(
            huber_weight=float(tr.get("huber_weight", 0.25)),
            qwk_weight=float(tr.get("qwk_weight", 0.15)),
            tier0_bce_weight=float(tr.get("tier0_bce_weight", 1.4)),
        )
    if target_mode == "softmax":
        if loss_variant == "ce":
            return keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        return SoftmaxOrdinalLoss(emd_weight=0.6, label_smoothing=0.03)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def compile_for_mode(
    model,
    target_mode,
    lr,
    total_steps,
    weight_decay=4e-4,
    clipnorm=1.0,
    cfg=None,
    loss_variant="hybrid",
):
    optimizer = build_optimizer(lr, total_steps, weight_decay=weight_decay, clipnorm=clipnorm)
    loss = build_loss_fn(target_mode, cfg=cfg, loss_variant=loss_variant)
    metrics = [OrdinalPearson(target_mode=target_mode)]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)


def _decode_target_batch(y_batch, target_mode):
    arr = y_batch.numpy()
    if target_mode == "coral":
        return arr.sum(axis=-1).astype(np.int32)
    return arr.astype(np.int32)


def _slice_mc_views(model):
    """Slice deterministic heavy encoders from the lightweight stochastic_mlp_head submodel."""
    return slice_encoder_and_head(model)


def predict_mc_dropout(model, dataset, target_mode, mc_passes=40, seed=42):
    """Run T seeded MC Dropout passes with training=False so BatchNormalization stays frozen."""
    keras.utils.set_random_seed(int(seed))
    set_mc_dropout_enabled(model, True)
    views = _slice_mc_views(model)
    if views is not None:
        encoder, head = views
        embs_list = []
        ys = []
        for batch_x, batch_y in dataset:
            enc_out = encoder(batch_x, training=False)
            # Offload cached encoder outputs to CPU NumPy immediately so GPU VRAM never accumulates.
            if isinstance(enc_out, (list, tuple)):
                embs_list.append([t.numpy() for t in enc_out])
            else:
                embs_list.append([enc_out.numpy()])
            ys.append(_decode_target_batch(batch_y, target_mode))

        y_true = np.concatenate(ys, axis=0)
        n_tensors = len(embs_list[0])
        merged = [np.concatenate([b[i] for b in embs_list], axis=0) for i in range(n_tensors)]
        del embs_list
        head_input = merged[0] if n_tensors == 1 else merged

        raw_passes = np.stack(
            [head(head_input, training=False).numpy() for _ in range(mc_passes)],
            axis=0,
        )
        class_passes = outputs_to_class_probs(raw_passes, target_mode)
        stats = mc_uncertainty_stats(class_passes)
        stats["mean_cum_probs"] = (
            raw_passes.mean(axis=0).astype(np.float32)
            if target_mode == "coral"
            else class_probs_to_cum_probs(stats["mean_probs"])
        )
        return y_true, stats

    ys = []
    pass_batches = [[] for _ in range(mc_passes)]
    raw_batches = [[] for _ in range(mc_passes)]
    for batch_x, batch_y in dataset:
        ys.append(_decode_target_batch(batch_y, target_mode))
        for t in range(mc_passes):
            raw = model(batch_x, training=False).numpy()
            raw_batches[t].append(raw)
            pass_batches[t].append(outputs_to_class_probs(raw, target_mode))
    y_true = np.concatenate(ys, axis=0)
    stacked = np.stack([np.concatenate(b, axis=0) for b in pass_batches], axis=0)
    raw_stacked = np.stack([np.concatenate(b, axis=0) for b in raw_batches], axis=0)
    stats = mc_uncertainty_stats(stacked)
    stats["mean_cum_probs"] = (
        raw_stacked.mean(axis=0).astype(np.float32)
        if target_mode == "coral"
        else class_probs_to_cum_probs(stats["mean_probs"])
    )
    return y_true, stats


def train_and_evaluate(
    model,
    train_ds,
    val_ds,
    test_ds,
    cfg,
    run_name,
    target_mode="coral",
    loss_variant="hybrid",
    checkpoint_dir="artifacts",
    backbone_ref=None,
    stage1_epochs=None,
    stage2_epochs=None,
    stage1_lr=None,
    stage2_lr=None,
    unfreeze_top_layers=None,
    mc_passes=None,
    return_arrays=False,
):
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.keras"

    tr = cfg["training"]
    seed = int(cfg["project"]["seed"])
    s1_epochs = stage1_epochs if stage1_epochs is not None else int(tr["stage1_epochs"])
    s2_epochs = stage2_epochs if stage2_epochs is not None else int(tr["stage2_epochs"])
    s1_lr = stage1_lr if stage1_lr is not None else float(tr["stage1_lr"])
    s2_lr = stage2_lr if stage2_lr is not None else float(tr["stage2_lr"])
    unfreeze_n = unfreeze_top_layers if unfreeze_top_layers is not None else int(tr["unfreeze_top_layers"])
    weight_decay = float(tr["weight_decay"])
    clipnorm = float(tr["clipnorm"])
    patience = int(tr["early_stopping_patience"])
    n_mc = mc_passes if mc_passes is not None else int(cfg["inference"]["mc_passes"])

    monitor = "val_ordinal_pearson"
    mode = "max"
    steps_per_epoch = sum(1 for _ in train_ds)

    compile_for_mode(
        model,
        target_mode,
        s1_lr,
        max(1, steps_per_epoch * s1_epochs),
        weight_decay=weight_decay,
        clipnorm=clipnorm,
        cfg=cfg,
        loss_variant=loss_variant,
    )
    callbacks_s1 = [
        DeterministicEvalCallback(),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=monitor, mode=mode, save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience, restore_best_weights=True),
    ]
    hist_s1 = model.fit(
        train_ds, validation_data=val_ds, epochs=s1_epochs, callbacks=callbacks_s1, shuffle=False, verbose=2
    )

    s1_curve = [round(float(x), 4) for x in hist_s1.history.get(monitor, [])]
    best_s1 = max(s1_curve) if s1_curve else -1.0
    best_s1_epoch = (s1_curve.index(best_s1) + 1) if s1_curve else 0

    unfrozen_count = 0
    hist_s2 = None
    if backbone_ref and s2_epochs > 0 and unfreeze_n > 0:
        unfrozen_count = set_backbone_unfreeze(model, backbone_ref, unfreeze_n)
        compile_for_mode(
            model,
            target_mode,
            s2_lr,
            max(1, steps_per_epoch * s2_epochs),
            weight_decay=weight_decay,
            clipnorm=clipnorm,
            cfg=cfg,
            loss_variant=loss_variant,
        )
        callbacks_s2 = [
            DeterministicEvalCallback(),
            keras.callbacks.ModelCheckpoint(
                str(ckpt_path),
                monitor=monitor,
                mode=mode,
                save_best_only=True,
                initial_value_threshold=float(best_s1),
                verbose=0,
            ),
            keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience, restore_best_weights=True),
        ]
        hist_s2 = model.fit(
            train_ds, validation_data=val_ds, epochs=s2_epochs, callbacks=callbacks_s2, shuffle=False, verbose=2
        )

    if ckpt_path.exists():
        # Release training graph and optimizer state from GPU before loading the saved checkpoint.
        del model
        keras.backend.clear_session()
        gc.collect()
        model = keras.saving.load_model(ckpt_path, compile=False)

    y_val, val_mc = predict_mc_dropout(model, val_ds, target_mode=target_mode, mc_passes=n_mc, seed=seed)
    rounder = OptimizedRounder().fit(val_mc["expected_score"], y_val)
    val_preds = rounder.predict(val_mc["expected_score"])
    val_metrics = classification_metrics(y_val, val_preds)
    val_roc = ordinal_roc_metrics(y_val, val_mc["mean_probs"], val_mc["mean_cum_probs"])

    # Choose the uncertainty metric (entropy vs score_std vs epistemic_mi) that correlates best
    # with absolute ordinal error on Validation (strictly zero Test peeking!).
    val_abs_err = np.abs(y_val - val_mc["expected_score"])
    cand_uncs = {
        "entropy": val_mc["entropy"],
        "score_std": val_mc["score_std"],
        "epistemic_mi": val_mc["epistemic_mi"],
    }
    unc_corrs = {
        name: float(np.corrcoef(vals, val_abs_err)[0, 1]) if np.std(vals) > 1e-12 else -1.0
        for name, vals in cand_uncs.items()
    }
    primary_unc_metric = max(unc_corrs, key=unc_corrs.get)

    q_cut = float(cfg["inference"]["low_confidence_quantile"])
    entropy_cutoff = float(np.quantile(val_mc["entropy"], q_cut))
    mi_cutoff = float(np.quantile(val_mc["epistemic_mi"], q_cut))
    score_std_cutoff = float(np.quantile(val_mc["score_std"], q_cut))
    primary_cutoff = float(np.quantile(cand_uncs[primary_unc_metric], q_cut))

    val_unc_audit = evaluate_uncertainty_split(
        y_val, val_preds, val_mc["expected_score"], cand_uncs[primary_unc_metric], primary_cutoff
    )

    report = {
        "run_name": run_name,
        "target_mode": target_mode,
        "loss_variant": loss_variant,
        "checkpoint": str(ckpt_path),
        "unfrozen_backbone_layers": unfrozen_count,
        "thresholds": [round(float(t), 4) for t in rounder.thresholds],
        "calibration": {
            "mc_passes": n_mc,
            "low_confidence_quantile": q_cut,
            "primary_uncertainty_metric": primary_unc_metric,
            "primary_uncertainty_threshold": round(primary_cutoff, 4),
            "val_uncertainty_error_corrs": {k: round(v, 4) for k, v in unc_corrs.items()},
            "entropy_threshold": round(entropy_cutoff, 4),
            "score_std_threshold": round(score_std_cutoff, 4),
            "epistemic_mi_threshold": round(mi_cutoff, 4),
        },
        "val": {
            **val_metrics,
            **val_roc,
            **val_unc_audit,
            "pearson": round(float(np.corrcoef(y_val, val_mc["expected_score"])[0, 1]), 4),
            "mean_entropy": round(float(val_mc["entropy"].mean()), 4),
            "mean_epistemic_mi": round(float(val_mc["epistemic_mi"].mean()), 4),
            "mean_score_std": round(float(val_mc["score_std"].mean()), 4),
            "risk_coverage": selective_prediction_curve(
                y_val,
                val_preds,
                cand_uncs[primary_unc_metric],
                expected_score=val_mc["expected_score"],
            ),
        },
        "history": {
            "stage1_best_epoch": best_s1_epoch,
            "stage1_best_val_ordinal_pearson": best_s1,
            f"stage1_{monitor}": s1_curve,
            f"stage2_{monitor}": (
                [round(float(x), 4) for x in hist_s2.history.get(monitor, [])] if hist_s2 else []
            ),
        },
    }

    arrays_out = {
        "val": {"y_true": y_val, "y_pred": val_preds, **val_mc},
    }

    if test_ds is not None:
        y_test, test_mc = predict_mc_dropout(
            model, test_ds, target_mode=target_mode, mc_passes=n_mc, seed=seed + 1
        )
        test_preds = rounder.predict(test_mc["expected_score"])
        test_metrics = classification_metrics(y_test, test_preds)
        test_roc = ordinal_roc_metrics(y_test, test_mc["mean_probs"], test_mc["mean_cum_probs"])
        test_unc_vals = test_mc[primary_unc_metric]
        test_unc_audit = evaluate_uncertainty_split(
            y_test, test_preds, test_mc["expected_score"], test_unc_vals, primary_cutoff
        )
        report["test"] = {
            **test_metrics,
            **test_roc,
            **test_unc_audit,
            "pearson": round(float(np.corrcoef(y_test, test_mc["expected_score"])[0, 1]), 4),
            "mean_entropy": round(float(test_mc["entropy"].mean()), 4),
            "mean_epistemic_mi": round(float(test_mc["epistemic_mi"].mean()), 4),
            "mean_score_std": round(float(test_mc["score_std"].mean()), 4),
            "risk_coverage": selective_prediction_curve(
                y_test,
                test_preds,
                test_unc_vals,
                expected_score=test_mc["expected_score"],
            ),
        }
        arrays_out["test"] = {"y_true": y_test, "y_pred": test_preds, **test_mc}

    if return_arrays:
        return report, arrays_out
    return report
