from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src.models.layers import OrdinalPearson
from src.models.multimodal import set_backbone_unfreeze
from src.training.metrics import (
    OptimizedRounder,
    classification_metrics,
    mc_uncertainty_stats,
    outputs_to_class_probs,
    quadratic_weighted_kappa,
    selective_prediction_curve,
)


def build_optimizer(initial_lr, total_steps, weight_decay=4e-4, clipnorm=1.0):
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


def compile_for_mode(model, target_mode, lr, total_steps, weight_decay=4e-4, clipnorm=1.0):
    optimizer = build_optimizer(lr, total_steps, weight_decay=weight_decay, clipnorm=clipnorm)
    if target_mode == "coral":
        loss = keras.losses.BinaryCrossentropy(from_logits=False)
        metrics = [OrdinalPearson()]
    elif target_mode == "softmax":
        loss = keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        metrics = ["accuracy"]
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)


def _decode_target_batch(y_batch, target_mode):
    arr = y_batch.numpy()
    if target_mode == "coral":
        return arr.sum(axis=-1).astype(np.int32)
    return arr.astype(np.int32)


def _slice_mc_views(model):
    layer_names = {layer.name for layer in model.layers}
    candidates = [
        ("fused_embedding", ["fusion_dense", "fusion_bn", "fusion_act", "fusion_mc_dropout", "output_head"]),
        ("vision_fused", ["vision_mcdrop", "output_head"]),
        ("desc_proj_act", ["text_mcdrop", "output_head"]),
    ]
    for anchor, tail in candidates:
        if anchor in layer_names and all(n in layer_names for n in tail):
            anchor_out = model.get_layer(anchor).output
            encoder = keras.Model(inputs=model.inputs, outputs=anchor_out)
            head_in = keras.Input(shape=(int(anchor_out.shape[-1]),), name=f"mc_head_in_{anchor}")
            x = head_in
            for name in tail:
                x = model.get_layer(name)(x)
            return encoder, keras.Model(inputs=head_in, outputs=x)
    return None


def predict_mc_dropout(model, dataset, target_mode, mc_passes=40):
    """Run T MC Dropout passes with training=False so BatchNormalization stays frozen."""
    views = _slice_mc_views(model)
    if views is not None:
        encoder, head = views
        embs = []
        ys = []
        for batch_x, batch_y in dataset:
            embs.append(encoder(batch_x, training=False))
            ys.append(_decode_target_batch(batch_y, target_mode))
        y_true = np.concatenate(ys, axis=0)
        all_emb = tf.concat(embs, axis=0)
        pass_probs = [
            outputs_to_class_probs(head(all_emb, training=False).numpy(), target_mode)
            for _ in range(mc_passes)
        ]
        return y_true, mc_uncertainty_stats(np.stack(pass_probs, axis=0))

    ys = []
    pass_batches = [[] for _ in range(mc_passes)]
    for batch_x, batch_y in dataset:
        ys.append(_decode_target_batch(batch_y, target_mode))
        for t in range(mc_passes):
            raw = model(batch_x, training=False).numpy()
            pass_batches[t].append(outputs_to_class_probs(raw, target_mode))
    y_true = np.concatenate(ys, axis=0)
    stacked = np.stack([np.concatenate(b, axis=0) for b in pass_batches], axis=0)
    return y_true, mc_uncertainty_stats(stacked)


def train_and_evaluate(
    model,
    train_ds,
    val_ds,
    test_ds,
    cfg,
    run_name,
    target_mode="coral",
    checkpoint_dir="artifacts",
    backbone_layer_names=None,
    stage1_epochs=None,
    stage2_epochs=None,
    stage1_lr=None,
    stage2_lr=None,
    unfreeze_top_layers=None,
    mc_passes=None,
):
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.keras"

    tr = cfg["training"]
    s1_epochs = stage1_epochs if stage1_epochs is not None else int(tr["stage1_epochs"])
    s2_epochs = stage2_epochs if stage2_epochs is not None else int(tr["stage2_epochs"])
    s1_lr = stage1_lr if stage1_lr is not None else float(tr["stage1_lr"])
    s2_lr = stage2_lr if stage2_lr is not None else float(tr["stage2_lr"])
    unfreeze_n = unfreeze_top_layers if unfreeze_top_layers is not None else int(tr["unfreeze_top_layers"])
    weight_decay = float(tr["weight_decay"])
    clipnorm = float(tr["clipnorm"])
    patience = int(tr["early_stopping_patience"])
    n_mc = mc_passes if mc_passes is not None else int(cfg["inference"]["mc_passes"])

    monitor = "val_ordinal_pearson" if target_mode == "coral" else "val_loss"
    mode = "max" if target_mode == "coral" else "min"
    steps_per_epoch = sum(1 for _ in train_ds)

    compile_for_mode(model, target_mode, s1_lr, max(1, steps_per_epoch * s1_epochs), weight_decay, clipnorm)
    callbacks_s1 = [
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=monitor, mode=mode, save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience, restore_best_weights=True),
    ]
    hist_s1 = model.fit(
        train_ds, validation_data=val_ds, epochs=s1_epochs, callbacks=callbacks_s1, shuffle=False, verbose=2
    )

    unfrozen_count = 0
    hist_s2 = None
    if backbone_layer_names and s2_epochs > 0 and unfreeze_n > 0:
        unfrozen_count = set_backbone_unfreeze(model, backbone_layer_names, unfreeze_n)
        compile_for_mode(model, target_mode, s2_lr, max(1, steps_per_epoch * s2_epochs), weight_decay, clipnorm)
        best_s1 = (
            max(hist_s1.history[monitor]) if mode == "max" else min(hist_s1.history[monitor])
        )
        callbacks_s2 = [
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
        model = keras.saving.load_model(ckpt_path, compile=False)

    y_val, val_mc = predict_mc_dropout(model, val_ds, target_mode=target_mode, mc_passes=n_mc)
    rounder = OptimizedRounder().fit(val_mc["expected_score"], y_val)
    val_preds = rounder.predict(val_mc["expected_score"])
    val_metrics = classification_metrics(y_val, val_preds)

    q_cut = float(cfg["inference"]["low_confidence_quantile"])
    entropy_cutoff = float(np.quantile(val_mc["entropy"], q_cut))
    mi_cutoff = float(np.quantile(val_mc["epistemic_mi"], q_cut))

    report = {
        "run_name": run_name,
        "target_mode": target_mode,
        "checkpoint": str(ckpt_path),
        "unfrozen_backbone_layers": unfrozen_count,
        "thresholds": [round(float(t), 4) for t in rounder.thresholds],
        "calibration": {
            "mc_passes": n_mc,
            "low_confidence_quantile": q_cut,
            "entropy_threshold": round(entropy_cutoff, 4),
            "epistemic_mi_threshold": round(mi_cutoff, 4),
        },
        "val": {
            **val_metrics,
            "pearson": round(float(np.corrcoef(y_val, val_mc["expected_score"])[0, 1]), 4),
            "mean_entropy": round(float(val_mc["entropy"].mean()), 4),
            "mean_epistemic_mi": round(float(val_mc["epistemic_mi"].mean()), 4),
            "risk_coverage": selective_prediction_curve(y_val, val_preds, val_mc["entropy"]),
        },
        "history": {
            f"stage1_{monitor}": [round(float(x), 4) for x in hist_s1.history.get(monitor, [])],
            f"stage2_{monitor}": (
                [round(float(x), 4) for x in hist_s2.history.get(monitor, [])] if hist_s2 else []
            ),
        },
    }

    if test_ds is not None:
        y_test, test_mc = predict_mc_dropout(model, test_ds, target_mode=target_mode, mc_passes=n_mc)
        test_preds = rounder.predict(test_mc["expected_score"])
        test_metrics = classification_metrics(y_test, test_preds)
        confident = test_mc["entropy"] <= entropy_cutoff
        flagged = ~confident
        report["test"] = {
            **test_metrics,
            "pearson": round(float(np.corrcoef(y_test, test_mc["expected_score"])[0, 1]), 4),
            "mean_entropy": round(float(test_mc["entropy"].mean()), 4),
            "mean_epistemic_mi": round(float(test_mc["epistemic_mi"].mean()), 4),
            "confident_fraction": round(float(confident.mean()), 4),
            "confident_qwk": (
                round(quadratic_weighted_kappa(y_test[confident], test_preds[confident]), 4)
                if confident.sum() > 1
                else None
            ),
            "flagged_qwk": (
                round(quadratic_weighted_kappa(y_test[flagged], test_preds[flagged]), 4)
                if flagged.sum() > 1
                else None
            ),
            "risk_coverage": selective_prediction_curve(y_test, test_preds, test_mc["entropy"]),
        }

    return report
