import json
from pathlib import Path

import keras
import keras_tuner as kt

from src.models.multimodal import build_multimodal_model, set_backbone_unfreeze
from src.training.trainer import DeterministicEvalCallback, compile_for_mode


class MultimodalHyperModel(kt.HyperModel):
    def __init__(
        self,
        cfg,
        train_df,
        steps_per_epoch,
        target_mode="coral",
        loss_variant="hybrid",
        heteroscedastic=True,
        glove_index=None,
        backbone_name=None,
        max_epochs=8,
        weights="imagenet",
    ):
        self.cfg = cfg
        self.train_df = train_df
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.target_mode = target_mode
        self.loss_variant = loss_variant
        self.heteroscedastic = bool(heteroscedastic)
        self.glove_index = glove_index
        self.backbone_name = backbone_name
        self.max_epochs = int(max_epochs)
        self.weights = weights

    def build(self, hp):
        tab_units = hp.Choice("tabular_units", [128, 160, 224])
        vis_proj = hp.Choice("vision_proj_dim", [128, 160, 224])
        fus_units = hp.Choice("fusion_units", [128, 160, 256])
        drop = hp.Float("dropout_rate", 0.25, 0.50, step=0.05)
        mc_drop = hp.Float("mc_dropout_rate", 0.20, 0.45, step=0.05)
        lr = hp.Float("learning_rate", 3e-4, 2.0e-3, sampling="log")
        unfreeze = hp.Choice("unfreeze_top_layers", [0, 25, 50])

        model, backbone_ref = build_multimodal_model(
            self.cfg,
            self.train_df,
            target_mode=self.target_mode,
            heteroscedastic=self.heteroscedastic,
            weights=self.weights,
            glove_index=self.glove_index,
            backbone_name=self.backbone_name,
            tabular_units=tab_units,
            vision_proj_dim=vis_proj,
            fusion_units=fus_units,
            dropout_rate=drop,
            mc_dropout_rate=mc_drop,
        )
        eff_lr = lr * 0.25 if unfreeze > 0 else lr
        if unfreeze > 0:
            set_backbone_unfreeze(model, backbone_ref, unfreeze)

        compile_for_mode(
            model,
            target_mode=self.target_mode,
            lr=eff_lr,
            total_steps=self.steps_per_epoch * self.max_epochs,
            weight_decay=float(self.cfg["training"]["weight_decay"]),
            clipnorm=float(self.cfg["training"]["clipnorm"]),
            cfg=self.cfg,
            loss_variant=self.loss_variant,
        )
        return model


def run_hyperband_search(
    cfg,
    train_df,
    train_ds,
    val_ds,
    target_mode="coral",
    loss_variant="hybrid",
    heteroscedastic=True,
    glove_index=None,
    backbone_name=None,
    directory="tuner_dir",
    project_name="petfinder_v2_hyperband",
    max_epochs=8,
    factor=3,
    weights="imagenet",
):
    steps_per_epoch = sum(1 for _ in train_ds)
    hypermodel = MultimodalHyperModel(
        cfg=cfg,
        train_df=train_df,
        steps_per_epoch=steps_per_epoch,
        target_mode=target_mode,
        loss_variant=loss_variant,
        heteroscedastic=heteroscedastic,
        glove_index=glove_index,
        backbone_name=backbone_name,
        max_epochs=max_epochs,
        weights=weights,
    )

    tuner = kt.Hyperband(
        hypermodel,
        objective=kt.Objective("val_ordinal_pearson", direction="max"),
        max_epochs=max_epochs,
        factor=factor,
        hyperband_iterations=1,
        directory=str(directory),
        project_name=project_name,
        overwrite=False,
        seed=int(cfg["project"]["seed"]),
    )
    callbacks = [
        DeterministicEvalCallback(),
        keras.callbacks.EarlyStopping(
            monitor="val_ordinal_pearson", mode="max", patience=3, restore_best_weights=True
        ),
    ]
    tuner.search(train_ds, validation_data=val_ds, callbacks=callbacks, shuffle=False, verbose=2)

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_trial = tuner.oracle.get_best_trials(num_trials=1)[0]

    trials_out = []
    for trial_id, trial in sorted(tuner.oracle.trials.items()):
        hp_vals = dict(trial.hyperparameters.values)
        raw_lr = float(hp_vals.get("learning_rate", 0.0))
        unf = int(hp_vals.get("unfreeze_top_layers", 0))
        hp_vals["effective_learning_rate"] = raw_lr * 0.25 if unf > 0 else raw_lr
        trials_out.append(
            {
                "trial_id": str(trial_id),
                "score": round(float(trial.score), 4) if trial.score is not None else None,
                "hp": hp_vals,
            }
        )

    summary = {
        "backbone": backbone_name or cfg["vision"]["backbone"],
        "target_mode": target_mode,
        "loss_variant": loss_variant,
        "best_val_ordinal_pearson": round(float(best_trial.score), 4),
        "best_hyperparameters": dict(best_hp.values),
        "total_trials": len(trials_out),
        "trials": trials_out,
    }

    out_path = Path(directory) / project_name / "best_hyperparameters.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
