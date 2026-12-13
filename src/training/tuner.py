import json
from pathlib import Path

import keras
import keras_tuner as kt

from src.models.multimodal import build_multimodal_model, set_backbone_unfreeze
from src.training.trainer import compile_for_mode


class MultimodalHyperModel(kt.HyperModel):
    def __init__(self, cfg, train_df, steps_per_epoch, glove_index=None, max_epochs=5, weights="imagenet"):
        self.cfg = cfg
        self.train_df = train_df
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.glove_index = glove_index
        self.max_epochs = int(max_epochs)
        self.weights = weights

    def build(self, hp):
        tab_units = hp.Choice("tabular_units", [128, 160, 224])
        vis_proj = hp.Choice("vision_proj_dim", [128, 160, 224])
        fus_units = hp.Choice("fusion_units", [128, 160, 256])
        drop = hp.Float("dropout_rate", 0.25, 0.45, step=0.05)
        mc_drop = hp.Float("mc_dropout_rate", 0.25, 0.45, step=0.05)
        lr = hp.Float("learning_rate", 4e-4, 1.4e-3, sampling="log")
        unfreeze = hp.Choice("unfreeze_top_layers", [0, 20, 40])

        model, backbone_names = build_multimodal_model(
            self.cfg,
            self.train_df,
            target_mode="coral",
            weights=self.weights,
            glove_index=self.glove_index,
            tabular_units=tab_units,
            vision_proj_dim=vis_proj,
            fusion_units=fus_units,
            dropout_rate=drop,
            mc_dropout_rate=mc_drop,
        )
        eff_lr = lr
        if unfreeze > 0:
            set_backbone_unfreeze(model, backbone_names, unfreeze)
            eff_lr = lr * 0.25

        compile_for_mode(
            model,
            target_mode="coral",
            lr=eff_lr,
            total_steps=self.steps_per_epoch * self.max_epochs,
            weight_decay=float(self.cfg["training"]["weight_decay"]),
            clipnorm=float(self.cfg["training"]["clipnorm"]),
        )
        return model


def run_hyperband_search(
    cfg,
    train_df,
    train_ds,
    val_ds,
    glove_index=None,
    directory="tuner_dir",
    project_name="petfinder_v4s_hyperband",
    max_epochs=5,
    factor=3,
    weights="imagenet",
):
    steps_per_epoch = sum(1 for _ in train_ds)
    hypermodel = MultimodalHyperModel(
        cfg=cfg,
        train_df=train_df,
        steps_per_epoch=steps_per_epoch,
        glove_index=glove_index,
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
        keras.callbacks.EarlyStopping(
            monitor="val_ordinal_pearson", mode="max", patience=2, restore_best_weights=True
        )
    ]
    tuner.search(train_ds, validation_data=val_ds, callbacks=callbacks, shuffle=False, verbose=2)

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_trial = tuner.oracle.get_best_trials(num_trials=1)[0]
    summary = {
        "best_val_ordinal_pearson": round(float(best_trial.score), 4),
        "best_hyperparameters": best_hp.values,
        "total_trials": len(tuner.oracle.trials),
    }

    out_path = Path(directory) / project_name / "best_hyperparameters.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
