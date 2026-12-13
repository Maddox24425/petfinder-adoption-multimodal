import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import keras
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import tensorflow as tf

from src.config import load_config, resolve_path
from src.data.dataset import build_dataset, list_split_shards
from src.inference.predictor import PetAdoptionPredictor
from src.models.baselines import (
    build_tabular_baseline,
    build_text_baseline,
    build_vision_baseline,
)
from src.models.layers import AdditiveAttention, CoralOrdinalHead, MCDropout
from src.models.multimodal import build_multimodal_model, set_backbone_unfreeze
from src.training.metrics import coral_to_class_probs, mc_uncertainty_stats
from src.training.trainer import compile_for_mode


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def splits_df(cfg):
    return pd.read_parquet(resolve_path(cfg["paths"]["splits_path"]))


def test_rescuer_splits_are_disjoint(splits_df):
    train_r = set(splits_df.loc[splits_df["split"] == "train", "RescuerID"])
    val_r = set(splits_df.loc[splits_df["split"] == "val", "RescuerID"])
    test_r = set(splits_df.loc[splits_df["split"] == "test", "RescuerID"])
    assert train_r.isdisjoint(val_r)
    assert train_r.isdisjoint(test_r)
    assert val_r.isdisjoint(test_r)


def test_coral_head_monotonic_and_valid_probs():
    head = CoralOrdinalHead(num_classes=5)
    x = tf.random.normal((12, 16))
    cum = head(x).numpy()
    assert cum.shape == (12, 4)
    assert np.all(cum[:, :-1] >= cum[:, 1:] - 1e-6)
    probs = coral_to_class_probs(cum)
    assert probs.shape == (12, 5)
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)


def test_attention_respects_padding_mask():
    attn = AdditiveAttention(units=16)
    base = tf.random.normal((4, 6, 8))
    mask = tf.constant([[True, True, True, False, False, False]] * 4)

    perturbed = tf.concat([base[:, :3, :], tf.random.normal((4, 3, 8)) * 50.0], axis=1)
    out1 = attn(base, mask=mask).numpy()
    out2 = attn(perturbed, mask=mask).numpy()
    assert np.allclose(out1, out2, atol=1e-5)


def test_tfrecord_pipeline_all_modalities(cfg):
    shards = list_split_shards(resolve_path(cfg["paths"]["tfrecords_dir"]), "val")
    for modality in ("tabular", "vision", "text", "multimodal"):
        for mode in ("softmax", "coral"):
            ds = build_dataset(shards, cfg, modality=modality, target_mode=mode, batch_size=4)
            bx, by = next(iter(ds))
            if mode == "coral":
                assert by.shape == (4, 4)
            else:
                assert by.shape == (4,)
            if modality in ("vision", "multimodal"):
                assert bx["image"].shape == (4, 224, 224, 3)
                assert bx["has_image"].shape == (4, 1)
            if modality in ("text", "multimodal"):
                assert bx["Description"].shape == (4, 1)


def test_unimodal_builders_forward_pass(cfg, splits_df):
    train_sub = splits_df[splits_df["split"] == "train"].head(256)
    shards = list_split_shards(resolve_path(cfg["paths"]["tfrecords_dir"]), "val")

    for modality, builder in [
        ("tabular", lambda: build_tabular_baseline(cfg, train_sub, target_mode="coral")),
        ("vision", lambda: build_vision_baseline(cfg, target_mode="coral", weights=None, backbone_name="EfficientNetV2B0")[0]),
        ("text", lambda: build_text_baseline(cfg, train_sub, target_mode="coral")),
    ]:
        model = builder()
        ds = build_dataset(shards, cfg, modality=modality, target_mode="coral", batch_size=4)
        bx, _ = next(iter(ds))
        out = model(bx, training=False)
        assert out.shape == (4, 4)


def test_multimodal_smoke_save_reload_mc_gradcam_and_api(cfg, splits_df, tmp_path, monkeypatch):
    train_sub = splits_df[splits_df["split"] == "train"].head(256)
    shards = list_split_shards(resolve_path(cfg["paths"]["tfrecords_dir"]), "val")
    ds = build_dataset(shards, cfg, modality="multimodal", target_mode="coral", batch_size=4).take(2)

    model, backbone_names = build_multimodal_model(
        cfg,
        train_sub,
        target_mode="coral",
        weights=None,
        backbone_name="EfficientNetV2B0",
        tabular_units=32,
        vision_proj_dim=32,
        text_lstm_units=16,
        fusion_units=32,
        dropout_rate=0.25,
        mc_dropout_rate=0.35,
    )
    compile_for_mode(model, target_mode="coral", lr=1e-3, total_steps=4)
    model.fit(ds, epochs=1, verbose=0)

    unfrozen = set_backbone_unfreeze(model, backbone_names, unfreeze_top_n=15)
    assert unfrozen > 0
    for layer in model.layers:
        if layer.name in backbone_names and isinstance(layer, keras.layers.BatchNormalization):
            assert not layer.trainable

    model_path = tmp_path / "multimodal_smoke.keras"
    cal_path = tmp_path / "calibration.json"
    model.save(model_path)
    cal_path.write_text(
        json.dumps(
            {
                "target_mode": "coral",
                "mc_passes": 16,
                "thresholds": [0.5, 1.5, 2.5, 3.5],
                "entropy_threshold": 1.2,
                "epistemic_mi_threshold": 0.03,
            }
        ),
        encoding="utf-8",
    )

    predictor = PetAdoptionPredictor(model_path=model_path, calibration_path=cal_path)

    img = Image.fromarray(np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    sample_payload = {
        "Type": 1,
        "Age": 4,
        "Breed1": 307,
        "Breed2": 0,
        "Breed1Name": "Mixed Breed",
        "Breed2Name": "None",
        "Gender": 1,
        "Color1": 1,
        "Color2": 2,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 2,
        "Health": 1,
        "Quantity": 1,
        "Fee": 0,
        "State": 41326,
        "StateName": "Selangor",
        "VideoAmt": 0,
        "PhotoAmt": 2,
        "Description": "Playful puppy looking for a warm home.",
    }

    res_with_img = predictor.predict(sample_payload, image_bytes=img_bytes, include_gradcam=True)
    assert 0 <= res_with_img["predicted_tier"] <= 4
    assert res_with_img["has_image"] is True
    assert isinstance(res_with_img["gradcam_overlay_base64"], str) and len(res_with_img["gradcam_overlay_base64"]) > 100
    assert res_with_img["uncertainty"]["score_std"] > 0.0

    res_no_img = predictor.predict(sample_payload, image_bytes=None, include_gradcam=True)
    assert res_no_img["has_image"] is False
    assert res_no_img["gradcam_overlay_base64"] is None

    # End-to-end FastAPI TestClient verification.
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("CALIBRATION_PATH", str(cal_path))
    from src.api.app import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        r_img = client.post(
            "/api/predict",
            data={"Type": "1", "Age": "4", "Description": "Friendly vaccinated puppy"},
            files={"image": ("pet.jpg", img_bytes, "image/jpeg")},
        )
        assert r_img.status_code == 200
        body = r_img.json()
        assert body["gradcam_overlay_base64"] is not None

        r_no_img = client.post(
            "/api/predict",
            data={"Type": "2", "Age": "36", "Description": "!!!"},
        )
        assert r_no_img.status_code == 200
        assert r_no_img.json()["has_image"] is False
