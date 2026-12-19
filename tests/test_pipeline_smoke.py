import io
import json

from fastapi.testclient import TestClient
import keras
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import tensorflow as tf

from src.config import load_config, resolve_path
from src.data.dataset import build_dataset, list_split_shards
from src.data.image_utils import compute_image_stats, letterbox_resize
from src.inference.predictor import PetAdoptionPredictor
from src.models.baselines import (
    build_tabular_baseline,
    build_text_baseline,
    build_vision_baseline,
)
from src.models.layers import (
    AdditiveAttention,
    CoralHybridLoss,
    CoralOrdinalHead,
    SoftmaxOrdinalLoss,
    SublinearUnitNorm,
)
from src.models.multimodal import build_multimodal_model, set_backbone_unfreeze
from src.training.metrics import coral_to_class_probs
from src.training.trainer import compile_for_mode


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def splits_df(cfg):
    return pd.read_parquet(resolve_path(cfg["paths"]["splits_path"]))


def test_rescuer_splits_and_dev_folds_are_disjoint(splits_df):
    train_r = set(splits_df.loc[splits_df["split"] == "train", "RescuerID"])
    val_r = set(splits_df.loc[splits_df["split"] == "val", "RescuerID"])
    test_r = set(splits_df.loc[splits_df["split"] == "test", "RescuerID"])
    assert train_r.isdisjoint(val_r)
    assert train_r.isdisjoint(test_r)
    assert val_r.isdisjoint(test_r)

    if "dev_fold" in splits_df.columns:
        fold_sets = [
            set(splits_df.loc[splits_df["dev_fold"] == k, "RescuerID"])
            for k in range(5)
        ]
        for i in range(5):
            assert fold_sets[i].isdisjoint(test_r)
            for j in range(i + 1, 5):
                assert fold_sets[i].isdisjoint(fold_sets[j])


def test_heteroscedastic_coral_head_monotonic_and_valid_probs():
    for het in (False, True):
        head = CoralOrdinalHead(num_classes=5, heteroscedastic=het)
        x = tf.random.normal((16, 24))
        cum = head(x).numpy()
        assert cum.shape == (16, 4)
        assert np.all(cum[:, :-1] >= cum[:, 1:] - 1e-6)
        probs = coral_to_class_probs(cum)
        assert probs.shape == (16, 5)
        assert np.all(probs >= 0.0)
        assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)


def test_sublinear_unit_norm_and_custom_losses():
    layer = SublinearUnitNorm()
    raw = tf.constant([[0.0, 4.0, 15.0], [1.0, 1.0, 1.0]], dtype=tf.float32)
    normed = layer(raw).numpy()
    norms = np.linalg.norm(normed, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    coral_loss = CoralHybridLoss()
    yt_c = tf.constant([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=tf.float32)
    yp_c = tf.constant([[0.9, 0.7, 0.3, 0.1], [0.95, 0.85, 0.75, 0.6], [0.4, 0.2, 0.1, 0.05]], dtype=tf.float32)
    lv_c = float(coral_loss(yt_c, yp_c).numpy())
    assert np.isfinite(lv_c) and lv_c > 0.0

    sm_loss = SoftmaxOrdinalLoss()
    yt_s = tf.constant([2, 4, 0], dtype=tf.int32)
    yp_s = tf.constant(
        [[0.05, 0.15, 0.5, 0.2, 0.1], [0.02, 0.03, 0.05, 0.2, 0.7], [0.5, 0.2, 0.15, 0.1, 0.05]],
        dtype=tf.float32,
    )
    lv_s = float(sm_loss(yt_s, yp_s).numpy())
    assert np.isfinite(lv_s) and lv_s > 0.0


def test_attention_respects_padding_mask():
    attn = AdditiveAttention(units=16)
    base = tf.random.normal((4, 6, 8))
    mask = tf.constant([[True, True, True, False, False, False]] * 4)

    perturbed = tf.concat([base[:, :3, :], tf.random.normal((4, 3, 8)) * 50.0], axis=1)
    out1 = attn(base, mask=mask).numpy()
    out2 = attn(perturbed, mask=mask).numpy()
    assert np.allclose(out1, out2, atol=1e-5)


def test_letterbox_and_image_stats():
    img = Image.fromarray(np.random.randint(0, 255, (120, 240, 3), dtype=np.uint8))
    canvas, box = letterbox_resize(img, 288)
    assert canvas.size == (288, 288)
    assert box == (0, 72, 288, 144)

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    stats = compute_image_stats(buf.getvalue())
    assert stats.shape == (7,)
    assert np.all(np.isfinite(stats))
    assert np.isclose(stats[2], 2.0, atol=0.05)


def test_tfrecord_pipeline_all_modalities(cfg):
    manifest_path = resolve_path(cfg["paths"]["tfrecords_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version", 1) < 2:
        pytest.skip("Rebuild v2 multi-photo TFRecords before running v2 TFRecord shape checks.")

    image_size = int(cfg["vision"]["image_size"])
    max_photos = int(cfg["vision"]["max_photos"])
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
                assert bx["images"].shape == (4, max_photos, image_size, image_size, 3)
                assert bx["image_mask"].shape == (4, max_photos)
                assert bx["has_image"].shape == (4, 1)
                assert bx["image_stats"].shape == (4, 7)
            if modality in ("text", "multimodal"):
                assert bx["Description"].shape == (4, 1)
                assert bx["Name"].shape == (4, 1)


def test_multimodal_v2_smoke_save_reload_mc_deterministic_gradcam_and_api(
    cfg, splits_df, tmp_path, monkeypatch
):
    small_cfg = json.loads(json.dumps(cfg))
    small_cfg["vision"]["image_size"] = 96
    small_cfg["vision"]["max_photos"] = 3
    small_cfg["text"]["max_tokens"] = 500
    small_cfg["text"]["tfidf_tokens"] = 128
    small_cfg["text"]["sequence_length"] = 32
    small_cfg["text"]["embedding_dim"] = 32

    train_sub = splits_df[splits_df["split"] == "train"].head(256).copy()

    # Check all three unimodal builders forward pass
    def _dummy_batch(modality):
        n = 4
        b = {
            "Age": tf.constant([[3.0], [24.0], [1.0], [60.0]], dtype=tf.float32),
            "Fee": tf.constant([[0.0], [50.0], [0.0], [100.0]], dtype=tf.float32),
            "PhotoAmt": tf.constant([[2.0], [1.0], [0.0], [3.0]], dtype=tf.float32),
            "Quantity": tf.constant([[1.0], [1.0], [2.0], [1.0]], dtype=tf.float32),
            "VideoAmt": tf.constant([[0.0], [1.0], [0.0], [0.0]], dtype=tf.float32),
            "Type": tf.constant([[1], [2], [1], [2]], dtype=tf.int32),
            "Gender": tf.constant([[1], [2], [1], [3]], dtype=tf.int32),
            "Color1": tf.constant([[1], [2], [3], [1]], dtype=tf.int32),
            "Color2": tf.constant([[0], [4], [0], [2]], dtype=tf.int32),
            "Color3": tf.constant([[0], [0], [6], [0]], dtype=tf.int32),
            "MaturitySize": tf.constant([[2], [1], [3], [2]], dtype=tf.int32),
            "FurLength": tf.constant([[1], [2], [1], [3]], dtype=tf.int32),
            "Vaccinated": tf.constant([[1], [2], [3], [1]], dtype=tf.int32),
            "Dewormed": tf.constant([[1], [2], [1], [2]], dtype=tf.int32),
            "Sterilized": tf.constant([[2], [1], [2], [1]], dtype=tf.int32),
            "Health": tf.constant([[1], [1], [2], [1]], dtype=tf.int32),
            "Breed1Name": tf.constant([["Mixed Breed"], ["Domestic Short Hair"], ["Mixed Breed"], ["Tabby"]]),
            "Breed2Name": tf.constant([["None"], ["None"], ["Mixed Breed"], ["None"]]),
            "StateName": tf.constant([["Selangor"], ["Kuala Lumpur"], ["Penang"], ["Selangor"]]),
            "BreedColorCross": tf.constant([["307_0_1"], ["266_0_2"], ["307_307_3"], ["299_0_1"]]),
            "Name": tf.constant([["Milo"], [""], ["Puppy 1"], ["Luna"]]),
            "Description": tf.constant([["Friendly puppy!\nCall 0123456"], ["!!!"], ["Urgent stray rescue"], [""]]),
            "images": tf.random.uniform((n, 3, 96, 96, 3), 0.0, 255.0),
            "image_mask": tf.constant([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]], dtype=tf.float32),
            "has_image": tf.constant([[1.0], [1.0], [0.0], [1.0]], dtype=tf.float32),
            "image_stats": tf.random.normal((n, 7)),
        }
        return b

    tab_m = build_tabular_baseline(small_cfg, train_sub, target_mode="coral")
    vis_m, _ = build_vision_baseline(small_cfg, train_df=train_sub, target_mode="coral", weights=None, backbone_name="EfficientNetV2B0")
    txt_m = build_text_baseline(small_cfg, train_sub, target_mode="coral")
    raw_b = _dummy_batch("multimodal")
    for m in (tab_m, vis_m, txt_m):
        in_names = {t.name for t in m.inputs}
        out = m({k: v for k, v in raw_b.items() if k in in_names}, training=False)
        assert out.shape == (4, 4)

    model, backbone_ref = build_multimodal_model(
        small_cfg,
        train_sub,
        target_mode="coral",
        heteroscedastic=True,
        weights=None,
        backbone_name="EfficientNetV2B0",
        tabular_units=32,
        vision_proj_dim=32,
        text_lstm_units=16,
        fusion_units=32,
        dropout_rate=0.25,
        mc_dropout_rate=0.35,
    )
    compile_for_mode(model, target_mode="coral", lr=1e-3, total_steps=4, cfg=small_cfg)
    y_dummy = tf.constant([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]], dtype=tf.float32)
    in_names = {t.name for t in model.inputs}
    ds = tf.data.Dataset.from_tensor_slices(({k: v for k, v in raw_b.items() if k in in_names}, y_dummy)).batch(2)
    model.fit(ds, epochs=1, verbose=0)

    unfrozen = set_backbone_unfreeze(model, backbone_ref, unfreeze_top_n=15)
    assert unfrozen > 0
    bb = model.get_layer(backbone_ref)
    for layer in bb.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            assert not layer.trainable

    model_path = tmp_path / "multimodal_v2_smoke.keras"
    cal_path = tmp_path / "calibration.json"
    model.save(model_path)
    cal_path.write_text(
        json.dumps(
            {
                "version": 2,
                "target_mode": "coral",
                "image_size": 96,
                "max_photos": 3,
                "mc_passes": 16,
                "thresholds": [0.5, 1.5, 2.5, 3.5],
                "primary_uncertainty_metric": "entropy",
                "primary_uncertainty_threshold": 1.2,
                "entropy_threshold": 1.2,
                "epistemic_mi_threshold": 0.03,
            }
        ),
        encoding="utf-8",
    )

    predictor = PetAdoptionPredictor(model_path=model_path, calibration_path=cal_path)

    img1 = Image.fromarray(np.random.randint(0, 255, (140, 200, 3), dtype=np.uint8))
    buf1 = io.BytesIO()
    img1.save(buf1, format="JPEG")
    img_bytes_1 = buf1.getvalue()

    img2 = Image.fromarray(np.random.randint(0, 255, (200, 140, 3), dtype=np.uint8))
    buf2 = io.BytesIO()
    img2.save(buf2, format="JPEG")
    img_bytes_2 = buf2.getvalue()

    sample_payload = {
        "Type": 1,
        "Name": "Milo",
        "Age": 4,
        "Breed1": 307,
        "Breed2": 0,
        "Breed1Name": "Mixed Breed",
        "Breed2Name": "None",
        "Gender": 1,
        "Color1": 1,
        "Color2": 2,
        "Color3": 5,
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
        "Description": "Playful puppy looking for a warm home!\nCall 012-3456789.",
    }

    res1 = predictor.predict(sample_payload, image_bytes=img_bytes_1, extra_images=[img_bytes_2], include_gradcam=True)
    res2 = predictor.predict(sample_payload, image_bytes=img_bytes_1, extra_images=[img_bytes_2], include_gradcam=True)
    assert 0 <= res1["predicted_tier"] <= 4
    assert res1["has_image"] is True
    assert res1["photos_used"] == 2
    assert res1["gradcam_direction"] in ("faster", "slower")
    assert res1["uncertainty"]["score_std"] > 0.0
    # Deterministic Grad-CAM invariant: identical heatmaps when direction matches
    if res1["gradcam_direction"] == res2["gradcam_direction"]:
        assert res1["gradcam_overlay_base64"] == res2["gradcam_overlay_base64"]

    res_no_img = predictor.predict(sample_payload, image_bytes=None, include_gradcam=True)
    assert res_no_img["has_image"] is False
    assert res_no_img["photos_used"] == 0
    assert res_no_img["gradcam_overlay_base64"] is None

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("CALIBRATION_PATH", str(cal_path))
    monkeypatch.setenv("HISTORY_BACKEND", "sqlite")
    monkeypatch.setenv("HISTORY_SQLITE_PATH", str(tmp_path / "smoke_hist.db"))
    from src.api.app import app

    with TestClient(app) as client:
        r_multi = client.post(
            "/api/v1/predict",
            data={"Type": "1", "Name": "Milo", "Age": "4", "Color3": "5", "Description": "Friendly vaccinated puppy"},
            files=[
                ("image", ("pet1.jpg", img_bytes_1, "image/jpeg")),
                ("extra_images", ("pet2.jpg", img_bytes_2, "image/jpeg")),
            ],
        )
        assert r_multi.status_code == 200
        body = r_multi.json()
        assert body["photos_used"] == 2
        assert body["gradcam_overlay_base64"] is not None

        r_no_img = client.post(
            "/api/v1/predict",
            data={"Type": "2", "Age": "36", "Description": "!!!"},
        )
        assert r_no_img.status_code == 200
        assert r_no_img.json()["has_image"] is False
