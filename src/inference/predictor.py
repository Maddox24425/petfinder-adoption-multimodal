import base64
import io
import json
from pathlib import Path
import pickle
import time

import keras
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

from src.data.image_utils import (
    IMAGE_STAT_NAMES,
    NUM_IMAGE_STATS,
    compute_image_stats,
    letterbox_resize,
)
import src.models.layers  # noqa: F401  # Registers custom Keras layers on load.
from src.models.multimodal import set_mc_dropout_enabled, slice_encoder_and_head
from src.models.preprocessing import (
    compute_engineered_tabular_numpy,
    compute_engineered_text_numpy,
)
from src.training.lightgbm_baseline import ENG_TAB_NAMES, ENG_TXT_NAMES
from src.training.metrics import (
    OptimizedRounder,
    mc_uncertainty_stats,
    outputs_to_class_probs,
)

SPEED_LABELS = {
    0: "Same Day",
    1: "1-7 Days",
    2: "8-30 Days",
    3: "31-90 Days",
    4: "No Adoption (>100 Days)",
}


def _differentiable_expected_score(raw_preds: tf.Tensor, target_mode: str) -> tf.Tensor:
    """Monotonic, non-vanishing expected ordinal score E[y] for clean Grad-CAM attribution."""
    if target_mode == "coral":
        return tf.reduce_sum(tf.clip_by_value(raw_preds, 0.0, 1.0), axis=-1)
    ranks = tf.constant([0.0, 1.0, 2.0, 3.0, 4.0], dtype=raw_preds.dtype)
    return tf.reduce_sum(raw_preds * ranks, axis=-1)


def _decode_letterbox_photo(
    raw_bytes: bytes,
    image_size: int,
    preserve_aspect: bool = True,
) -> tuple[Image.Image, np.ndarray, tuple[int, int, int, int]]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if preserve_aspect:
            canvas, box = letterbox_resize(rgb, image_size)
            return rgb.copy(), np.asarray(canvas, dtype=np.float32), box
        resized = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
        return rgb.copy(), np.asarray(resized, dtype=np.float32), (0, 0, image_size, image_size)


_TURBO_STOPS = np.array(
    [
        [48, 18, 59],
        [67, 107, 232],
        [40, 188, 235],
        [106, 238, 128],
        [244, 200, 44],
        [239, 91, 20],
        [122, 4, 3],
    ],
    dtype=np.float32,
)
_TURBO_POS = np.linspace(0.0, 1.0, len(_TURBO_STOPS), dtype=np.float32)


def _turbo_rgb(heatmap: np.ndarray) -> np.ndarray:
    x = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
    rgb = np.stack(
        [np.interp(x, _TURBO_POS, _TURBO_STOPS[:, ch]) for ch in range(3)],
        axis=-1,
    )
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _encode_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_gradcam_images(
    original_rgb: Image.Image,
    heatmap: np.ndarray,
    crop_box: tuple[int, int, int, int],
    image_size: int,
) -> tuple[str, str]:
    colored = _turbo_rgb(heatmap)
    heat_sq = Image.fromarray(colored).resize((image_size, image_size), Image.Resampling.BILINEAR)
    x0, y0, new_w, new_h = crop_box
    heat_cropped = heat_sq.crop((x0, y0, x0 + new_w, y0 + new_h))
    heat_img = heat_cropped.resize(original_rgb.size, Image.Resampling.BILINEAR)
    blended = Image.blend(original_rgb, heat_img, alpha=0.42)
    return _encode_png_base64(blended), _encode_png_base64(heat_img)


class PetAdoptionPredictor:
    def __init__(
        self,
        model_path: str | Path,
        calibration_path: str | Path | None = None,
        gradcam_layer: str | None = None,
        image_size: int | None = None,
        lgbm_bundle_path: str | Path | None = None,
    ):
        self.model_path = Path(model_path)
        self.model = keras.saving.load_model(self.model_path, compile=False)

        cal: dict = {}
        if calibration_path and Path(calibration_path).exists():
            cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))

        self._expected_inputs = {t.name: t for t in self.model.inputs}
        self._is_multi_photo = "images" in self._expected_inputs
        if self._is_multi_photo:
            img_shape = self._expected_inputs["images"].shape
            self.max_photos = int(img_shape[1])
            inferred_size = int(img_shape[2])
        elif "image" in self._expected_inputs:
            self.max_photos = 1
            inferred_size = int(self._expected_inputs["image"].shape[1])
        else:
            self.max_photos = 1
            inferred_size = 288

        self.image_size = int(image_size or cal.get("image_size", inferred_size))
        self._preserve_aspect = self._is_multi_photo or int(cal.get("version", 1)) >= 2

        out_dim = int(self.model.output_shape[-1])
        self.target_mode = cal.get("target_mode", "coral" if out_dim == 4 else "softmax")
        self.mc_passes = int(cal.get("mc_passes", 40))
        self.primary_uncertainty_metric = str(cal.get("primary_uncertainty_metric", "entropy"))
        self.entropy_threshold = float(cal.get("entropy_threshold", 1.35))
        self.score_std_threshold = float(cal.get("score_std_threshold", 0.15))
        self.epistemic_mi_threshold = float(cal.get("epistemic_mi_threshold", 0.04))
        self.primary_uncertainty_threshold = float(
            cal.get("primary_uncertainty_threshold", self.entropy_threshold)
        )
        self.blend_alpha = float(cal.get("blend_alpha", 1.0))

        self._lgbm_bundle = None
        bundle_file = (
            Path(lgbm_bundle_path)
            if lgbm_bundle_path
            else self.model_path.parent / "lgbm_blend.pkl"
        )
        if self.blend_alpha < 0.999 and bundle_file.exists():
            with bundle_file.open("rb") as fh:
                self._lgbm_bundle = pickle.load(fh)
            self.rounder = OptimizedRounder(cal.get("thresholds"))
        else:
            self.blend_alpha = 1.0
            self.rounder = OptimizedRounder(cal.get("standalone_thresholds") or cal.get("thresholds"))

        self._encoder_model: keras.Model | None = None
        self._stochastic_head_model: keras.Model | None = None
        self._gradcam_model: keras.Model | None = None
        self._init_fast_views(gradcam_layer)

    def _init_fast_views(self, gradcam_layer: str | None) -> None:
        layer_names = {layer.name for layer in self.model.layers}
        views = slice_encoder_and_head(self.model)
        if views is not None:
            self._encoder_model, self._stochastic_head_model = views

        cam_candidates = (
            [gradcam_layer]
            if gradcam_layer
            else ["primary_conv_features", "top_activation"]
        )
        for cand in cam_candidates:
            if cand in layer_names:
                self._gradcam_model = keras.Model(
                    inputs=self.model.inputs,
                    outputs=[self.model.get_layer(cand).output, self.model.output],
                )
                break

    def _prepare_inputs(
        self,
        payload: dict,
        image_bytes_list: list[bytes],
    ) -> tuple[dict[str, tf.Tensor], Image.Image | None, tuple[int, int, int, int], np.ndarray]:
        valid_bytes = [b for b in image_bytes_list if b][: self.max_photos]
        original_rgb: Image.Image | None = None
        crop_box = (0, 0, self.image_size, self.image_size)
        img_stats = compute_image_stats(valid_bytes[0]) if valid_bytes else np.zeros(NUM_IMAGE_STATS, dtype=np.float32)

        slot_arrs = np.zeros((self.max_photos, self.image_size, self.image_size, 3), dtype=np.float32)
        slot_mask = np.zeros((self.max_photos,), dtype=np.float32)
        for idx, raw_b in enumerate(valid_bytes):
            rgb, arr, box = _decode_letterbox_photo(raw_b, self.image_size, preserve_aspect=self._preserve_aspect)
            slot_arrs[idx] = arr
            slot_mask[idx] = 1.0
            if idx == 0:
                original_rgb = rgb
                crop_box = box

        has_image = 1.0 if valid_bytes else 0.0
        breed1 = int(payload.get("Breed1", 0))
        breed2 = int(payload.get("Breed2", 0))
        color1 = int(payload.get("Color1", 0))
        cross = f"{breed1}_{breed2}_{color1}"

        tensors: dict[str, tf.Tensor] = {
            "Age": tf.constant([[float(payload.get("Age", 12))]], dtype=tf.float32),
            "Fee": tf.constant([[float(payload.get("Fee", 0))]], dtype=tf.float32),
            "PhotoAmt": tf.constant([[float(payload.get("PhotoAmt", len(valid_bytes)))]], dtype=tf.float32),
            "Quantity": tf.constant([[float(payload.get("Quantity", 1))]], dtype=tf.float32),
            "VideoAmt": tf.constant([[float(payload.get("VideoAmt", 0))]], dtype=tf.float32),
            "Type": tf.constant([[int(payload.get("Type", 1))]], dtype=tf.int32),
            "Gender": tf.constant([[int(payload.get("Gender", 1))]], dtype=tf.int32),
            "Color1": tf.constant([[color1]], dtype=tf.int32),
            "Color2": tf.constant([[int(payload.get("Color2", 0))]], dtype=tf.int32),
            "Color3": tf.constant([[int(payload.get("Color3", 0))]], dtype=tf.int32),
            "MaturitySize": tf.constant([[int(payload.get("MaturitySize", 2))]], dtype=tf.int32),
            "FurLength": tf.constant([[int(payload.get("FurLength", 1))]], dtype=tf.int32),
            "Vaccinated": tf.constant([[int(payload.get("Vaccinated", 2))]], dtype=tf.int32),
            "Dewormed": tf.constant([[int(payload.get("Dewormed", 2))]], dtype=tf.int32),
            "Sterilized": tf.constant([[int(payload.get("Sterilized", 2))]], dtype=tf.int32),
            "Health": tf.constant([[int(payload.get("Health", 1))]], dtype=tf.int32),
            "Breed1Name": tf.constant([[str(payload.get("Breed1Name", "Unknown"))]], dtype=tf.string),
            "Breed2Name": tf.constant([[str(payload.get("Breed2Name", "None"))]], dtype=tf.string),
            "StateName": tf.constant([[str(payload.get("StateName", "Unknown"))]], dtype=tf.string),
            "BreedColorCross": tf.constant([[cross]], dtype=tf.string),
            "Name": tf.constant([[str(payload.get("Name", "") or "")]], dtype=tf.string),
            "Description": tf.constant([[str(payload.get("Description", "") or "")]], dtype=tf.string),
            "has_image": tf.constant([[has_image]], dtype=tf.float32),
            "image_stats": tf.constant(img_stats[None, ...], dtype=tf.float32),
            "images": tf.constant(slot_arrs[None, ...], dtype=tf.float32),
            "image_mask": tf.constant(slot_mask[None, ...], dtype=tf.float32),
            "image": tf.constant(slot_arrs[0:1], dtype=tf.float32),
        }
        filtered = {k: v for k, v in tensors.items() if k in self._expected_inputs}
        return filtered, original_rgb, crop_box, img_stats

    def _predict_lgbm_blend(self, payload: dict, img_stats: np.ndarray, has_image: bool) -> float | None:
        if self._lgbm_bundle is None:
            return None
        row = {
            "Age": float(payload.get("Age", 12)),
            "Fee": float(payload.get("Fee", 0)),
            "PhotoAmt": float(payload.get("PhotoAmt", 1 if has_image else 0)),
            "Quantity": float(payload.get("Quantity", 1)),
            "VideoAmt": float(payload.get("VideoAmt", 0)),
            "Type": int(payload.get("Type", 1)),
            "Gender": int(payload.get("Gender", 1)),
            "Color1": int(payload.get("Color1", 1)),
            "Color2": int(payload.get("Color2", 0)),
            "Color3": int(payload.get("Color3", 0)),
            "MaturitySize": int(payload.get("MaturitySize", 2)),
            "FurLength": int(payload.get("FurLength", 1)),
            "Vaccinated": int(payload.get("Vaccinated", 2)),
            "Dewormed": int(payload.get("Dewormed", 2)),
            "Sterilized": int(payload.get("Sterilized", 2)),
            "Health": int(payload.get("Health", 1)),
            "Breed1Name": str(payload.get("Breed1Name", "Unknown")),
            "Breed2Name": str(payload.get("Breed2Name", "None")),
            "StateName": str(payload.get("StateName", "Unknown")),
            "BreedColorCross": f"{int(payload.get('Breed1', 0))}_{int(payload.get('Breed2', 0))}_{int(payload.get('Color1', 0))}",
            "Name": str(payload.get("Name", "") or ""),
            "Description": str(payload.get("Description", "") or ""),
            "has_image": 1.0 if has_image else 0.0,
        }
        for j, col in enumerate(IMAGE_STAT_NAMES):
            row[col] = float(img_stats[j])
        frame = pd.DataFrame([row])

        base_cols = [
            "Age", "Fee", "PhotoAmt", "Quantity", "VideoAmt",
            "Type", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Breed1Name", "Breed2Name", "StateName", "BreedColorCross", "has_image",
        ]
        x = frame[base_cols].copy()
        eng_tab = compute_engineered_tabular_numpy(frame)
        for j, name in enumerate(ENG_TAB_NAMES):
            x[name] = eng_tab[:, j]
        eng_txt = compute_engineered_text_numpy(frame)
        for j, name in enumerate(ENG_TXT_NAMES):
            x[name] = eng_txt[:, j]
        for col in IMAGE_STAT_NAMES:
            x[col] = frame[col].to_numpy(dtype=np.float32)

        for col in self._lgbm_bundle["cat_cols"]:
            x[col] = pd.Categorical(x[col], categories=self._lgbm_bundle["categories"][col])

        preds = []
        desc_text = frame["Description"].fillna("").astype(str)
        for model, (tfidf, svd) in zip(self._lgbm_bundle["models"], self._lgbm_bundle["pipelines"]):
            xf = x.copy()
            svd_vals = svd.transform(tfidf.transform(desc_text)).astype(np.float32)
            for j in range(svd_vals.shape[1]):
                xf[f"tfidf_svd_{j}"] = svd_vals[:, j]
            preds.append(float(model.predict(xf)[0]))
        return float(np.mean(preds))

    def _run_mc_passes(self, model_inputs: dict[str, tf.Tensor]) -> np.ndarray:
        if self._encoder_model is not None and self._stochastic_head_model is not None:
            # Heavy CNN/BiLSTM encoders run once; tile lightweight embeddings across T passes.
            enc_out = self._encoder_model(model_inputs, training=False)
            if isinstance(enc_out, (list, tuple)):
                tiled = [tf.repeat(t, repeats=self.mc_passes, axis=0) for t in enc_out]
            else:
                tiled = tf.repeat(enc_out, repeats=self.mc_passes, axis=0)
            raw_mc = self._stochastic_head_model(tiled, training=False).numpy()
            return outputs_to_class_probs(raw_mc, self.target_mode)[:, None, :]

        passes = []
        for _ in range(self.mc_passes):
            raw = self.model(model_inputs, training=False).numpy()
            passes.append(outputs_to_class_probs(raw, self.target_mode))
        return np.stack(passes, axis=0)

    def _compute_gradcam(
        self,
        model_inputs: dict[str, tf.Tensor],
        original_rgb: Image.Image,
        crop_box: tuple[int, int, int, int],
        predicted_tier: int,
    ) -> tuple[str | None, str | None, str | None]:
        if self._gradcam_model is None:
            return None, None, None

        # Run Grad-CAM deterministically (MC Dropout off) against expected ordinal score E[y]
        # so gradients never vanish on middle tiers and heatmaps never flicker randomly.
        direction = "faster" if predicted_tier <= 1 else "slower"
        set_mc_dropout_enabled(self.model, False)
        try:
            with tf.GradientTape() as tape:
                conv_out, raw_preds = self._gradcam_model(model_inputs, training=False)
                exp_score = _differentiable_expected_score(raw_preds, self.target_mode)
                target_score = -exp_score if direction == "faster" else exp_score
            grads = tape.gradient(target_score, conv_out)
        finally:
            set_mc_dropout_enabled(self.model, True)

        if grads is None:
            return None, None, None

        # Index 0 selects the primary profile photo for both single-image (1,h,w,C) and multi-photo (M,h,w,C).
        pooled = tf.reduce_mean(grads[0], axis=(0, 1))
        cam = tf.tensordot(conv_out[0], pooled, axes=([2], [0]))
        cam = tf.nn.relu(cam)
        denom = tf.reduce_max(cam)
        heatmap = (cam / denom).numpy() if float(denom) > 1e-8 else np.zeros(cam.shape, dtype=np.float32)
        overlay_b64, heat_b64 = _build_gradcam_images(original_rgb, heatmap, crop_box, self.image_size)
        return overlay_b64, heat_b64, direction

    def predict(
        self,
        payload: dict,
        image_bytes: bytes | None = None,
        include_gradcam: bool = True,
        extra_images: list[bytes] | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        photos: list[bytes] = []
        if image_bytes:
            photos.append(image_bytes)
        if extra_images:
            photos.extend([b for b in extra_images if b])

        model_inputs, original_rgb, crop_box, img_stats = self._prepare_inputs(payload, photos)
        mc_probs = self._run_mc_passes(model_inputs)
        stats = mc_uncertainty_stats(mc_probs)

        mean_probs = stats["mean_probs"][0]
        nn_score = float(stats["expected_score"][0])
        lgbm_score = self._predict_lgbm_blend(payload, img_stats, has_image=original_rgb is not None)
        if lgbm_score is not None and self.blend_alpha < 0.999:
            exp_score = self.blend_alpha * nn_score + (1.0 - self.blend_alpha) * lgbm_score
            shift = exp_score - nn_score
        else:
            exp_score = nn_score
            shift = 0.0

        pred_tier = int(self.rounder.predict(np.array([exp_score]))[0])
        entropy = float(stats["entropy"][0])
        epistemic_mi = float(stats["epistemic_mi"][0])
        score_std = float(stats["score_std"][0])

        unc_map = {"entropy": entropy, "score_std": score_std, "epistemic_mi": epistemic_mi}
        primary_val = unc_map.get(self.primary_uncertainty_metric, entropy)
        low_conf = primary_val > self.primary_uncertainty_threshold

        gradcam_b64 = None
        heatmap_b64 = None
        gradcam_direction = None
        if include_gradcam and original_rgb is not None:
            gradcam_b64, heatmap_b64, gradcam_direction = self._compute_gradcam(
                model_inputs, original_rgb, crop_box, pred_tier
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted_tier": pred_tier,
            "predicted_label": SPEED_LABELS[pred_tier],
            "expected_score": round(exp_score, 4),
            "confidence_interval_95": [
                round(float(np.clip(stats["ci_low"][0] + shift, 0.0, 4.0)), 4),
                round(float(np.clip(stats["ci_high"][0] + shift, 0.0, 4.0)), 4),
            ],
            "class_probabilities": {
                str(i): round(float(mean_probs[i]), 4) for i in range(len(mean_probs))
            },
            "uncertainty": {
                "mc_passes": self.mc_passes,
                "primary_metric": self.primary_uncertainty_metric,
                "primary_threshold": round(self.primary_uncertainty_threshold, 4),
                "predictive_entropy": round(entropy, 4),
                "epistemic_mi": round(epistemic_mi, 4),
                "score_std": round(score_std, 4),
                "entropy_threshold": round(self.entropy_threshold, 4),
                "low_confidence_flag": low_conf,
                "review_recommendation": (
                    "Flag for manual shelter staff review (high predictive uncertainty)."
                    if low_conf
                    else "High confidence prediction."
                ),
            },
            "has_image": original_rgb is not None,
            "photos_used": min(len(photos), self.max_photos),
            "gradcam_direction": gradcam_direction,
            "gradcam_overlay_base64": gradcam_b64,
            "gradcam_heatmap_base64": heatmap_b64,
            "latency_ms": round(elapsed_ms, 1),
        }
