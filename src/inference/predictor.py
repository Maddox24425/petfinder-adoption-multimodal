import base64
import io
import json
from pathlib import Path
import time

import keras
import numpy as np
from PIL import Image
import tensorflow as tf

import src.models.layers  # noqa: F401  # Registers custom Keras layers on load.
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


def _differentiable_class_probs(raw_preds: tf.Tensor, target_mode: str) -> tf.Tensor:
    if target_mode == "softmax":
        return raw_preds
    p = tf.clip_by_value(raw_preds, 0.0, 1.0)
    ones = tf.ones_like(p[:, :1])
    zeros = tf.zeros_like(p[:, :1])
    padded = tf.concat([ones, p, zeros], axis=-1)
    return tf.clip_by_value(padded[:, :-1] - padded[:, 1:], 0.0, 1.0)


def _decode_pil_image(raw_bytes: bytes, image_size: int) -> tuple[Image.Image, np.ndarray]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        return rgb.copy(), arr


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


def _build_gradcam_images(original_rgb: Image.Image, heatmap: np.ndarray) -> tuple[str, str]:
    colored = _turbo_rgb(heatmap)
    heat_img = Image.fromarray(colored).resize(original_rgb.size, Image.Resampling.BILINEAR)
    blended = Image.blend(original_rgb, heat_img, alpha=0.42)
    return _encode_png_base64(blended), _encode_png_base64(heat_img)


class PetAdoptionPredictor:
    def __init__(
        self,
        model_path: str | Path,
        calibration_path: str | Path | None = None,
        gradcam_layer: str = "top_activation",
        image_size: int = 224,
    ):
        self.model_path = Path(model_path)
        self.image_size = int(image_size)
        self.model = keras.saving.load_model(self.model_path, compile=False)

        cal: dict = {}
        if calibration_path and Path(calibration_path).exists():
            cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))

        out_dim = int(self.model.output_shape[-1])
        self.target_mode = cal.get("target_mode", "coral" if out_dim == 4 else "softmax")
        self.mc_passes = int(cal.get("mc_passes", 40))
        self.entropy_threshold = float(cal.get("entropy_threshold", 1.35))
        self.epistemic_mi_threshold = float(cal.get("epistemic_mi_threshold", 0.04))
        self.rounder = OptimizedRounder(cal.get("thresholds"))

        self._encoder_model: keras.Model | None = None
        self._fusion_head_model: keras.Model | None = None
        self._gradcam_model: keras.Model | None = None
        self._init_fast_views(gradcam_layer)

    def _init_fast_views(self, gradcam_layer: str) -> None:
        layer_names = {layer.name for layer in self.model.layers}
        fusion_chain = ["fusion_dense", "fusion_bn", "fusion_act", "fusion_mc_dropout", "output_head"]
        if "fused_embedding" in layer_names and all(n in layer_names for n in fusion_chain):
            fused_tensor = self.model.get_layer("fused_embedding").output
            self._encoder_model = keras.Model(inputs=self.model.inputs, outputs=fused_tensor)

            fused_in = keras.Input(shape=(int(fused_tensor.shape[-1]),), name="fast_fused_in")
            x = fused_in
            for name in fusion_chain:
                x = self.model.get_layer(name)(x)
            self._fusion_head_model = keras.Model(inputs=fused_in, outputs=x)

        if gradcam_layer in layer_names:
            self._gradcam_model = keras.Model(
                inputs=self.model.inputs,
                outputs=[self.model.get_layer(gradcam_layer).output, self.model.output],
            )

    def _prepare_inputs(self, payload: dict, image_bytes: bytes | None) -> tuple[dict[str, tf.Tensor], Image.Image | None]:
        original_rgb: Image.Image | None = None
        if image_bytes:
            original_rgb, img_arr = _decode_pil_image(image_bytes, self.image_size)
            has_image = 1.0
        else:
            img_arr = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)
            has_image = 0.0

        breed1 = int(payload.get("Breed1", 0))
        breed2 = int(payload.get("Breed2", 0))
        color1 = int(payload.get("Color1", 0))
        cross = f"{breed1}_{breed2}_{color1}"

        tensors: dict[str, tf.Tensor] = {
            "Age": tf.constant([[float(payload.get("Age", 12))]], dtype=tf.float32),
            "Fee": tf.constant([[float(payload.get("Fee", 0))]], dtype=tf.float32),
            "PhotoAmt": tf.constant([[float(payload.get("PhotoAmt", 1 if image_bytes else 0))]], dtype=tf.float32),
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
            "Description": tf.constant([[str(payload.get("Description", ""))]], dtype=tf.string),
            "image": tf.constant(img_arr[None, ...], dtype=tf.float32),
            "has_image": tf.constant([[has_image]], dtype=tf.float32),
        }
        expected_names = {t.name for t in self.model.inputs}
        filtered = {k: v for k, v in tensors.items() if k in expected_names}
        return filtered, original_rgb

    def _run_mc_passes(self, model_inputs: dict[str, tf.Tensor]) -> np.ndarray:
        if self._encoder_model is not None and self._fusion_head_model is not None:
            # Heavy vision/text encoders are deterministic with training=False;
            # tile the fused embedding so all T MC Dropout passes run in one matmul.
            fused = self._encoder_model(model_inputs, training=False)
            tiled = tf.repeat(fused, repeats=self.mc_passes, axis=0)
            raw_mc = self._fusion_head_model(tiled, training=False).numpy()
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
        target_class: int,
    ) -> tuple[str | None, str | None]:
        if self._gradcam_model is None:
            return None, None

        with tf.GradientTape() as tape:
            conv_out, raw_preds = self._gradcam_model(model_inputs, training=False)
            probs = _differentiable_class_probs(raw_preds, self.target_mode)
            target_score = probs[:, target_class]

        grads = tape.gradient(target_score, conv_out)
        if grads is None:
            return None, None

        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.tensordot(conv_out[0], pooled, axes=([2], [0]))
        cam = tf.nn.relu(cam)
        denom = tf.reduce_max(cam)
        heatmap = (cam / denom).numpy() if float(denom) > 1e-8 else np.zeros(cam.shape, dtype=np.float32)
        return _build_gradcam_images(original_rgb, heatmap)

    def predict(self, payload: dict, image_bytes: bytes | None = None, include_gradcam: bool = True) -> dict:
        t0 = time.perf_counter()
        model_inputs, original_rgb = self._prepare_inputs(payload, image_bytes)
        mc_probs = self._run_mc_passes(model_inputs)
        stats = mc_uncertainty_stats(mc_probs)

        mean_probs = stats["mean_probs"][0]
        exp_score = float(stats["expected_score"][0])
        pred_tier = int(self.rounder.predict(np.array([exp_score]))[0])
        entropy = float(stats["entropy"][0])
        epistemic_mi = float(stats["epistemic_mi"][0])
        low_conf = entropy > self.entropy_threshold

        gradcam_b64 = None
        heatmap_b64 = None
        if include_gradcam and original_rgb is not None:
            gradcam_b64, heatmap_b64 = self._compute_gradcam(model_inputs, original_rgb, pred_tier)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted_tier": pred_tier,
            "predicted_label": SPEED_LABELS[pred_tier],
            "expected_score": round(exp_score, 4),
            "confidence_interval_95": [
                round(float(stats["ci_low"][0]), 4),
                round(float(stats["ci_high"][0]), 4),
            ],
            "class_probabilities": {
                str(i): round(float(mean_probs[i]), 4) for i in range(len(mean_probs))
            },
            "uncertainty": {
                "mc_passes": self.mc_passes,
                "predictive_entropy": round(entropy, 4),
                "epistemic_mi": round(epistemic_mi, 4),
                "score_std": round(float(stats["score_std"][0]), 4),
                "entropy_threshold": round(self.entropy_threshold, 4),
                "low_confidence_flag": low_conf,
                "review_recommendation": (
                    "Flag for manual shelter staff review (high predictive uncertainty)."
                    if low_conf
                    else "High confidence prediction."
                ),
            },
            "has_image": original_rgb is not None,
            "gradcam_overlay_base64": gradcam_b64,
            "gradcam_heatmap_base64": heatmap_b64,
            "latency_ms": round(elapsed_ms, 1),
        }
