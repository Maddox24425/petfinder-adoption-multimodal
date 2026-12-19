import keras
from keras import ops
import tensorflow as tf


@keras.saving.register_keras_serializable(package="petfinder")
class MCDropout(keras.layers.Dropout):
    """Monte Carlo Dropout (stays active at training=False unless mc_enabled is toggled off for Grad-CAM)."""

    def __init__(self, rate, **kwargs):
        super().__init__(rate, **kwargs)
        self.mc_enabled = True

    def call(self, inputs, training=None):
        if training is True:
            return super().call(inputs, training=True)
        return super().call(inputs, training=bool(self.mc_enabled))


@keras.saving.register_keras_serializable(package="petfinder")
class EnsureNonEmptyTokens(keras.layers.Layer):
    """Replaces token 0 with [UNK] (1) for empty/punctuation-only text so cuDNN LSTM masks stay valid."""

    def call(self, inputs):
        first = ops.where(ops.equal(inputs[:, :1], 0), ops.ones_like(inputs[:, :1]), inputs[:, :1])
        return ops.concatenate([first, inputs[:, 1:]], axis=1)


@keras.saving.register_keras_serializable(package="petfinder")
class SublinearUnitNorm(keras.layers.Layer):
    """Applies sublinear log1p scaling and L2 normalization to raw Keras TF-IDF vectors."""

    def call(self, inputs):
        x = ops.log1p(ops.maximum(inputs, 0.0))
        norm = ops.sqrt(ops.sum(ops.square(x), axis=-1, keepdims=True) + 1e-8)
        return x / norm


@keras.saving.register_keras_serializable(package="petfinder")
class FlattenPhotos(keras.layers.Layer):
    """Flattens (batch, max_photos, H, W, 3) into (batch * max_photos, H, W, 3) for one CNN call."""

    def call(self, inputs):
        shape = ops.shape(inputs)
        return ops.reshape(inputs, (shape[0] * shape[1], shape[2], shape[3], shape[4]))

    def compute_output_shape(self, input_shape):
        batch = None if input_shape[0] is None else input_shape[0] * input_shape[1]
        return (batch, input_shape[2], input_shape[3], input_shape[4])


@keras.saving.register_keras_serializable(package="petfinder")
class UnflattenPhotoVectors(keras.layers.Layer):
    """Reshapes (batch * max_photos, D) back into (batch, max_photos, D) for attention pooling."""

    def __init__(self, max_photos=3, **kwargs):
        super().__init__(**kwargs)
        self.max_photos = int(max_photos)

    def call(self, inputs):
        shape = ops.shape(inputs)
        return ops.reshape(inputs, (shape[0] // self.max_photos, self.max_photos, shape[-1]))

    def compute_output_shape(self, input_shape):
        batch = None if input_shape[0] is None else input_shape[0] // self.max_photos
        return (batch, self.max_photos, input_shape[-1])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_photos": self.max_photos})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class ExtractPrimaryFeatureMap(keras.layers.Layer):
    """Extracts slot-0 spatial feature map (batch, h, w, C) from batched CNN output for Grad-CAM."""

    def __init__(self, max_photos=3, **kwargs):
        super().__init__(**kwargs)
        self.max_photos = int(max_photos)

    def call(self, inputs):
        shape = ops.shape(inputs)
        unflat = ops.reshape(
            inputs,
            (shape[0] // self.max_photos, self.max_photos, shape[1], shape[2], shape[3]),
        )
        return unflat[:, 0, :, :, :]

    def compute_output_shape(self, input_shape):
        batch = None if input_shape[0] is None else input_shape[0] // self.max_photos
        return (batch, input_shape[1], input_shape[2], input_shape[3])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_photos": self.max_photos})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class SliceImageSlot(keras.layers.Layer):
    """Extracts photo slot k from a (batch, max_photos, H, W, 3) tensor."""

    def __init__(self, slot_index=0, **kwargs):
        super().__init__(**kwargs)
        self.slot_index = int(slot_index)

    def call(self, inputs):
        return inputs[:, self.slot_index, :, :, :]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2], input_shape[3], input_shape[4])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"slot_index": self.slot_index})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class StackPhotoFeatures(keras.layers.Layer):
    """Stacks a list of per-photo feature vectors [(B, D), ...] into (B, M, D)."""

    def call(self, inputs):
        return ops.stack(inputs, axis=1)

    def compute_output_shape(self, input_shape):
        first = input_shape[0]
        return (first[0], len(input_shape), first[-1])


@keras.saving.register_keras_serializable(package="petfinder")
class SafePhotoMask(keras.layers.Layer):
    """Converts float photo masks (B, M) to bool while keeping slot 0 safe from all-zero softmax NaNs."""

    def call(self, inputs):
        mask = inputs > 0.5
        any_valid = ops.any(mask, axis=-1, keepdims=True)
        first_fallback = ops.logical_or(mask[:, :1], ops.logical_not(any_valid))
        return ops.concatenate([first_fallback, mask[:, 1:]], axis=1)

    def compute_output_shape(self, input_shape):
        return input_shape


@keras.saving.register_keras_serializable(package="petfinder")
class EngineeredTabularFeatures(keras.layers.Layer):
    """In-graph structured tabular + Name domain transforms (100% serving-safe, no text/image leakage)."""

    def call(self, inputs):
        (
            age,
            fee,
            photo_amt,
            qty,
            video_amt,
            breed1_name,
            breed2_name,
            color1,
            color2,
            color3,
            vaccinated,
            dewormed,
            sterilized,
            name_str,
            has_image,
        ) = inputs

        age_c = ops.maximum(age, 0.0)
        fee_c = ops.maximum(fee, 0.0)
        photo_c = ops.maximum(photo_amt, 0.0)
        qty_c = ops.maximum(qty, 1.0)
        vid_c = ops.maximum(video_amt, 0.0)

        has_second_breed = tf.cast(tf.not_equal(breed2_name, "None"), tf.float32)
        is_mixed_breed = tf.cast(
            tf.logical_or(
                tf.equal(breed1_name, "Mixed Breed"),
                tf.equal(breed2_name, "Mixed Breed"),
            ),
            tf.float32,
        )
        is_purebred = tf.cast(
            tf.logical_and(
                tf.not_equal(breed1_name, "Mixed Breed"),
                tf.logical_or(tf.equal(breed2_name, "None"), tf.equal(breed1_name, breed2_name)),
            ),
            tf.float32,
        )

        num_colors = (
            tf.cast(color1 > 0, tf.float32)
            + tf.cast(color2 > 0, tf.float32)
            + tf.cast(color3 > 0, tf.float32)
        )
        care_score = (
            tf.cast(tf.equal(vaccinated, 1), tf.float32)
            + tf.cast(tf.equal(dewormed, 1), tf.float32)
            + tf.cast(tf.equal(sterilized, 1), tf.float32)
        )
        care_unknown = (
            tf.cast(tf.equal(vaccinated, 3), tf.float32)
            + tf.cast(tf.equal(dewormed, 3), tf.float32)
            + tf.cast(tf.equal(sterilized, 3), tf.float32)
        )
        age_exact_year = tf.cast(
            tf.logical_and(age_c > 0.0, tf.equal(tf.math.floormod(age_c, 12.0), 0.0)),
            tf.float32,
        )

        nm = tf.strings.strip(name_str)
        nm_lower = tf.strings.lower(nm)
        nm_bytes = tf.cast(tf.strings.length(nm), tf.float32)
        nm_missing = tf.cast(tf.equal(nm_bytes, 0.0), tf.float32)
        nm_generic = tf.cast(
            tf.strings.regex_full_match(
                nm_lower,
                r"(?s).*(no name|unnamed|unknown|kitty|kitten|puppy|puppies|dog|cat|male|female|baby|babies).*",
            ),
            tf.float32,
        )
        nm_has_digit = tf.cast(tf.strings.regex_full_match(nm, r"(?s).*[0-9].*"), tf.float32)

        return ops.concatenate(
            [
                ops.log1p(age_c),
                ops.log1p(fee_c),
                ops.cast(ops.equal(fee_c, 0.0), "float32"),
                ops.cast(age_c <= 3.0, "float32"),
                ops.cast(age_c >= 48.0, "float32"),
                age_exact_year,
                ops.log1p(photo_c),
                ops.cast(vid_c > 0.0, "float32"),
                ops.log1p(qty_c),
                ops.cast(qty_c > 1.0, "float32"),
                ops.log1p(fee_c / qty_c),
                has_second_breed,
                is_mixed_breed,
                is_purebred,
                num_colors,
                care_score,
                care_unknown,
                nm_missing,
                ops.log1p(nm_bytes),
                nm_generic,
                nm_has_digit,
                has_image,
            ],
            axis=-1,
        )


@keras.saving.register_keras_serializable(package="petfinder")
class EngineeredTextStats(keras.layers.Layer):
    """In-graph lexical metadata extracted purely from Description (no external NLP APIs)."""

    def call(self, inputs):
        desc = tf.strings.strip(inputs)
        desc_lower = tf.strings.lower(desc)
        desc_bytes = tf.cast(tf.strings.length(desc), tf.float32)
        # Approximate word count via space transitions (cleanly graph-traceable in TF).
        spaces = tf.strings.regex_replace(desc, r"[^\s]+", "")
        word_approx = tf.cast(tf.strings.length(spaces), tf.float32) + tf.cast(desc_bytes > 0.0, tf.float32)
        has_excl = tf.cast(tf.strings.regex_full_match(desc, r"(?s).*!.*"), tf.float32)
        has_digit = tf.cast(tf.strings.regex_full_match(desc, r"(?s).*[0-9].*"), tf.float32)
        has_contact = tf.cast(
            tf.strings.regex_full_match(desc_lower, r"(?s).*(call|sms|whatsapp|contact|email|01[0-9]).*"),
            tf.float32,
        )
        has_urgent = tf.cast(
            tf.strings.regex_full_match(
                desc_lower,
                r"(?s).*(urgent|rescue|stray|abandon|injur|sick|blind|limp|paraly).*",
            ),
            tf.float32,
        )
        return ops.concatenate(
            [
                ops.log1p(desc_bytes),
                ops.log1p(word_approx),
                has_excl,
                has_digit,
                has_contact,
                has_urgent,
            ],
            axis=-1,
        )


@keras.saving.register_keras_serializable(package="petfinder")
class AdditiveAttention(keras.layers.Layer):
    """Mask-aware attention pooling reused across both BiLSTM text timesteps and multi-photo slots."""

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.supports_masking = True
        self.proj = keras.layers.Dense(self.units, activation="tanh", name="attn_proj")
        self.score = keras.layers.Dense(1, use_bias=False, name="attn_score")

    def build(self, input_shape):
        self.proj.build(input_shape)
        proj_shape = self.proj.compute_output_shape(input_shape)
        self.score.build(proj_shape)
        super().build(input_shape)

    def call(self, inputs, mask=None):
        scores = ops.squeeze(self.score(self.proj(inputs)), axis=-1)
        if mask is not None:
            # Put -1e9 on padded/absent slots before softmax so they receive zero weight.
            mask_f = ops.cast(mask, scores.dtype)
            scores = scores + (1.0 - mask_f) * (-1e9)
        weights = ops.softmax(scores, axis=-1)
        return ops.sum(inputs * ops.expand_dims(weights, axis=-1), axis=1)

    def compute_mask(self, inputs, mask=None):
        return None

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class CoralOrdinalHead(keras.layers.Layer):
    """Monotonic CORAL ordinal head with optional learned input-dependent sharpness tau(x) > 0."""

    def __init__(self, num_classes=5, heteroscedastic=False, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)
        self.heteroscedastic = bool(heteroscedastic)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="coral_kernel",
            shape=(in_dim, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias_first = self.add_weight(
            name="coral_bias_first",
            shape=(1,),
            initializer=keras.initializers.Constant(1.5),
            trainable=True,
        )
        self.bias_deltas = self.add_weight(
            name="coral_bias_deltas",
            shape=(self.num_classes - 2,),
            initializer="zeros",
            trainable=True,
        )
        if self.heteroscedastic:
            # Initialize scale close to 1.0 (softplus(0.3) + 0.15 ~= 1.0) for stable warmup.
            self.scale_kernel = self.add_weight(
                name="coral_scale_kernel",
                shape=(in_dim, 1),
                initializer="zeros",
                trainable=True,
            )
            self.scale_bias = self.add_weight(
                name="coral_scale_bias",
                shape=(1,),
                initializer=keras.initializers.Constant(0.3),
                trainable=True,
            )
        super().build(input_shape)

    def call(self, inputs):
        latent = ops.matmul(inputs, self.kernel)
        steps = ops.softplus(self.bias_deltas) + 1e-4
        zero = ops.zeros((1,), dtype=inputs.dtype)
        offsets = ops.concatenate([zero, ops.cumsum(steps, axis=0)], axis=0)
        biases = self.bias_first - offsets
        logits = latent + biases
        if self.heteroscedastic:
            # Strictly positive tau(x) preserves exact monotonicity b_1 > b_2 > b_3 > b_4
            # while letting clear middle-tier pets sharpen probabilities (low entropy).
            tau = ops.softplus(ops.matmul(inputs, self.scale_kernel) + self.scale_bias) + 0.15
            tau = ops.clip(tau, 0.15, 4.0)
            logits = logits * tau
        return ops.sigmoid(logits)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.num_classes - 1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_classes": self.num_classes, "heteroscedastic": self.heteroscedastic})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class CoralHybridLoss(keras.losses.Loss):
    """Weighted CORAL BCE + Huber expected-score + differentiable Concordance (Soft-QWK) loss."""

    def __init__(
        self,
        huber_weight=0.25,
        qwk_weight=0.15,
        tier0_bce_weight=1.4,
        name="coral_hybrid_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.huber_weight = float(huber_weight)
        self.qwk_weight = float(qwk_weight)
        self.tier0_bce_weight = float(tier0_bce_weight)

    def call(self, y_true, y_pred):
        yt = ops.cast(y_true, "float32")
        yp = ops.clip(ops.cast(y_pred, "float32"), 1e-6, 1.0 - 1e-6)

        bce = -(yt * ops.log(yp) + (1.0 - yt) * ops.log(1.0 - yp))
        w = ops.convert_to_tensor([self.tier0_bce_weight, 1.0, 1.0, 1.0], dtype="float32")
        weighted_bce = ops.mean(bce * w, axis=-1)

        pred_score = ops.sum(yp, axis=-1)
        true_score = ops.sum(yt, axis=-1)
        diff = ops.abs(pred_score - true_score)
        huber = ops.where(diff <= 1.0, 0.5 * ops.square(diff), diff - 0.5)

        loss = weighted_bce + self.huber_weight * huber

        if self.qwk_weight > 0.0:
            # Batch Lin's Concordance Correlation Coefficient (continuous QWK proxy).
            mx = ops.mean(pred_score)
            my = ops.mean(true_score)
            vx = ops.mean(ops.square(pred_score - mx))
            vy = ops.mean(ops.square(true_score - my))
            cov = ops.mean((pred_score - mx) * (true_score - my))
            ccc = (2.0 * cov) / (vx + vy + ops.square(mx - my) + 1e-6)
            loss = loss + self.qwk_weight * (1.0 - ccc)
        return loss

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "huber_weight": self.huber_weight,
                "qwk_weight": self.qwk_weight,
                "tier0_bce_weight": self.tier0_bce_weight,
            }
        )
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class SoftmaxOrdinalLoss(keras.losses.Loss):
    """5-class Cross-Entropy + Squared Earth Mover's Distance (cumulative CDF MSE)."""

    def __init__(self, emd_weight=0.6, label_smoothing=0.03, name="softmax_ordinal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.emd_weight = float(emd_weight)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true, y_pred):
        y_idx = ops.cast(ops.squeeze(y_true, axis=-1) if len(y_true.shape) > 1 else y_true, "int32")
        y_oh = ops.one_hot(y_idx, 5, dtype="float32")
        y_smooth = y_oh * (1.0 - self.label_smoothing) + self.label_smoothing / 5.0
        yp = ops.clip(ops.cast(y_pred, "float32"), 1e-6, 1.0)
        ce = -ops.sum(y_smooth * ops.log(yp), axis=-1)

        cdf_true = ops.cumsum(y_oh, axis=-1)
        cdf_pred = ops.cumsum(yp, axis=-1)
        emd2 = ops.mean(ops.square(cdf_pred - cdf_true), axis=-1)
        return ce + self.emd_weight * emd2

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"emd_weight": self.emd_weight, "label_smoothing": self.label_smoothing})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class OrdinalPearson(keras.metrics.Metric):
    """Streaming Pearson correlation between expected ordinal score and true AdoptionSpeed."""

    def __init__(self, target_mode="coral", name="ordinal_pearson", **kwargs):
        super().__init__(name=name, **kwargs)
        self.target_mode = str(target_mode)
        self.sum_x = self.add_weight(name="sum_x", initializer="zeros")
        self.sum_y = self.add_weight(name="sum_y", initializer="zeros")
        self.sum_xx = self.add_weight(name="sum_xx", initializer="zeros")
        self.sum_yy = self.add_weight(name="sum_yy", initializer="zeros")
        self.sum_xy = self.add_weight(name="sum_xy", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yp = ops.cast(y_pred, "float32")
        yt = ops.cast(y_true, "float32")
        if self.target_mode == "coral":
            x = ops.sum(yp, axis=-1)
            y = ops.sum(yt, axis=-1)
        else:
            ranks = ops.convert_to_tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype="float32")
            x = ops.sum(yp * ranks, axis=-1)
            y = ops.squeeze(yt, axis=-1) if len(yt.shape) > 1 else yt

        self.sum_x.assign_add(ops.sum(x))
        self.sum_y.assign_add(ops.sum(y))
        self.sum_xx.assign_add(ops.sum(x * x))
        self.sum_yy.assign_add(ops.sum(y * y))
        self.sum_xy.assign_add(ops.sum(x * y))
        self.count.assign_add(ops.cast(ops.size(x), "float32"))

    def result(self):
        n = ops.maximum(self.count, 1.0)
        num = n * self.sum_xy - self.sum_x * self.sum_y
        den_x = ops.maximum(n * self.sum_xx - self.sum_x * self.sum_x, 1e-8)
        den_y = ops.maximum(n * self.sum_yy - self.sum_y * self.sum_y, 1e-8)
        return num / ops.sqrt(den_x * den_y)

    def reset_state(self):
        for w in (self.sum_x, self.sum_y, self.sum_xx, self.sum_yy, self.sum_xy, self.count):
            w.assign(0.0)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"target_mode": self.target_mode})
        return cfg


# Backwards-compatible alias if any saved v1 model references EngineeredPetFeatures.
@keras.saving.register_keras_serializable(package="petfinder")
class EngineeredPetFeatures(keras.layers.Layer):
    """Legacy v1 in-graph engineered features kept for v1 .keras deserialization compatibility."""

    def call(self, inputs):
        age, fee, photo_amt, qty, video_amt, desc, breed2_name = inputs
        age_c = ops.maximum(age, 0.0)
        fee_c = ops.maximum(fee, 0.0)
        photo_c = ops.maximum(photo_amt, 0.0)
        qty_c = ops.maximum(qty, 1.0)
        vid_c = ops.maximum(video_amt, 0.0)
        desc_chars = tf.cast(tf.strings.length(desc), tf.float32)
        has_second_breed = tf.cast(tf.not_equal(breed2_name, "None"), tf.float32)
        return ops.concatenate(
            [
                ops.log1p(age_c),
                ops.log1p(fee_c),
                ops.cast(ops.equal(fee_c, 0.0), "float32"),
                ops.cast(age_c <= 3.0, "float32"),
                ops.cast(age_c >= 48.0, "float32"),
                ops.log1p(photo_c),
                ops.cast(vid_c > 0.0, "float32"),
                ops.log1p(qty_c),
                ops.cast(qty_c > 1.0, "float32"),
                ops.log1p(fee_c / qty_c),
                ops.log1p(desc_chars),
                has_second_breed,
            ],
            axis=-1,
        )
