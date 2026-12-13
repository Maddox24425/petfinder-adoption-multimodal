import keras
from keras import ops
import tensorflow as tf


@keras.saving.register_keras_serializable(package="petfinder")
class MCDropout(keras.layers.Dropout):
    """Monte Carlo Dropout layer (stays active during inference with training=False)."""

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


@keras.saving.register_keras_serializable(package="petfinder")
class EnsureNonEmptyTokens(keras.layers.Layer):
    """Replaces token 0 with [UNK] (1) for empty/punctuation-only text so cuDNN LSTM masks stay valid."""

    def call(self, inputs):
        first = ops.where(ops.equal(inputs[:, :1], 0), ops.ones_like(inputs[:, :1]), inputs[:, :1])
        return ops.concatenate([first, inputs[:, 1:]], axis=1)


@keras.saving.register_keras_serializable(package="petfinder")
class EngineeredPetFeatures(keras.layers.Layer):
    """In-graph domain transforms computed strictly from raw model inputs."""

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


@keras.saving.register_keras_serializable(package="petfinder")
class AdditiveAttention(keras.layers.Layer):
    """Mask-aware attention pooling over Bidirectional LSTM timesteps."""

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
            # Put -1e9 on padded timesteps before softmax so padding receives zero weight.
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
    """Monotonic CORAL ordinal head predicting P(y >= 1), ..., P(y >= K-1)."""

    def __init__(self, num_classes=5, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)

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
        super().build(input_shape)

    def call(self, inputs):
        latent = ops.matmul(inputs, self.kernel)
        steps = ops.softplus(self.bias_deltas) + 1e-4
        zero = ops.zeros((1,), dtype=inputs.dtype)
        offsets = ops.concatenate([zero, ops.cumsum(steps, axis=0)], axis=0)
        biases = self.bias_first - offsets
        return ops.sigmoid(latent + biases)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.num_classes - 1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_classes": self.num_classes})
        return cfg


@keras.saving.register_keras_serializable(package="petfinder")
class OrdinalPearson(keras.metrics.Metric):
    """Streaming Pearson correlation between expected CORAL score and true AdoptionSpeed."""

    def __init__(self, name="ordinal_pearson", **kwargs):
        super().__init__(name=name, **kwargs)
        self.sum_x = self.add_weight(name="sum_x", initializer="zeros")
        self.sum_y = self.add_weight(name="sum_y", initializer="zeros")
        self.sum_xx = self.add_weight(name="sum_xx", initializer="zeros")
        self.sum_yy = self.add_weight(name="sum_yy", initializer="zeros")
        self.sum_xy = self.add_weight(name="sum_xy", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        x = ops.sum(ops.cast(y_pred, "float32"), axis=-1)
        y = ops.sum(ops.cast(y_true, "float32"), axis=-1)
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
