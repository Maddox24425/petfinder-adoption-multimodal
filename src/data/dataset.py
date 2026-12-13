from pathlib import Path
import tensorflow as tf


def build_feature_spec(cfg):
    spec = {
        "PetID": tf.io.FixedLenFeature([], tf.string),
        "image_bytes": tf.io.FixedLenFeature([], tf.string),
        "has_image": tf.io.FixedLenFeature([], tf.float32),
        "Description": tf.io.FixedLenFeature([], tf.string),
        "BreedColorCross": tf.io.FixedLenFeature([], tf.string),
        "AdoptionSpeed": tf.io.FixedLenFeature([], tf.int64),
    }
    for col in cfg["features"]["continuous"]:
        spec[col] = tf.io.FixedLenFeature([], tf.float32)
    for col in cfg["features"]["categorical_int"]:
        spec[col] = tf.io.FixedLenFeature([], tf.int64)
    for col in cfg["features"]["categorical_str"]:
        spec[col] = tf.io.FixedLenFeature([], tf.string)
    return spec


def decode_image(image_bytes, image_size):
    def _from_jpeg():
        img = tf.io.decode_jpeg(image_bytes, channels=3)
        img = tf.image.resize(img, [image_size, image_size])
        return tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)

    def _blank():
        return tf.zeros([image_size, image_size, 3], dtype=tf.uint8)

    img = tf.cond(tf.strings.length(image_bytes) > 0, _from_jpeg, _blank)
    img.set_shape([image_size, image_size, 3])
    return img


def augment_image(image, has_image):
    def _apply():
        x = tf.image.random_flip_left_right(image)
        x = tf.image.random_brightness(x, max_delta=18.0)
        x = tf.image.random_contrast(x, lower=0.88, upper=1.12)
        return tf.clip_by_value(x, 0.0, 255.0)

    return tf.cond(has_image > 0.5, _apply, lambda: image)


def encode_target(label, target_mode):
    y = tf.cast(label, tf.int32)
    if target_mode == "coral":
        thresholds = tf.constant([1, 2, 3, 4], dtype=tf.int32)
        return tf.cast(y >= thresholds, tf.float32)
    return y


def list_split_shards(tfrecords_dir, split):
    paths = sorted(Path(tfrecords_dir).glob(f"{split}_*.tfrecord"))
    if not paths:
        raise FileNotFoundError(f"No TFRecord shards found for split='{split}' in {tfrecords_dir}")
    return [str(p) for p in paths]


def build_dataset(
    shard_paths,
    cfg,
    modality="multimodal",
    target_mode="coral",
    batch_size=None,
    training=False,
    cache=False,
    shuffle_buffer=4096,
    seed=42,
):
    image_size = int(cfg["vision"]["image_size"])
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"])
    spec = build_feature_spec(cfg)
    bs = batch_size or int(cfg["training"]["batch_size"])

    def parse_example(serialized):
        parsed = tf.io.parse_single_example(serialized, spec)
        target = encode_target(parsed["AdoptionSpeed"], target_mode)
        inputs = {}

        if modality in ("multimodal", "tabular"):
            for col in cont_cols:
                inputs[col] = tf.reshape(parsed[col], [1])
            for col in cat_int_cols:
                inputs[col] = tf.reshape(tf.cast(parsed[col], tf.int32), [1])
            for col in cat_str_cols:
                inputs[col] = tf.reshape(parsed[col], [1])
            inputs["BreedColorCross"] = tf.reshape(parsed["BreedColorCross"], [1])
            inputs["Description"] = tf.reshape(parsed["Description"], [1])

        if modality in ("multimodal", "vision"):
            inputs["image"] = decode_image(parsed["image_bytes"], image_size)
            inputs["has_image"] = tf.reshape(parsed["has_image"], [1])

        if modality in ("multimodal", "text"):
            inputs["Description"] = tf.reshape(parsed["Description"], [1])

        return inputs, target

    def finalize_batch_item(inputs, target):
        if "image" not in inputs:
            return inputs, target
        out = dict(inputs)
        img = tf.cast(out["image"], tf.float32)
        if training:
            img = augment_image(img, out["has_image"][0])
        out["image"] = img
        return out, target

    # Keep num_parallel_reads=1 for val/test so shard order is strictly deterministic.
    parallel_reads = tf.data.AUTOTUNE if training else 1
    ds = tf.data.TFRecordDataset(shard_paths, num_parallel_reads=parallel_reads)
    ds = ds.map(parse_example, num_parallel_calls=tf.data.AUTOTUNE if training else 1)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(finalize_batch_item, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(bs)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
