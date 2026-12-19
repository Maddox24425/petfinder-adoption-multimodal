from pathlib import Path
import tensorflow as tf

from src.data.image_utils import NUM_IMAGE_STATS


def build_feature_spec(cfg):
    max_photos = int(cfg["vision"].get("max_photos", 3))
    spec = {
        "PetID": tf.io.FixedLenFeature([], tf.string),
        "Name": tf.io.FixedLenFeature([], tf.string),
        "has_image": tf.io.FixedLenFeature([], tf.float32),
        "image_mask": tf.io.FixedLenFeature([max_photos], tf.float32),
        "image_stats": tf.io.FixedLenFeature([NUM_IMAGE_STATS], tf.float32),
        "Description": tf.io.FixedLenFeature([], tf.string),
        "BreedColorCross": tf.io.FixedLenFeature([], tf.string),
        "AdoptionSpeed": tf.io.FixedLenFeature([], tf.int64),
        "dev_fold": tf.io.FixedLenFeature([], tf.int64),
    }
    for slot in range(max_photos):
        spec[f"image_bytes_{slot}"] = tf.io.FixedLenFeature([], tf.string)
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


def augment_single_image(image, is_valid, image_size):
    def _apply():
        x = tf.image.random_flip_left_right(image)
        # Random zoom/crop (90%..100%) preserves framing while preventing pixel memorization.
        pad = int(round(image_size * 0.06))
        x = tf.image.resize_with_crop_or_pad(x, image_size + 2 * pad, image_size + 2 * pad)
        x = tf.image.random_crop(x, [image_size, image_size, 3])
        x = tf.image.random_brightness(x, max_delta=18.0)
        x = tf.image.random_contrast(x, lower=0.88, upper=1.12)
        x = tf.image.random_saturation(x, lower=0.90, upper=1.10)
        return tf.clip_by_value(x, 0.0, 255.0)

    return tf.cond(is_valid > 0.5, _apply, lambda: image)


def encode_target(label, target_mode):
    y = tf.cast(label, tf.int32)
    if target_mode == "coral":
        thresholds = tf.constant([1, 2, 3, 4], dtype=tf.int32)
        return tf.cast(y >= thresholds, tf.float32)
    return y


def list_fold_shards(tfrecords_dir, val_fold=0, n_folds=5):
    base = Path(tfrecords_dir)
    val_paths = sorted(base.glob(f"dev_f{val_fold}_*.tfrecord"))
    if not val_paths:
        raise FileNotFoundError(f"No TFRecord shards found for dev_f{val_fold} in {tfrecords_dir}")
    train_paths = []
    for f in range(n_folds):
        if f != val_fold:
            train_paths.extend(sorted(base.glob(f"dev_f{f}_*.tfrecord")))
    return [str(p) for p in train_paths], [str(p) for p in val_paths]


def list_split_shards(tfrecords_dir, split, default_val_fold=0, n_folds=5):
    base = Path(tfrecords_dir)
    if split == "test":
        paths = sorted(base.glob("test_*.tfrecord"))
    elif split == "dev":
        paths = sorted(base.glob("dev_f*_*.tfrecord"))
    elif split == "val":
        paths = sorted(base.glob("val_*.tfrecord"))
        if not paths:
            _, val_list = list_fold_shards(base, val_fold=default_val_fold, n_folds=n_folds)
            return val_list
    elif split == "train":
        paths = sorted(base.glob("train_*.tfrecord"))
        if not paths:
            tr_list, _ = list_fold_shards(base, val_fold=default_val_fold, n_folds=n_folds)
            return tr_list
    else:
        paths = sorted(base.glob(f"{split}_*.tfrecord"))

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
    max_photos = int(cfg["vision"].get("max_photos", 3))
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
            inputs["Name"] = tf.reshape(parsed["Name"], [1])
            inputs["has_image"] = tf.reshape(parsed["has_image"], [1])

        if modality in ("multimodal", "vision"):
            slots = [decode_image(parsed[f"image_bytes_{s}"], image_size) for s in range(max_photos)]
            inputs["images"] = tf.stack(slots, axis=0)
            inputs["image_mask"] = tf.reshape(parsed["image_mask"], [max_photos])
            inputs["has_image"] = tf.reshape(parsed["has_image"], [1])
            inputs["image_stats"] = tf.reshape(parsed["image_stats"], [NUM_IMAGE_STATS])

        if modality in ("multimodal", "text"):
            inputs["Description"] = tf.reshape(parsed["Description"], [1])
            inputs["Name"] = tf.reshape(parsed["Name"], [1])

        return inputs, target

    def finalize_batch_item(inputs, target):
        if "images" not in inputs:
            return inputs, target
        out = dict(inputs)
        imgs = tf.cast(out["images"], tf.float32)
        if training:
            mask = out["image_mask"]
            aug_slots = [
                augment_single_image(imgs[s], mask[s], image_size)
                for s in range(max_photos)
            ]
            imgs = tf.stack(aug_slots, axis=0)
        out["images"] = imgs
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
