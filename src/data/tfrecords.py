import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import load_config, resolve_path
from src.data.image_utils import IMAGE_STAT_NAMES, encode_letterbox_jpeg


def _bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _str_feature(value: str) -> tf.train.Feature:
    return _bytes_feature((value or "").encode("utf-8"))


def _float_feature(value: float) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))


def _float_list_feature(values: list[float]) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(v) for v in values]))


def _int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))


def _serialize_row(
    row: dict,
    photo_bytes_list: list[bytes],
    cont_cols: list[str],
    cat_int_cols: list[str],
    cat_str_cols: list[str],
) -> bytes:
    mask = [1.0 if b else 0.0 for b in photo_bytes_list]
    has_image = 1.0 if any(mask) else 0.0
    img_stats = [float(row.get(col, 0.0)) for col in IMAGE_STAT_NAMES]

    features = {
        "PetID": _str_feature(str(row["PetID"])),
        "Name": _str_feature(str(row.get("Name", "") or "")),
        "has_image": _float_feature(has_image),
        "image_mask": _float_list_feature(mask),
        "image_stats": _float_list_feature(img_stats),
        "Description": _str_feature(str(row.get("Description", "") or "")),
        "BreedColorCross": _str_feature(str(row["BreedColorCross"])),
        "AdoptionSpeed": _int64_feature(int(row["AdoptionSpeed"])),
        "dev_fold": _int64_feature(int(row.get("dev_fold", -1))),
    }
    for slot_idx, raw_b in enumerate(photo_bytes_list):
        features[f"image_bytes_{slot_idx}"] = _bytes_feature(raw_b)
    for col in cont_cols:
        features[col] = _float_feature(float(row[col]))
    for col in cat_int_cols:
        features[col] = _int64_feature(int(row[col]))
    for col in cat_str_cols:
        features[col] = _str_feature(str(row[col]))

    example = tf.train.Example(features=tf.train.Features(feature=features))
    return example.SerializeToString()


def _write_partition(
    sub_df: pd.DataFrame,
    shard_prefix: str,
    n_shards: int,
    out_dir: Path,
    zf: zipfile.ZipFile,
    zip_members: set[str],
    max_photos: int,
    image_size: int,
    jpeg_quality: int,
    cont_cols: list[str],
    cat_int_cols: list[str],
    cat_str_cols: list[str],
) -> dict:
    shard_paths = [out_dir / f"{shard_prefix}_{i:02d}.tfrecord" for i in range(n_shards)]
    writers = [tf.io.TFRecordWriter(str(p)) for p in shard_paths]
    corrupted = 0
    written = 0
    total_photos_encoded = 0

    try:
        for idx, row in enumerate(sub_df.to_dict(orient="records")):
            pet_id = str(row["PetID"])
            photo_bytes: list[bytes] = []
            for slot in range(1, max_photos + 1):
                member = f"train_images/{pet_id}-{slot}.jpg"
                encoded = b""
                if member in zip_members:
                    try:
                        encoded = encode_letterbox_jpeg(zf.read(member), image_size, jpeg_quality)
                        total_photos_encoded += 1
                    except Exception:
                        corrupted += 1
                        encoded = b""
                photo_bytes.append(encoded)

            serialized = _serialize_row(row, photo_bytes, cont_cols, cat_int_cols, cat_str_cols)
            writers[idx % n_shards].write(serialized)
            written += 1
    finally:
        for w in writers:
            w.close()

    total_bytes = sum(p.stat().st_size for p in shard_paths)
    return {
        "rows": written,
        "photos_encoded": total_photos_encoded,
        "corrupted_images": corrupted,
        "shards": [p.name for p in shard_paths],
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    }


def build_tfrecords(cfg: dict | None = None, max_rows_per_partition: int | None = None) -> dict:
    cfg = cfg or load_config()
    zip_path = resolve_path(cfg["paths"]["zip_path"])
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    out_dir = resolve_path(cfg["paths"]["tfrecords_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear legacy v1 shards so train/val/test and dev_f* files never collide.
    for old_file in out_dir.glob("*.tfrecord"):
        old_file.unlink()

    image_size = int(cfg["vision"]["image_size"])
    max_photos = int(cfg["vision"].get("max_photos", 3))
    jpeg_quality = int(cfg["vision"]["jpeg_quality"])
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"])
    n_dev_folds = int(cfg["splits"].get("dev_folds", 5))
    shards_per_fold = int(cfg["tfrecords"].get("shards_per_fold", 2))
    test_shards = int(cfg["tfrecords"].get("test_shards", 2))

    df = pd.read_parquet(splits_path)
    manifest: dict = {
        "version": 2,
        "image_size": image_size,
        "max_photos": max_photos,
        "jpeg_quality": jpeg_quality,
        "resize_mode": "letterbox_aspect_preserving",
        "partitions": {},
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_members = set(zf.namelist())
        for fold in range(n_dev_folds):
            sub = df[df["dev_fold"] == fold].reset_index(drop=True)
            if max_rows_per_partition is not None:
                sub = sub.iloc[:max_rows_per_partition]
            manifest["partitions"][f"dev_f{fold}"] = _write_partition(
                sub_df=sub,
                shard_prefix=f"dev_f{fold}",
                n_shards=shards_per_fold,
                out_dir=out_dir,
                zf=zf,
                zip_members=zip_members,
                max_photos=max_photos,
                image_size=image_size,
                jpeg_quality=jpeg_quality,
                cont_cols=cont_cols,
                cat_int_cols=cat_int_cols,
                cat_str_cols=cat_str_cols,
            )

        test_sub = df[df["split"] == "test"].reset_index(drop=True)
        if max_rows_per_partition is not None:
            test_sub = test_sub.iloc[:max_rows_per_partition]
        manifest["partitions"]["test"] = _write_partition(
            sub_df=test_sub,
            shard_prefix="test",
            n_shards=test_shards,
            out_dir=out_dir,
            zf=zf,
            zip_members=zip_members,
            max_photos=max_photos,
            image_size=image_size,
            jpeg_quality=jpeg_quality,
            cont_cols=cont_cols,
            cat_int_cols=cat_int_cols,
            cat_str_cols=cat_str_cols,
        )

    total_mb = round(sum(p["size_mb"] for p in manifest["partitions"].values()), 2)
    total_photos = int(sum(p["photos_encoded"] for p in manifest["partitions"].values()))
    manifest["total_size_mb"] = total_mb
    manifest["total_photos_encoded"] = total_photos

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_tfrecords()
    print("Multi-photo aspect-preserved TFRecord generation complete:")
    print(json.dumps(info, indent=2))
