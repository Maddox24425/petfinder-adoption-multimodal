import io
import json
from pathlib import Path
import zipfile

import pandas as pd
from PIL import Image
import tensorflow as tf

from src.config import load_config, resolve_path


def _bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _str_feature(value: str) -> tf.train.Feature:
    return _bytes_feature((value or "").encode("utf-8"))


def _float_feature(value: float) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))


def _int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))


def _encode_resized_jpeg(raw_bytes: bytes, image_size: int, quality: int) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def _serialize_row(
    row: dict,
    image_bytes: bytes,
    cont_cols: list[str],
    cat_int_cols: list[str],
    cat_str_cols: list[str],
) -> bytes:
    features = {
        "PetID": _str_feature(str(row["PetID"])),
        "image_bytes": _bytes_feature(image_bytes),
        "has_image": _float_feature(1.0 if image_bytes else 0.0),
        "Description": _str_feature(str(row["Description"])),
        "BreedColorCross": _str_feature(str(row["BreedColorCross"])),
        "AdoptionSpeed": _int64_feature(int(row["AdoptionSpeed"])),
    }
    for col in cont_cols:
        features[col] = _float_feature(float(row[col]))
    for col in cat_int_cols:
        features[col] = _int64_feature(int(row[col]))
    for col in cat_str_cols:
        features[col] = _str_feature(str(row[col]))

    example = tf.train.Example(features=tf.train.Features(feature=features))
    return example.SerializeToString()


def build_tfrecords(cfg: dict | None = None, max_rows_per_split: int | None = None) -> dict:
    cfg = cfg or load_config()
    zip_path = resolve_path(cfg["paths"]["zip_path"])
    splits_path = resolve_path(cfg["paths"]["splits_path"])
    out_dir = resolve_path(cfg["paths"]["tfrecords_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(cfg["vision"]["image_size"])
    jpeg_quality = int(cfg["vision"]["jpeg_quality"])
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"])
    shard_counts = {
        "train": int(cfg["tfrecords"]["train_shards"]),
        "val": int(cfg["tfrecords"]["val_shards"]),
        "test": int(cfg["tfrecords"]["test_shards"]),
    }

    df = pd.read_parquet(splits_path)
    manifest: dict = {
        "image_size": image_size,
        "jpeg_quality": jpeg_quality,
        "splits": {},
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_members = set(zf.namelist())
        for split_name, n_shards in shard_counts.items():
            sub = df[df["split"] == split_name].reset_index(drop=True)
            if max_rows_per_split is not None:
                sub = sub.iloc[:max_rows_per_split]

            shard_paths = [out_dir / f"{split_name}_{i:02d}.tfrecord" for i in range(n_shards)]
            writers = [tf.io.TFRecordWriter(str(p)) for p in shard_paths]
            corrupted = 0
            written = 0

            try:
                for idx, row in enumerate(sub.to_dict(orient="records")):
                    member = f"train_images/{row['PetID']}-1.jpg"
                    img_bytes = b""
                    if member in zip_members:
                        try:
                            img_bytes = _encode_resized_jpeg(zf.read(member), image_size, jpeg_quality)
                        except Exception:
                            corrupted += 1
                            img_bytes = b""

                    serialized = _serialize_row(row, img_bytes, cont_cols, cat_int_cols, cat_str_cols)
                    writers[idx % n_shards].write(serialized)
                    written += 1
            finally:
                for w in writers:
                    w.close()

            total_bytes = sum(p.stat().st_size for p in shard_paths)
            manifest["splits"][split_name] = {
                "rows": written,
                "corrupted_images": corrupted,
                "shards": [p.name for p in shard_paths],
                "size_mb": round(total_bytes / (1024 * 1024), 2),
            }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_tfrecords()
    print("TFRecord generation complete:")
    print(json.dumps(info, indent=2))
