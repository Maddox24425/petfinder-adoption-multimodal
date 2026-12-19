import io

import numpy as np
from PIL import Image

IMAGE_STAT_NAMES = [
    "img_log_width",
    "img_log_height",
    "img_aspect_ratio",
    "img_log_bytes",
    "img_brightness",
    "img_contrast",
    "img_log_sharpness",
]
NUM_IMAGE_STATS = len(IMAGE_STAT_NAMES)


def letterbox_resize(
    img: Image.Image,
    target_size: int,
    fill_color: tuple[int, int, int] = (128, 128, 128),
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize preserving aspect ratio onto a square canvas; returns (canvas, (x0, y0, new_w, new_h))."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = target_size / max(w, h, 1)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), fill_color)
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2
    canvas.paste(resized, (x0, y0))
    return canvas, (x0, y0, new_w, new_h)


def encode_letterbox_jpeg(raw_bytes: bytes, image_size: int, quality: int = 88) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        canvas, _ = letterbox_resize(img, image_size)
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def compute_image_stats(raw_bytes: bytes | None) -> np.ndarray:
    """Extract 7 offline, serving-safe image quality statistics from raw JPEG/PNG bytes."""
    if not raw_bytes:
        return np.zeros(NUM_IMAGE_STATS, dtype=np.float32)

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # Simple 2D finite-difference Laplacian variance as a pure-NumPy sharpness proxy.
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(lap.var()) * 1000.0

    aspect = float(np.clip(w / max(h, 1), 0.25, 4.0))
    return np.array(
        [
            np.log1p(float(w)),
            np.log1p(float(h)),
            aspect,
            np.log1p(float(len(raw_bytes))),
            brightness,
            contrast,
            np.log1p(max(0.0, sharpness)),
        ],
        dtype=np.float32,
    )
