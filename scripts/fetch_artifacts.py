"""Fetch production model artifacts from remote URLs when not mounted locally.

Useful for GitHub Releases or Hugging Face Hub hosting since multimodal_best.keras
(132 MB) exceeds GitHub's 100 MB standard repository file limit.
"""

import hashlib
import os
from pathlib import Path
import urllib.request


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(target: Path, url: str, expected_sha256: str | None = None) -> bool:
    if target.exists() and target.stat().st_size > 0:
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name} from {url} ...")
    urllib.request.urlretrieve(url, tmp_path)

    if expected_sha256:
        actual = _sha256(tmp_path)
        if actual.lower() != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {target.name}: expected {expected_sha256}, got {actual}"
            )

    tmp_path.replace(target)
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"Saved {target} ({size_mb:.2f} MB).")
    return True


def main() -> None:
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/multimodal_best.keras"))
    cal_path = Path(os.getenv("CALIBRATION_PATH", "artifacts/calibration.json"))
    lookup_path = Path(os.getenv("LOOKUP_PATH", "artifacts/lookups.json"))
    lgbm_path = model_path.parent / "lgbm_blend.pkl"

    downloads = [
        (model_path, os.getenv("MODEL_DOWNLOAD_URL", "").strip(), os.getenv("MODEL_SHA256", "").strip() or None),
        (cal_path, os.getenv("CALIBRATION_DOWNLOAD_URL", "").strip(), None),
        (lookup_path, os.getenv("LOOKUPS_DOWNLOAD_URL", "").strip(), None),
        (lgbm_path, os.getenv("LGBM_BLEND_DOWNLOAD_URL", "").strip(), None),
    ]

    for path, url, digest in downloads:
        if path.exists():
            continue
        if url:
            download_if_missing(path, url, expected_sha256=digest)
        else:
            print(f"Notice: {path} not present locally and no download URL configured.")


if __name__ == "__main__":
    main()
