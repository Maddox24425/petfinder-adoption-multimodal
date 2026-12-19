import argparse
from pathlib import Path
import shutil

from src.config import REPO_ROOT, load_config, resolve_path

DEFAULT_DRIVE_DIR = Path(r"G:\My Drive\PetFinder Adoption")


def _ignore_junk(_src: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith(".pyc")}


def push_to_drive(drive_dir: Path = DEFAULT_DRIVE_DIR, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    drive_dir.mkdir(parents=True, exist_ok=True)

    for folder_name, src_path in [
        ("src", REPO_ROOT / "src"),
        ("configs", REPO_ROOT / "configs"),
        ("tfrecords", resolve_path(cfg["paths"]["tfrecords_dir"])),
    ]:
        dst = drive_dir / folder_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_path, dst, ignore=_ignore_junk)

    shutil.copy2(resolve_path(cfg["paths"]["splits_path"]), drive_dir / "petfinder_splits.parquet")

    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    for fname in ("lightgbm_baseline.json", "lgbm_oof_and_test.npz", "split_summary.json"):
        src_file = outputs_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, drive_dir / fname)

    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    (drive_dir / "artifacts").mkdir(exist_ok=True)
    for fname in ("lookups.json", "lgbm_blend.pkl"):
        src_file = artifacts_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, drive_dir / "artifacts" / fname)

    nb_v2 = REPO_ROOT / "notebooks" / "colab_train_v2.ipynb"
    if nb_v2.exists():
        shutil.copy2(nb_v2, drive_dir / "colab_train_v2.ipynb")

    (drive_dir / "outputs").mkdir(exist_ok=True)
    return {
        "drive_dir": str(drive_dir),
        "tfrecord_shards": len(list((drive_dir / "tfrecords").glob("*.tfrecord"))),
    }


def pull_from_drive(drive_dir: Path = DEFAULT_DRIVE_DIR, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    local_artifacts = resolve_path(cfg["paths"]["artifacts_dir"])
    local_outputs = resolve_path(cfg["paths"]["outputs_dir"])
    local_artifacts.mkdir(parents=True, exist_ok=True)
    local_outputs.mkdir(parents=True, exist_ok=True)

    pulled: list[str] = []
    for name in ("multimodal_best.keras", "calibration.json", "lookups.json", "lgbm_blend.pkl"):
        src = drive_dir / "artifacts" / name
        if src.exists():
            shutil.copy2(src, local_artifacts / name)
            pulled.append(f"artifacts/{name}")

    drive_outputs = drive_dir / "outputs"
    if drive_outputs.exists():
        for item in drive_outputs.rglob("*"):
            if item.is_file():
                rel = item.relative_to(drive_outputs)
                dst = local_outputs / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst)
                pulled.append(f"outputs/{rel.as_posix()}")

    nb_v2 = drive_dir / "colab_train_v2.ipynb"
    if nb_v2.exists():
        shutil.copy2(nb_v2, REPO_ROOT / "notebooks" / "colab_train_v2.ipynb")
        pulled.append("notebooks/colab_train_v2.ipynb")

    return {"pulled": pulled}


def push_code(drive_dir: Path = DEFAULT_DRIVE_DIR) -> dict:
    drive_dir.mkdir(parents=True, exist_ok=True)
    for folder_name, src_path in [("src", REPO_ROOT / "src"), ("configs", REPO_ROOT / "configs")]:
        dst = drive_dir / folder_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_path, dst, ignore=_ignore_junk)
    nb_v2 = REPO_ROOT / "notebooks" / "colab_train_v2.ipynb"
    if nb_v2.exists():
        shutil.copy2(nb_v2, drive_dir / "colab_train_v2.ipynb")
    return {"drive_dir": str(drive_dir), "synced": ["src", "configs", "colab_train_v2.ipynb"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync compact PetFinder bundle with Google Drive Desktop.")
    parser.add_argument("action", choices=["push", "push_code", "pull"])
    parser.add_argument("--drive-dir", type=Path, default=DEFAULT_DRIVE_DIR)
    args = parser.parse_args()

    if args.action == "push":
        res = push_to_drive(args.drive_dir)
    elif args.action == "push_code":
        res = push_code(args.drive_dir)
    else:
        res = pull_from_drive(args.drive_dir)
    print(res)
