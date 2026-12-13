import os
from pathlib import Path

from dotenv import load_dotenv
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    cfg_path = Path(path) if path else REPO_ROOT / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs):
    p = Path(rel_or_abs)
    return p if p.is_absolute() else REPO_ROOT / p


def load_mysql_settings():
    load_dotenv(REPO_ROOT / ".env")
    return {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "database": os.getenv("MYSQL_DATABASE", "petfinder"),
        "user": os.getenv("MYSQL_USER", "petfinder_user"),
        "password": os.getenv("MYSQL_PASSWORD", "petfinder_pass"),
    }
