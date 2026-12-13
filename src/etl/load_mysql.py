import csv
import io
import json
from pathlib import Path
from typing import Iterable
import zipfile

from src.config import REPO_ROOT, load_config, resolve_path
from src.etl.db import mysql_connection, wait_for_mysql

BATCH_SIZE = 1000


def _read_zip_csv(zf: zipfile.ZipFile, member: str) -> list[dict[str, str]]:
    with zf.open(member) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        return list(reader)


def _batched(rows: list[tuple], size: int) -> Iterable[list[tuple]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _nullable_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _apply_schema(cur, schema_path: Path) -> None:
    sql_text = schema_path.read_text(encoding="utf-8")
    for stmt in sql_text.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


def _export_lookups(
    breeds: list[dict[str, str]],
    colors: list[dict[str, str]],
    states: list[dict[str, str]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "breeds": [
            {"id": int(r["BreedID"]), "type": int(r["Type"]), "name": r["BreedName"].strip()}
            for r in breeds
        ],
        "colors": [
            {"id": int(r["ColorID"]), "name": r["ColorName"].strip()}
            for r in colors
        ],
        "states": [
            {"id": int(r["StateID"]), "name": r["StateName"].strip()}
            for r in states
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ingest_zip_to_mysql(cfg: dict | None = None) -> dict[str, int]:
    cfg = cfg or load_config()
    zip_path = resolve_path(cfg["paths"]["zip_path"])
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    schema_path = REPO_ROOT / "sql" / "schema.sql"

    wait_for_mysql()

    with zipfile.ZipFile(zip_path, "r") as zf:
        breeds = _read_zip_csv(zf, "breed_labels.csv")
        colors = _read_zip_csv(zf, "color_labels.csv")
        states = _read_zip_csv(zf, "state_labels.csv")
        train_rows = _read_zip_csv(zf, "train/train.csv")
        test_rows = _read_zip_csv(zf, "test/test.csv")

    _export_lookups(breeds, colors, states, artifacts_dir / "lookups.json")

    with mysql_connection() as conn:
        with conn.cursor() as cur:
            _apply_schema(cur, schema_path)

            cur.executemany(
                """
                INSERT INTO breed_labels (BreedID, Type, BreedName)
                VALUES (%s, %s, %s)
                ON DUPLICATE KEY UPDATE Type = VALUES(Type), BreedName = VALUES(BreedName)
                """,
                [(int(r["BreedID"]), int(r["Type"]), r["BreedName"].strip()) for r in breeds],
            )
            cur.executemany(
                """
                INSERT INTO color_labels (ColorID, ColorName)
                VALUES (%s, %s)
                ON DUPLICATE KEY UPDATE ColorName = VALUES(ColorName)
                """,
                [(int(r["ColorID"]), r["ColorName"].strip()) for r in colors],
            )
            cur.executemany(
                """
                INSERT INTO state_labels (StateID, StateName)
                VALUES (%s, %s)
                ON DUPLICATE KEY UPDATE StateName = VALUES(StateName)
                """,
                [(int(r["StateID"]), r["StateName"].strip()) for r in states],
            )

            train_sql = """
                INSERT INTO pets_train (
                    PetID, Type, Name, Age, Breed1, Breed2, Gender,
                    Color1, Color2, Color3, MaturitySize, FurLength,
                    Vaccinated, Dewormed, Sterilized, Health, Quantity,
                    Fee, State, RescuerID, VideoAmt, PhotoAmt, Description,
                    AdoptionSpeed
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s
                )
                ON DUPLICATE KEY UPDATE
                    AdoptionSpeed = VALUES(AdoptionSpeed),
                    Description = VALUES(Description),
                    PhotoAmt = VALUES(PhotoAmt)
            """
            train_tuples = [
                (
                    r["PetID"],
                    int(r["Type"]),
                    _nullable_str(r["Name"]),
                    int(r["Age"]),
                    int(r["Breed1"]),
                    int(r["Breed2"]),
                    int(r["Gender"]),
                    int(r["Color1"]),
                    int(r["Color2"]),
                    int(r["Color3"]),
                    int(r["MaturitySize"]),
                    int(r["FurLength"]),
                    int(r["Vaccinated"]),
                    int(r["Dewormed"]),
                    int(r["Sterilized"]),
                    int(r["Health"]),
                    int(r["Quantity"]),
                    int(r["Fee"]),
                    int(r["State"]),
                    r["RescuerID"],
                    int(r["VideoAmt"]),
                    float(r["PhotoAmt"]),
                    _nullable_str(r["Description"]),
                    int(r["AdoptionSpeed"]),
                )
                for r in train_rows
            ]
            for batch in _batched(train_tuples, BATCH_SIZE):
                cur.executemany(train_sql, batch)

            test_sql = """
                INSERT INTO pets_test (
                    PetID, Type, Name, Age, Breed1, Breed2, Gender,
                    Color1, Color2, Color3, MaturitySize, FurLength,
                    Vaccinated, Dewormed, Sterilized, Health, Quantity,
                    Fee, State, RescuerID, VideoAmt, PhotoAmt, Description
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                )
                ON DUPLICATE KEY UPDATE
                    Description = VALUES(Description),
                    PhotoAmt = VALUES(PhotoAmt)
            """
            test_tuples = [
                (
                    r["PetID"],
                    int(r["Type"]),
                    _nullable_str(r["Name"]),
                    int(r["Age"]),
                    int(r["Breed1"]),
                    int(r["Breed2"]),
                    int(r["Gender"]),
                    int(r["Color1"]),
                    int(r["Color2"]),
                    int(r["Color3"]),
                    int(r["MaturitySize"]),
                    int(r["FurLength"]),
                    int(r["Vaccinated"]),
                    int(r["Dewormed"]),
                    int(r["Sterilized"]),
                    int(r["Health"]),
                    int(r["Quantity"]),
                    int(r["Fee"]),
                    int(r["State"]),
                    r["RescuerID"],
                    int(r["VideoAmt"]),
                    float(r["PhotoAmt"]),
                    _nullable_str(r["Description"]),
                )
                for r in test_rows
            ]
            for batch in _batched(test_tuples, BATCH_SIZE):
                cur.executemany(test_sql, batch)

        conn.commit()

        counts: dict[str, int] = {}
        with conn.cursor() as cur:
            for tbl in ("breed_labels", "color_labels", "state_labels", "pets_train", "pets_test"):
                cur.execute(f"SELECT COUNT(*) FROM {tbl}")
                counts[tbl] = int(cur.fetchone()[0])
    return counts


if __name__ == "__main__":
    summary = ingest_zip_to_mysql()
    print("MySQL ingestion complete:", json.dumps(summary, indent=2))
