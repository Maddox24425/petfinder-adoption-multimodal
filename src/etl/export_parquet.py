from pathlib import Path
import zipfile

import pandas as pd

from src.config import load_config, resolve_path
from src.etl.db import mysql_connection

JOINED_TRAIN_QUERY = """
SELECT
    p.PetID,
    p.Type,
    COALESCE(p.Name, '') AS Name,
    p.Age,
    p.Breed1,
    p.Breed2,
    COALESCE(b1.BreedName, 'Unknown') AS Breed1Name,
    COALESCE(b2.BreedName, 'None') AS Breed2Name,
    p.Gender,
    p.Color1,
    p.Color2,
    p.Color3,
    COALESCE(c1.ColorName, 'None') AS Color1Name,
    COALESCE(c2.ColorName, 'None') AS Color2Name,
    COALESCE(c3.ColorName, 'None') AS Color3Name,
    p.MaturitySize,
    p.FurLength,
    p.Vaccinated,
    p.Dewormed,
    p.Sterilized,
    p.Health,
    p.Quantity,
    p.Fee,
    p.State,
    COALESCE(s.StateName, 'Unknown') AS StateName,
    p.RescuerID,
    p.VideoAmt,
    p.PhotoAmt,
    COALESCE(p.Description, '') AS Description,
    p.AdoptionSpeed
FROM pets_train p
LEFT JOIN breed_labels b1 ON p.Breed1 = b1.BreedID
LEFT JOIN breed_labels b2 ON p.Breed2 = b2.BreedID
LEFT JOIN color_labels c1 ON p.Color1 = c1.ColorID
LEFT JOIN color_labels c2 ON p.Color2 = c2.ColorID
LEFT JOIN color_labels c3 ON p.Color3 = c3.ColorID
LEFT JOIN state_labels s ON p.State = s.StateID
WHERE p.AdoptionSpeed BETWEEN %s AND %s
ORDER BY p.PetID
"""


def _available_primary_images(zip_path: Path) -> set[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        return {
            name.split("/")[-1][:-6]
            for name in zf.namelist()
            if name.startswith("train_images/") and name.endswith("-1.jpg")
        }


def build_breed_color_cross(df: pd.DataFrame) -> pd.Series:
    return (
        df["Breed1"].astype(str)
        + "_"
        + df["Breed2"].astype(str)
        + "_"
        + df["Color1"].astype(str)
    )


def export_joined_parquet(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    zip_path = resolve_path(cfg["paths"]["zip_path"])
    out_path = resolve_path(cfg["paths"]["parquet_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with mysql_connection(dict_cursor=True) as conn:
        with conn.cursor() as cur:
            cur.execute(JOINED_TRAIN_QUERY, (0, 4))
            rows = cur.fetchall()

    df = pd.DataFrame(rows)
    primary_ids = _available_primary_images(zip_path)
    df["has_image"] = df["PetID"].isin(primary_ids).astype("float32")
    df["BreedColorCross"] = build_breed_color_cross(df)
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["Age"] = df["Age"].clip(lower=0).astype("float32")
    df["Fee"] = df["Fee"].clip(lower=0).astype("float32")
    df["PhotoAmt"] = df["PhotoAmt"].clip(lower=0).astype("float32")
    df["Quantity"] = df["Quantity"].clip(lower=1).astype("float32")
    df["VideoAmt"] = df["VideoAmt"].clip(lower=0).astype("float32")
    df["AdoptionSpeed"] = df["AdoptionSpeed"].astype("int32")

    df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = export_joined_parquet()
    frame = pd.read_parquet(path)
    print(f"Exported {len(frame)} rows x {frame.shape[1]} cols -> {path}")
    print("has_image counts:", frame["has_image"].value_counts().to_dict())
