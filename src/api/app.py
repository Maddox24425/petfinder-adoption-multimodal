from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import keras
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import tensorflow as tf

from src.api.history import PredictionHistoryStore
from src.api.schemas import (
    HealthResponse,
    HistoryResponse,
    ModelInfoResponse,
    PlotMeta,
    PredictionResponse,
    SamplePet,
)
from src.config import REPO_ROOT
from src.inference.predictor import PetAdoptionPredictor

SAMPLES_DIR = Path(__file__).resolve().parent / "sample_pets"
FRONTEND_DIR = REPO_ROOT / "frontend"
PLOTS_DIR = REPO_ROOT / "outputs" / "plots"
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_MB", "10")) * 1024 * 1024

FEATURED_PLOTS = [
    ("ablation_and_progression.png", "Ablation Benchmark & Test Progression", "Benchmark"),
    ("confusion_matrix_detailed.png", "Confusion Matrix & Per-Class F1", "Classification"),
    ("roc_curves.png", "One-vs-Rest & Cumulative Ordinal ROC Curves", "Ranking"),
    ("mc_uncertainty_diagnostics.png", "MC Dropout Uncertainty & Calibration", "Uncertainty"),
    ("training_curves.png", "Two-Stage Fine-Tuning Learning Curves", "Training"),
    ("hyperband_trials.png", "KerasTuner Hyperband Trial Analysis", "Tuning"),
    ("gradcam_gallery.png", "Held-Out Test Ordinal Grad-CAM Gallery", "Explainability"),
]


class AppState:
    predictor: PetAdoptionPredictor | None = None
    lookups: dict = {"breeds": [], "colors": [], "states": []}
    ablation: dict = {}
    samples: list[dict] = []
    history: PredictionHistoryStore | None = None
    started_at: float = time.monotonic()


state = AppState()


def _load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def _resolve_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return Path(env_path)
    default_best = REPO_ROOT / "artifacts" / "multimodal_best.keras"
    if default_best.exists():
        return default_best
    return REPO_ROOT / "artifacts" / "multimodal_smoke.keras"


def _resolve_history_sqlite_path() -> Path:
    env_path = os.getenv("HISTORY_SQLITE_PATH")
    if env_path:
        return Path(env_path)
    return REPO_ROOT / "data" / "predictions.db"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.started_at = time.monotonic()
    lookup_path = Path(os.getenv("LOOKUP_PATH", str(REPO_ROOT / "artifacts" / "lookups.json")))
    state.lookups = _load_json(lookup_path, {"breeds": [], "colors": [], "states": []})
    state.ablation = _load_json(REPO_ROOT / "outputs" / "ablation_results.json", {})
    state.samples = _load_json(SAMPLES_DIR / "samples.json", [])
    state.history = PredictionHistoryStore(_resolve_history_sqlite_path())

    model_path = _resolve_model_path()
    cal_path = Path(os.getenv("CALIBRATION_PATH", str(REPO_ROOT / "artifacts" / "calibration.json")))
    if model_path.exists():
        state.predictor = PetAdoptionPredictor(model_path=model_path, calibration_path=cal_path)
    else:
        state.predictor = None
    yield


app = FastAPI(
    title="PetFinder Multimodal Adoption Speed ML Microservice",
    description=(
        "Production inference API combining Tabular + Name preprocessing, Multi-Photo CNN "
        "(with deterministic ordinal Grad-CAM), and GloVe BiLSTM+Attention+Normalized TF-IDF "
        "text branches with Heteroscedastic Monotonic CORAL and 40-pass vectorized MC Dropout."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _lookup_name(items: list[dict], item_id: int, default: str) -> str:
    for row in items:
        if int(row["id"]) == int(item_id):
            return str(row["name"])
    return default


def _validate_image_bytes(raw_bytes: bytes) -> None:
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        max_mb = MAX_IMAGE_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Uploaded photo exceeds the {max_mb} MB limit.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    pred = state.predictor
    return HealthResponse(
        status="ok",
        model_loaded=pred is not None,
        model_path=str(pred.model_path.name) if pred else None,
        target_mode=pred.target_mode if pred else None,
        mc_passes=pred.mc_passes if pred else None,
        entropy_threshold=round(pred.entropy_threshold, 4) if pred else None,
        history_backend=state.history.backend_name if state.history else "disabled",
        tensorflow_version=tf.__version__,
        keras_version=keras.__version__,
        uptime_seconds=round(time.monotonic() - state.started_at, 1),
    )


@app.get("/api/v1/lookups", tags=["Metadata"])
@app.get("/api/lookups", include_in_schema=False)
def get_lookups() -> dict:
    return state.lookups


@app.get("/api/v1/samples", response_model=list[SamplePet], tags=["Metadata"])
def list_samples() -> list[SamplePet]:
    return [
        SamplePet(
            id=item["id"],
            title=item["title"],
            subtitle=item["subtitle"],
            pet_id=item["pet_id"],
            true_tier=int(item["true_tier"]),
            image_url=f"/api/v1/samples/{item['id']}/image",
            payload=item["payload"],
        )
        for item in state.samples
    ]


@app.get("/api/v1/samples/{sample_id}/image", tags=["Metadata"])
def get_sample_image(sample_id: str) -> FileResponse:
    match = next((s for s in state.samples if s["id"] == sample_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Sample pet not found.")
    img_path = SAMPLES_DIR / match["image_filename"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample pet image missing.")
    return FileResponse(img_path, media_type="image/jpeg")


@app.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Metadata"])
def get_model_info() -> ModelInfoResponse:
    pred = state.predictor
    mm = state.ablation.get("details", {}).get("multimodal", {})
    mm_test = mm.get("test", {})
    plots = [
        PlotMeta(filename=fname, title=title, category=cat, url=f"/api/v1/plots/{fname}")
        for fname, title, cat in FEATURED_PLOTS
        if (PLOTS_DIR / fname).exists()
    ]
    return ModelInfoResponse(
        project_name="Multimodal Pet Adoption Speed Predictor",
        backbone=str(state.ablation.get("backbone", "EfficientNetV2S")),
        target_mode=pred.target_mode if pred else str(state.ablation.get("winning_loss_mode", "coral")),
        mc_passes=pred.mc_passes if pred else 40,
        thresholds=[round(float(t), 4) for t in pred.rounder.thresholds] if pred else mm.get("thresholds", []),
        entropy_threshold=round(pred.entropy_threshold, 4) if pred else mm.get("calibration", {}).get("entropy_threshold", 1.5),
        epistemic_mi_threshold=round(pred.epistemic_mi_threshold, 4) if pred else mm.get("calibration", {}).get("epistemic_mi_threshold", 0.01),
        ablation_table=state.ablation.get("table", []),
        selective_prediction={
            "full_test_qwk": mm_test.get("qwk"),
            "full_test_mae": mm_test.get("mae"),
            "confident_qwk": mm_test.get("confident_qwk"),
            "flagged_qwk": mm_test.get("flagged_qwk"),
            "confident_mae": mm_test.get("confident_mae"),
            "flagged_mae": mm_test.get("flagged_mae"),
            "confident_fraction": mm_test.get("confident_fraction"),
            "coral_mean_roc_auc": mm_test.get("coral_mean_roc_auc"),
            "ovr_macro_roc_auc": mm_test.get("ovr_macro_roc_auc"),
            "primary_uncertainty_metric": mm.get("calibration", {}).get("primary_uncertainty_metric", "entropy"),
            # Legacy keys for smooth UI compatibility
            "confident_85_qwk": mm_test.get("confident_qwk"),
            "flagged_15_qwk": mm_test.get("flagged_qwk"),
        },
        best_hyperparameters=state.ablation.get("best_hyperparameters", {}),
        plots=plots,
    )


@app.get("/api/v1/plots/{filename}", tags=["Metadata"])
def get_plot(filename: str) -> FileResponse:
    allowed = {fname for fname, _, _ in FEATURED_PLOTS}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Evaluation plot not found.")
    plot_path = PLOTS_DIR / filename
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation plot file missing.")
    return FileResponse(plot_path, media_type="image/png")


@app.get("/api/v1/history", response_model=HistoryResponse, tags=["History"])
def get_history(limit: int = Query(25, ge=1, le=100)) -> HistoryResponse:
    if state.history is None:
        return HistoryResponse(backend="disabled", count=0, items=[])
    items = state.history.list_recent(limit=limit)
    return HistoryResponse(backend=state.history.backend_name, count=len(items), items=items)


@app.delete("/api/v1/history", tags=["History"])
def clear_history() -> dict:
    if state.history is not None:
        state.history.clear()
    return {"status": "cleared"}


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
@app.post("/api/predict", response_model=PredictionResponse, include_in_schema=False)
async def predict(
    Type: int = Form(1, ge=1, le=2),
    Name: str = Form(""),
    Age: float = Form(12, ge=0, le=300),
    Breed1: int = Form(307),
    Breed2: int = Form(0),
    Gender: int = Form(1, ge=1, le=3),
    Color1: int = Form(1),
    Color2: int = Form(0),
    Color3: int = Form(0),
    MaturitySize: int = Form(2, ge=0, le=4),
    FurLength: int = Form(1, ge=0, le=3),
    Vaccinated: int = Form(2, ge=1, le=3),
    Dewormed: int = Form(2, ge=1, le=3),
    Sterilized: int = Form(2, ge=1, le=3),
    Health: int = Form(1, ge=1, le=3),
    Quantity: float = Form(1, ge=1, le=50),
    Fee: float = Form(0, ge=0, le=10000),
    State: int = Form(41326),
    VideoAmt: float = Form(0, ge=0, le=20),
    PhotoAmt: float = Form(1, ge=0, le=50),
    Description: str = Form(""),
    include_gradcam: bool = Form(True),
    image: UploadFile | None = File(None),
    extra_images: list[UploadFile] | None = File(None),
) -> PredictionResponse:
    if state.predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Place multimodal_best.keras in artifacts/ or set MODEL_DOWNLOAD_URL.",
        )

    image_bytes = await image.read() if image is not None else None
    if image_bytes is not None and len(image_bytes) == 0:
        image_bytes = None
    if image_bytes is not None:
        _validate_image_bytes(image_bytes)

    extra_bytes_list: list[bytes] = []
    if extra_images:
        for up in extra_images[:2]:
            raw = await up.read()
            if raw:
                _validate_image_bytes(raw)
                extra_bytes_list.append(raw)

    n_uploaded = (1 if image_bytes else 0) + len(extra_bytes_list)
    breed1_name = _lookup_name(state.lookups.get("breeds", []), Breed1, "Unknown")
    breed2_name = _lookup_name(state.lookups.get("breeds", []), Breed2, "None")
    state_name = _lookup_name(state.lookups.get("states", []), State, "Unknown")

    payload = {
        "Type": Type,
        "Name": Name[:120],
        "Age": Age,
        "Breed1": Breed1,
        "Breed2": Breed2,
        "Breed1Name": breed1_name,
        "Breed2Name": breed2_name,
        "Gender": Gender,
        "Color1": Color1,
        "Color2": Color2,
        "Color3": Color3,
        "MaturitySize": MaturitySize,
        "FurLength": FurLength,
        "Vaccinated": Vaccinated,
        "Dewormed": Dewormed,
        "Sterilized": Sterilized,
        "Health": Health,
        "Quantity": Quantity,
        "Fee": Fee,
        "State": State,
        "StateName": state_name,
        "VideoAmt": VideoAmt,
        "PhotoAmt": max(PhotoAmt, float(n_uploaded)) if n_uploaded > 0 else 0.0,
        "Description": Description[:4000],
    }

    try:
        result = await run_in_threadpool(
            state.predictor.predict,
            payload,
            image_bytes,
            include_gradcam,
            extra_bytes_list,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc

    if state.history is not None:
        pred_id, created_at = state.history.record(payload, result)
        result["prediction_id"] = pred_id
        result["timestamp_utc"] = created_at

    return PredictionResponse(**result)


if FRONTEND_DIR.exists() and os.getenv("SERVE_LOCAL_FRONTEND", "true").lower() == "true":
    if (FRONTEND_DIR / "css").exists():
        app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="frontend-css")
    if (FRONTEND_DIR / "js").exists():
        app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="frontend-js")

    @app.get("/", include_in_schema=False)
    def dev_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
