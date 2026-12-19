from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str | None
    target_mode: str | None
    mc_passes: int | None
    entropy_threshold: float | None
    history_backend: str
    tensorflow_version: str
    keras_version: str
    uptime_seconds: float


class UncertaintyMetrics(BaseModel):
    mc_passes: int
    primary_metric: str = "entropy"
    primary_threshold: float | None = None
    predictive_entropy: float
    epistemic_mi: float
    score_std: float
    entropy_threshold: float
    low_confidence_flag: bool
    review_recommendation: str


class PredictionResponse(BaseModel):
    prediction_id: str | None = None
    timestamp_utc: str | None = None
    predicted_tier: int = Field(..., ge=0, le=4)
    predicted_label: str
    expected_score: float
    confidence_interval_95: list[float]
    class_probabilities: dict[str, float]
    uncertainty: UncertaintyMetrics
    has_image: bool
    photos_used: int = 0
    gradcam_direction: str | None = None
    gradcam_overlay_base64: str | None = None
    gradcam_heatmap_base64: str | None = None
    latency_ms: float


class HistoryItem(BaseModel):
    id: str
    created_at: str
    species: str
    age_months: float
    breed_name: str
    state_name: str
    fee: float
    has_image: bool
    predicted_tier: int
    predicted_label: str
    expected_score: float
    predictive_entropy: float
    epistemic_mi: float
    low_confidence_flag: bool
    latency_ms: float


class HistoryResponse(BaseModel):
    backend: str
    count: int
    items: list[HistoryItem]


class SamplePet(BaseModel):
    id: str
    title: str
    subtitle: str
    pet_id: str
    true_tier: int
    image_url: str
    payload: dict


class PlotMeta(BaseModel):
    filename: str
    title: str
    category: str
    url: str


class ModelInfoResponse(BaseModel):
    project_name: str
    backbone: str
    target_mode: str
    mc_passes: int
    thresholds: list[float]
    entropy_threshold: float
    epistemic_mi_threshold: float
    ablation_table: list[dict]
    selective_prediction: dict
    best_hyperparameters: dict
    plots: list[PlotMeta]
