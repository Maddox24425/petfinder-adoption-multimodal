from fastapi.testclient import TestClient
import pytest

from src.config import REPO_ROOT


MODEL_PATH = REPO_ROOT / "artifacts" / "multimodal_best.keras"
CAL_PATH = REPO_ROOT / "artifacts" / "calibration.json"
LOOKUP_PATH = REPO_ROOT / "artifacts" / "lookups.json"


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    if not MODEL_PATH.exists():
        pytest.skip("Production model artifact not present locally.")

    import os

    tmp_dir = tmp_path_factory.mktemp("api_test")
    prev_env = {
        k: os.environ.get(k)
        for k in ("MODEL_PATH", "CALIBRATION_PATH", "LOOKUP_PATH", "HISTORY_BACKEND", "HISTORY_SQLITE_PATH")
    }
    os.environ["MODEL_PATH"] = str(MODEL_PATH)
    os.environ["CALIBRATION_PATH"] = str(CAL_PATH)
    os.environ["LOOKUP_PATH"] = str(LOOKUP_PATH)
    os.environ["HISTORY_BACKEND"] = "sqlite"
    os.environ["HISTORY_SQLITE_PATH"] = str(tmp_dir / "test_history.db")

    from src.api.app import app

    with TestClient(app) as client:
        yield client

    for k, v in prev_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_health_and_cors(api_client):
    res = api_client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["target_mode"] == "coral"
    assert body["mc_passes"] == 40
    assert body["history_backend"] == "sqlite"
    assert res.headers.get("access-control-allow-origin") == "*"


def test_lookups_samples_and_model_info(api_client):
    lookups = api_client.get("/api/v1/lookups")
    assert lookups.status_code == 200
    lbody = lookups.json()
    assert len(lbody["breeds"]) > 200
    assert len(lbody["states"]) >= 10

    samples = api_client.get("/api/v1/samples")
    assert samples.status_code == 200
    slist = samples.json()
    assert len(slist) == 4
    img_res = api_client.get(slist[0]["image_url"])
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/jpeg"
    assert len(img_res.content) > 1000

    info = api_client.get("/api/v1/model-info")
    assert info.status_code == 200
    ibody = info.json()
    assert ibody["backbone"] == "EfficientNetV2S"
    assert len(ibody["ablation_table"]) >= 5
    assert len(ibody["plots"]) == 7

    plot_res = api_client.get(ibody["plots"][0]["url"])
    assert plot_res.status_code == 200
    assert plot_res.headers["content-type"] == "image/png"

    bad_plot = api_client.get("/api/v1/plots/not_a_real_plot.png")
    assert bad_plot.status_code == 404


def test_predict_with_real_sample_gradcam_and_history(api_client):
    samples = api_client.get("/api/v1/samples").json()
    sample = samples[0]
    img_bytes = api_client.get(sample["image_url"]).content

    form_data = {k: str(v) for k, v in sample["payload"].items()}
    form_data["include_gradcam"] = "true"

    res = api_client.post(
        "/api/v1/predict",
        data=form_data,
        files={"image": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["prediction_id"]
    assert body["has_image"] is True
    assert 0 <= body["predicted_tier"] <= 4
    assert body["gradcam_overlay_base64"] is not None
    assert body["gradcam_heatmap_base64"] is not None
    assert abs(sum(body["class_probabilities"].values()) - 1.0) < 0.02

    # Photo uploaded with Grad-CAM disabled should keep has_image=True and omit heatmap
    form_no_cam = {k: str(v) for k, v in sample["payload"].items()}
    form_no_cam["include_gradcam"] = "false"
    res_no_cam = api_client.post(
        "/api/v1/predict",
        data=form_no_cam,
        files={"image": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert res_no_cam.status_code == 200
    assert res_no_cam.json()["has_image"] is True
    assert res_no_cam.json()["gradcam_overlay_base64"] is None

    # Missing-image gating + punctuation-only description
    res_no_img = api_client.post(
        "/api/v1/predict",
        data={"Type": "2", "Age": "60", "Description": "!!!"},
    )
    assert res_no_img.status_code == 200
    no_img_body = res_no_img.json()
    assert no_img_body["has_image"] is False
    assert no_img_body["gradcam_overlay_base64"] is None

    # History recorded both predictions
    hist = api_client.get("/api/v1/history")
    assert hist.status_code == 200
    hbody = hist.json()
    assert hbody["count"] >= 2

    cleared = api_client.delete("/api/v1/history")
    assert cleared.status_code == 200
    assert api_client.get("/api/v1/history").json()["count"] == 0


def test_predict_rejects_bad_uploads_and_invalid_fields(api_client):
    bad_img = api_client.post(
        "/api/v1/predict",
        data={"Type": "1", "Age": "12"},
        files={"image": ("fake.jpg", b"not-an-image-bytes", "image/jpeg")},
    )
    assert bad_img.status_code == 400

    bad_type = api_client.post(
        "/api/v1/predict",
        data={"Type": "9", "Age": "12"},
    )
    assert bad_type.status_code == 422
