import base64
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

outputs = Path(__file__).resolve().parents[1]
work = outputs
artifacts = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else work / "artifacts"
dataset = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else work / "dataset"
sys.path.insert(0, str(outputs))

with tempfile.TemporaryDirectory() as scratch:
    os.environ["LESION_DB"] = str(Path(scratch) / "app.sqlite3")
    os.environ["LESION_ARTIFACTS"] = str(artifacts)
    os.environ["LESION_DATASET"] = str(dataset)
    os.environ["LESION_ADMIN_TOKEN"] = "temporary-local-verification"
    from api import app

    verified = json.loads((artifacts / "inference_verification.json").read_text(encoding="utf-8"))
    records = verified["checks"]
    record = next(item for item in records if item["grad_cam_has_positive_signal"])
    sample = (dataset / "images" / (record["image_id"] + ".jpg")).read_bytes()
    with TestClient(app) as client:
        status = client.get("/api/status").json()
        assert status["model_verification"]["status"] == "inference_verified", status
        response = client.post("/api/analyze", content=sample, headers={"Content-Type": "image/jpeg"})
        assert response.status_code == 200, response.json()
        inference = response.json()
        assert inference["class_code"] == record["prediction"]
        assert inference["model_version"] == status["model_verification"]["model_version"]
        confidence = inference["probabilities"][inference["class_code"]]
        assert math.isclose(inference["confidence_calibrated"], confidence)
        assert len(inference["probabilities"]) == 7
        assert math.isclose(sum(inference["probabilities"].values()), 1, abs_tol=1e-6)
        assert inference["grad_cam_has_positive_signal"] is True
        assert response.headers["cache-control"] == "no-store"
        for name in ("heatmap_png", "overlay_png"):
            with Image.open(io.BytesIO(base64.b64decode(inference[name], validate=True))) as image:
                assert image.format == "PNG"
                image.verify()
        result = client.get("/api/evaluation")
        assert result.status_code == 200, result.json()
        assert result.json()["results"]["checkpoint_sha256"] == verified["checkpoint_sha256"]
        assert set(result.json()["plots"]) == {"confusion_matrix.png", "learning_curves.png", "reliability.png"}
        for name in result.json()["plots"]:
            assert client.get("/api/evaluation/" + name).status_code == 200
        admin = client.get("/api/admin/status", headers={"Authorization": "Bearer temporary-local-verification"})
        assert admin.status_code == 200
        assert admin.json()["analysis_outcomes"] == {"prediction_completed": 1}

    at = AppTest.from_file(str(outputs / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    at.selectbox[0].select_index(0).run()
    at.button[0].click().run()
    assert not at.exception and not at.error, (at.exception, at.error)
    assert len(at.metric) == 2
    assert any("Calibrated model confidence" == metric.label for metric in at.metric)
    assert any("AI model prediction" == header.value for header in at.subheader)
    assert any("Grad-CAM explanation" == header.value for header in at.subheader)
print("FastAPI produced a matching verified held-out prediction, calibrated confidence, and positive Grad-CAM. Streamlit rendered prediction and Grad-CAM from a licensed demonstration image.")

