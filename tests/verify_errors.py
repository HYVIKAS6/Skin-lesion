import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from fastapi.testclient import TestClient

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
with tempfile.TemporaryDirectory() as scratch:
    os.environ["LESION_ARTIFACTS"] = str(Path(scratch) / "artifacts")
    os.environ["LESION_DATASET"] = str(Path(scratch) / "dataset")
    os.environ["LESION_DB"] = str(Path(scratch) / "app.sqlite3")
    with closing(sqlite3.connect(os.environ["LESION_DB"])) as legacy, legacy:
        legacy.execute("CREATE TABLE analysis_event (occurred_at TEXT DEFAULT CURRENT_TIMESTAMP, outcome TEXT NOT NULL)")
        legacy.execute("INSERT INTO analysis_event (outcome) VALUES ('legacy_event')")
    import inference_ui
    # Exercise an installation where neither the custom path nor bundled weights exist.
    inference_ui.ARTIFACTS = Path(os.environ['LESION_ARTIFACTS'])
    from api import app

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        for filename in ("site.css", "site.js", "admin.html", "admin.js"):
            assert client.get(f"/static/{filename}").status_code == 200
        assert client.get("/api/status").json()["model_files"] == {"model.pt": False, "calibration.json": False}
        assert client.get("/api/evaluation").status_code == 404
        assert client.get("/api/evaluation/unknown.png").status_code == 404
        assert client.post("/api/analyze", content=b"bad", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post("/api/analyze", content=b"bad", headers={"Content-Type": "image/jpeg"}).status_code == 422
        assert client.post("/api/analyze", content=b"a" * (8 * 1024 * 1024 + 1), headers={"Content-Type": "image/jpeg"}).status_code == 413
        demos = client.get("/api/demo").json()["samples"]
        assert len(demos) == 7, demos
        image = client.get("/api/demo/" + demos[0])
        assert image.status_code == 200
        assert client.get("/api/demo/unknown.jpg").status_code == 404
        missing = client.post("/api/analyze", content=image.content, headers={"Content-Type": "image/jpeg"})
        assert missing.status_code == 503 and "trained checkpoint" in missing.json()["detail"]
        assert client.get("/api/admin/status").status_code == 503
        os.environ["LESION_ADMIN_TOKEN"] = "local-smoke-test-only"
        assert client.get("/api/admin/status").status_code == 401
        assert client.get("/api/admin/status", headers={"Authorization": "Bearer invalid"}).status_code == 401
        admin = client.get("/api/admin/status", headers={"Authorization": "Bearer local-smoke-test-only"})
        assert admin.status_code == 200
        assert admin.json()["analysis_outcomes"] == {"invalid_image": 1, "model_unavailable": 1, "legacy_event": 1}
        assert admin.json()["database_schema"] == 1
        assert admin.json()["model_verification"]["status"] == "artifacts_missing"
        assert admin.json()["latest_analysis_events_utc"][-1][1] == "legacy_event"
        assert admin.headers["cache-control"] == "no-store"
        with closing(sqlite3.connect(os.environ["LESION_DB"])) as current:
            assert current.execute("PRAGMA user_version").fetchone() == (1,)
            assert current.execute("SELECT COUNT(*) FROM analysis_event").fetchone() == (3,)

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(base / "streamlit_app.py")).run()
    assert not at.exception, at.exception
    assert at.button[0].disabled
    assert any("Evaluation results are not available yet." in item.value for item in at.info)
    at.selectbox[0].select(demos[0]).run()
    assert not at.button[0].disabled
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("trained checkpoint" in error.value for error in at.error)
print("API and Streamlit smoke checks passed with a licensed demonstration image; genuine inference requires real artifacts.")


