"""Local academic research website and HTTP API."""

import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Column, MetaData, Table, Text, URL, create_engine, func, select, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from inference_ui import (
    ARTIFACT_NAMES,
    ARTIFACTS,
    BASE_DIR,
    DATASET,
    MAX_BYTES,
    DemoUnavailable,
    InvalidImage,
    ModelUnavailable,
    decode_image,
    demo_bytes,
    demo_manifest,
    predict,
    verification_status,
)

WEB = BASE_DIR / "website"
REACT_BUILD = BASE_DIR / "frontend" / "dist"
DATABASE = Path(os.getenv("LESION_DB", BASE_DIR / "runtime" / "app.sqlite3")).resolve()
SCHEMA_VERSION = 1
engine = create_engine(URL.create("sqlite", database=str(DATABASE)), connect_args={"timeout": 5})
metadata = MetaData()
analysis_event = Table(
    "analysis_event",
    metadata,
    Column("occurred_at", Text, server_default=func.current_timestamp()),
    Column("outcome", Text, nullable=False),
)
PLOTS = {"confusion_matrix.png", "reliability.png", "learning_curves.png"}
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with engine.begin() as connection:
        version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version not in {0, SCHEMA_VERSION}:
            raise RuntimeError(f"Unsupported analysis history schema version {version}.")
        metadata.create_all(connection)
        if version == 0:
            # Version zero includes existing deployments with the original event table.
            connection.exec_driver_sql("PRAGMA user_version = 1")
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(title="Calibrated AI Skin Lesion Diagnosis System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/ui", StaticFiles(directory=REACT_BUILD, check_dir=False), name="react")


def record(outcome: str) -> None:
    try:
        with engine.begin() as connection:
            connection.execute(analysis_event.insert().values(outcome=outcome))
    except SQLAlchemyError:
        logger.exception("Unable to record analysis outcome")


def status() -> dict:
    return {
        "model_files": {name: (ARTIFACTS / name).is_file() for name in ARTIFACT_NAMES},
        "evaluation_file": (ARTIFACTS / "evaluation.json").is_file(),
        "split_manifest": (DATASET / "split.csv").is_file(),
        "dataset_statistics": (DATASET / "statistics.json").is_file(),
        "model_verification": verification_status(),
    }


@app.get("/", include_in_schema=False)
def index():
    if (REACT_BUILD / "index.html").is_file():
        return FileResponse(REACT_BUILD / "index.html")
    return FileResponse(WEB / "index.html")


@app.get("/api/status")
def get_status():
    return status()


@app.get("/api/evaluation")
def evaluation():
    try:
        with (ARTIFACTS / "evaluation.json").open(encoding="utf-8") as stream:
            report = json.load(stream)
    except FileNotFoundError:
        raise HTTPException(404, "Evaluation results are not available yet.") from None
    except (OSError, ValueError):
        logger.exception("Unable to read evaluation report")
        raise HTTPException(503, "The evaluation report could not be read.") from None
    return {"results": report, "plots": sorted(name for name in PLOTS if (ARTIFACTS / name).is_file())}


@app.get("/api/evaluation-example")
def evaluation_example():
    try:
        record = json.loads((ARTIFACTS / "inference_verification.json").read_text(encoding="utf-8"))
        example = record["gradcam_example"]
        if not (ARTIFACTS / "heldout-gradcam.png").is_file():
            raise FileNotFoundError
        return example
    except (FileNotFoundError, KeyError):
        raise HTTPException(404, "Held-out Grad-CAM example unavailable.") from None


@app.get("/api/evaluation-example/image")
def evaluation_example_image():
    evaluation_example()
    return FileResponse(ARTIFACTS / "heldout-gradcam.png", media_type="image/png")


@app.get("/api/evaluation/{name}")
def plot(name: str):
    if name not in PLOTS or not (ARTIFACTS / name).is_file():
        raise HTTPException(404, "Evaluation figure unavailable.")
    return FileResponse(ARTIFACTS / name, media_type="image/png")


@app.post("/api/analyze")
async def analyze(request: Request, response: Response):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise HTTPException(415, "Send a JPEG or PNG image.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose an image up to 8 MiB.")
        body.extend(chunk)
    try:
        image = await run_in_threadpool(decode_image, bytes(body))
        result = await run_in_threadpool(predict, image)
    except InvalidImage as error:
        await run_in_threadpool(record, "invalid_image")
        raise HTTPException(422, str(error)) from None
    except ModelUnavailable as error:
        if error.__cause__:
            logger.exception("Model loading failed")
        await run_in_threadpool(record, "model_unavailable")
        raise HTTPException(503, str(error)) from None
    except (RuntimeError, ValueError, OSError):
        logger.exception("Model prediction failed")
        await run_in_threadpool(record, "prediction_error")
        raise HTTPException(503, "Analysis failed. Review the local application logs.") from None
    await run_in_threadpool(record, "prediction_completed")
    response.headers["Cache-Control"] = "no-store"
    return result


@app.get("/api/admin/status")
def admin(request: Request, response: Response):
    secret = os.environ.get("LESION_ADMIN_TOKEN")
    if not secret:
        raise HTTPException(503, "Administration is disabled. Configure LESION_ADMIN_TOKEN to enable it.")
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(credential.encode(), secret.encode()):
        raise HTTPException(401, "Enter a valid administrator token.", headers={"WWW-Authenticate": "Bearer"})
    try:
        with engine.connect() as connection:
            count = connection.execute(
                select(analysis_event.c.outcome, func.count()).group_by(analysis_event.c.outcome)
            ).all()
            recent = connection.execute(
                select(analysis_event.c.occurred_at, analysis_event.c.outcome)
                .order_by(text("analysis_event.rowid DESC")).limit(20)
            ).all()
    except SQLAlchemyError:
        logger.exception("Unable to read analysis history")
        raise HTTPException(503, "Unable to read the local analysis history.") from None
    response.headers["Cache-Control"] = "no-store"
    return {
        **status(),
        "database_schema": SCHEMA_VERSION,
        "analysis_outcomes": {row[0]: row[1] for row in count},
        "latest_analysis_events_utc": [tuple(row) for row in recent],
    }


@app.get("/api/demo")
def demo():
    try:
        return demo_manifest()
    except DemoUnavailable as error:
        logger.exception("Unable to read demonstration manifest")
        raise HTTPException(503, str(error)) from None


@app.get("/api/demo/{name}")
def demo_image(name: str):
    try:
        return Response(demo_bytes(name), media_type="image/jpeg")
    except FileNotFoundError:
        raise HTTPException(404, "Demonstration image unavailable.") from None
    except DemoUnavailable as error:
        logger.exception("Unable to read demonstration image")
        raise HTTPException(503, str(error)) from None
