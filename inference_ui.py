"""Shared image decoding and lazy predictor loading for both interfaces."""

import io
import json
import os
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
def resolve_artifact_directory():
    bundled = BASE_DIR / "artifacts"
    configured = os.environ.get("LESION_ARTIFACTS", "").strip()
    if not configured:
        return bundled
    candidate = (BASE_DIR / Path(configured).expanduser()).resolve()
    # A stale override from a previous launch can point to an empty directory.
    # Never mix a partially installed custom model with another calibration file.
    if not any((candidate / name).exists() for name in ("model.pt", "calibration.json")):
        if all((bundled / name).is_file() for name in ("model.pt", "calibration.json")):
            return bundled
    return candidate


ARTIFACTS = resolve_artifact_directory()
DATASET = Path(os.getenv("LESION_DATASET", BASE_DIR / "dataset")).resolve()
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORMATS = {"JPEG", "PNG"}
ARTIFACT_NAMES = ("model.pt", "calibration.json")


class InvalidImage(ValueError):
    """The upload cannot be used by the image pipeline."""


class ModelUnavailable(RuntimeError):
    """A locally installed checkpoint/calibration bundle cannot be used."""


class DemoUnavailable(RuntimeError):
    """The local license manifest or demonstration asset cannot be used."""


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise InvalidImage("Choose a JPEG or PNG image up to 8 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in FORMATS or getattr(source, "is_animated", False):
                raise InvalidImage("Choose a single-frame JPEG or PNG image.")
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage("Choose an image with at most 20 million pixels.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise InvalidImage("The image cannot be decoded. Export a new JPEG or PNG and try again.") from None


_predictor_lock = Lock()


def artifact_versions() -> tuple:
    return tuple(
        (stat.st_mtime_ns, stat.st_size)
        for stat in ((ARTIFACTS / name).stat() for name in ARTIFACT_NAMES)
    )


@lru_cache(maxsize=2)
def artifact_digest(name: str, version: tuple) -> str:
    with (ARTIFACTS / name).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verification_status() -> dict:
    try:
        versions = artifact_versions()
    except FileNotFoundError:
        return {"status": "artifacts_missing"}
    except OSError:
        return {"status": "artifacts_unreadable"}

    try:
        verification = json.loads((ARTIFACTS / "inference_verification.json").read_text(encoding="utf-8"))
        calibration = json.loads((ARTIFACTS / "calibration.json").read_text(encoding="utf-8"))
        digest = artifact_digest("model.pt", versions[0])
        calibration_digest = artifact_digest("calibration.json", versions[1])
        if (
            verification.get("checkpoint_sha256") == calibration.get("checkpoint_sha256") == digest
            and verification.get("calibration_sha256") == calibration_digest
            and verification.get("partition") == "test"
            and verification.get("calibrated_inference_verified") is True
            and verification.get("grad_cam_positive_signal_verified") is True
            and calibration.get("method") == "temperature_scaling"
            and calibration.get("fit_partition") == "calibration"
        ):
            return {
                "status": "inference_verified",
                "model_version": verification.get("model_version"),
                "checkpoint_sha256": digest,
            }
    except (OSError, ValueError, AttributeError):
        pass
    return {"status": "artifacts_present_unverified"}


@lru_cache(maxsize=1)
def _load_predictor(versions: tuple):
    from model import Predictor

    return Predictor(ARTIFACTS)


def predict(image: Image.Image) -> dict:
    with _predictor_lock:
        try:
            versions = artifact_versions()
        except FileNotFoundError:
            raise ModelUnavailable("Analysis requires a trained checkpoint and its calibration artifact.") from None
        try:
            predictor = _load_predictor(versions)
        except (AttributeError, EOFError, ImportError, KeyError, OSError,
                RuntimeError, TypeError, UnpicklingError, ValueError) as error:
            raise ModelUnavailable("The model bundle could not be loaded. Review the local application logs.") from error
        return predictor.predict(image)


DEMO_BUNDLE = BASE_DIR / "academic-demo-images.zip"


def _demo_manifest() -> dict:
    local = DATASET / "demo" / "samples.json"
    if local.is_file():
        with local.open(encoding="utf-8-sig") as stream:
            source = json.load(stream)
        samples = [
            item["image"] for item in source["samples"]
            if Path(item["image"]).name == item["image"]
            and (local.parent / item["image"]).is_file()
        ]
        return {"samples": samples, "attribution": source["attribution"], "selected_from": source["selected_from"]}
    if not DEMO_BUNDLE.is_file():
        return {"samples": []}
    with ZipFile(DEMO_BUNDLE) as bundle:
        records = json.loads(bundle.read("ATTRIBUTION.json"))
        samples = [
            item["filename"] for item in records
            if Path(item["filename"]).name == item["filename"]
            and item["filename"] in bundle.namelist()
        ]
    return {
        "samples": samples,
        "attribution": "HAM10000 (c) ViDIR Group, Department of Dermatology, Medical University of Vienna. CC BY-NC 4.0. See accompanying archive for image-level attribution.",
        "selected_from": "public ISIC archive examples; possible training overlap",
    }


def demo_manifest() -> dict:
    try:
        return _demo_manifest()
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        raise DemoUnavailable("The demonstration manifest could not be read.") from error


def demo_bytes(name: str) -> bytes:
    if name not in demo_manifest()["samples"]:
        raise FileNotFoundError(name)
    local = DATASET / "demo" / "samples.json"
    try:
        if local.is_file():
            return local.with_name(name).read_bytes()
        with ZipFile(DEMO_BUNDLE) as bundle:
            return bundle.read(name)
    except (BadZipFile, KeyError, OSError) as error:
        raise DemoUnavailable("The demonstration image could not be read.") from error
