"""Recompute held-out inference checks for a previously trained artifact bundle."""
import argparse
import base64
import csv
import json
from pathlib import Path

from PIL import Image
from model import CLASSES, Predictor, file_hash, verify_prediction, write_json

def verify_heldout(dataset, artifacts):
    manifest = dataset / "split.csv"
    evaluation = json.loads((artifacts / "evaluation.json").read_text(encoding="utf-8"))
    predictor = Predictor(artifacts)
    if evaluation["split_sha256"] != file_hash(manifest) or evaluation["checkpoint_sha256"] != predictor.digest:
        raise ValueError("The evaluation, split manifest, and checkpoint must describe the same run.")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    checks = []
    example = None
    for code in CLASSES:
        row = next(row for row in rows if row["dx"] == code)
        with Image.open(dataset / row["path"]) as image:
            result = predictor.predict(image)
        verify_prediction(result)
        check = {"image_id": row["image_id"], "label": code, "prediction": result["class_code"],
                 "grad_cam_has_positive_signal": result["grad_cam_has_positive_signal"]}
        checks.append(check)
        if example is None and check["grad_cam_has_positive_signal"]:
            example = check
            (artifacts / "heldout-gradcam.png").write_bytes(base64.b64decode(result["overlay_png"], validate=True))
    if example is None:
        raise RuntimeError("No positive Grad-CAM signal in the seven held-out checks.")
    write_json(artifacts / "inference_verification.json", {
        "checkpoint_sha256": predictor.digest,
        "calibration_sha256": file_hash(artifacts / "calibration.json"),
        "model_version": result["model_version"], "partition": "test",
        "calibrated_inference_verified": True, "grad_cam_positive_signal_verified": True,
        "gradcam_example": example, "checks": checks,
    })
    print(f"Verified seven held-out predictions and recorded Grad-CAM for {example['image_id']}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    options = parser.parse_args()
    verify_heldout(options.dataset, options.artifacts)
