"""Train a MobileNetV3-Small classifier and serve calibrated, explainable predictions."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES = {
    "nv": "Melanocytic nevi",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesions",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "vasc": "Vascular lesions",
    "df": "Dermatofibroma",
}
CLASSES = tuple(CLASS_NAMES)
ARCHITECTURE = "mobilenet_v3_small"
SIZE = 224
BIN_COUNT = 15
MAX_PIXELS = 24_000_000


def network(pretrained=False):
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def preprocess(image, augment=None):
    image = ImageOps.exif_transpose(image).convert("RGB").resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR
    )
    if augment is not None:
        image = augment(image)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    mean = pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (pixels - mean) / std


class Lesions(Dataset):
    def __init__(self, root, rows, split):
        self.root = root
        self.rows = [row for row in rows if row["split"] == split]
        self.augment = None
        if split == "train":
            from torchvision import transforms

            self.augment = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(12, fill=128),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            tensor = preprocess(image, self.augment)
        return tensor, CLASSES.index(row["dx"])


@torch.no_grad()
def score(model, batches, device):
    model.eval()
    logits, targets = [], []
    for images, labels in batches:
        logits.append(model(images.to(device)).cpu())
        targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def temperature_scale(logits, targets):
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    values = logits.numpy().astype(np.float64)
    rows = np.arange(len(targets))

    def validation_nll(log_temperature):
        scaled = values / math.exp(log_temperature)
        return (logsumexp(scaled, axis=1) - scaled[rows, targets.numpy()]).mean()

    # Bounds avoid numerical degeneracy for separable or uninformative predictions.
    result = minimize_scalar(validation_nll, bounds=(-5, 5), method="bounded")
    if not result.success or not math.isfinite(result.fun):
        raise RuntimeError("Temperature optimization did not converge.")
    return math.exp(result.x) if result.fun < validation_nll(0) else 1.0


def reliability(probabilities, targets):
    confidence, predicted = probabilities.max(dim=1)
    correct = predicted.eq(targets)
    bins = []
    for index in range(BIN_COUNT):
        low, high = index / BIN_COUNT, (index + 1) / BIN_COUNT
        members = confidence.ge(low) & (
            confidence.le(high) if index == BIN_COUNT - 1 else confidence.lt(high)
        )
        count = int(members.sum())
        if count:
            bins.append({
                "lower": low,
                "upper": high,
                "count": count,
                "confidence": float(confidence[members].mean()),
                "accuracy": float(correct[members].float().mean()),
            })
    ece = sum(
        point["count"] * abs(point["accuracy"] - point["confidence"]) for point in bins
    ) / len(targets)
    return bins, ece


def write_plots(directory, matrix, history, raw_bins, calibrated_bins):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Test images")
    axis.set(
        xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
        xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Predicted class",
        ylabel="True class", title="Held-out test confusion matrix",
    )
    for (row, col), count in np.ndenumerate(matrix):
        axis.text(col, row, str(count), ha="center", va="center",
                  color="white" if count > matrix.max() / 2 else "black")
    figure.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for axis, bins, title in zip(axes, (raw_bins, calibrated_bins), ("Raw", "Calibrated")):
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.scatter([b["confidence"] for b in bins], [b["accuracy"] for b in bins],
                     s=[20 + 100 * b["count"] / sum(x["count"] for x in bins) for b in bins])
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence",
                 ylabel="Observed accuracy", title=title)
    figure.suptitle("Held-out test reliability (15 equal-width bins)")
    figure.savefig(directory / "reliability.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for axis, metric, label in zip(axes, ("nll", "accuracy"), ("Cross-entropy", "Accuracy")):
        for split, name in (("train", "Training"), ("val", "Validation")):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history],
                      marker="o", label=name)
        axis.set(xlabel="Epoch", ylabel=label)
        axis.legend()
    figure.savefig(directory / "learning_curves.png", dpi=150)
    plt.close(figure)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(model, loaders, device, temp, directory, history, split_hash, run_settings):
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

    logits, targets = score(model, loaders["test"], device)
    raw = logits.softmax(dim=1)
    calibrated = (logits / temp).softmax(dim=1)
    raw_bins, raw_ece = reliability(raw, targets)
    calibrated_bins, calibrated_ece = reliability(calibrated, targets)
    predicted = logits.argmax(dim=1)
    matrix = confusion_matrix(targets, predicted, labels=range(len(CLASSES)))
    report = classification_report(
        targets, predicted, labels=range(len(CLASSES)), target_names=CLASSES,
        zero_division=0, output_dict=True,
    )

    latency = []
    probe = loaders["test"].dataset[0][0].unsqueeze(0).to(device)
    with torch.no_grad():
        for attempt in range(11):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(probe)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if attempt:
                latency.append((time.perf_counter() - start) * 1000)

    counts = {}
    for split, loader in loaders.items():
        counts[split] = {
            code: sum(row["dx"] == code for row in loader.dataset.rows) for code in CLASSES
        }
    representatives = {}
    test_rows = loaders["test"].dataset.rows
    for name, mask in (("correct", predicted.eq(targets)), ("incorrect", predicted.ne(targets))):
        indices = mask.nonzero(as_tuple=True)[0].tolist()
        representatives[name] = [{
            "image_id": test_rows[index]["image_id"],
            "true_class": CLASSES[targets[index]],
            "predicted_class": CLASSES[predicted[index]],
            "confidence_calibrated": float(calibrated[index, predicted[index]]),
        } for index in indices[:5]]
    metrics = {
        "architecture": ARCHITECTURE,
        "checkpoint_sha256": file_hash(directory / "model.pt"),
        "split_sha256": split_hash,
        "training": run_settings,
        "accuracy": float(predicted.eq(targets).float().mean()),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_order": CLASSES,
        "class_counts": counts,
        "epochs": history,
        "macro_roc_auc_raw_ovr": float(roc_auc_score(targets, raw, multi_class="ovr")),
        "macro_roc_auc_calibrated_ovr": float(roc_auc_score(targets, calibrated, multi_class="ovr")),
        "raw_nll": float(nn.functional.cross_entropy(logits, targets)),
        "calibrated_nll": float(nn.functional.cross_entropy(logits / temp, targets)),
        "raw_ece": raw_ece,
        "calibrated_ece": calibrated_ece,
        "raw_reliability": raw_bins,
        "calibrated_reliability": calibrated_bins,
        "temperature": temp,
        "checkpoint_bytes": (directory / "model.pt").stat().st_size,
        "median_forward_ms_batch_1": float(np.median(latency)),
        "latency_device": str(device),
        "representatives": representatives,
    }
    write_plots(directory, matrix, history, raw_bins, calibrated_bins)
    write_json(directory / "evaluation.json", metrics)


def train(args):
    from prepare import PARTITIONS, verify_split

    target = args.artifacts.resolve()
    if target.exists():
        raise FileExistsError(f"Artifact directory exists: {target}. Choose a new directory.")
    if args.threads < 1:
        raise ValueError("Use at least one PyTorch CPU thread.")
    torch.set_num_threads(args.threads)
    rows = verify_split(args.dataset)
    split_hash = file_hash(args.dataset / "split.csv")
    if args.epochs < 1 or args.batch_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Use positive epochs, batch size of at least 2, and positive learning rate.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports no CUDA device.")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    datasets = {split: Lesions(args.dataset, rows, split) for split in PARTITIONS}
    for split, dataset in datasets.items():
        if {row["dx"] for row in dataset.rows} != set(CLASSES):
            raise ValueError(f"The {split} partition must contain each HAM10000 class.")
    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train")
        for split, dataset in datasets.items()
    }
    model = network(pretrained=True).to(device)
    if not args.fine_tune:
        model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.lr
    )
    counts = torch.bincount(
        torch.tensor([CLASSES.index(row["dx"]) for row in datasets["train"].rows]),
        minlength=len(CLASSES),
    )
    class_weights = counts.float().rsqrt().to(device)
    run_settings = {
        "pretrained_weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "features_frozen": not args.fine_tune,
        "seed": args.seed,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "training_device": str(device),
        "patient_wise_isolation_verified": all(row.get("patient_id") for row in rows),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        history = []
        best_nll = float("inf")
        checkpoint = stage / "model.pt"
        for epoch in range(1, args.epochs + 1):
            model.train()
            if not args.fine_tune:
                model.features.eval()
            nll = correct = total = 0
            for images, labels in loaders["train"]:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels, weight=class_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("Training loss became non-finite.")
                loss.backward()
                optimizer.step()
                nll += nn.functional.cross_entropy(logits.detach(), labels, reduction="sum").item()
                correct += logits.detach().argmax(dim=1).eq(labels).sum().item()
                total += len(labels)

            val_logits, val_targets = score(model, loaders["val"], device)
            val_nll = float(nn.functional.cross_entropy(val_logits, val_targets))
            if not math.isfinite(val_nll):
                raise RuntimeError("Validation loss became non-finite.")
            history.append({
                "epoch": epoch, "train_nll": nll / total, "train_accuracy": correct / total,
                "val_nll": val_nll,
                "val_accuracy": float(val_logits.argmax(dim=1).eq(val_targets).float().mean()),
            })
            print(json.dumps(history[-1]), flush=True)
            if val_nll < best_nll:
                torch.save({
                    "state_dict": model.state_dict(), "class_order": CLASSES,
                    "architecture": ARCHITECTURE, "split_sha256": split_hash,
                    "epoch": epoch,
                }, checkpoint)
                best_nll = val_nll

        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
        calibration_logits, calibration_targets = score(model, loaders["calibration"], device)
        temp = temperature_scale(calibration_logits, calibration_targets)
        write_json(stage / "calibration.json", {
            "method": "temperature_scaling",
            "fit_partition": "calibration",
            "temperature": temp,
            "calibration_count": len(calibration_targets),
            "calibration_raw_nll": float(nn.functional.cross_entropy(calibration_logits, calibration_targets)),
            "calibration_scaled_nll": float(nn.functional.cross_entropy(calibration_logits / temp, calibration_targets)),
            "checkpoint_sha256": file_hash(checkpoint),
        })
        evaluate(model, loaders, device, temp, stage, history, split_hash, run_settings)
        predictor = Predictor(stage)
        checks = []
        for code in CLASSES:
            row = next(row for row in datasets["test"].rows if row["dx"] == code)
            with Image.open(args.dataset / row["path"]) as image:
                result = predictor.predict(image)
            verify_prediction(result)
            checks.append({
                "image_id": row["image_id"],
                "label": row["dx"],
                "prediction": result["class_code"],
                "grad_cam_has_positive_signal": result["grad_cam_has_positive_signal"],
            })
        write_json(stage / "inference_verification.json", {
            "checkpoint_sha256": predictor.digest,
            "calibration_sha256": file_hash(stage / "calibration.json"),
            "model_version": result["model_version"],
            "partition": "test",
            "calibrated_inference_verified": True,
            "grad_cam_positive_signal_verified": any(
                check["grad_cam_has_positive_signal"] for check in checks
            ),
            "checks": checks,
        })
        stage.rename(target)
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


class Predictor:
    """Share one read-only model between the API and the academic prototype."""

    def __init__(self, artifact_dir):
        directory = Path(artifact_dir)
        checkpoint = directory / "model.pt"
        metadata = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        self.digest = file_hash(checkpoint)
        try:
            self.temperature = float(metadata["temperature"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Calibration file is missing a valid temperature.") from exc
        if (
            metadata.get("checkpoint_sha256") != self.digest
            or metadata.get("method") != "temperature_scaling"
            or metadata.get("fit_partition") != "calibration"
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Calibration does not match the checkpoint or is invalid.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("class_order") != CLASSES or state.get("architecture") != ARCHITECTURE:
            raise ValueError("Checkpoint architecture or class order is incompatible.")
        self.model = network()
        self.model.load_state_dict(state["state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)

    def predict(self, image):
        if image.width * image.height > MAX_PIXELS:
            raise ValueError(f"Image exceeds the {MAX_PIXELS:,}-pixel limit.")
        start = time.perf_counter()
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        tensor = preprocess(image).unsqueeze(0)
        with torch.enable_grad():
            # Compute the derivative on this request's final convolutional activation.
            # Detached activations avoid accumulating gradients on shared model parameters.
            activation = self.model.features(tensor).detach().requires_grad_(True)
            logits = self.model.classifier(self.model.avgpool(activation).flatten(1))[0]
            predicted = int(logits.argmax())
            gradient = torch.autograd.grad(logits[predicted], activation)[0]
        logits = logits.detach()
        if not torch.isfinite(logits).all() or not torch.isfinite(gradient).all():
            raise ValueError("Model produced a non-finite prediction or Grad-CAM.")
        raw = logits.softmax(dim=0)
        calibrated = (logits / self.temperature).softmax(dim=0)

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation.detach()).sum(dim=1).relu()[0]
        peak = float(cam.max())
        if peak:
            cam = cam / peak
        gray = Image.fromarray((cam.numpy() * 255).round().astype(np.uint8))
        gray = gray.resize(preview.size, Image.Resampling.BILINEAR)
        # A dark violet to orange scale indicates relative positive influence.
        heatmap = ImageOps.colorize(gray, "#111627", "#ffd280", mid="#9a315e")
        overlay = preview.copy()
        overlay.paste(heatmap, mask=gray.point(lambda value: round(value * 0.55)))
        heatmap_png, overlay_png = png(heatmap), png(overlay)
        code = CLASSES[predicted]
        return {
            "class_code": code, "class_name": CLASS_NAMES[code],
            "confidence_raw": float(raw[predicted]),
            "confidence_calibrated": float(calibrated[predicted]),
            "probabilities": dict(zip(CLASSES, calibrated.tolist())),
            "model_version": f"{ARCHITECTURE}-{self.digest[:12]}",
            "inference_ms": (time.perf_counter() - start) * 1000,
            "heatmap_png": heatmap_png, "overlay_png": overlay_png,
            "grad_cam_has_positive_signal": peak > 0,
        }


def verify_prediction(result):
    for field in ("heatmap_png", "overlay_png"):
        with Image.open(io.BytesIO(base64.b64decode(result[field], validate=True))) as image:
            image.verify()
    probabilities = result["probabilities"]
    if (
        set(probabilities) != set(CLASSES)
        or not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values())
        or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6)
        or not math.isclose(
            probabilities[result["class_code"]], result["confidence_calibrated"], abs_tol=1e-6
        )
    ):
        raise RuntimeError("Calibrated probabilities failed the prediction integrity check.")


def verify(args):
    predictor = Predictor(args.artifacts)
    with Image.open(args.image) as image:
        result = predictor.predict(image)
    verify_prediction(result)
    if not result["grad_cam_has_positive_signal"]:
        raise RuntimeError("Grad-CAM completed but found no positive signal for this image.")
    del result["heatmap_png"], result["overlay_png"]
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--dataset", type=Path, default=Path("dataset"))
    training.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=2026)
    training.add_argument("--threads", type=int, default=4)
    training.add_argument("--fine-tune", action="store_true", help="Train the pretrained feature layers as well")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    verification = commands.add_parser("verify")
    verification.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    verification.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args)
        else:
            verify(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
