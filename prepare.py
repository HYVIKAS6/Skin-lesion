"""Audit HAM10000 and create lesion- and exact-duplicate-grouped splits, with patient grouping when available."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
PARTITIONS = ("train", "val", "calibration", "test")
METADATA = Path("raw/HAM10000_metadata.csv")
PATIENTS = Path("patient_map.csv")
MANIFEST = Path("split.csv")
ARCHIVE_SETS = (
    ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip"),
    ("HAM10000_images_part1.zip", "HAM10000_images_part2.zip"),
    ("ISIC2018_Task3_Training_Input.zip",),
)
ATTRIBUTION = (
    "HAM10000 Dataset © ViDIR Group, Department of Dermatology, Medical University of Vienna. "
    "Tschandl, Rosendahl & Kittler (2018), https://doi.org/10.1038/sdata.2018.161. "
    "Data: https://doi.org/10.7910/DVN/DBW86T. ISIC 2018 Challenge Task 3: "
    "Codella et al., https://arxiv.org/abs/1902.03368. "
    "CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/. "
    "Local academic demonstration copies remain unmodified."
)


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(required).issubset(header):
            raise ValueError(f"{path} must contain columns {', '.join(required)}")
        rows = list(reader)
    if not rows or any(not (row.get(field) or "").strip() for row in rows for field in required):
        raise ValueError(f"{path} has no rows or has blank required fields")
    return rows


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as temporary:
        pending = Path(temporary.name)
        try:
            writer(temporary)
        except BaseException:
            temporary.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda target: json.dump(payload, target, indent=2))


def write_csv(path, rows, columns):
    def save(target):
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, save)


def extract(root):
    provenance = root / "image_archives.json"
    selected = tuple(json.loads(provenance.read_text(encoding="utf-8"))) if provenance.is_file() else ()
    if selected and selected not in ARCHIVE_SETS:
        raise ValueError(f"Unrecognized source archives in {provenance}")
    available = []
    for archive_set in (selected,) if selected else ARCHIVE_SETS:
        paths = [root / "raw" / archive for archive in archive_set]
        if all(path.is_file() for path in paths):
            available = paths
            break
    if not available:
        return
    destination = root / "images"
    destination.mkdir(exist_ok=True)
    if not selected:
        write_json(provenance, [path.name for path in available])
    for archive in available:
        with ZipFile(archive) as source:
            for member in source.infolist():
                name = PurePosixPath(member.filename).name
                if not re.fullmatch(r"ISIC_\d+\.jpg", name):
                    continue
                if member.file_size > 50_000_000:
                    raise ValueError(f"Unexpected image size in {archive.name}: {name}")
                image_path = destination / name
                with source.open(member) as incoming:
                    content = incoming.read()
                if image_path.exists():
                    if image_path.read_bytes() != content:
                        raise ValueError(f"Conflicting image bytes for {name}")
                    continue
                with tempfile.NamedTemporaryFile(dir=destination, delete=False) as pending:
                    pending_path = Path(pending.name)
                    pending.write(content)
                try:
                    pending_path.replace(image_path)
                finally:
                    pending_path.unlink(missing_ok=True)


def pixel_hash(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        pixels = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256(f"{pixels.width}x{pixels.height}:".encode("ascii"))
        digest.update(pixels.tobytes())
        return digest.hexdigest()


def inspect_ham(root):
    rows = read_csv(root / METADATA, ("image_id", "lesion_id", "dx"))
    seen = set()
    missing, corrupt, valid = [], [], []
    labels_by_lesion = defaultdict(set)
    metadata_counts = Counter()
    for row in rows:
        image_id, lesion, label = (row[key] for key in ("image_id", "lesion_id", "dx"))
        if not re.fullmatch(r"ISIC_\d+", image_id) or image_id in seen or label not in CLASSES:
            raise ValueError(f"Invalid or duplicate metadata row for {image_id!r}, label {label!r}")
        seen.add(image_id)
        labels_by_lesion[lesion].add(label)
        metadata_counts[label] += 1
        path = Path("images") / f"{image_id}.jpg"
        if not (root / path).is_file():
            missing.append(image_id)
            continue
        try:
            digest = pixel_hash(root / path)
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            corrupt.append({"image_id": image_id, "error": str(error)})
            continue
        valid.append({"image_id": image_id, "lesion_id": lesion, "dx": label,
                      "path": path.as_posix(), "pixel_sha256": digest})
    counts = Counter(row["dx"] for row in valid)
    labels_by_hash = defaultdict(set)
    for row in valid:
        labels_by_hash[row["pixel_sha256"]].add(row["dx"])
    report = {
        "expected_images": 10015,
        "metadata_rows": len(rows),
        "valid_images": len(valid),
        "missing_images": missing,
        "corrupt_images": corrupt,
        "unlisted_images": sorted(
            image.name for image in (root / "images").glob("*.jpg") if image.stem not in seen
        ),
        "metadata_class_counts": {label: metadata_counts[label] for label in CLASSES},
        "class_counts": {label: counts[label] for label in CLASSES},
        "majority_to_minority_ratio": max(counts.values()) / min(counts.values())
        if len(counts) == len(CLASSES) else None,
        "conflicting_lesions": sorted(key for key, labels in labels_by_lesion.items() if len(labels) > 1),
        "conflicting_duplicate_hashes": sorted(key for key, labels in labels_by_hash.items() if len(labels) > 1),
        "exact_duplicate_images": len(valid) - len(labels_by_hash),
    }
    return valid, report


def require_complete_dataset(report):
    bad_fields = ("missing_images", "corrupt_images", "unlisted_images", "conflicting_lesions",
                  "conflicting_duplicate_hashes")
    problems = [f"{len(report[key])} {key.replace('_', ' ')}" for key in bad_fields if report[key]]
    if report["metadata_rows"] != report["expected_images"]:
        problems.append(f"{report['metadata_rows']} metadata rows, expected {report['expected_images']}")
    if problems:
        raise ValueError("HAM10000 completeness and integrity checks failed: " + ", ".join(problems))
    if any(count == 0 for count in report["class_counts"].values()):
        raise ValueError("At least one HAM10000 class is missing")


def audit_isic(root, candidates, ham):
    ham_by_name = {row["image_id"]: row["image_id"] for row in ham}
    ham_by_hash = defaultdict(list)
    for row in ham:
        ham_by_hash[row["pixel_sha256"]].append(row["image_id"])
    if not candidates.is_dir():
        raise ValueError(f"ISIC image folder does not exist: {candidates}")
    results = []
    for path in sorted(candidates.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        item = {"path": path.relative_to(candidates).as_posix()}
        try:
            item["same_pixels"] = ham_by_hash.get(pixel_hash(path), [])
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            item["error"] = str(error)
        item["same_id"] = ham_by_name.get(path.stem)
        results.append(item)
    if not results:
        raise ValueError(f"No supported ISIC images found in {candidates}")
    write_json(root / "isic_overlap.json", {
        "method": "ISIC identifier and decoded RGB pixel hash; near-duplicates are not certified",
        "audited_images": len(results),
        "matches_or_errors": [item for item in results if item.get("same_id")
                              or item.get("same_pixels") or item.get("error")],
    })


def attach_patients(rows, path):
    mapping = {}
    for row in read_csv(path, ("image_id", "patient_id")):
        image_id, patient = row["image_id"], row["patient_id"].strip()
        if image_id in mapping or patient.lower() in {"na", "n/a", "nan", "none", "unknown", "null"}:
            raise ValueError(f"Duplicate image or unknown patient in mapping for {image_id!r}")
        mapping[image_id] = patient
    expected = {row["image_id"] for row in rows}
    if set(mapping) != expected:
        raise ValueError(f"Patient map mismatch: {len(expected - mapping.keys())} missing, "
                         f"{len(mapping.keys() - expected)} unrecognized images")
    lesion_patients = defaultdict(set)
    for row in rows:
        row["patient_id"] = mapping[row["image_id"]]
        lesion_patients[row["lesion_id"]].add(row["patient_id"])
    if any(len(patients) != 1 for patients in lesion_patients.values()):
        raise ValueError("The patient map assigns the same lesion ID to multiple patients")


def groups_for(rows):
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for field in ("patient_id", "lesion_id", "pixel_sha256"):
        initial_index = {}
        for index, row in enumerate(rows):
            if not row.get(field):
                continue
            first = initial_index.setdefault(row[field], index)
            parents[find(index)] = find(first)
    return [find(index) for index in range(len(rows))]


def partition(rows, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    group_ids = groups_for(rows)
    labels = [row["dx"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [held_out for _, held_out in splitter.split(labels, labels, group_ids)]
    balanced_folds = [index for index, fold in enumerate(folds)
                      if {labels[row_index] for row_index in fold} == set(CLASSES)]
    if len(balanced_folds) < 3:
        raise ValueError("Grouped partition could not put all classes into validation, calibration and test")
    held_out = dict(zip(balanced_folds[:3], PARTITIONS[1:]))
    for index, fold in enumerate(folds):
        split = held_out.get(index, "train")
        for row_index in fold:
            rows[row_index]["split"] = split
    validate_partition(rows)


def validate_partition(rows):
    groups = {}
    counts = {split: Counter() for split in PARTITIONS}
    patient_counts = sum(bool(row.get("patient_id")) for row in rows)
    if patient_counts not in (0, len(rows)):
        raise ValueError("Patient identifiers must be supplied for every image or omitted")
    for row in rows:
        split = row["split"]
        if split not in counts:
            raise ValueError(f"Unknown partition: {split}")
        counts[split][row["dx"]] += 1
        for field in ("patient_id", "lesion_id", "pixel_sha256"):
            if not row.get(field):
                continue
            key = (field, row[field])
            if groups.setdefault(key, split) != split:
                raise ValueError(f"{field} crosses partition boundaries")
    if any(set(counts[split]) != set(CLASSES) for split in PARTITIONS):
        raise ValueError("Each train, validation, calibration and test partition must contain all seven classes")
    return {split: dict(counter) for split, counter in counts.items()}


FIELDS = ("image_id", "lesion_id", "patient_id", "dx", "path", "pixel_sha256", "split")


def verify_split(root):
    """Recheck the manifest against current inputs before training."""
    if not (root / MANIFEST).is_file():
        raise ValueError("Run preparation to create the verified split manifest before training.")
    rows, report = inspect_ham(root)
    require_complete_dataset(report)
    return verify_manifest(root, rows)


def verify_manifest(root, rows):
    if (root / PATIENTS).is_file():
        attach_patients(rows, root / PATIENTS)
    actual = read_csv(root / MANIFEST, tuple(field for field in FIELDS if field != "patient_id"))
    expected = {row["image_id"]: row for row in rows}
    for row in actual:
        match = expected.pop(row["image_id"], None)
        if match is None or any(row.get(field, "") != match.get(field, "") for field in FIELDS if field != "split"):
            raise ValueError(f"Split manifest does not match verified inputs for {row['image_id']}")
    if expected:
        raise ValueError(f"Split manifest is missing {len(expected)} verified images")
    validate_partition(actual)
    return actual


def demo(root, seed, split_is_verified=False):
    rows = verify_split(root) if split_is_verified else inspect_ham(root)[0]
    eligible = sorted(
        [row for row in rows if not split_is_verified or row["split"] == "test"],
        key=lambda row: row["image_id"],
    )
    if not eligible:
        raise ValueError("No valid HAM10000 images are available for demonstrations")
    examples = []
    target = root / "demo"
    target.mkdir(exist_ok=True)
    generator = random.Random(seed)
    for label in CLASSES:
        choices = [row for row in eligible if row["dx"] == label]
        if not choices:
            continue
        row = generator.choice(choices)
        source = root / row["path"]
        shutil.copyfile(source, target / source.name)
        examples.append({"image": source.name, "dx": label})
    write_json(target / "samples.json", {"attribution": ATTRIBUTION,
               "selected_from": "test" if split_is_verified else "unsplit",
               "samples": examples})


def prepare(root, patient_map, isic_images, seed):
    extract(root)
    rows, report = inspect_ham(root)
    write_json(root / "statistics.json", report)
    if isic_images is not None:
        audit_isic(root, isic_images, rows)
    require_complete_dataset(report)
    rows.sort(key=lambda row: row["image_id"])
    if patient_map is not None or (root / PATIENTS).is_file():
        attach_patients(rows, patient_map if patient_map is not None else root / PATIENTS)
        write_csv(root / PATIENTS, rows, ("image_id", "patient_id"))
    partition(rows, seed)
    report["split_seed"] = seed
    report["split_class_counts"] = validate_partition(rows)
    report["patient_wise_isolation_verified"] = all(row.get("patient_id") for row in rows)
    write_csv(root / MANIFEST, rows, FIELDS)
    write_json(root / "statistics.json", report)


def readiness(root, checkpoint, calibration):
    result = {
        "metadata_available": (root / METADATA).is_file(),
        "images_available": (root / "images").is_dir(),
        "image_integrity": False,
        "split_integrity": False,
        "checkpoint_available": checkpoint.is_file() and checkpoint.stat().st_size > 0,
        "calibration_available": False,
        "held_out_calibrated_inference_verified": False,
        "held_out_grad_cam_verified": False,
        "errors": [],
    }
    try:
        payload = json.loads(calibration.read_text(encoding="utf-8"))
        temperature = payload.get("temperature")
        if (type(temperature) not in (float, int) or not math.isfinite(temperature)
                or temperature <= 0):
            raise ValueError("Temperature must be a positive finite number")
        if payload.get("method") != "temperature_scaling" or payload.get("fit_partition") != "calibration":
            raise ValueError("Calibration must identify temperature scaling fitted on the dedicated calibration partition")
        with checkpoint.open("rb") as artifact:
            checkpoint_sha256 = hashlib.file_digest(artifact, "sha256").hexdigest()
            if payload.get("checkpoint_sha256") != checkpoint_sha256:
                raise ValueError("Calibration does not match the checkpoint digest")
        result["calibration_available"] = True
    except (OSError, ValueError, AttributeError) as error:
        result["errors"].append(f"Calibration: {error}")
    if result["calibration_available"]:
        try:
            evidence = json.loads(
                (checkpoint.parent / "inference_verification.json").read_text(encoding="utf-8")
            )
            with calibration.open("rb") as artifact:
                calibration_sha256 = hashlib.file_digest(artifact, "sha256").hexdigest()
            if (
                evidence.get("checkpoint_sha256") != checkpoint_sha256
                or evidence.get("calibration_sha256") != calibration_sha256
                or evidence.get("partition") != "test"
            ):
                raise ValueError("Inference evidence does not match the artifacts and held-out test partition")
            result["held_out_calibrated_inference_verified"] = (
                evidence.get("calibrated_inference_verified") is True
            )
            result["held_out_grad_cam_verified"] = (
                evidence.get("grad_cam_positive_signal_verified") is True
            )
        except (OSError, ValueError, AttributeError) as error:
            result["errors"].append(f"Inference verification: {error}")
    try:
        rows, report = inspect_ham(root)
        result["dataset"] = {
            key: {"count": len(value), "first_10": value[:10]} if isinstance(value, list) else value
            for key, value in report.items()
        }
        require_complete_dataset(report)
        result["image_integrity"] = True
        verified = verify_manifest(root, rows)
        result["split_class_counts"] = validate_partition(verified)
        result["patient_wise_isolation_verified"] = all(row.get("patient_id") for row in verified)
        result["split_integrity"] = True
    except (OSError, ValueError) as error:
        result["errors"].append(f"Dataset or split: {error}")
    if not result["checkpoint_available"]:
        result["errors"].append(f"Checkpoint missing or empty: {checkpoint}")
    result["artifacts_and_data_available"] = all(result[key] for key in (
        "metadata_available", "images_available", "image_integrity", "split_integrity",
        "checkpoint_available", "calibration_available"))
    result["prototype_inference_ready"] = all(result[key] for key in (
        "artifacts_and_data_available", "held_out_calibrated_inference_verified",
        "held_out_grad_cam_verified"))
    print(json.dumps(result, indent=2))
    return 0 if result["prototype_inference_ready"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--patient-map", type=Path)
    prep.add_argument("--isic-images", type=Path, help="Local authorized ISIC images for overlap audit only")
    prep.add_argument("--seed", type=int, default=42)
    samples = commands.add_parser("demo")
    samples.add_argument("--seed", type=int, default=42)
    samples.add_argument("--verified-test-only", action="store_true")
    status = commands.add_parser("readiness")
    status.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    status.add_argument("--calibration", type=Path, default=Path("artifacts/calibration.json"))
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.root, args.patient_map, args.isic_images, args.seed)
        elif args.command == "demo":
            demo(args.root, args.seed, args.verified_test_only)
        else:
            return readiness(args.root, args.checkpoint, args.calibration)
    except (OSError, ValueError, RuntimeError, ImportError, BadZipFile) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
