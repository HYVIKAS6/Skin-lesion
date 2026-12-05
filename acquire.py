"""Fetch the public HAM10000 V4 release and matching ISIC 2018 labels."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

DATAVERSE = "https://dataverse.harvard.edu"
RECORD = f"{DATAVERSE}/api/datasets/:persistentId/versions/4.0?persistentId=doi:10.7910/DVN/DBW86T"
ISIC = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
FILES = (
    ("HAM10000_metadata.tab", "HAM10000_metadata.csv"),
    ("HAM10000_images_part_1.zip", "HAM10000_images_part_1.zip"),
    ("HAM10000_images_part_2.zip", "HAM10000_images_part_2.zip"),
)

def curl(url, *options):
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if not executable:
        raise OSError("curl is required for official HTTPS acquisition.")
    return subprocess.run(
        [executable, "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
         "--retry", "2", "--connect-timeout", "20", *options, url],
        check=True, stdout=subprocess.PIPE,
    ).stdout

def fetch(url, target, *, size=None, checksum=None, digest="md5"):
    if target.is_file() and checksum:
        with target.open("rb") as stream:
            if target.stat().st_size == size and hashlib.file_digest(stream, digest).hexdigest() == checksum:
                return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
        curl(url, "--max-time", "1800", "--output", str(temporary))
        if size and temporary.stat().st_size != size:
            raise ValueError(f"Incomplete response for {target.name}")
        if checksum:
            with temporary.open("rb") as stream:
                if hashlib.file_digest(stream, digest).hexdigest() != checksum:
                    raise ValueError(f"Archive checksum mismatch for {target.name}")
        if target.suffix == ".zip":
            with ZipFile(temporary) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f"Corrupted member in {target.name}: {bad}")
        temporary.replace(target)
        print(f"Acquired {target.name} ({target.stat().st_size:,} bytes)", flush=True)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)

def verify_labels(raw):
    with (raw / "HAM10000_metadata.csv").open(newline="", encoding="utf-8-sig") as stream:
        metadata = list(csv.DictReader(stream))
    with ZipFile(raw / "ISIC2018_Task3_Training_GroundTruth.zip") as archive:
        member, = [name for name in archive.namelist() if Path(name).name == "ISIC2018_Task3_Training_GroundTruth.csv"]
        contents = archive.read(member)
        labels = list(csv.DictReader(contents.decode("utf-8-sig").splitlines()))
    ham = {row["image_id"]: row["dx"] for row in metadata}
    isic = {}
    for row in labels:
        values = [float(row[code.upper()]) for code in CLASSES]
        if any(value not in (0, 1) for value in values) or sum(values) != 1:
            raise ValueError(f"Invalid one-hot labels for {row['image']}")
        isic[row["image"]] = CLASSES[values.index(1)]
    if len(metadata) != 10015 or len(labels) != 10015 or len(ham) != 10015 or ham != isic:
        raise ValueError("Official label files do not agree on all 10,015 images.")
    (raw / "ISIC2018_Task3_Training_GroundTruth.csv").write_bytes(contents)
    print("Cross-checked all 10,015 labels against official ISIC ground truth.", flush=True)

def acquire(raw, metadata_only, isic_mirror):
    release = json.loads(curl(RECORD, "--max-time", "60"))["data"]
    if "Attribution-NonCommercial 4.0" not in release.get("termsOfUse", ""):
        raise ValueError("Review the publisher's current license before downloading.")
    records = {entry["label"]: entry for entry in release["files"]}
    raw.mkdir(parents=True, exist_ok=True)
    ground_truth = "ISIC2018_Task3_Training_GroundTruth.zip"
    fetch(ISIC + ground_truth, raw / ground_truth)

    def download_harvard(pair):
        label, target = pair
        entry = records[label]
        if entry["restricted"] is not False:
            raise PermissionError(f"Publisher marks {label} as restricted.")
        item = entry["dataFile"]
        original = (label == "HAM10000_metadata.tab")
        query = "?format=original" if original else ""
        size = item["originalFileSize"] if original else item["filesize"]
        if item["checksum"]["type"] != "MD5":
            raise ValueError(f"Unsupported publisher checksum type for {label}.")
        fetch(f"{DATAVERSE}/api/access/datafile/{item['id']}{query}", raw / target,
              size=size, checksum=item["checksum"]["value"])

    download_harvard(FILES[0])
    verify_labels(raw)
    if metadata_only:
        return
    if isic_mirror:
        name = "ISIC2018_Task3_Training_Input.zip"
        fetch(ISIC + name, raw / name, size=2771732744, digest="sha256",
              checksum="4151b6de5e31eb21586732d2dc0df047737501d5f5333cb52b071ad704364cc0")
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download_harvard, FILES[1:]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--isic-mirror", action="store_true", help="Download the equivalent ISIC 2018 HAM10000 training corpus.")
    args = parser.parse_args()
    try:
        acquire(args.root / "raw", args.metadata_only, args.isic_mirror)
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"Acquisition failed: {error}")
