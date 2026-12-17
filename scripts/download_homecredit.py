"""Download, extract and verify the Home Credit Default Risk dataset into data/raw/.

Usage:
    python scripts/download_homecredit.py                  # download via Kaggle CLI & extract CSV.gz
    python scripts/download_homecredit.py --no-gzip        # keep uncompressed CSVs (faster reads, larger disk)
    python scripts/download_homecredit.py --zip data/home-credit.zip  # extract from an existing local archive
    python scripts/download_homecredit.py --verify-only    # verify existing data/raw/ files against source.json

Prerequisites for Kaggle download:
    1. pip install kaggle
    2. Place Kaggle API token at ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME / KAGGLE_KEY).
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "source.json"
DEFAULT_DATASET = "megancrenshaw/home-credit-default-risk"


def _crc32_file(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    crc = 0
    with opener(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


def _find_table_file(raw_dir: Path, filename: str) -> Path | None:
    plain = raw_dir / filename
    if plain.is_file():
        return plain
    gz = raw_dir / f"{filename}.gz"
    if gz.is_file():
        return gz
    return None


def verify_raw(raw_dir: Path, manifest: dict) -> bool:
    ok = True
    for filename, meta in manifest.get("files", {}).items():
        found = _find_table_file(raw_dir, filename)
        if found is None:
            print(f"[MISSING] {filename}")
            ok = False
            continue
        expected = meta.get("crc32", "").lower()
        actual = _crc32_file(found)
        if expected and actual != expected:
            print(f"[MISMATCH] {found.name}: expected crc32={expected}, got {actual}")
            ok = False
        else:
            print(f"[OK] {found.name} (crc32={actual})")
    return ok


def download_zip(dest_zip: Path, dataset: str) -> Path:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise SystemExit(
            "Kaggle CLI not found. Install it with `pip install kaggle`, configure ~/.kaggle/kaggle.json "
            "(from https://www.kaggle.com/settings), and re-run this script.\n"
            f"Or download manually from https://www.kaggle.com/datasets/{dataset} and pass --zip <path>."
        )
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle, "datasets", "download", "-d", dataset, "-p", str(dest_zip.parent), "--force"]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    slug = dataset.split("/")[-1]
    downloaded = dest_zip.parent / f"{slug}.zip"
    if downloaded.is_file() and downloaded != dest_zip:
        downloaded.replace(dest_zip)
    if not dest_zip.is_file():
        raise SystemExit(f"Expected archive not found at {dest_zip}")
    return dest_zip


def extract_archive(archive: Path, raw_dir: Path, compress_gzip: bool) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX")]
        if not csv_members:
            raise SystemExit(f"No CSV files found inside {archive}")
        for member in csv_members:
            name = Path(member).name
            if compress_gzip:
                target = raw_dir / f"{name}.gz"
                print(f"Extracting -> {target.name}", flush=True)
                with zf.open(member, "r") as src, gzip.open(target, "wb", compresslevel=6) as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
            else:
                target = raw_dir / name
                print(f"Extracting -> {target.name}", flush=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle dataset slug")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Destination directory for CSV/CSV.gz files")
    parser.add_argument("--zip", dest="zip_path", type=Path, default=None, help="Existing local archive to extract")
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded zip archive after extraction")
    parser.add_argument("--no-gzip", action="store_true", help="Extract plain .csv instead of .csv.gz")
    parser.add_argument("--verify-only", action="store_true", help="Only verify files in data/raw against source.json")
    args = parser.parse_args(argv)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {}
    if args.verify_only:
        return 0 if verify_raw(args.raw_dir, manifest) else 1

    archive = args.zip_path
    downloaded = False
    if archive is None:
        archive = ROOT / "data" / "home-credit.zip"
        if not archive.is_file():
            download_zip(archive, args.dataset)
            downloaded = True
    elif not archive.is_file():
        raise SystemExit(f"Archive not found: {archive}")

    extract_archive(archive, args.raw_dir, compress_gzip=not args.no_gzip)
    if downloaded and not args.keep_zip:
        archive.unlink(missing_ok=True)

    if manifest:
        print("\nVerifying checksums against data/raw/source.json...")
        if not verify_raw(args.raw_dir, manifest):
            return 1
    print("\nDataset ready in", args.raw_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
