"""Remove train/test leakage from the Roboflow-style dataset in data/.

Image names look like  Tr-gl_0125_jpg.rf.<hash>.jpg : the part before "_jpg.rf." identifies the ORIGINAL scan, and the dataset
contains several augmented copies of one scan. If a scan has copies in both data/train and data/test, the model would be tested on
pictures it has effectively seen. The notebook's MD5 check cannot catch this (the copies are not byte-identical).

This script moves every TRAIN image whose original scan also appears in TEST into data/.removed_leakage/ (a hidden folder the
notebook ignores). The test set is never changed. Safe to run more than once.

Usage (project root):   python prepare_dataset.py [--dry-run]
"""
import argparse, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def source_id(name):
    return re.sub(r"_jpg\.rf\..*$", "", Path(name).stem + Path(name).suffix) if "_jpg.rf." in name else Path(name).stem


def images(split):
    return [p for p in (DATA / split).rglob("*") if p.is_file() and p.suffix.lower() in EXT]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only report, do not move anything")
    args = ap.parse_args()
    if not (DATA / "train").is_dir() or not (DATA / "test").is_dir():
        sys.exit("Expected data/train/<class>/ and data/test/<class>/ folders. See docs/SETUP.md.")
    test_ids = {source_id(p.name) for p in images("test")}
    leaking = [p for p in images("train") if source_id(p.name) in test_ids]
    print(f"Train images: {len(images('train'))} | test images: {len(images('test'))} | train images sharing an original scan with test: {len(leaking)}")
    if args.dry_run or not leaking:
        return
    quarantine = DATA / ".removed_leakage"
    for p in leaking:
        dest = quarantine / p.relative_to(DATA)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))
    print(f"Moved {len(leaking)} images to {quarantine.relative_to(ROOT)} (train now has {len(images('train'))} images; test unchanged).")


if __name__ == "__main__":
    main()
