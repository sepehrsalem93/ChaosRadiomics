#!/usr/bin/env python3
"""Download ISIC challenge data with lesion masks and build manifests.

    python scripts/download_isic.py 2016 data/isic2016
    python scripts/download_isic.py 2017 data/isic2017

2016: 900 training and 379 test images, benign/malignant, with masks.
2017: training, validation and test images, melanoma/seborrheic keratosis/nevus,
      with masks.
URLs as listed on https://challenge.isic-archive.com/data/ (December 2026),
which states CC-0 for both years. Neither year provides patient or lesion IDs.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from _fetch import download, record, unzip

BASE = "https://isic-archive.s3.amazonaws.com/challenges/"
SETS = {
    "2016": {
        "train": (
            "2016/ISBI2016_ISIC_Part1_Training_Data.zip",
            "2016/ISBI2016_ISIC_Part1_Training_GroundTruth.zip",
            "2016/ISBI2016_ISIC_Part3_Training_GroundTruth.csv",
        ),
        "test": (
            "2016/ISBI2016_ISIC_Part1_Test_Data.zip",
            "2016/ISBI2016_ISIC_Part1_Test_GroundTruth.zip",
            "2016/ISBI2016_ISIC_Part3_Test_GroundTruth.csv",
        ),
    },
    "2017": {
        "train": (
            "2017/ISIC-2017_Training_Data.zip",
            "2017/ISIC-2017_Training_Part1_GroundTruth.zip",
            "2017/ISIC-2017_Training_Part3_GroundTruth.csv",
        ),
        "validation": (
            "2017/ISIC-2017_Validation_Data.zip",
            "2017/ISIC-2017_Validation_Part1_GroundTruth.zip",
            "2017/ISIC-2017_Validation_Part3_GroundTruth.csv",
        ),
        "test": (
            "2017/ISIC-2017_Test_v2_Data.zip",
            "2017/ISIC-2017_Test_v2_Part1_GroundTruth.zip",
            "2017/ISIC-2017_Test_v2_Part3_GroundTruth.csv",
        ),
    },
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("year", choices=SETS)
    p.add_argument("folder")
    p.add_argument("--parts", nargs="+", help="for example: train test")
    a = p.parse_args()
    root, files = Path(a.folder), []
    parts = a.parts or list(SETS[a.year])
    if set(parts) - set(SETS[a.year]):
        p.error(f"parts for {a.year}: {', '.join(SETS[a.year])}")
    for part in parts:
        images, masks, labels = SETS[a.year][part]
        got = [
            download(BASE + u, root / "download" / Path(u).name) for u in (images, masks, labels)
        ]
        files += got
        unzip(got[0], root / part / "images")
        unzip(got[1], root / part / "masks")
        cmd = [sys.executable, "-m", "roi_complexity.cli", "isic"]
        cmd += [str(root / part / "images"), str(got[2]), "--masks", str(root / part / "masks")]
        if a.year == "2017":  # PH2 holds melanocytic lesions only
            cmd.append("--melanocytic-only")
        cmd += ["--out", str(root / f"{part}.csv")]
        if subprocess.call(cmd):
            raise SystemExit(f"could not build the manifest for {part}")
    record(root, files, "https://challenge.isic-archive.com/data/", "CC-0")


if __name__ == "__main__":
    main()
