#!/usr/bin/env python3
"""Download the brain tumour dataset of Cheng (figshare 1512427) and build a manifest.

    python scripts/download_figshare_brain.py data/brain

The file list, sizes, checksums and licence are read from the figshare API. The
script prints the licence and stops unless --accept-license is given.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from _fetch import download, get_json, record, unzip

API = "https://api.figshare.com/v2/articles/1512427"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--accept-license", action="store_true")
    a = p.parse_args()
    info = get_json(API)
    lic = info.get("license", {})
    print(
        f"{info['title']}\nLicence: {lic.get('name')} {lic.get('url', '')}\n{info.get('doi', '')}"
    )
    if not a.accept_license:
        raise SystemExit("Read the licence, then repeat with --accept-license.")
    raw = Path(a.folder) / "download"
    files = []
    for f in info["files"]:
        md5 = f.get("supplied_md5") or f.get("computed_md5")
        files.append(download(f["download_url"], raw / f["name"], f["size"], md5))
    mats = Path(a.folder) / "mat"
    for f in files:
        if f.suffix == ".zip":
            unzip(f, mats)
            # The archive may contain further archives.
            for inner in list(mats.rglob("*.zip")):
                unzip(inner, mats)
                inner.unlink()
        elif f.suffix == ".mat":
            mats.mkdir(parents=True, exist_ok=True)
            (mats / f.name).write_bytes(f.read_bytes())
    record(a.folder, files, API, lic)
    out = str(Path(a.folder) / "manifest.csv")
    cmd = [sys.executable, "-m", "roi_complexity.cli", "figshare", str(mats), "--out", out]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
