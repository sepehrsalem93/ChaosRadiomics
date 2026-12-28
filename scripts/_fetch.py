"""Resumable downloads with checksums. Standard library only."""

import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

AGENT = {"User-Agent": "roi-complexity-downloader"}
WAIT = 30  # longest pause between attempts, seconds


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return json.load(r)


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _fetch(url, part, offset):
    """Append to or restart ``part``; returns the total size the server reports."""
    req = urllib.request.Request(url, headers=AGENT)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(req, timeout=120) as r:
        resumed = offset and r.status == 206
        length = r.headers.get("Content-Length")
        total = int(length) + (offset if resumed else 0) if length else None
        with open(part, "ab" if resumed else "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
    return total


def download(url, path, size=None, md5=None, tries=5):
    """Fetch url to path, checking size and checksum; a partial file is continued."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (md5 is None or digest(path, "md5") == md5):
        print(f"have {path.name}")
        return path
    part = path.with_name(path.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            done = part.stat().st_size if part.exists() else 0
            if size is not None and done > size:
                part.unlink()
                done = 0
            total = size
            if size is None or done < size:
                reported = _fetch(url, part, done)
                total = reported if size is None else size
            got = part.stat().st_size
            if total is not None and got != total:
                raise OSError(f"got {got} of {total} bytes")
            if total is None and md5 is None:
                print(f"{path.name}: the server gave no size, completeness is unknown")
            if md5 and digest(part, "md5") != md5:
                part.unlink()
                raise OSError("checksum mismatch")
            if path.suffix == ".zip":
                try:
                    with zipfile.ZipFile(part) as z:
                        bad = z.testzip()
                except zipfile.BadZipFile as e:
                    bad = str(e)
                if bad:
                    part.unlink()
                    raise OSError(f"damaged archive ({bad})")
            part.replace(path)
            print(f"downloaded {path.name} ({got / 1e6:.0f} MB)")
            return path
        except OSError as e:
            if getattr(e, "code", None) == 416 and part.exists():
                part.unlink()  # the partial file does not fit the remote one
            print(f"{path.name}: attempt {attempt} failed: {e}", file=sys.stderr)
            if attempt == tries:
                raise SystemExit(f"giving up on {url}") from e
            time.sleep(min(5 * attempt, WAIT))


def unzip(path, folder):
    """Extract, refusing entries that point outside the folder."""
    folder = Path(folder).resolve()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not (folder / name).resolve().is_relative_to(folder):
                raise SystemExit(f"unsafe path in {path}: {name}")
        z.extractall(folder)


def record(folder, files, source, licence):
    rows = [
        {"file": f.name, "bytes": f.stat().st_size, "sha256": digest(f, "sha256")} for f in files
    ]
    info = {"source": source, "licence_as_stated": licence, "files": rows}
    Path(folder, "DOWNLOAD_RECORD.json").write_text(json.dumps(info, indent=2) + "\n")
