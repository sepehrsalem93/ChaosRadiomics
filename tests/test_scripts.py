"""Download helper against a local server that misbehaves on request."""

import hashlib
import io
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import _fetch  # noqa: E402

BODY = bytes(range(256)) * 400


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(_fetch, "WAIT", 0)
    state = {"body": BODY, "cut": [], "ranges": True, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            body, start = state["body"], 0
            r = self.headers.get("Range")
            if r and state["ranges"]:
                start = int(r[6:-1])
                if start >= len(body):
                    self.send_response(416)
                    self.end_headers()
                    return
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            stop = state["cut"].pop(0) if state["cut"] else len(body)
            self.wfile.write(body[start:stop])

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/f", state
    http.shutdown()


@pytest.mark.parametrize("ranges", [True, False])
def test_truncated_transfer_is_completed(server, tmp_path, ranges):
    url, state = server
    state |= {"cut": [5000], "ranges": ranges}
    assert _fetch.download(url, tmp_path / "f.bin").read_bytes() == BODY
    assert state["requests"] == 2


def test_oversized_partial_file_recovers(server, tmp_path):
    (tmp_path / "f.bin.part").write_bytes(BODY + b"x")
    assert _fetch.download(server[0], tmp_path / "f.bin").read_bytes() == BODY


def test_checksum_mismatch_is_fatal(server, tmp_path):
    with pytest.raises(SystemExit):
        _fetch.download(server[0], tmp_path / "f.bin", md5="0" * 32, tries=2)
    assert not (tmp_path / "f.bin").exists()
    good = hashlib.md5(BODY).hexdigest()
    _fetch.download(server[0], tmp_path / "f.bin", len(BODY), good)


def test_damaged_archive_is_refused(server, tmp_path):
    with pytest.raises(SystemExit):
        _fetch.download(server[0], tmp_path / "f.zip", tries=2)


def test_unzip_refuses_paths_outside(tmp_path):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("../evil.txt", "x")
    (tmp_path / "a.zip").write_bytes(b.getvalue())
    with pytest.raises(SystemExit):
        _fetch.unzip(tmp_path / "a.zip", tmp_path / "out")
