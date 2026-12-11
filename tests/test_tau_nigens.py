import functools
import http.server
import io
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from audio_ml.data import tau_nigens
from audio_ml.data.remote_zip import HttpRangeFile, extract_member, remote_zip
from audio_ml.data.tau_nigens import TauNigens2021, parse_metadata


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler + single `Range: bytes=a-b` support."""

    def log_message(self, format, *args):  # noqa: A002
        pass

    def do_GET(self):  # noqa: N802
        header = self.headers.get("Range")
        if not header:
            return super().do_GET()
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        start, end = (int(v) for v in header.removeprefix("bytes=").split("-"))
        end = min(end, len(data) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(data[start : end + 1])


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    handler = functools.partial(RangeHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def make_wav(seconds: float = 0.5) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal((int(24000 * seconds), 4)) * 0.1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, 24000, format="WAV", subtype="PCM_24")
    return buf.getvalue(), audio


def test_http_range_file_reads_like_bytes(server):
    root, url = server
    payload = bytes(range(256)) * 1000
    (root / "blob.bin").write_bytes(payload)
    f = HttpRangeFile(f"{url}/blob.bin", block_bytes=4096)
    assert f.size == len(payload)
    f.seek(5000)
    assert f.read(10000) == payload[5000:15000]
    f.seek(-10, 2)
    assert f.read() == payload[-10:]


def test_remote_zip_extracts_one_member(server, tmp_path):
    root, url = server
    wav, _ = make_wav()
    with zipfile.ZipFile(root / "a.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("foa_eval/mix001.wav", wav)
        zf.writestr("foa_eval/mix002.wav", b"x" * 100_000)
    with remote_zip(f"{url}/a.zip") as archive:
        assert sorted(archive.namelist()) == [
            "foa_eval/mix001.wav",
            "foa_eval/mix002.wav",
        ]
        out = extract_member(
            archive, "foa_eval/mix001.wav", tmp_path / "out" / "mix001.wav"
        )
    assert out.read_bytes() == wav


def test_parse_metadata():
    events = parse_metadata("16,5,0,55,-7\n17,5,0,55,-7\n17,3,1,-170,10\n\n")
    assert len(events) == 3
    assert events[2].class_name == "barking dog"
    assert events[2].azimuth_deg == -170 and events[2].elevation_deg == 10
    assert events[0].time_s == pytest.approx(1.6)


def test_facade_lazy_eval_clip(server, tmp_path, monkeypatch):
    root, url = server
    wav, audio = make_wav()
    with zipfile.ZipFile(root / "foa_eval.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("foa_eval/mix001.wav", wav)
    with zipfile.ZipFile(root / "metadata_eval.zip", "w") as zf:
        zf.writestr("metadata_eval/mix001.csv", "3,11,0,-90,0\n")
    monkeypatch.setattr(tau_nigens, "RECORD_URL", url)
    monkeypatch.setitem(tau_nigens.MD5, "metadata_eval.zip", None)

    dataset = TauNigens2021("eval", "foa", root=tmp_path / "data")
    assert dataset.clip_names == ["mix001"]
    clip = dataset.load("mix001")
    assert clip.audio.shape == (4, audio.shape[0])
    assert torch.allclose(clip.audio, torch.from_numpy(audio.T), atol=1e-6)
    assert clip.events[0].class_name == "piano"
    # the full audio archive was never downloaded
    assert not (tmp_path / "data" / "downloads" / "foa_eval.zip").exists()


def test_mic_positions():
    mics = TauNigens2021.mic_positions()
    assert mics.shape == (4, 3)
    assert torch.allclose(mics.norm(dim=-1), torch.full((4,), 0.042))
    assert mics[0, 0] > 0 and mics[0, 1] > 0 and mics[0, 2] > 0  # M1: az 45, el 35
