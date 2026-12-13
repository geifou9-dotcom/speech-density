"""Offline unit tests plus an optional smoke test against downloaded models."""

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from speech_density import audio, models


def test_speakers_anonymous_per_session():
    first = audio._Speakers()
    a, b = np.eye(2)
    assert first.assign(a, 3) == 1
    assert first.assign(b, 2) == 2
    assert first.assign(audio._unit(a + b * 0.1), 3) == 1
    assert first.assign(b, 1) == 2
    assert audio._Speakers().assign(b, 2) == 1
    # An uncertain 0.5 s interjection must not create a spurious third speaker.
    assert first.assign(-a, 0.5) == 2


class ContinuousVAD:
    """Always speech. Exposes finalization and the hard maximum segment duration."""

    def __init__(self):
        self.buffer = []
        self.start = 0
        self.front = None

    def accept_waveform(self, block):
        self.buffer.append(block)

    def is_speech_detected(self):
        return bool(self.buffer)

    def flush(self):
        if self.buffer:
            pcm = np.concatenate(self.buffer)
            self.front = SimpleNamespace(start=self.start, samples=pcm)
            self.start += len(pcm)
            self.buffer.clear()

    def empty(self):
        return self.front is None

    def pop(self):
        self.front = None


def test_unbroken_speech_is_bounded_and_tail_not_padded():
    def capture(samples, start, speakers):
        return [(start, len(samples))]

    engine = SimpleNamespace(transcribe=capture)
    session = audio.Session(engine, ContinuousVAD())
    pcm = np.ones(7 * audio.RATE + 3, dtype=np.float32)
    emitted = []
    for block in np.array_split(pcm, 13):
        emitted.extend(session.feed(block))
    assert len(emitted) == 1
    start, size = emitted[0]
    assert start == 0 and 5 < size / audio.RATE < 7
    assert session.feed(np.empty(0), final=True) == [(size, len(pcm) - size)]
    with pytest.raises(ValueError):
        session.feed(pcm)


def test_invalid_pcm():
    session = audio.Session(None, ContinuousVAD())
    for bad in [np.zeros((2, 3)), np.array([np.nan]), np.array([np.inf])]:
        with pytest.raises(ValueError):
            session.feed(bad)


def test_model_install_verifies_and_repairs(tmp_path, monkeypatch):
    def sha(payload):
        return hashlib.sha256(payload).hexdigest()

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:bz2") as out:
        for name in ("tokens.txt", "../unsafe"):
            info = tarfile.TarInfo(f"{models._ASR}/{name}")
            info.size = 4
            out.addfile(info, io.BytesIO(b"test"))
    calls = []

    def fake_fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(archive.getvalue() if url.endswith(".bz2") else b"speaker")

    monkeypatch.setenv("SPEECH_DENSITY_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(models, "urlopen", fake_fetch)
    monkeypatch.setattr(models, "_ARCHIVE_HASH", sha(archive.getvalue()))
    monkeypatch.setattr(models, "_ASR_FILES", {"tokens.txt": sha(b"test")})
    monkeypatch.setattr(models, "_STANDALONE", {"test.onnx": ("voice", sha(b"speaker"))})
    assert not models.ready()
    with pytest.raises(RuntimeError, match="speech_density.models"):
        audio.Engine()
    models.install()
    assert models.ready()
    assert {file.name for file in tmp_path.iterdir()} == {"tokens.txt", "test.onnx"}
    models.install()
    assert len(calls) == 2
    (tmp_path / "test.onnx").write_bytes(b"bad")
    assert not models.ready()
    monkeypatch.setattr(models, "urlopen", lambda url, timeout: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256"):
        models.install()
    assert (tmp_path / "test.onnx").read_bytes() == b"bad"
    monkeypatch.setattr(models, "urlopen", fake_fetch)
    models.install()
    assert len(calls) == 3 and models.ready()


def test_real_two_speaker_demo():
    if not models.ready() or not shutil.which("ffmpeg"):
        pytest.skip("需要已安装的本地模型和 ffmpeg")
    web = Path(audio.__file__).parent / "web"
    expected = json.loads((web / "demo.json").read_text(encoding="utf-8"))
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(web / "demo.mp3"),
            "-ac",
            "1",
            "-ar",
            str(audio.RATE),
            "-f",
            "f32le",
            "-",
        ]
    )
    pcm = np.frombuffer(raw, dtype="<f4")
    engine = audio.Engine()
    session = engine.session()
    turns = []
    for offset in range(0, len(pcm), 17003):
        turns.extend(session.feed(pcm[offset : offset + 17003]))
    assert turns  # Output arrives before finalization.
    turns.extend(session.feed(np.empty(0), final=True))
    assert [t["speaker"] for t in turns] == [t["speaker"] for t in expected]
    assert "注册" in turns[2]["text"]
    assert all(0 <= t["start"] < t["end"] <= len(pcm) / audio.RATE for t in turns)
    assert engine.session().feed(np.zeros(audio.RATE), final=True) == []
