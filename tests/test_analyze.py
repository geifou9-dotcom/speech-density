"""CLI checks. Real decoding uses a generated recording and a fake recognizer."""

import json
import os
import shutil
import wave

import numpy as np
import pytest

from speech_density import analyze

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg unavailable")


@pytest.fixture
def recording(tmp_path):
    source = tmp_path / "会议 & (1).wav"
    samples = np.full(5 * 16000, -16384, dtype="<i2")
    samples[4000:72000] = 8192
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(samples.tobytes())
    return source


@pytest.mark.parametrize(
    "start, end",
    [(-1, 2), (2, 2), (3, 1), (float("nan"), None), (0, float("inf"))],
)
def test_invalid_interval(recording, start, end):
    with pytest.raises(ValueError, match="起点|终点"):
        analyze.analyze_file(recording, start=start, end=end)


def test_reject_remote():
    with pytest.raises(ValueError, match="本地文件"):
        analyze.analyze_file("https://example.invalid/recording.wav")


def test_missing_ffmpeg(monkeypatch, recording):
    monkeypatch.setattr(analyze.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="FFmpeg"):
        analyze.analyze_file(recording)


@needs_ffmpeg
@pytest.mark.parametrize(
    "start, expected", [(0.25, [32000, 32000, 4000, 0]), (1.25, [32000, 20000, 0])]
)
def test_decode_slice(recording, monkeypatch, start, expected):
    sizes = []

    class Session:
        def feed(self, pcm, final=False):
            assert pcm.dtype == np.float32
            sizes.append(len(pcm))
            if final:
                return [
                    {"start": 0.0, "end": 4.5 - start, "speaker": 1, "text": "本周已完成两项测试"}
                ]
            assert np.all(pcm == 0.25)
            return []

    monkeypatch.setattr(analyze, "_new_session", Session)
    report = analyze.analyze_file(recording, start=start, end=4.5)
    assert sizes == expected
    assert report["offset"] == start
    assert report["segments"][0]["start"] == 0
    assert report["segments"][0]["speaker"] == 1


@needs_ffmpeg
def test_empty_interval(recording):
    with pytest.raises(ValueError, match="没有音频样本"):
        analyze.analyze_file(recording, start=6)


@needs_ffmpeg
def test_decode_failure(tmp_path):
    source = tmp_path / "bad.wav"
    source.write_bytes(b"bad bytes")
    output = tmp_path / "out.json"
    with pytest.raises(SystemExit) as exc:
        analyze.main([str(source), "-o", str(output)])
    assert exc.value.code != 0
    assert not output.exists()


def test_output_exclusive(tmp_path, monkeypatch, capsys):
    output = tmp_path / "results.json"
    monkeypatch.setattr(analyze, "analyze_file", lambda *a, **kw: {"offset": kw["start"]})
    analyze.main(["in.wav", "--start", "0.5"])
    assert json.loads(capsys.readouterr().out) == {"offset": 0.5}
    analyze.main(["in.wav", "-o", str(output)])
    with pytest.raises(SystemExit) as exc:
        analyze.main(["in.wav", "--start", "1.5", "-o", str(output)])
    assert exc.value.code != 0
    assert json.loads(output.read_text(encoding="utf-8")) == {"offset": 0}
    if os.name == "posix":
        assert output.stat().st_mode & 0o077 == 0
