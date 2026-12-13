"""Semantic model controls, installation integrity and optional real-model inference."""

import hashlib
import io

import numpy as np
import pytest

from speech_density import encoder, models


def test_model_selection(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "install", lambda: calls.append("audio"))
    monkeypatch.setattr(models, "install_semantic", lambda: calls.append("semantic"))
    models.main([])
    assert calls == ["audio", "semantic"]
    calls.clear()
    models.main(["--semantic-only"])
    assert calls == ["semantic"]
    calls.clear()
    models.main(["--audio-only"])
    assert calls == ["audio"]
    with pytest.raises(SystemExit):
        models.main(["--audio-only", "--semantic-only"])
    assert calls == ["audio"]


def test_semantic_install_and_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEECH_DENSITY_MODEL_DIR", str(tmp_path))
    payload = b"fake tokenizer"
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    item = ("tokenizer.json", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(models, "_SEMANTIC_FILES", {"tokenizer.json": item})
    monkeypatch.setattr(models, "urlopen", fetch)
    assert not encoder.ready()
    with pytest.raises(RuntimeError, match="--semantic-only"):
        encoder.encode(["测试"])
    models.install_semantic()
    assert encoder.ready() and not models.ready()
    models.install_semantic()
    assert calls == [f"{models._SEMANTIC_BASE}/tokenizer.json"]
    (models.semantic_directory() / "tokenizer.json").write_bytes(b"bad")
    assert not encoder.ready()
    payload = b"corrupted download"
    with pytest.raises(ValueError, match="SHA-256"):
        models.install_semantic()
    assert not encoder.ready()


def test_empty_input():
    result = encoder.encode([])
    assert result.shape == (0, 512) and result.dtype == np.float32
    for invalid in ("测试", [""], ["    "], [123]):
        with pytest.raises(ValueError):
            encoder.encode(invalid)


def test_real_chinese_embeddings():
    if not encoder.ready():
        pytest.skip("需先运行 python -m speech_density.models --semantic-only")
    sentences = [
        "会议改到周五上午十点。",
        "我们将于星期五上午十点开会。",
        "今年夏天杭州天气炎热，建议出门前做好防晒。",
    ]
    vectors = encoder.encode(sentences)
    assert vectors.shape == (3, 512) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2] + 0.15
    np.testing.assert_allclose(encoder.encode(sentences[:1])[0], vectors[0], atol=1e-5)
    long = encoder.encode(["语音" * 5000])
    assert np.isfinite(long).all()
    np.testing.assert_allclose(np.linalg.norm(long), 1, atol=1e-5)
