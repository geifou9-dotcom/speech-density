"""Opt-in installation, local directional inference and optional real-model smoke test."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest

from speech_density import entailment, models


def test_entailment_is_opt_in(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "install", lambda: calls.append("audio"))
    monkeypatch.setattr(models, "install_semantic", lambda: calls.append("semantic"))
    monkeypatch.setattr(models, "install_entailment", lambda: calls.append("entailment"))
    models.main([])
    assert calls == ["audio", "semantic"]
    for flag in ["--audio-only", "--semantic-only"]:
        with pytest.raises(SystemExit):
            models.main([flag, "--entailment-only"])
    models.main(["--entailment-only"])
    assert calls == ["audio", "semantic", "entailment"]


def test_verified_offline_install_and_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEECH_DENSITY_MODEL_DIR", str(tmp_path))
    files = {
        name: (asset, hashlib.sha256(asset.encode()).hexdigest())
        for name, (asset, _) in models._ENTAILMENT_FILES.items()
    }
    monkeypatch.setattr(models, "_ENTAILMENT_FILES", files)
    calls = []

    def download(url, timeout):
        assert url.startswith(models._ENTAILMENT_BASE + "/")
        asset = url.removeprefix(models._ENTAILMENT_BASE + "/")
        calls.append(asset)
        return io.BytesIO(asset.encode())

    monkeypatch.setattr(models, "urlopen", download)
    with pytest.raises(RuntimeError, match="--entailment-only"):
        entailment.probability("测试", "测试")
    assert not calls
    models.install_entailment()
    assert models.entailment_ready()
    assert not models.semantic_ready() and not models.ready()
    models.install_entailment()
    assert sorted(calls) == ["onnx/model_quantized.onnx", "tokenizer.json"]
    tokenizer = models.entailment_directory() / "tokenizer.json"
    tokenizer.write_bytes(b"corrupted")
    assert not models.entailment_ready()
    with monkeypatch.context() as patch:
        patch.setattr(models, "urlopen", lambda url, timeout: io.BytesIO(b"bad"))
        with pytest.raises(ValueError, match="SHA-256"):
            models.install_entailment()
    assert tokenizer.read_bytes() == b"corrupted"
    models.install_entailment()
    assert models.entailment_ready() and calls[2:] == ["tokenizer.json"]


@pytest.mark.parametrize("invalid", ["", "   ", None, 12])
def test_empty_input(invalid):
    with pytest.raises(ValueError):
        entailment.probability(invalid, "假设")
    with pytest.raises(ValueError):
        entailment.probability("前提", invalid)


def test_direction_stable_softmax_and_no_text_cache(monkeypatch):
    calls = []

    def encode(premise, hypothesis):
        calls.append((premise, hypothesis))
        return SimpleNamespace(ids=[1, 5, 3], attention_mask=[1, 1, 1])

    def run(names, inputs):
        assert inputs.keys() == {"input_ids", "attention_mask"}
        assert all(x.dtype == np.int64 and x.shape == (1, 3) for x in inputs.values())
        return [logits]

    monkeypatch.setattr(models, "entailment_ready", lambda: True)
    runtime = SimpleNamespace(encode=encode), SimpleNamespace(run=run)
    monkeypatch.setattr(entailment, "_runtime", lambda root: runtime)
    logits = np.array([[1001, 1000, 1000]], dtype=np.float32)
    pair = ("前提", "假设")
    for _ in range(2):
        assert entailment.probability(*pair) == pytest.approx(np.e / (np.e + 2))
    assert calls == [pair, pair]
    for logits in (np.array([[0.0, np.nan, 0.0]]), np.zeros((1, 2))):
        with pytest.raises(RuntimeError, match="输出异常"):
            entailment.probability(*pair)


def test_local_chinese_inference():
    if not models.entailment_ready():
        pytest.skip("需先运行 python -m speech_density.models --entailment-only")
    premise = "今天上午十点钟，图书馆已经开门。"
    positive = entailment.probability(premise, "图书馆今天上午已经开门。")
    negative = entailment.probability(premise, "图书馆今天全天没有开门。")
    assert 0 <= negative < positive <= 1
    tokenizer, _ = entailment._runtime(models.entailment_directory().resolve())
    assert len(tokenizer.encode(premise * 100, premise * 100).ids) == 256
