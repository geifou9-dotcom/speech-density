"""Check semantic behavior offline; run real embeddings when cached locally."""

import json
from pathlib import Path

import numpy as np
import pytest

from speech_density import encoder, semantic, train_semantic
from speech_density.meaning import Unit, clean, duplicate_of, incompatible
from speech_density.report import build_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NEEDS_ENCODER = pytest.mark.skipif(not encoder.ready(), reason="需要本地中文编码器")


def turn(text, index=0, speaker=1):
    return {"start": index * 5, "end": index * 5 + 5, "text": text, "speaker": speaker}


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("周五上午开会", "周六上午开会"),
        ("明天上午开会", "明天下午开会"),
        ("昨天完成验收", "今天完成验收"),
        ("已经付款", "尚未付款"),
        ("我们收到三百个订单", "我们收到301个订单"),
        ("报价为2.5元", "报价为25元"),
        ("比例为10%", "比例为10"),
        ("门店今天有五十单", "门店今天有五十人"),
        ("千分之一", "百分之一"),
        ("今日利润率-10%", "今日利润率10%"),
        ("今天收入٧٠元", "今天收入六十元"),
        ("销售额增长10%", "销售额下降10%"),
        ("人员从8增至10", "人员从10减至8"),
        ("研发组已上线", "运营组已上线"),
        ("财务说款项已到", "出纳说款项已到"),
        ("北京门店今天卖了三台", "上海门店今天卖了三台"),
    ],
)
def test_near_identical_vectors_do_not_override_changes(a, b):
    x, y = (Unit(clean(t), np.ones(1)) for t in (a, b))
    assert incompatible(x, y)
    assert duplicate_of(x, [(0, y)], np.ones(8)) is None


def test_numeric_alias_and_first_match():
    a, b = (
        Unit(clean(t), np.ones(1))
        for t in ("会议改到周五上午十点", "也就是说，会议改到星期五上午10点")
    )
    assert not incompatible(a, b)
    assert duplicate_of(a, [(0, b)], np.ones(8)) == 0


def test_no_encoder_fallback(monkeypatch):
    monkeypatch.setattr(encoder, "ready", lambda: False)
    report = build_report([turn("本月审核了二十家供应商。")])
    assert report["semantic_version"] is None
    assert "semantic" not in report["overall"]
    assert report["overall"]["score"] is not None


def test_mixed_aggregate():
    items = [
        {"kind": "fact", "duplicate_of": None},
        {"kind": "fact", "duplicate_of": 0},
        {"kind": "other", "duplicate_of": None},
        {"kind": "opinion", "duplicate_of": None},
    ]
    summary = semantic.summarize(items, 10, True)
    assert summary == {
        "facts": 1,
        "opinions": 1,
        "repeats": 1,
        "other": 1,
        "points_per_minute": 12,
        "score": 70,
        "grade": "B",
    }
    assert semantic.summarize([], 0, False)["score"] is None


def test_real_model_artifact_does_not_embed_transcripts(tmp_path):
    params = json.loads(semantic.DEFAULT.read_text())
    assert set(params) == {"encoder", "version", "kinds", "pair_weights", "kind_weights"}
    assert semantic.load_weights(semantic.DEFAULT)[1].shape == (8,)
    bad = tmp_path / "model.json"
    params["encoder"] = "unexpected"
    bad.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="编码器"):
        semantic.load_weights(bad)


def test_sessions_checked_and_not_leaked(tmp_path):
    source = EXAMPLES / "semantic.reviewed.jsonl"
    valid = EXAMPLES / "semantic.eval.jsonl"
    seed = EXAMPLES / "semantic.seed.jsonl"
    training = train_semantic.read_groups([source, seed])
    assert len(training) == 55 and sum(map(len, training.values())) == 430
    assert not training.keys() & train_semantic.read_groups([valid]).keys()
    with pytest.raises(ValueError, match="重复"):
        train_semantic.read_groups([source, source])
    with pytest.raises(SystemExit):
        train_semantic.main([str(source), "--eval", str(source), "-o", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize("ref", [-1, True, 0, 1, "0"])
def test_bad_labels(tmp_path, ref):
    example = tmp_path / "x.jsonl"
    example.write_text(
        json.dumps(
            {"group": "g", "items": [{"text": "本周交付", "kind": "fact", "duplicate_of": ref}]}
        )
    )
    with pytest.raises(ValueError):
        train_semantic.read_groups([example])


@NEEDS_ENCODER
def test_speaker_repetition_realtime_and_corrections(monkeypatch):
    monkeypatch.delenv("SPEECH_DENSITY_SEMANTIC_MODEL", raising=False)
    turns = [
        turn("注册时间从两分钟缩短到了四十秒。"),
        turn("也就是说，注册从两分钟变成了四十秒。", 1, 2),
        turn("我建议先检查短信服务的发送记录。", 2, 2),
    ]
    stream = semantic.SemanticSession()
    first = build_report(turns[:1], session=stream)
    assert first["overall"]["semantic"]["facts"] == 1
    result = build_report(turns, session=stream)
    assert result == build_report(turns)
    assert stream.next_id == 3
    assert result["speakers"][1]["semantic"]["repeats"] == 1
    assert result["segments"][1]["semantic"]["items"][0]["duplicate_of"] == 0
    assert result["segments"][2]["semantic"]["opinions"] == 1
    assert build_report(turns[1:])["overall"]["semantic"]["repeats"] == 0
    turns[1]["text"] = "注册时间从两分钟缩短到了五十秒。"
    assert build_report(turns)["overall"]["semantic"]["facts"] == 2


@NEEDS_ENCODER
def test_end_to_end_training_and_load(tmp_path, monkeypatch):
    out = tmp_path / "model.json"
    source = EXAMPLES / "semantic.reviewed.jsonl"
    train_semantic.main([str(source), "-o", str(out)])
    monkeypatch.setenv("SPEECH_DENSITY_SEMANTIC_MODEL", str(out))
    result = build_report([turn("新接口平均延迟两百毫秒。")])
    assert result["segments"][0]["semantic"]["items"][0]["kind"] == "fact"
    with pytest.raises(SystemExit):
        train_semantic.main([str(source), "-o", str(out)])
