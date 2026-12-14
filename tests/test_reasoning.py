"""The release model, hard contrasts, streaming revision and data boundaries."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from speech_density import encoder, reasoning, train_context, train_reasoning, value
from speech_density.meaning import clean
from speech_density.report import build_report
from speech_density.review import Correction
from speech_density.semantic import SemanticSession

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def claim(text):
    return reasoning.Claim(clean(text), np.ones(1))


@pytest.mark.parametrize(
    "left,right",
    [
        ("她听得不清楚", "她听不清楚"),
        ("两吨半", "2500 公斤"),
        ("这批纸重四吨二", "这批纸重四千二百公斤"),
        ("三点五吨", "3500公斤"),
        ("一吨二公斤", "1002千克"),
        ("一吨二百公斤", "1200公斤"),
        ("半吨", "五百公斤"),
        ("本月用了三十千瓦时电", "本月用了三十度电"),
        ("停车免费", "停车不用付费"),
        ("交付日期已定在星期三", "就定周三交付"),
        ("这个月销售额达三万", "本月营收三万"),
    ],
)
def test_equivalences(left, right):
    a, b = claim(left), claim(right)
    assert a.numbers == b.numbers
    assert not reasoning.conflict(a, b)
    assert not reasoning.conflict(b, a)


@pytest.mark.parametrize(
    "left,right",
    [
        ("她听得不清楚", "她听得清楚"),
        ("日付套餐需要五元押金", "月付套餐需要五元押金"),
        ("我建议买一台电脑", "我建议买一台电脑，因为旧的坏了"),
        ("我建议改签车票", "如果下雨，我建议改签车票"),
        ("能不能把门票改成十元", "好，门票就定为十元"),
        ("本周预计销量三十套", "本周实际销量三十套"),
        ("这次招到十名员工", "上次招到十名员工"),
        ("西坡今天用水十吨", "东坡今天用水十吨"),
        ("新用户有八十人", "付费用户有八十人"),
        ("英文通知限期十天", "中文通知限期十天"),
        ("这个月支出三万", "本月收入三万"),
        ("一吨半", "一吨"),
        ("蓝色小车已到货", "红色小车已到货"),
        ("主路加宽两米", "主路收窄两米"),
        ("停车需要付费", "停车不用付费"),
    ],
)
def test_material_changes(left, right):
    a, b = claim(left), claim(right)
    assert reasoning.conflict(a, b) and reasoning.conflict(b, a)


def test_origin_is_checked_even_after_eviction():
    # Force a high match probability, independent of the encoder. A paraphrase
    # omitting the colour must not allow a later incompatible assignment.
    first = claim("红队到了会场")
    roles = np.zeros((len(reasoning.role_features(first)), len(value.ROLES)))
    roles[-1, 0] = 1
    pairs = np.zeros_like(reasoning.pair_features(first, first, "evidence", "evidence"))
    pairs[-1] = 10
    w = reasoning.Weights(roles, pairs)
    history = deque(maxlen=1)
    predictions = reasoning.predict(
        [first, claim("队员已到会场"), claim("蓝队到了会场")], w, history
    )
    assert [r["duplicate_of"] for r in predictions] == [None, 0, None]


def test_release_schema_and_legacy_coefficients(tmp_path):
    weights = reasoning.load_weights(reasoning.DEFAULT)
    assert isinstance(weights, reasoning.Weights)
    assert reasoning.load_weights(value.DEFAULT) is value.load_weights(value.DEFAULT)
    assert reasoning.load_weights(value.PREVIOUS) is value.load_weights(value.PREVIOUS)
    obj = json.loads(reasoning.DEFAULT.read_text(encoding="utf8"))
    for key, bad in [
        ("version", 99),
        ("encoder", "unknown"),
        ("roles", []),
        ("role_weights", []),
        ("pair_weights", [float("inf")] * len(weights.pairs)),
    ]:
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps({**obj, key: bad}), encoding="utf8")
        with pytest.raises(ValueError):
            reasoning.load_weights(path)


def test_training_does_not_include_evaluation(tmp_path):
    extra = EXAMPLES / "reasoning.seed.jsonl"
    rows, seed = train_context.training_data(
        ROOT, [extra, EXAMPLES / "field.seed.jsonl"], sorted(EXAMPLES.glob("*.eval.jsonl"))
    )
    assert len(rows) == 5400 and len(seed) == 192
    assert sum(map(len, seed.values())) == 1689
    existing = tmp_path / "trained.json"
    existing.write_text("private", encoding="utf8")
    with pytest.raises(SystemExit):
        train_reasoning.main(["-o", str(existing)])
    assert existing.read_text() == "private"


@pytest.mark.skipif(not encoder.ready(), reason="需要本地中文编码器")
def test_support_recomputed_after_review_without_changing_previous_reports(monkeypatch):
    monkeypatch.delenv("SPEECH_DENSITY_SEMANTIC_MODEL", raising=False)
    monkeypatch.delenv("SPEECH_DENSITY_VALUE_MODEL", raising=False)
    turns = [
        {"speaker": 1, "start": 0, "end": 4, "text": "昨天有四十名乘客没能上车。"},
        {"speaker": 1, "start": 4, "end": 12, "text": "因此我建议增加班次。"},
        {"speaker": 2, "start": 13, "end": 18, "text": "公交车晚点是因为道路施工。"},
    ]
    session = SemanticSession()
    snapshot = build_report(turns[:2], session=session)
    report = build_report(turns, session=session)
    assert report == build_report(turns)
    assert snapshot["overall"]["semantic"]["support_counts"] == {
        "evidence": 1,
        "reason": 0,
        "none": 0,
    }
    for scope in (report["segments"][1], report["speakers"][0]):
        assert scope["semantic"]["support_counts"]["evidence"] == 1
    assert report["overall"]["semantic"]["support_counts"] == {
        "evidence": 1,
        "reason": 1,
        "none": 0,
    }
    assert report["segments"][1]["semantic"]["items"][0]["support"]["source_id"] == 0
    edits = [Correction(id=0, text=turns[0]["text"], role="other", duplicate_of=None)]
    edited = build_report(turns, session=session, corrections=edits)
    assert edited["overall"]["semantic"]["support_counts"] == {
        "evidence": 0,
        "reason": 1,
        "none": 1,
    }
    assert report == build_report(turns, session=session)
    assert all("support" not in item for row in session.rows for item in row)


def test_short_recap_requires_one_unambiguous_recent_source():
    detail = claim("这台设备的充电时间是两分钟")
    short = claim("大概是一百二十秒左右")
    assert short.recap == "120秒"
    history = deque([(0, detail, "evidence")])
    assert reasoning.short_recap(short, history) is detail
    assert reasoning.short_recap(claim("大概是两分钟吗？"), history) is None
    assert reasoning.short_recap(claim("至少两分钟"), history) is None
    assert reasoning.short_recap(claim("烘干时间两分钟"), history) is None
    history.append((1, claim("排队也要一百二十秒"), "evidence"))
    assert reasoning.short_recap(short, history) is None
    for _ in range(4):
        history.append((2, claim("好的"), "other"))
    assert reasoning.short_recap(short, history) is None


def test_question_and_reply_do_not_merge():
    question = claim("春季班现在是六十名学生吗？")
    statement = claim("春季班现在是六十名学生。")
    assert reasoning.conflict(question, statement)


def test_training_and_both_public_evaluations_use_distinct_sessions():
    import re

    def urls(name):
        doc = (ROOT / "docs" / name).read_text(encoding="utf8")
        return re.findall(r"\(https://sayit\.archive\.tw/([^#]+)#s\d+\)", doc)

    train = urls("field-training.md")
    test = urls("public-corpus.md")
    assert len(set(train)) == len(set(test)) == 23
    assert set(train).isdisjoint(test)


@pytest.mark.parametrize(
    "text",
    [
        "我建议先发出邀请，免得大家临时改行程。",
        "为避免排队，我建议大家提前网上预约。",
        "鉴于明天要停电，我建议会议延期。",
        "我建议先点名，好让领队知道谁到了。",
    ],
)
def test_motivation_is_kept_with_the_proposal(text):
    from speech_density.clauses import split_units

    assert split_units(text) == [text]
