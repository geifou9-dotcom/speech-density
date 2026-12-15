"""Adversarial changes, local scoring, and backwards-compatible report behavior."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from speech_density import encoder, evaluate, semantic, train_value, value
from speech_density.clauses import split_units
from speech_density.meaning import clean
from speech_density.report import build_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NEEDS_ENCODER = pytest.mark.skipif(not encoder.ready(), reason="需要本地中文编码器")


def claim(text):
    return value.Claim(clean(text), np.ones(1))


@pytest.mark.parametrize(
    "a,b",
    [
        ("约好十点半出发", "约好十点三十分出发"),
        ("明天10:30开会", "明天十点半开会"),
        ("耗时一小时二十分钟", "耗时八十分钟"),
        ("本月收入2.5万元", "这个月收入两万五千元"),
        ("本周三九点开始", "这周三9点开始"),
        ("售票处不收取手续费", "售票处免收手续费"),
        ("一分半", "90秒"),
        ("一个半小时", "90分钟"),
        ("一百二十秒", "两分钟"),
        ("每分钟三十元", "每分钟30元"),
        ("来访者中有三成学生", "来访者中有30%学生"),
    ],
)
def test_equivalent_quantities(a, b):
    x, y = claim(a), claim(b)
    assert x.numbers == y.numbers
    assert not value.conflict(x, y)


@pytest.mark.parametrize(
    "a,b",
    [
        ("面试约在三月二日", "面试约在二月三日"),
        ("咖啡用九十度的水", "咖啡泡九十秒"),
        ("销量从100涨到120", "销量从120降到100"),
        ("订单增长了三成", "订单增长到三成"),
        ("我建议周五提交", "我会周五提交"),
        ("决定本周发版", "已经发版"),
        ("我支持扩建", "我反对扩建"),
        ("小王今天提交五份报告", "今天小林提交五份报告"),
        ("办公室从东门进", "办公室从西门进"),
        ("产品A销售十件", "产品B销售十件"),
        ("本周新增一百名用户", "本周流失100名用户"),
        ("门票上涨10%", "门票下降10%"),
        ("新设备已启用", "新设备已停用"),
        ("上月营收三万元", "上月利润为三万元"),
        ("我们将安排会议", "我们将不安排会议"),
        ("一个半小时", "一小时零五分钟"),
        ("我对结果满意", "我对结果不满意"),
        ("明天我们来公司", "明天我们不来公司"),
    ],
)
def test_near_neighbors_with_changed_meaning(a, b):
    x, y = claim(a), claim(b)
    assert value.conflict(x, y) and value.conflict(y, x)


def test_causal_proposal_and_fee_scope():
    t = "因为费用太高，所以我建议分批采购。"
    assert split_units(t) == [t]
    assert value._canonical("我不用交接") == "我不用交接"


def test_summary_counts_once_and_keeps_raw_rate():
    items = [{"kind": value.KINDS[r], "role": r, "duplicate_of": None} for r in value.ROLES]
    items.append(dict(items[1], duplicate_of=1))
    summary = semantic.summarize(iter(items), 24, True)
    assert summary["role_counts"] == dict.fromkeys(value.ROLES, 1)
    assert summary["facts"] == summary["opinions"] == 2
    assert summary["points_per_minute"] == 10
    assert summary["value_points_per_minute"] == 10.2
    assert summary["score"] == 68
    assert semantic.summarize(items, 0, False)["score"] is None
    assert semantic.summarize([], 0, False, weighted=True)["role_counts"]["other"] == 0


def test_v2_weights_schema(tmp_path):
    w = value.load_weights(value.DEFAULT)
    assert w[0].shape[1] == len(value.ROLES)
    obj = json.loads(value.DEFAULT.read_text())
    assert set(obj) == {"version", "encoder", "roles", "role_weights", "pair_weights"}
    for key, bad in [
        ("version", 3),
        ("encoder", "mismatch"),
        ("roles", []),
        ("role_weights", []),
        ("pair_weights", [float("nan")] * len(w[1])),
    ]:
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps({**obj, key: bad}))
        with pytest.raises(ValueError):
            value.load_weights(path)


def test_no_inference_needed_for_distinct_speaker_promises():
    unit = claim("我保证周五提交报告")
    roles = np.zeros((len(value.role_features(unit)), 5))
    roles[-1, 1] = 1
    weights = (roles, np.ones_like(value.pair_features(unit, unit, "action", "action")))
    history = deque()
    for i, (speaker, ref) in enumerate([(1, None), (2, None), (2, 1), (1, 0)]):
        result = value.predict([claim(unit.text)], weights, history, i, speaker=speaker)[0]
        assert result["duplicate_of"] == ref
        assert result["value_weight"] == (1.2 if ref is None else 0.0)


@NEEDS_ENCODER
def test_real_decision_was_not_just_a_restatement(monkeypatch):
    monkeypatch.delenv("SPEECH_DENSITY_SEMANTIC_MODEL", raising=False)
    monkeypatch.delenv("SPEECH_DENSITY_VALUE_MODEL", raising=False)
    turns = [
        {
            "speaker": 1,
            "start": 0,
            "end": 10,
            "text": "我建议周五发布新版。我们的建议是星期五上线新版本。",
        },
        {
            "speaker": 2,
            "start": 10,
            "end": 20,
            "text": "我们决定周五发布新版。周五已经发布了新版。",
        },
    ]
    live = semantic.SemanticSession()
    build_report(turns[:1], session=live)
    report = build_report(turns, session=live)
    assert report == build_report(turns)
    assert report["semantic_version"] == 2
    items = [item for t in report["segments"] for item in t["semantic"]["items"]]
    assert [it["duplicate_of"] for it in items] == [None, 0, None, None]
    assert [it["role"] for it in items] == ["proposal", "proposal", "action", "evidence"]
    assert [it["value_weight"] for it in items] == [0.8, 0.0, 1.2, 1.0]
    assert report["speakers"][1]["semantic"]["role_counts"]["action"] == 1
    monkeypatch.setenv("SPEECH_DENSITY_SEMANTIC_MODEL", str(semantic.DEFAULT))
    old = build_report(turns)
    assert old["semantic_version"] == 1 and "role_counts" not in old["overall"]["semantic"]
    monkeypatch.setenv("SPEECH_DENSITY_VALUE_MODEL", str(value.DEFAULT))
    # Older reports omit the new per-link explanation.
    assert items[1].pop("match_method") == "semantic"
    assert items[1]["related_ids"] == [0]
    for item in items:
        item.pop("related_ids", None)
    assert build_report(turns) == report


@NEEDS_ENCODER
def test_evaluation_scores_roles_and_references():
    path = EXAMPLES / "value.dev.jsonl"
    result = evaluate.evaluate(path, value.load_weights(value.DEFAULT))
    baseline = evaluate.evaluate(path, semantic.load_weights(semantic.DEFAULT), legacy=True)
    assert result["groups"] == 16 and result["items"] == 128
    assert result["links"]["gold"] == 40 and "roles" not in baseline
    assert result["links"]["f1"] > baseline["links"]["f1"]
    assert result["roles"]["macro_f1"] > 0.75
    assert result["weight_mae"] < baseline["weight_mae"]


def test_trainer_checks_role_alignment_and_overwrite(tmp_path):
    path = tmp_path / "wrong.jsonl"
    path.write_text(
        json.dumps(
            {
                "group": "test",
                "items": [
                    {"kind": "fact", "role": "insight", "text": "今天休息", "duplicate_of": None}
                ],
            }
        )
    )
    with pytest.raises(ValueError):
        train_value.load_supplement(path)
    with pytest.raises(SystemExit):
        train_value.main(["-o", str(path)])
