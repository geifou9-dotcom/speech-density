"""Check v0.6 link provenance, streaming boundaries, training splits and fallback."""

import json
import re
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from speech_density import (
    encoder,
    entailment,
    meeting,
    models,
    reasoning,
    semantic,
    train_context,
    train_meeting,
    value,
)
from speech_density.meaning import clean
from speech_density.review import Correction, apply_corrections

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def claim(text):
    return meeting.Claim(clean(text), np.ones(1))


def test_training_population_and_split():
    rows, seed = train_context.training_data(
        ROOT, [ROOT / name for name in train_meeting.EXTRA], sorted(EXAMPLES.glob("*.eval.jsonl"))
    )
    assert len(rows) == 5400 and len(seed) == 233
    assert sum(map(len, seed.values())) == 2319

    def sources(filename):
        doc = (ROOT / "docs" / filename).read_text(encoding="utf8")
        return set(re.findall(r"\(https://sayit\.archive\.tw/([^#)]+)#s\d+\)", doc))

    new_train = sources("meeting-training.md")
    new_eval = sources("meeting-corpus.md")
    previous = sources("public-corpus.md") | sources("field-training.md")
    fresh = sources("fresh-corpus.md")
    assert len(fresh) == 23 and not fresh & (new_train | new_eval | previous)
    assert len(new_train) == 41 and len(new_eval) == 23
    assert not new_train & new_eval and not previous & (new_train | new_eval)


def test_local_weight_schema_and_legacy_models(tmp_path):
    w = meeting.load_weights(meeting.DEFAULT)
    assert isinstance(w, meeting.Weights) and not w.entailment
    assert meeting.load_weights(reasoning.DEFAULT) is reasoning.load_weights(reasoning.DEFAULT)
    assert meeting.load_weights(value.DEFAULT) is value.load_weights(value.DEFAULT)
    obj = json.loads(meeting.DEFAULT.read_text(encoding="utf8"))
    for key, invalid in [
        ("version", 99),
        ("encoder", "unknown"),
        ("roles", []),
        ("role_weights", []),
        ("conversation_weights", [1.0]),
        ("pair_weights", [float("inf")] * len(w.pairs)),
    ]:
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps({**obj, key: invalid}), encoding="utf8")
        with pytest.raises(ValueError):
            meeting.load_weights(path)


def test_coverage_is_directional():
    # A short claim is fully covered by a longer one only in this direction.
    a = meeting.Claim("旧", np.ones(2), np.eye(2)[:1])
    b = meeting.Claim("旧新", np.ones(2), np.eye(2))
    assert meeting._coverage(a, b)[0] > meeting._coverage(b, a)[0]
    assert meeting._coverage(a, b)[1] > meeting._coverage(b, a)[1]


@pytest.mark.parametrize(
    "left,right",
    [
        ("我建议先把方案发给客户", "我建议先把方案发给客户，等对方确认后再开工"),
        ("已经通过验收", "已经通过验收，另外还要上线"),
        ("这项费用可以报销", "如果审批通过，这项费用可以报销"),
        ("旅客已到站", "三十人已到站"),
        ("上个星期一收到的", "上个星期二收到的"),
        ("周五已经发布", "周五尚未发布"),
        ("下周要再次送审", "下周无须再次送审"),
    ],
)
def test_new_details_are_retained(left, right):
    assert meeting.conflict(claim(left), claim(right))


def test_week_and_amount_normalization():
    a = claim("上个星期一共收到30条投诉")
    b = claim("上周总共收到三十条投诉")
    assert a.numbers == b.numbers == ("30",)
    assert a.periods == b.periods == {"上周"}
    assert not meeting.conflict(a, b)


def _forced_weights(role):
    unit = claim("测试")
    roles = np.zeros((len(meeting.role_features(unit)), len(value.ROLES)))
    roles[-1, value.ROLES.index(role)] = 1.0
    pairs = np.zeros_like(meeting.pair_features(unit, unit, role, role))
    pairs[-1] = 10.0
    return meeting.Weights(
        roles, pairs, np.zeros_like(meeting.conversation_features(unit, unit, 1, 1.0))
    )


def test_promises_are_personal_and_repeats_keep_source():
    history = deque()
    w = _forced_weights("action")
    for i, (speaker, ref) in enumerate([(1, None), (2, None), (2, 1), (1, 0)]):
        result = meeting.predict([claim("我保证周五提交报告")], w, history, i, speaker=speaker)[0]
        assert result["duplicate_of"] == ref
        assert result.get("match_method") == ("exact" if ref is not None else None)
        assert result["value_weight"] == (1.2 if ref is None else 0.0)


def test_refer_back_to_earliest_even_after_window_eviction():
    history = deque(maxlen=1)
    texts = ["红队到了会场", "队员已到会场", "队员已到会场", "蓝队到了会场"]
    result = meeting.predict(list(map(claim, texts)), _forced_weights("evidence"), history)
    assert [i["duplicate_of"] for i in result] == [None, 0, 0, None]
    assert [i.get("match_method") for i in result] == [None, "semantic", "exact", None]


def test_review_replaces_stale_link_provenance():
    rows = [
        [
            {
                "text": "已发布",
                "id": i,
                "role": "evidence",
                "duplicate_of": 0 if i else None,
                **({"match_method": "semantic"} if i else {}),
            }
            for i in range(3)
        ]
    ]

    def edit(i, role, ref=None):
        return Correction(id=i, text="已发布", role=role, duplicate_of=ref)

    _, promoted, moved = apply_corrections(rows, [edit(0, "other")])[0]
    assert promoted["duplicate_of"] is None and "match_method" not in promoted
    assert moved["duplicate_of"] == 1 and moved["match_method"] == "reviewed"
    assert apply_corrections(rows, [edit(1, "evidence", 0)])[0][1]["match_method"] == "reviewed"
    assert rows[0][1]["match_method"] == "semantic"


def test_explicit_opt_in_and_missing_model(monkeypatch):
    monkeypatch.delenv("SPEECH_DENSITY_VALUE_MODEL", raising=False)
    monkeypatch.delenv("SPEECH_DENSITY_SEMANTIC_MODEL", raising=False)
    monkeypatch.setattr(encoder, "ready", lambda: True)
    monkeypatch.setattr(models, "entailment_ready", lambda: True)
    monkeypatch.delenv("SPEECH_DENSITY_NLI", raising=False)
    assert not semantic.SemanticSession().weights.entailment
    monkeypatch.setenv("SPEECH_DENSITY_NLI", "1")
    assert semantic.SemanticSession().weights.entailment
    assert not meeting.load_weights(meeting.DEFAULT).entailment
    monkeypatch.setattr(models, "entailment_ready", lambda: False)
    with pytest.raises(ValueError, match="--entailment-only"):
        semantic.SemanticSession()
    monkeypatch.setenv("SPEECH_DENSITY_VALUE_MODEL", str(reasoning.DEFAULT))
    with pytest.raises(ValueError, match="v0.6"):
        semantic.SemanticSession()


def test_nli_rechecks_original_once_and_caps_cpu(monkeypatch):
    calls = []

    def probability(premise, hypothesis):
        calls.append((premise, hypothesis))
        return {"原句0": 0.01, "原句1": 0.98, "原句2": 0.3}[premise]

    monkeypatch.setattr(entailment, "probability", probability)
    candidates = [(0.5 - i, i, "evidence", claim(f"原句{i}")) for i in range(5)]
    candidates.insert(1, candidates[0])
    assert [r[1] for r in meeting._verify(claim("总结"), candidates)] == [1]
    assert calls == [(f"原句{i}", "总结") for i in range(3)]


def test_encoder_reuses_hidden_states_and_bounds_long_clauses(monkeypatch):
    calls = []

    def encode(text):
        return SimpleNamespace(
            ids=[1],
            attention_mask=[1],
            type_ids=[0],
            special_tokens_mask=[1, 0] + [0] * 100,
            tokens=["[CLS]", "。"] + ["词"] * 100,
        )

    def run(names, inputs):
        calls.append(names)
        return [np.ones((1, 102, encoder.DIMENSION), np.float32)]

    monkeypatch.setattr(encoder, "ready", lambda: True)
    monkeypatch.setattr(
        encoder, "_runtime", lambda root: (SimpleNamespace(encode=encode), SimpleNamespace(run=run))
    )
    vectors, words = encoder.encode_tokens(["示例"])
    assert len(calls) == 1 and vectors.shape == (1, encoder.DIMENSION)
    assert words[0].shape == (64, encoder.DIMENSION)
    np.testing.assert_allclose(np.linalg.norm(words[0], axis=1), 1.0, atol=1e-5)


@pytest.mark.skipif(not encoder.ready(), reason="需安装本地中文编码器")
def test_released_coverage_and_link_types():
    weights = meeting.load_weights(meeting.DEFAULT)
    for texts, expected in [
        (["这次提交的申请共有三十份。", "三十份。", "上次提交的申请共有三十份。"], "recap"),
        (
            [
                "北区的系统昨晚已经恢复了。",
                "昨天晚上，北区系统恢复正常。",
                "南区的系统昨晚已经恢复了。",
            ],
            "semantic",
        ),
        (
            [
                "上周客服收到了三十条投诉。",
                "上个星期一共收到30条客户投诉。",
                "其中有12条是关于发货的。",
            ],
            "semantic",
        ),
    ]:
        units = meeting.encode_claims(list(map(clean, texts)))
        predicted = meeting.predict(units, weights, deque())
        assert [i["duplicate_of"] for i in predicted] == [None, 0, None]
        assert predicted[1]["match_method"] == expected
