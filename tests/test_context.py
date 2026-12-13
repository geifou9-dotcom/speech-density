"""Verify the cross-family adjudication and local correction training path."""

import json
from pathlib import Path

import numpy as np
import pytest

from corpus.adjudicate import adjudicate, decision
from speech_density import train_context as training
from speech_density import value
from speech_density.train_value import load_supplement

ROOT = Path(__file__).resolve().parents[1]


def test_adjudication_replays_from_votes():
    rows = list(adjudicate(ROOT / "corpus/votes"))
    published = [
        json.loads(s)
        for s in (ROOT / "corpus/adjudicated.jsonl").read_text(encoding="utf8").splitlines()
    ]
    assert len(rows) == 144 and rows == published
    assert len({r["group"] for r in rows}) == 144
    assert all(
        r["decision"][2] is not True or r["decision"][0] == r["decision"][1] != "other"
        for r in rows
    )


def test_ties_abstain_without_removing_known_labels():
    votes = [
        ["proposal", "action", True],
        ["insight", "action", False],
        ["action", "evidence", True],
    ]
    result = decision(votes)
    assert result == [None, "action", None]
    target, _, scale = training.labels(
        {"decision": result, "intent": ["proposal", "action", False]}
    )
    assert scale[0] == scale[2] == 0 and scale[1] > 0
    assert np.sum(target[0]) == 0 and target[1, value.ROLES.index("action")] == 1
    assert decision([["action", "evidence", True]] * 3) == ["action", "evidence", None]
    assert decision([["other", "other", True]] * 3) == ["other", "other", None]


def test_curated_pair_overrides_generation_intent():
    row = {"decision": ["evidence", "evidence", False], "intent": ["evidence", "evidence", True]}
    targets, p, weights = training.labels(row)
    assert np.all(targets[:, 0] == 1) and p == 0 and min(weights) > 0
    assert training.labels({"intent": row["intent"]})[1] == 1


def test_changed_inputs_or_missing_teacher_are_rejected(tmp_path):
    example = {
        "text": ["新工厂已完工", "新厂建好了"],
        "group": "demo",
        "intent": ["evidence", "evidence", True],
        "q4": ["evidence", "evidence", True],
    }
    path = tmp_path / "audit.jsonl"
    for patch in ({"text": ["甲", "乙"]}, {"decision": ["action", "evidence", True]}, {"q4": None}):
        path.write_text(
            json.dumps({**example, "decision": example["intent"], **patch}), encoding="utf8"
        )
        with pytest.raises(ValueError):
            training.attach_decisions([example], path)
    path.write_text("", encoding="utf8")
    with pytest.raises(ValueError):
        training.attach_decisions([example], path)


def test_review_round_trip_and_holdout_isolation(tmp_path):
    demo = {
        "group": "review-local-A",
        "items": [
            {
                "text": "花溪湾的环湖巴士停靠枫桥北端。",
                "role": "evidence",
                "kind": "fact",
                "duplicate_of": None,
            }
        ],
    }
    data = tmp_path / "reviewed.jsonl"
    data.write_text(json.dumps(demo), encoding="utf8")
    rows, seed = training.training_data(ROOT, [data], [ROOT / "examples/context.eval.jsonl"])
    assert len(rows) == 5400 and seed[demo["group"]][0][1:] == ("evidence", None)
    assert len(load_supplement(ROOT / "examples/context.eval.jsonl")) == 26
    assert all("ctx-" not in name for name in seed)
    copy = tmp_path / "copy.jsonl"
    copy.write_text(json.dumps({**demo, "group": "new-uuid"}), encoding="utf8")
    with pytest.raises(ValueError, match="重复"):
        training.training_data(ROOT, [data, copy])
    with pytest.raises(ValueError, match="相同"):
        training.training_data(ROOT, [data], [copy])
    with pytest.raises(ValueError, match="重叠"):
        training.training_data(ROOT, [data], [data])
    with pytest.raises(SystemExit):
        training.main(["-o", str(data)])
