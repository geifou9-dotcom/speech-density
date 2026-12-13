"""Offline checks for the published cross-labels, voting and data splits."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from corpus import generate, labels
from speech_density import train_value, value

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA = ROOT / "corpus"


def test_replay_published_teacher_labels():
    rows = train_value.load_corpus(DATA / "mandarin.jsonl")
    assert rows == labels.assemble(DATA / "votes")
    assert len(rows) == 5400 and len({r["scene"] for r in rows}) == 38
    assert sum("q4" in r for r in rows) == 144
    assert all(r["q25"] != r["q3"] for r in rows if "q4" in r)
    assert Counter(r["intent"][2] for r in rows) == {True: 1926, False: 3474}
    assert len({generate.key(t) for r in rows for t in r["text"]}) == 10800
    assert all({r[k][i] for r in rows} == set(value.ROLES) for k in ("q25", "q3") for i in range(2))


def test_teacher_calibration_is_per_column_and_position():
    scores = np.asarray([[0, 4], [3, 2], [-4, 1], [4, 0]], dtype=float)
    choices = labels.classify(scores)
    biased = scores + np.array([8, -4])[None, :] + np.arange(4)[:, None]
    assert np.array_equal(choices, labels.classify(biased))
    assert list(choices) == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        labels.classify(np.ones((24, 5)))


def test_inputs_sealed_and_votes_validated(tmp_path, monkeypatch):
    row = {
        "group": "z",
        "scene": "demo",
        "text": ["我们十点开会", "十点钟开会"],
        "intent": ["evidence", "evidence", True],
    }
    generate.write_inputs(tmp_path, [row])
    assert (tmp_path / "blind.tsv").read_text() == "z\t我们十点开会\t十点钟开会\n"
    assert (tmp_path / "blind.sha256").read_text().strip() == hashlib.sha256(
        (tmp_path / "blind.tsv").read_bytes()
    ).hexdigest()
    with pytest.raises(FileExistsError):
        generate.write_inputs(tmp_path, [row])
    monkeypatch.setattr(labels, "generate", lambda: [{**row, "text": ["十点", "十一点"]}])
    with pytest.raises(ValueError, match="变化"):
        labels.assemble(tmp_path)
    f = tmp_path / "q3.tsv"
    for line in ["missing\t0", "z\t2", "z" + "\tnan" * 12]:
        f.write_text(line)
        with pytest.raises(ValueError):
            labels.read_votes(f, [row])


def test_soft_targets_include_dissent_and_adjudication(tmp_path):
    row = {
        "group": "demo",
        "text": ["西门开了", "西侧入口开放了"],
        "intent": ["evidence", "evidence", True],
        "q3": ["evidence", "insight", True],
        "q25": ["other", "proposal", False],
    }
    votes, p = train_value.targets(row)
    assert np.allclose(votes.sum(axis=1), 1)
    assert np.allclose(votes[1], [0.65, 0, 0.25, 0.10, 0])
    assert p == pytest.approx(0.9)
    row["q4"] = ["action", "other", False]
    adjudicated, q = train_value.targets(row)
    assert q == pytest.approx(0.775)
    assert adjudicated[0, 1] == pytest.approx(0.175)
    fixed, r = train_value.targets(row, intent_only=True)
    assert r == 1 and fixed[0, 0] == 1
    path = tmp_path / "invalid.jsonl"
    for bad in [
        {"q25": None},
        {"q3": ["a", "b", False]},
        {"q4": ["other", "evidence", 1]},
        {"intent": ["evidence", "proposal", True]},
        {"text": ["同一条", "同一条。"]},
    ]:
        path.write_text(json.dumps({**row, **bad}))
        with pytest.raises(ValueError):
            train_value.load_corpus(path)


def test_multi_turn_groups_and_training_separation():
    groups = train_value.load_seed(
        [EXAMPLES / f"semantic.{name}.jsonl" for name in ("seed", "reviewed")],
        EXAMPLES / "value.roles.tsv",
    )
    more = train_value.load_supplement(EXAMPLES / "value.supplement.jsonl")
    assert not (groups.keys() & more.keys())
    groups.update(more)
    assert len(groups) == 85 and sum(map(len, groups.values())) == 670
    rows = train_value.load_corpus(DATA / "mandarin.jsonl")
    ids = set(groups) | {r["group"] for r in rows}
    texts = {generate.key(t) for r in rows for t in r["text"]}
    for name in ("semantic.seed", "semantic.reviewed", "value.supplement"):
        for line in (EXAMPLES / f"{name}.jsonl").read_text(encoding="utf8").splitlines():
            texts.update(generate.key(item["text"]) for item in json.loads(line)["items"])
    for name in ("value.dev", "value.eval", "semantic.eval"):
        file = EXAMPLES / f"{name}.jsonl"
        if name.startswith("value"):
            train_value.load_supplement(file)
        for line in file.read_text(encoding="utf8").splitlines():
            g = json.loads(line)
            assert g["group"] not in ids
            assert not texts.intersection(generate.key(i["text"]) for i in g["items"])
            ids.add(g["group"])
