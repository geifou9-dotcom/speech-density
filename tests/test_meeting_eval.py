"""Exercise meeting evaluation on synthetic groups without reading any held-out data."""

import json

import pytest

from speech_density import evaluate, grounds, meeting, models, reasoning, support, value


def _item(text, speaker, role, label=None, source=None, duplicate=None):
    item = {
        "text": text,
        "speaker": speaker,
        "role": role,
        "kind": value.KINDS[role],
        "duplicate_of": duplicate,
    }
    if label:
        item["support"] = {"type": label, "source_id": source}
    return item


@pytest.fixture
def items():
    return [
        _item("抽检时有七箱漏液。", 4, "evidence"),
        _item("嗯。", 4, "other"),
        _item("所以我建议暂停漏液产品出库。", 4, "proposal", "evidence", 0),
        _item("运输慢是因为道路结冰。", 7, "insight", "reason", 3),
        _item("换句话说，漏液的有七箱。", 4, "evidence", duplicate=0),
    ]


def _write(tmp_path, *groups):
    path = tmp_path / "groups.jsonl"
    path.write_text(
        "\n".join(json.dumps({"group": str(i), "items": g}) for i, g in enumerate(groups)),
        encoding="utf8",
    )
    return path


@pytest.mark.parametrize("speaker", [None, False, True, -1, 0, 1.5, "4"])
def test_invalid_speaker_without_support(tmp_path, items, speaker):
    items[0]["speaker"] = speaker
    with pytest.raises(ValueError, match="speaker"):
        evaluate.evaluate(_write(tmp_path, items[:1]), None)


def test_speakers_cannot_be_missing_in_another_group(tmp_path, items):
    del items[1]["speaker"]
    with pytest.raises(ValueError, match="speaker"):
        evaluate.evaluate(_write(tmp_path, items[:1], items[1:2]), None)


@pytest.mark.parametrize("following", [True, False])
def test_source_two_clauses_away_requires_one_uninterrupted_turn(items, following):
    row = items[:3]
    if following:
        row.reverse()
        row[0]["support"]["source_id"] = 2
    evaluate._validate_support({"group": row})
    row[1]["speaker"] = 7
    with pytest.raises(ValueError, match="依据来源"):
        evaluate._validate_support({"group": row})
    row[1]["speaker"] = 4
    row[0]["speaker"] = 7
    with pytest.raises(ValueError, match="依据来源"):
        evaluate._validate_support({"group": row})


def test_actual_detectors_respect_turn_and_version_boundaries(items):
    row = items[:3]
    assert evaluate._detect_support(row, row, support)[2]["support"]["type"] == "none"
    assert evaluate._detect_support(row, row, grounds)[2]["support"]["source_id"] == 0
    row[1]["speaker"] = 7
    assert evaluate._detect_support(row, row, grounds)[2]["support"]["type"] == "none"


@pytest.mark.parametrize(
    "model, detector", [(value, None), (reasoning, support), (meeting, grounds)]
)
def test_group_history_and_support_inputs(tmp_path, items, monkeypatch, model, detector):
    path = _write(tmp_path, items, items)
    calls = []

    def predict(texts, weights, history, start, *, speaker):
        assert list(history) == list(range(start))
        calls.append((start, speaker, len(texts)))
        results = []
        for i, text in enumerate(texts, start):
            assert isinstance(text, str) and not text.startswith("换句话说")
            history.append(i)
            # Miss both the proposal and the final duplicate on purpose.
            role = ("evidence", "other", "action", "insight", "evidence")[i]
            results.append(
                {
                    "role": role,
                    "kind": value.KINDS[role],
                    "duplicate_of": None,
                    "value_weight": value.VALUES[role],
                }
            )
        return results

    def enrich(rows, turns):
        assert turns == [
            {"speaker": 4, "start": 0, "end": 3},
            {"speaker": 7, "start": 3, "end": 4},
            {"speaker": 4, "start": 4, "end": 5},
        ]
        assert [[it["id"] for it in row] for row in rows] == [[0, 1, 2], [3], [4]]
        assert rows[2][0]["text"].startswith("换句话说")
        for row in rows:
            for item in row:
                assert set(item) == {"text", "id", "role", "duplicate_of"}
        if rows[0][2]["role"] == "proposal":
            assert rows[2][0]["duplicate_of"] == 0
            rows[0][2]["support"] = {"type": "evidence", "source_id": 0}
        else:
            assert rows[2][0]["duplicate_of"] is None
        rows[1][0]["support"] = {"type": "reason", "source_id": 3}
        return rows

    monkeypatch.setattr(model, "encode_claims", lambda texts: texts)
    monkeypatch.setattr(model, "predict", predict)
    if detector:
        monkeypatch.setattr(detector, "enrich", enrich)
    report = evaluate.evaluate(path, model.load_weights(model.DEFAULT))
    assert calls == [(0, 4, 3), (3, 7, 1), (4, 4, 1)] * 2
    assert report["links"]["gold"] == 2 and report["links"]["correct"] == 0
    if detector is None:
        assert "support" not in report
        return
    stats = report["support"]["by_source"]
    assert stats["inline"]["end_to_end_links"]["correct"] == 2
    assert stats["context"]["conditional_links"]["correct"] == 2
    assert stats["context"]["end_to_end_links"]["gold"] == 2
    assert stats["context"]["end_to_end_links"]["predicted"] == 0


def test_wrong_source_is_charged_to_predicted_and_expected_categories(items, monkeypatch):
    def enrich(rows, turns):
        rows[0][2]["support"] = {"type": "evidence", "source_id": 2}
        return rows

    monkeypatch.setattr(grounds, "enrich", enrich)
    groups = {"a": items[:3]}
    stats = evaluate._support_metrics(groups, groups, grounds)["by_source"]
    for key in ("conditional_links", "end_to_end_links"):
        assert stats["inline"][key] == evaluate._links(1, 0, 0)
        assert stats["context"][key] == evaluate._links(0, 0, 1)


@pytest.mark.parametrize("custom", [False, True])
def test_optional_entailment_preserves_baselines(tmp_path, monkeypatch, capsys, custom):
    monkeypatch.setenv("SPEECH_DENSITY_NLI", "1")
    monkeypatch.setattr(models, "entailment_ready", lambda: True)
    monkeypatch.setattr(
        evaluate, "evaluate", lambda path, weights, **kw: getattr(weights, "entailment", False)
    )
    options = []
    if custom:
        path = tmp_path / "new-model.json"
        path.write_bytes(meeting.DEFAULT.read_bytes())
        options = ["--model", str(path)]
    name = "custom" if custom else "v0.6"
    evaluate.main(["test.jsonl", *options])
    base = json.loads(capsys.readouterr().out)["test.jsonl"]
    assert list(base) == ["v0.2", "v0.3", "v0.4", "v0.5", name]
    assert not any(base.values())
    evaluate.main(["test.jsonl", *options, "--entailment"])
    report = json.loads(capsys.readouterr().out)["test.jsonl"]
    assert list(report) == [*base, f"{name}+nli"]
    assert report == {**base, f"{name}+nli": True}


@pytest.mark.parametrize("path", [value.DEFAULT, reasoning.DEFAULT])
def test_entailment_rejects_old_weights(path, capsys):
    with pytest.raises(SystemExit) as error:
        evaluate.main(["test.jsonl", "--model", str(path), "--entailment"])
    assert error.value.code == 2
    assert "--entailment 仅支持 v0.6" in capsys.readouterr().err
