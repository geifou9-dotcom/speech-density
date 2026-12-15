"""Separate support extraction errors from role and duplicate prediction errors."""

import json

import pytest

from speech_density import evaluate, reasoning, support, value


def _item(text, role, label=None, source=None, duplicate=None):
    item = {"text": text, "role": role, "kind": value.KINDS[role], "duplicate_of": duplicate}
    if label:
        item["support"] = {"type": label, "source_id": source}
    return item


@pytest.fixture
def items():
    return [
        _item("昨天有四十名乘客没能上车。", "evidence"),
        _item("因此我建议增加班次。", "proposal", "evidence", 0),
        _item("换句话说，发车次数应该增加。", "proposal", duplicate=1),
        _item("我们订单减少是因为价格太高。", "insight", "reason", 3),
        _item("我建议先检查短信服务的发送记录。", "proposal", "none"),
        _item("好的。", "other"),
    ]


def test_support_given_gold_roles_and_full_pipeline(tmp_path, items, monkeypatch):
    path = tmp_path / "groups.jsonl"
    path.write_text(
        "\n".join(json.dumps({"group": g, "items": items}) for g in ("a", "b")),
        encoding="utf8",
    )

    def predict(texts, weights, history):
        assert not texts[2].startswith("换句话说")
        # Misclassify the first proposal in each group as a fact.
        results = []
        for i, item in enumerate(items):
            role = "evidence" if i == 1 else item["role"]
            ref = item["duplicate_of"]
            results.append(
                {
                    "kind": value.KINDS[role],
                    "role": role,
                    "duplicate_of": ref,
                    "value_weight": 0.0 if ref is not None else value.VALUES[role],
                }
            )
        return results

    enrich = support.enrich

    def checked(rows, turns):
        assert rows[0][2]["text"].startswith("换句话说")
        assert all("support" not in item for item in rows[0])
        return enrich(rows, turns)

    monkeypatch.setattr(support, "enrich", checked)
    for model in (value, reasoning):
        monkeypatch.setattr(model, "encode_claims", lambda texts: texts)
        monkeypatch.setattr(model, "predict", predict)
    assert "support" not in evaluate.evaluate(path, value.load_weights(value.DEFAULT))
    stats = evaluate.evaluate(path, reasoning.load_weights(reasoning.DEFAULT))["support"]
    assert stats["opinions"] == 6
    assert stats["conditional_types"]["confusion"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert stats["conditional_types"]["macro_f1"] == 1
    assert stats["conditional_links"]["correct"] == 4
    assert stats["end_to_end_links"] == {
        "correct": 2,
        "predicted": 2,
        "gold": 4,
        "precision": 1,
        "recall": 0.5,
        "f1": 0.6667,
    }


def test_correct_type_wrong_source_is_a_miss(items):
    items[1]["support"]["source_id"] = 1
    stats = evaluate._support_metrics({"a": items}, {"a": items})
    assert stats["conditional_types"]["macro_f1"] == 1
    assert stats["conditional_links"]["f1"] == 0.5
    assert stats["end_to_end_links"]["f1"] == 0.5


@pytest.mark.parametrize(
    "index,label",
    [
        (0, {"type": "none", "source_id": None}),
        (2, {"type": "evidence", "source_id": 1}),
        (3, None),
        (3, {"type": "unrecognized", "source_id": 3}),
        (3, {"type": "reason"}),
        (4, {"type": "none", "source_id": 3}),
        (1, {"type": "evidence", "source_id": False}),
        (1, {"type": "evidence", "source_id": 2}),  # repetition
        (4, {"type": "evidence", "source_id": 5}),  # filler
        (4, {"type": "evidence", "source_id": 0}),  # too far
        (4, {"type": "evidence", "source_id": 6}),
    ],
)
def test_support_label_validation(items, index, label):
    evaluate._validate_support({"a": items})
    if label is None:
        del items[index]["support"]
    else:
        items[index]["support"] = label
    with pytest.raises(ValueError, match="依据"):
        evaluate._validate_support({"a": items})


def test_evaluator_version_names(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "evaluate", lambda *a, **kw: {})
    evaluate.main(["test.jsonl"])
    assert list(json.loads(capsys.readouterr().out)["test.jsonl"]) == [
        "v0.2",
        "v0.3",
        "v0.4",
        "v0.5",
        "v0.6",
    ]
    evaluate.main(["test.jsonl", "--model", str(value.DEFAULT)])
    assert list(json.loads(capsys.readouterr().out)["test.jsonl"])[-1] == "custom"
