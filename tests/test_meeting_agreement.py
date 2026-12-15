"""Check symmetric, source-specific agreement and the alignment of both transcripts."""

import json
from copy import deepcopy

import pytest

from scripts import meeting_agreement as agreement


def _write(tmp_path, left, right):
    paths = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
    for path, groups in zip(paths, [left, right]):
        path.write_text("\n".join(json.dumps(g) for g in groups), encoding="utf8")
    return paths


def _group(name, labels):
    items = []
    for i, (role, target) in enumerate(labels):
        item = {"text": f"句子{i}", "speaker": 1, "role": role, "duplicate_of": None}
        if isinstance(target, tuple):
            item["support"] = {"type": target[0], "source_id": target[1]}
        else:
            item["duplicate_of"] = target
        items.append(item)
    return {"group": name, "items": items}


def test_only_shared_independent_opinions_and_exact_positive_links_count(tmp_path):
    left = [
        ("evidence", None),
        ("evidence", None),
        ("evidence", 0),
        ("evidence", 0),
        ("insight", ("evidence", 4)),
        ("proposal", ("evidence", 4)),
        ("proposal", ("reason", 6)),
        ("proposal", ("none", None)),
        ("insight", ("reason", 8)),
        ("proposal", 5),
        ("proposal", ("evidence", 10)),
    ]
    right = left.copy()
    right[3] = ("evidence", 1)  # Same duplicate position, different original.
    right[5] = ("proposal", ("evidence", 5))  # Same type, different source.
    right[6] = ("insight", ("none", None))  # Both eligible, even though roles differ.
    right[8] = ("evidence", None)  # Exclude from both support denominators.
    right[9] = ("proposal", ("reason", 9))  # Only one side has an independent proposal.
    right[10] = ("proposal", ("reason", 10))  # Same source, different type.
    paths = _write(tmp_path, [_group("a", left)], [_group("a", right)])
    result = agreement.compare(*paths)
    assert result["roles"] == {"total": 11, "same": 9, "agreement": 0.8182}
    assert result["duplicates"] == {"left": 3, "right": 2, "intersection": 1, "f1": 0.4}
    assert result["shared_opinions"] == {
        "types": {"total": 5, "same": 3, "agreement": 0.6},
        "links": {"left": 4, "right": 3, "intersection": 1, "f1": 0.2857},
    }
    reversed_result = agreement.compare(*reversed(paths))
    assert reversed_result["duplicates"]["f1"] == result["duplicates"]["f1"]
    assert reversed_result["shared_opinions"]["links"]["f1"] == 0.2857


def test_group_local_references_do_not_match_across_groups(tmp_path):
    common = [("evidence", None), ("evidence", 0)]
    distinct = [("evidence", None), ("evidence", None)]
    left = [_group("a", common), _group("b", distinct)]
    right = [_group("a", distinct), _group("b", common)]
    result = agreement.compare(*_write(tmp_path, left, right))
    assert result["duplicates"]["f1"] == 0
    assert result["shared_opinions"]["types"]["agreement"] is None
    assert result["shared_opinions"]["links"]["f1"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda groups: groups.reverse(),
        lambda groups: groups[0]["items"].reverse(),
        lambda groups: groups[0]["items"].pop(),
        lambda groups: groups[0]["items"][0].update(speaker=2),
        lambda groups: groups[0]["items"][0].update(speaker=True),
        lambda groups: groups[0]["items"][0].update(text="改动"),
    ],
)
def test_refuse_misaligned_annotations(tmp_path, change):
    original = [_group(name, [("other", None)] * 2) for name in ("a", "b")]
    altered = deepcopy(original)
    change(altered)
    with pytest.raises(ValueError):
        agreement.compare(*_write(tmp_path, original, altered))


def test_published_files_align_and_default_cli_emits_json(capsys):
    agreement.main([])
    report = json.loads(capsys.readouterr().out)
    assert report["groups"] == 23
    assert report["roles"]["total"] == 370
    assert report["shared_opinions"]["types"]["total"] > 0


@pytest.mark.parametrize(
    "invalid",
    [
        [("evidence", 0)],
        [("evidence", None), ("action", 0)],
        [("other", ("none", None))],
        [("proposal", ("none", 0))],
        [("insight", ("reason", 1))],
        [("other", None), ("insight", ("reason", 0))],
    ],
)
def test_refuse_invalid_links_even_when_both_sides_agree(tmp_path, invalid):
    data = [_group("a", invalid)]
    with pytest.raises(ValueError):
        agreement.compare(*_write(tmp_path, data, data))


def test_fresh_meetings_align():
    result = agreement.compare(
        agreement.EXAMPLES / "fresh.eval.jsonl", agreement.EXAMPLES / "fresh.peer.jsonl"
    )
    assert result["groups"] == 23 and result["roles"]["total"] == 353
