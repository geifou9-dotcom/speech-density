"""Check clause review, reference integrity and aggregation without model downloads."""

import pytest
from fastapi.testclient import TestClient

from speech_density import encoder, reasoning, semantic, server, value
from speech_density.report import build_report
from speech_density.review import Correction

CLIENT = TestClient(server.app)
TEXTS = [
    "新店今天收到六十笔订单。",
    "周五发货已经排好了。",
    "货物定在周五发出。",
    "周五是发货日。",
    "你们怎么看呀？",
]
TURNS = [
    {"start": 0, "end": 16, "speaker": 1, "text": TEXTS[0] + TEXTS[1]},
    {"start": 17, "end": 25, "speaker": 2, "text": TEXTS[2]},
    {"start": 25, "end": 33, "speaker": 1, "text": TEXTS[3]},
    {"start": 34, "end": 42, "speaker": 2, "text": TEXTS[4]},
]


def edit(index, role="evidence", ref=None):
    return {"id": index, "text": TEXTS[index], "role": role, "duplicate_of": ref}


def post(*corrections, turns=TURNS, **kwargs):
    return CLIENT.post("/api/review", json={"turns": turns, "corrections": corrections}, **kwargs)


def items(report):
    return [item for segment in report["segments"] for item in segment["semantic"]["items"]]


@pytest.fixture(autouse=True)
def model(monkeypatch):
    """Two originals, two repeats of the second, then one question."""

    def predict(units, weights, history, start, *, speaker):
        out = []
        for idx in range(start, start + len(units)):
            role = "other" if idx == 4 else "evidence"
            ref = 1 if idx in (2, 3) else None
            out.append(
                {
                    "id": idx,
                    "role": role,
                    "kind": value.KINDS[role],
                    "duplicate_of": ref,
                    "value_weight": value.VALUES[role] if ref is None else 0.0,
                }
            )
        return out

    monkeypatch.delenv("SPEECH_DENSITY_SEMANTIC_MODEL", raising=False)
    monkeypatch.delenv("SPEECH_DENSITY_VALUE_MODEL", raising=False)
    monkeypatch.setattr(encoder, "ready", lambda: True)
    monkeypatch.setattr(reasoning, "load_weights", lambda _: object())
    monkeypatch.setattr(value, "encode_claims", lambda texts: texts)
    monkeypatch.setattr(value, "predict", predict)


def test_review_recalculates_scores_at_all_levels():
    before = CLIENT.post("/api/report", json=TURNS).json()
    # Turn IDs and clause IDs differ. Release a repeat and change its role.
    result = post(edit(2, "insight"))
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    after = result.json()
    assert after["semantic_version"] == 2
    clauses = items(after)
    assert [t["id"] for t in clauses if "reviewed" in t] == [2]
    assert clauses[2]["reviewed"] is True and clauses[2]["kind"] == "opinion"
    assert clauses[2]["value_weight"] == 1.1
    assert clauses[3]["duplicate_of"] == 1
    for path in (("overall",), ("speakers", 1), ("segments", 1)):
        old, new = before, after
        for key in path:
            old, new = old[key], new[key]
        assert old["score"] == new["score"]
        a, b = old["semantic"], new["semantic"]
        assert b["opinions"] == b["role_counts"]["insight"] == 1
        assert b["repeats"] == a["repeats"] - 1
        assert b["points_per_minute"] > a["points_per_minute"]
        assert b["value_points_per_minute"] > a["value_points_per_minute"]
        assert b["score"] > a["score"]
    assert before["speakers"][0] == after["speakers"][0]
    assert post().json() == before == CLIENT.post("/api/report", json=TURNS).json()


def test_explicit_and_automatic_links_are_updated_in_time_order():
    out = post(edit(3, "proposal", 0), edit(1, "proposal", 0), edit(0, "proposal")).json()
    clauses = items(out)
    assert [t["duplicate_of"] for t in clauses] == [None, 0, 0, 0, None]
    assert all(t["role"] == "proposal" and t["kind"] == "opinion" for t in clauses[:4])
    assert [t["value_weight"] for t in clauses] == [0.8, 0, 0, 0, 0]
    assert "reviewed" not in clauses[2]
    assert out["overall"]["semantic"]["role_counts"]["proposal"] == 1
    changed = items(post(edit(1, "action")).json())
    assert changed[1]["value_weight"] == 1.2
    assert changed[2]["role"] == changed[3]["role"] == "action"


def test_demoted_origin_promotes_first_remaining_repeat_without_extra_credit():
    after = post(edit(1, "other")).json()
    clauses = items(after)
    assert [t["duplicate_of"] for t in clauses] == [None, None, None, 2, None]
    assert [t["value_weight"] for t in clauses] == [1, 0, 1, 0, 0]
    assert after["overall"]["semantic"]["facts"] == 2
    assert after["overall"]["semantic"]["other"] == 2
    assert post(edit(1, "other"), edit(3, "evidence", 2)).status_code == 200


def test_edits_do_not_mutate_stream_state():
    session = semantic.SemanticSession()
    initial = build_report(TURNS, session=session)
    changes = [Correction(**edit(1, "other"))]
    reviewed = build_report(TURNS, session=session, corrections=changes)
    assert items(reviewed)[1]["kind"] == "other"
    assert items(initial)[1]["kind"] == "fact"
    assert build_report(TURNS, session=session) == initial


@pytest.mark.parametrize(
    "edits",
    [
        [dict(edit(0), id=5)],
        [dict(edit(0), id=-1)],
        [dict(edit(0), id=False)],
        [dict(edit(0), id="0")],
        [edit(1), edit(1, "proposal")],
        [edit(1, "unknown")],
        [edit(1, "other", 0)],
        [edit(1, ref=1)],
        [edit(1, ref=2)],
        [edit(1, ref=-1)],
        [edit(1, ref=False)],
        [edit(1, ref=0.0)],
        [edit(1, ref="0")],
        [edit(1, "proposal", 0)],
        [edit(1, ref=0), edit(0, "other")],
        [edit(3, ref=2)],
        [edit(3, ref=1), edit(1, ref=0)],
        [dict(edit(1), text="非公开内容")],
        [dict(edit(1), kind="非公开内容")],
        [{"id": 3, "text": "非公开内容", "role": "other"}],
    ],
)
def test_reject_conflicting_or_stale_edits_without_echoing_input(edits):
    response = post(*edits)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert "非公开内容" not in response.text
    assert response.headers["cache-control"] == "no-store"


def test_original_turn_limits_and_origin_policy(monkeypatch):
    assert post(turns=[dict(TURNS[0], end=0)]).status_code == 422
    assert post(turns=TURNS[::-1]).status_code == 422
    assert post(turns=[dict(TURNS[0], text=" ")]).status_code == 422
    monkeypatch.delenv("SPEECH_DENSITY_ORIGIN", raising=False)
    assert post(headers={"Origin": "https://example.invalid"}).status_code == 403
    assert post(headers={"Content-Length": "2000001"}).status_code == 413


def test_review_requires_role_model(monkeypatch):
    monkeypatch.setattr(encoder, "ready", lambda: False)
    assert post(edit(0)).status_code == 409
    assert CLIENT.post("/api/report", json=TURNS).json()["semantic_version"] is None
    monkeypatch.setattr(encoder, "ready", lambda: True)
    monkeypatch.setenv("SPEECH_DENSITY_SEMANTIC_MODEL", str(semantic.DEFAULT))
    assert post().status_code == 409
