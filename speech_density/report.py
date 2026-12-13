"""Shared report schema for files, corrected transcripts and live audio."""

from collections import defaultdict

from .scoring import VERSION, score
from .semantic import SemanticSession, summarize


def _summary(turns, model, rows=None):
    seconds = sum(t["end"] - t["start"] for t in turns)
    text = " ".join(t["text"] for t in turns)
    result = {"seconds": round(seconds, 3), **score(text, seconds, model)}
    if rows is not None:
        items = (item for row in rows for item in row)
        result["semantic"] = summarize(items, seconds, result["score"] is not None)
    return result


def build_report(turns: list[dict], model=None, *, session: SemanticSession | None = None) -> dict:
    """Keep v0.1 expression scores and add independent semantic-density results.

    A session is only reused on one append-only audio stream. Rebuild from scratch on edits.
    """
    session = session or SemanticSession()
    session.append(turns[len(session.rows) :])
    enabled = session.weights is not None
    groups = defaultdict(list)
    segments = []
    for index, turn in enumerate(turns):
        groups[turn["speaker"]].append(index)
        row = session.rows[index] if enabled else None
        segment = {**turn, **_summary([turn], model, [row] if enabled else None)}
        if enabled:
            segment["semantic"]["items"] = row
        segments.append(segment)
    speakers = []
    for key, indices in sorted(groups.items()):
        rows = [session.rows[i] for i in indices] if enabled else None
        summary = _summary([turns[i] for i in indices], model, rows)
        speakers.append({"speaker": key, **summary})
    return {
        "method": "custom" if model else "baseline",
        "version": VERSION,
        "semantic_version": 1 if enabled else None,
        "overall": _summary(turns, model, session.rows if enabled else None),
        "speakers": speakers,
        "segments": segments,
    }
