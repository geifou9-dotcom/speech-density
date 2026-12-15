"""Shared report schema for files, corrected transcripts and live audio."""

from collections import defaultdict

from . import grounds, meeting, support, value
from .review import Correction
from .scoring import VERSION, score
from .semantic import SemanticSession, summarize


def _summary(turns, model, rows=None, version=None):
    seconds = sum(t["end"] - t["start"] for t in turns)
    text = " ".join(t["text"] for t in turns)
    result = {"seconds": round(seconds, 3), **score(text, seconds, model)}
    if rows is not None:
        items = (item for row in rows for item in row)
        result["semantic"] = summarize(
            items, seconds, result["score"] is not None, weighted=version == value.VERSION
        )
    return result


def build_report(
    turns: list[dict],
    model=None,
    *,
    session: SemanticSession | None = None,
    corrections: list[Correction] | None = None,
) -> dict:
    """Keep v0.1 expression scores and add independent semantic-density results.

    A session is only reused on one append-only audio stream. Rebuild from scratch on edits.
    """
    session = session or SemanticSession()
    all_rows = session.report_rows(turns, corrections)
    if all_rows is not None and session.version == value.VERSION:
        detector = grounds if isinstance(session.weights, meeting.Weights) else support
        all_rows = detector.enrich(all_rows, turns)
    groups = defaultdict(list)
    segments = []
    for index, turn in enumerate(turns):
        groups[turn["speaker"]].append(index)
        rows = [all_rows[index]] if all_rows is not None else None
        segment = {**turn, **_summary([turn], model, rows, session.version)}
        if rows is not None:
            segment["semantic"]["items"] = rows[0]
        segments.append(segment)
    speakers = []
    for key, indices in sorted(groups.items()):
        rows = [all_rows[i] for i in indices] if all_rows is not None else None
        summary = _summary([turns[i] for i in indices], model, rows, session.version)
        speakers.append({"speaker": key, **summary})
    return {
        "method": "custom" if model else "baseline",
        "version": VERSION,
        "semantic_version": session.version,
        "overall": _summary(turns, model, all_rows, session.version),
        "speakers": speakers,
        "segments": segments,
    }
