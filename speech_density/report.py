"""Common report schema for files, corrected transcripts and live audio."""

from collections import defaultdict

from .scoring import VERSION, score


def _summary(turns, model):
    seconds = sum(t["end"] - t["start"] for t in turns)
    text = " ".join(t["text"] for t in turns)
    return {"seconds": round(seconds, 3), **score(text, seconds, model)}


def build_report(turns: list[dict], model=None) -> dict:
    """Score individual turns, each speaker's concatenated turns, and the conversation."""
    groups = defaultdict(list)
    segments = []
    for turn in turns:
        groups[turn["speaker"]].append(turn)
        segments.append({**turn, **_summary([turn], model)})
    return {
        "method": "custom" if model else "baseline",
        "version": VERSION,
        "overall": _summary(turns, model),
        "speakers": [
            {"speaker": key, **_summary(group, model)} for key, group in sorted(groups.items())
        ],
        "segments": segments,
    }
