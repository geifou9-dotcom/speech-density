"""Session-scoped inference for semantic units, independent of the speech recognizer."""

from __future__ import annotations

import json
import os
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import encoder
from .clauses import split_units
from .meaning import KINDS, WINDOW, Unit, clean, duplicate_of, features
from .scoring import _grade

VERSION = 1
DEFAULT = Path(__file__).with_name("semantic-v1.json")


@lru_cache(maxsize=4)
def load_weights(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read data-only coefficients for the correct encoder and feature schema."""
    obj = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(obj, dict)
        or obj.get("version") != VERSION
        or obj.get("encoder") != encoder.MODEL_ID
        or obj.get("kinds") != list(KINDS)
    ):
        raise ValueError("语义模型版本、编码器或类别不匹配")
    kind = np.asarray(obj.get("kind_weights"), dtype=float)
    pair = np.asarray(obj.get("pair_weights"), dtype=float)
    dim = len(features("", np.zeros(encoder.DIMENSION))) + 1
    if (
        kind.shape != (dim, len(KINDS))
        or pair.shape != (8,)
        or not np.isfinite(kind).all()
        or not np.isfinite(pair).all()
    ):
        raise ValueError("语义模型参数无效")
    return kind, pair


def predict(units: list[Unit], weights, history, start=0) -> list[dict]:
    """Stream in time order, never inspecting future text, including during evaluation."""
    kind_weights, pair_weights = weights
    predictions = []
    for i, unit in enumerate(units, start):
        signal = np.r_[features(unit.text, unit.vector), 1.0]
        kind = KINDS[int(np.argmax(signal @ kind_weights))]
        match = None
        # Acknowledgements and filler carry no credit, including when repeated.
        if kind != "other":
            match = duplicate_of(
                unit, ((idx, u) for idx, u, k in history if k != "other"), pair_weights
            )
            if match is not None:
                kind = next(k for idx, u, k in history if idx == match)
        predictions.append({"id": i, "kind": kind, "duplicate_of": match})
        history.append((i if match is None else match, unit, kind))
    return predictions


def summarize(items, seconds, eligible):
    facts = opinions = repeats = other = 0
    for item in items:
        if item["duplicate_of"] is not None:
            repeats += 1
        elif item["kind"] == "fact":
            facts += 1
        elif item["kind"] == "opinion":
            opinions += 1
        else:
            other += 1
    new = facts + opinions
    rate = 60 * new / seconds if seconds > 0 else 0.0
    n = new + repeats + other
    score = round(65 * min(1, rate / 15) + 35 * new / n) if eligible and n else None
    return {
        "facts": facts,
        "opinions": opinions,
        "repeats": repeats,
        "other": other,
        "points_per_minute": round(rate, 1),
        "score": score,
        "grade": _grade(score) if score is not None else "—",
    }


class SemanticSession:
    """Cache only this connection's past predictions and a bounded vector window."""

    def __init__(self):
        path = Path(os.getenv("SPEECH_DENSITY_SEMANTIC_MODEL", DEFAULT))
        self.weights = load_weights(path) if encoder.ready() else None
        self.history = deque(maxlen=WINDOW)
        self.rows = []
        self.next_id = 0

    def append(self, turns: list[dict]):
        if self.weights is None:
            return
        for turn in turns:
            original = split_units(turn["text"])
            texts = list(map(clean, original))
            units = [Unit(t, v) for t, v in zip(texts, encoder.encode(texts))]
            outputs = predict(units, self.weights, self.history, self.next_id)
            self.next_id += len(outputs)
            self.rows.append([dict(pred, text=t) for pred, t in zip(outputs, original)])
