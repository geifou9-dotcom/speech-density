"""Session-scoped inference for semantic units, independent of the speech recognizer."""

from __future__ import annotations

import json
import os
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import candidates, encoder, meeting, reasoning, value
from .clauses import split_units
from .meaning import KINDS, WINDOW, Unit, clean, duplicate_of, features
from .review import Correction, ReviewUnavailable, apply_corrections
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


def summarize(items, seconds, eligible, *, weighted=False):
    facts = opinions = repeats = other = 0
    counts = dict.fromkeys(value.ROLES, 0)
    grounds = dict.fromkeys(("evidence", "reason", "none"), 0)
    for item in items:
        if "role" in item:
            weighted = True
        if item["duplicate_of"] is not None:
            repeats += 1
            continue
        if "role" in item:
            counts[item["role"]] += 1
            if item["role"] in ("insight", "proposal"):
                grounds[item.get("support", {}).get("type", "none")] += 1
        if item["kind"] == "fact":
            facts += 1
        elif item["kind"] == "opinion":
            opinions += 1
        else:
            other += 1
    new = facts + opinions
    rate = 60 * new / seconds if seconds > 0 else 0.0
    n = new + repeats + other
    score_rate = rate
    extra = {}
    if weighted:
        points = sum(value.VALUES[role] * count for role, count in counts.items())
        score_rate = 60 * points / seconds if seconds > 0 else 0.0
        extra = {
            "value_points_per_minute": round(score_rate, 1),
            "role_counts": counts,
            "support_counts": grounds,
        }
    score = round(65 * min(1, score_rate / 15) + 35 * new / n) if eligible and n else None
    return {
        "facts": facts,
        "opinions": opinions,
        "repeats": repeats,
        "other": other,
        "points_per_minute": round(rate, 1),
        "score": score,
        "grade": _grade(score) if score is not None else "—",
        **extra,
    }


class SemanticSession:
    """Cache only this connection's past predictions and a bounded vector window."""

    def __init__(self):
        old = os.getenv("SPEECH_DENSITY_SEMANTIC_MODEL")
        current = os.getenv("SPEECH_DENSITY_VALUE_MODEL")
        self.version = None
        self.weights = None
        if encoder.ready():
            if old and not current:
                self.version = VERSION
                self.weights = load_weights(Path(old))
            else:
                self.version = value.VERSION
                self.weights = meeting.load_weights(Path(current or meeting.DEFAULT))
        if os.getenv("SPEECH_DENSITY_NLI") == "1":
            if not isinstance(self.weights, meeting.Weights):
                raise ValueError("本地蕴含复核需要先安装中文编码器并使用 v0.6 权重")
            self.weights = meeting.with_entailment(self.weights)
        self.history = deque(maxlen=WINDOW)
        self.candidate_history = deque(maxlen=WINDOW)
        self.rows = []
        self.next_id = 0

    def report_rows(self, turns: list[dict], corrections: list[Correction] | None = None):
        """Append new predictions and optionally review an isolated copy for this report."""
        if corrections is not None and (self.version is None or self.version < 2):
            raise ReviewUnavailable("人工纠正需要启用第 2 版或更新的语义模型")
        if self.weights is None:
            return None
        self.append(turns[len(self.rows) :])
        return apply_corrections(self.rows, corrections) if corrections else self.rows

    def append(self, turns: list[dict]):
        if self.weights is None:
            return
        for turn in turns:
            original = split_units(turn["text"])
            texts = list(map(clean, original))
            if self.version == value.VERSION:
                if isinstance(self.weights, meeting.Weights):
                    model = meeting
                else:
                    model = reasoning if isinstance(self.weights, reasoning.Weights) else value
                units = model.encode_claims(texts)
                outputs = model.predict(
                    units, self.weights, self.history, self.next_id, speaker=turn.get("speaker")
                )
                if model is meeting:
                    candidates.suggest(self.candidate_history, units, outputs)
            else:
                units = [Unit(t, v) for t, v in zip(texts, encoder.encode(texts))]
                outputs = predict(units, self.weights, self.history, self.next_id)
            self.next_id += len(outputs)
            self.rows.append([dict(pred, text=t) for pred, t in zip(outputs, original)])
