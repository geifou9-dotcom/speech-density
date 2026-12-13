"""Transparent lexical information-density proxy for Chinese and English."""

from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from pathlib import Path

VERSION = 1
FEATURES = (
    "content_rate",
    "content_share",
    "fresh_share",
    "filler_ratio",
    "repeat_ratio",
)
BASELINE = (65.0, 25.0, 10.0, 0.0, 0.0)
_WINDOW = 128
_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]"
_TOKEN = re.compile(rf"{_HAN}|[a-z]+(?:['’][a-z]+)*|\d+(?:\.\d+)?")
# Ambiguous expressions such as 那个 are only counted alone or when doubled.
_FILLER = re.compile(
    r"[嗯呃唔诶啊]|就是说|怎么说呢|那个啥|你知道吧"
    r"|(?P<word>这个|那个|然后|就是)(?P=word)+"
    r"|(?<!\w)(?:这个|那个|然后|就是)(?!\w)"
    r"|(?<![a-z'’])(?:um+|uh+|uhm+|erm+|hmm+)(?![a-z'’])"
)
_FUNCTION = frozenset("的地得了着是和与或而也都就把被呢吧吗呀我你他她它们").union(
    ("the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "for"),
    ("is", "are", "was", "were", "be", "been"),
    ("i", "we", "you", "he", "she", "it", "they"),
)


def _patterns(tokens: list[str]) -> tuple[set[int], float]:
    """Find repeated spans and count fresh bigrams within a bounded context."""
    pairs, triples = {}, {}
    repeats = set()
    fresh = 0
    for i in range(1, len(tokens)):
        pair = tokens[i - 1], tokens[i]
        if pair not in pairs or i - pairs[pair] > _WINDOW:
            fresh += 1
        pairs[pair] = i
        if i >= 2:
            triple = (tokens[i - 2], *pair)
            prev = triples.get(triple)
            if prev is not None and i - prev <= _WINDOW:
                # Keep the first occurrence, including when the two overlap.
                repeats.update(range(max(prev + 1, i - 2), i + 1))
            triples[triple] = i
    return repeats, fresh / max(len(tokens) - 1, 1)


def _measure(text: str, seconds: float) -> tuple[dict, tuple[float, ...]]:
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    if not _finite(seconds) or seconds < 0:
        raise ValueError("seconds 必须是非负有限数")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    units = len(_TOKEN.findall(normalized))
    clean = _TOKEN.findall(_FILLER.sub(" ", normalized))
    repeats, novelty = _patterns(clean)
    filler = (units - len(clean)) / max(units, 1)
    repeat = len(repeats) / max(units, 1)
    kept = len(clean) - len(repeats)
    content = sum(i not in repeats and word not in _FUNCTION for i, word in enumerate(clean))

    # Saturate the pace contribution to avoid rewarding ever faster delivery.
    han = len(re.findall(_HAN, normalized))
    pace = min(1.0, (han / 5 + (units - han) / 3) / seconds) if seconds else 0.0
    share = min(kept, content / 0.8) / max(units, 1)
    features = (pace * share, share, novelty * kept / max(units, 1), filler, repeat)
    rate = 60 * units / seconds if seconds else 0.0
    if not math.isfinite(rate):
        raise ValueError("seconds 过小，无法计算语速")
    metrics = {
        "units": units,
        "rate": round(rate, 1),
        "filler_ratio": round(filler, 4),
        "repeat_ratio": round(repeat, 4),
        "novelty": round(novelty, 4),
        "low_sample": seconds < 8 or units < 20,
    }
    return metrics, features


def _finite(value) -> bool:
    # Reject booleans, nonfinite floats and JSON integers too large for float conversion.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def load_model(path: str | Path) -> dict:
    """Load versioned model coefficients, never executable training objects."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(model, dict)
        or type(model.get("version")) is not int
        or model.get("version") != VERSION
        or model.get("features") != list(FEATURES)
        or not isinstance(model.get("weights"), list)
        or len(model["weights"]) != len(FEATURES)
        or not _finite(model.get("intercept"))
        or not all(_finite(w) for w in model["weights"])
    ):
        raise ValueError("评分模型版本、特征或系数无效")
    return model


def _predict(features: tuple[float, ...], model: dict | None = None) -> int:
    weights = model["weights"] if model is not None else BASELINE
    intercept = model["intercept"] if model is not None else 0.0
    value = intercept + sum(w * x for w, x in zip(weights, features))
    return round(min(100, max(0, value)))


def _grade(value: int) -> str:
    for cutoff, grade in ((90, "S"), (75, "A"), (60, "B"), (40, "C")):
        if value >= cutoff:
            return grade
    return "D"


def score(text: str, seconds: float, model: dict | None = None) -> dict:
    """Score one speaker's transcript over the sum of their speech intervals."""
    metrics, features = _measure(text, seconds)
    if metrics["units"] < 4 or seconds < 1:
        return dict(metrics, score=None, grade="—")
    value = _predict(features, model)
    return dict(metrics, score=value, grade=_grade(value))
