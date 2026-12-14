"""Compare published models on the same ordered, pre-segmented held-out conversations."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import encoder, reasoning, semantic, support, value
from .meaning import KINDS, WINDOW, Unit
from .train_semantic import read_groups
from .train_value import load_supplement

_SUPPORT_TYPES = ("evidence", "reason", "none")


def _classification(matrix, labels):
    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return {
        "order": labels,
        "confusion": matrix.tolist(),
        "f1": f1.round(4).tolist(),
        "macro_f1": round(float(f1.mean()), 4),
    }


def _links(predicted, correct, gold):
    return {
        "predicted": predicted,
        "correct": correct,
        "gold": gold,
        "precision": round(correct / max(1, predicted), 4),
        "recall": round(correct / max(1, gold), 4),
        "f1": round(2 * correct / max(1, predicted + gold), 4),
    }


def _validate_support(groups):
    """Every independent opinion in an annotated file needs an explicit label."""
    for name, items in groups.items():
        for i, item in enumerate(items):
            opinion = item.get("role") in ("insight", "proposal")
            if not opinion or item["duplicate_of"] is not None:
                if "support" in item:
                    raise ValueError(f"{name} 第 {i} 项只有独立观点或建议可以标注依据")
                continue
            label = item.get("support")
            if (
                not isinstance(label, dict)
                or label.get("type") not in _SUPPORT_TYPES
                or "source_id" not in label
            ):
                raise ValueError(f"{name} 第 {i} 项的依据标注缺失或无效")
            ref = label["source_id"]
            if label["type"] == "none":
                valid = ref is None
            else:
                valid = (
                    type(ref) is int
                    and 0 <= ref < len(items)
                    and abs(ref - i) <= 1
                    and items[ref]["duplicate_of"] is None
                    and items[ref]["kind"] != "other"
                )
            if not valid:
                raise ValueError(f"{name} 第 {i} 项的依据来源无效")


def _detect_support(items, roles):
    # A group represents a single speaker turn. Keep discourse markers in the
    # original wording, and never pass annotated support to the detector.
    row = [
        {"id": i, "text": items[i]["text"], "role": r["role"], "duplicate_of": r["duplicate_of"]}
        for i, r in enumerate(roles)
    ]
    return support.enrich([row], [{"speaker": 1}])[0]


def _support_links(name, items):
    """A correct link needs the right opinion, type and source in the same group."""
    return {
        (name, i, label["type"], label["source_id"])
        for i, item in enumerate(items)
        if (label := item.get("support")) and label["type"] != "none"
    }


def _support_metrics(groups, predictions):
    counts = np.zeros((3, 3), int)
    gold, conditional, end_to_end = set(), set(), set()
    for name, items in groups.items():
        isolated = _detect_support(items, items)
        for item, result in zip(items, isolated, strict=True):
            if "support" in item:
                expected = _SUPPORT_TYPES.index(item["support"]["type"])
                found = _SUPPORT_TYPES.index(result["support"]["type"])
                counts[expected, found] += 1
        gold.update(_support_links(name, items))
        conditional.update(_support_links(name, isolated))
        end_to_end.update(_support_links(name, _detect_support(items, predictions[name])))
    return {
        "opinions": int(counts.sum()),
        "conditional_types": _classification(counts, _SUPPORT_TYPES),
        "conditional_links": _links(len(conditional), len(conditional & gold), len(gold)),
        "end_to_end_links": _links(len(end_to_end), len(end_to_end & gold), len(gold)),
    }


def evaluate(path, weights, *, legacy=False):
    groups = read_groups([path])
    if not groups:
        raise ValueError("评测集不能为空")
    raw = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            entry = json.loads(line)
            raw[entry["group"]] = entry["items"]
    has_roles = any("role" in item for items in raw.values() for item in items)
    has_support = any("support" in item for items in raw.values() for item in items)
    annotations = load_supplement(path) if has_roles else None
    if has_support:
        _validate_support(raw)
    current = isinstance(weights, reasoning.Weights)
    predictions = {}
    kind_counts = np.zeros((3, 3), int)
    role_counts = np.zeros((5, 5), int)
    gold = predicted = correct = 0
    errors = []
    for name, group in groups.items():
        texts = [item[0] for item in group]
        if legacy:
            units = [Unit(t, v) for t, v in zip(texts, encoder.encode(texts))]
            results = semantic.predict(units, weights, deque(maxlen=WINDOW))
        else:
            model = reasoning if current else value
            results = model.predict(model.encode_claims(texts), weights, deque(maxlen=WINDOW))
            if has_support and current:
                predictions[name] = results
        for i, ((_, kind, ref), result) in enumerate(zip(group, results, strict=True)):
            kind_counts[KINDS.index(kind), KINDS.index(result["kind"])] += 1
            match = result["duplicate_of"]
            gold += int(ref is not None)
            predicted += int(match is not None)
            correct += int(ref is not None and match == ref)
            if has_roles:
                role = annotations[name][i][1]
                target = value.VALUES[role] if ref is None else 0.0
                if legacy:
                    estimate = float(match is None and result["kind"] != "other")
                else:
                    role_counts[value.ROLES.index(role), value.ROLES.index(result["role"])] += 1
                    estimate = result["value_weight"]
                errors.append(abs(target - estimate))
    output = {
        "groups": len(groups),
        "items": int(kind_counts.sum()),
        "kinds": _classification(kind_counts, KINDS),
        "links": _links(predicted, correct, gold),
    }
    if has_roles:
        output["weight_mae"] = round(float(np.mean(errors)), 4)
        if not legacy:
            output["roles"] = _classification(role_counts, value.ROLES)
    if predictions:
        output["support"] = _support_metrics(raw, predictions)
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--model", type=Path, default=reasoning.DEFAULT)
    args = p.parse_args(argv)
    try:
        previous = semantic.load_weights(semantic.DEFAULT)
        v03 = value.load_weights(value.PREVIOUS)
        v04 = value.load_weights(value.DEFAULT)
        current = reasoning.load_weights(args.model)
        name = "v0.5" if args.model == reasoning.DEFAULT else "custom"
        print(
            json.dumps(
                {
                    str(path): {
                        "v0.2": evaluate(path, previous, legacy=True),
                        "v0.3": evaluate(path, v03),
                        "v0.4": evaluate(path, v04),
                        name: evaluate(path, current),
                    }
                    for path in args.datasets
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
