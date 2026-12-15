"""Compare published models on the same ordered, pre-segmented held-out conversations."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import encoder, grounds, meeting, reasoning, semantic, support, value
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


def _validate_speakers(groups):
    if not any("speaker" in item for items in groups.values() for item in items):
        return
    for name, items in groups.items():
        for i, item in enumerate(items):
            speaker = item.get("speaker")
            if type(speaker) is not int or speaker <= 0:
                raise ValueError(f"{name} 第 {i} 项缺少有效的正整数 speaker")


def _spans(items):
    """Yield contiguous turns with group-global, half-open item offsets."""
    start = 0
    for stop in range(1, len(items) + 1):
        speaker = items[start].get("speaker", 1)
        if stop == len(items) or items[stop].get("speaker", 1) != speaker:
            yield start, stop, speaker
            start = stop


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
                    and abs(ref - i) <= 2
                    and items[ref]["duplicate_of"] is None
                    and items[ref]["kind"] != "other"
                    and all(
                        row.get("speaker") == item.get("speaker")
                        for row in items[min(i, ref) : max(i, ref) + 1]
                    )
                )
            if not valid:
                raise ValueError(f"{name} 第 {i} 项的依据来源无效")


def _detect_support(items, roles, detector=support):
    # Keep discourse markers, but never pass annotated support to the detector.
    clauses = [
        {"id": i, "text": item["text"], "role": r["role"], "duplicate_of": r["duplicate_of"]}
        for i, (item, r) in enumerate(zip(items, roles, strict=True))
    ]
    rows, turns = [], []
    for start, stop, speaker in _spans(items):
        rows.append(clauses[start:stop])
        # There are no timestamps in these datasets. Assume no time gaps.
        turns.append({"speaker": speaker, "start": start, "end": stop})
    return [item for row in detector.enrich(rows, turns) for item in row]


def _support_links(name, items):
    """A correct link needs the right opinion, type and source in the same group."""
    return {
        (name, i, label["type"], label["source_id"])
        for i, item in enumerate(items)
        if (label := item.get("support")) and label["type"] != "none"
    }


def _link_metrics(gold, conditional, end_to_end, *, inline=None):
    # Filter predictions independently of gold. A wrong source can be both
    # a false positive for inline evidence and a miss for contextual evidence.
    def select(links):
        if inline is None:
            return links
        return {link for link in links if (link[1] == link[3]) == inline}

    expected = select(gold)

    def score(links):
        predicted = select(links)
        return _links(len(predicted), len(predicted & expected), len(expected))

    return {
        "conditional_links": score(conditional),
        "end_to_end_links": score(end_to_end),
    }


def _support_metrics(groups, predictions, detector=support):
    counts = np.zeros((3, 3), int)
    gold, conditional, end_to_end = set(), set(), set()
    for name, items in groups.items():
        isolated = _detect_support(items, items, detector)
        for item, result in zip(items, isolated, strict=True):
            if "support" in item:
                expected = _SUPPORT_TYPES.index(item["support"]["type"])
                found = _SUPPORT_TYPES.index(result["support"]["type"])
                counts[expected, found] += 1
        gold.update(_support_links(name, items))
        conditional.update(_support_links(name, isolated))
        end_to_end.update(_support_links(name, _detect_support(items, predictions[name], detector)))
    return {
        "opinions": int(counts.sum()),
        "conditional_types": _classification(counts, _SUPPORT_TYPES),
        **_link_metrics(gold, conditional, end_to_end),
        "by_source": {
            "inline": _link_metrics(gold, conditional, end_to_end, inline=True),
            "context": _link_metrics(gold, conditional, end_to_end, inline=False),
        },
    }


def _predict(model, weights, texts, items):
    units = model.encode_claims(texts)
    history = deque(maxlen=WINDOW)
    if "speaker" not in items[0]:
        return model.predict(units, weights, history)
    results = []
    for start, stop, speaker in _spans(items):
        results.extend(
            model.predict(units[start:stop], weights, history, start=start, speaker=speaker)
        )
    return results


def evaluate(path, weights, *, legacy=False):
    groups = read_groups([path])
    if not groups:
        raise ValueError("评测集不能为空")
    raw = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            entry = json.loads(line)
            raw[entry["group"]] = entry["items"]
    _validate_speakers(raw)
    has_roles = any("role" in item for items in raw.values() for item in items)
    has_support = any("support" in item for items in raw.values() for item in items)
    annotations = load_supplement(path) if has_roles else None
    if has_support:
        _validate_support(raw)
    if isinstance(weights, meeting.Weights):
        model, detector = meeting, grounds
    elif isinstance(weights, reasoning.Weights):
        model, detector = reasoning, support
    else:
        model, detector = value, None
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
            results = _predict(model, weights, texts, raw[name])
            if has_support and detector is not None:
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
        output["support"] = _support_metrics(raw, predictions, detector)
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--model", type=Path, default=meeting.DEFAULT)
    p.add_argument(
        "--entailment", action="store_true", help="额外评测 v0.6 开启本地 NLI 复核后的结果"
    )
    args = p.parse_args(argv)
    try:
        previous = semantic.load_weights(semantic.DEFAULT)
        current = meeting.load_weights(args.model)
        name = "v0.6" if args.model == meeting.DEFAULT else "custom"
        models = {
            "v0.3": value.load_weights(value.PREVIOUS),
            "v0.4": value.load_weights(value.DEFAULT),
            "v0.5": reasoning.load_weights(reasoning.DEFAULT),
            name: current,
        }
        if args.entailment:
            if not isinstance(current, meeting.Weights):
                raise ValueError("--entailment 仅支持 v0.6 格式的模型权重")
            models[f"{name}+nli"] = meeting.with_entailment(current)
        print(
            json.dumps(
                {
                    str(path): {
                        "v0.2": evaluate(path, previous, legacy=True),
                        **{label: evaluate(path, weights) for label, weights in models.items()},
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
