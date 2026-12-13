"""Compare the three published models on the same ordered, pre-segmented held-out conversations."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import encoder, semantic, value
from .meaning import KINDS, WINDOW, Unit
from .train_semantic import read_groups
from .train_value import load_supplement


def _classification(matrix, labels):
    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return {
        "order": labels,
        "confusion": matrix.tolist(),
        "f1": f1.round(4).tolist(),
        "macro_f1": round(float(f1.mean()), 4),
    }


def evaluate(path, weights, *, legacy=False):
    groups = read_groups([path])
    if not groups:
        raise ValueError("评测集不能为空")
    has_roles = any(
        "role" in item
        for line in path.read_text(encoding="utf8").splitlines()
        if line.strip()
        for item in json.loads(line)["items"]
    )
    annotations = load_supplement(path) if has_roles else None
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
            results = value.predict(value.encode_claims(texts), weights, deque(maxlen=WINDOW))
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
        "links": {
            "predicted": predicted,
            "correct": correct,
            "gold": gold,
            "precision": round(correct / max(1, predicted), 4),
            "recall": round(correct / max(1, gold), 4),
            "f1": round(2 * correct / max(1, predicted + gold), 4),
        },
    }
    if has_roles:
        output["weight_mae"] = round(float(np.mean(errors)), 4)
        if not legacy:
            output["roles"] = _classification(role_counts, value.ROLES)
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--model", type=Path, default=value.DEFAULT)
    args = p.parse_args(argv)
    try:
        previous = semantic.load_weights(semantic.DEFAULT)
        v03 = value.load_weights(value.PREVIOUS)
        current = value.load_weights(args.model)
        print(
            json.dumps(
                {
                    str(path): {
                        "v0.2": evaluate(path, previous, legacy=True),
                        "v0.3": evaluate(path, v03),
                        "v0.4" if args.model == value.DEFAULT else "custom": evaluate(
                            path, current
                        ),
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
