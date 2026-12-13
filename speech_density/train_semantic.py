"""Distill structured teacher labels into two small linear heads on frozen embeddings."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import deque
from pathlib import Path

import numpy as np

from . import encoder
from .meaning import KINDS, WINDOW, Unit, clean, features, pair_features
from .semantic import VERSION, predict


def read_groups(paths):
    sessions = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                name = obj.get("group") if isinstance(obj, dict) else None
                if not isinstance(name, str) or not name.strip() or name in sessions:
                    raise ValueError(f"{path.name} 第 {n} 行分组为空或重复")
                items = obj.get("items")
                if not isinstance(items, list) or not items:
                    raise ValueError(f"{name} 缺少分句")
                group = []
                for i, item in enumerate(items):
                    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                        raise TypeError(f"{name} 第 {i} 项缺少文本")
                    t, kind = item["text"].strip(), item.get("kind")
                    if not t or len(t) > 256 or kind not in KINDS or "duplicate_of" not in item:
                        raise ValueError(f"{name} 第 {i} 项的文本或标签无效")
                    ref = item["duplicate_of"]
                    if ref is not None:
                        if (
                            type(ref) is not int
                            or not 0 <= ref < i
                            or kind != group[ref][1]
                            or kind == "other"
                        ):
                            raise ValueError(f"{name} 第 {i} 项需引用此前的同类事实或观点")
                        if group[ref][2] is not None:
                            ref = group[ref][2]
                    group.append((clean(t), kind, ref))
                sessions[name] = group
    return sessions


def encode_groups(data):
    for group in data.values():
        vectors = encoder.encode([row[0] for row in group])
        yield [(Unit(t, v), k, r) for (t, k, r), v in zip(group, vectors)]


def _fit_pair(x, y):
    """L2-regularized logistic regression via Newton steps, with positive reweighting."""
    if len(set(y)) != 2:
        raise ValueError("训练组需同时包含重复关系和不同含义的分句对")
    x = np.column_stack([x, np.ones(len(y))])
    y = np.asarray(y, dtype=float)
    weights = np.zeros(x.shape[1])
    # Sampled pairs are overwhelmingly negative. Cap the correction for small corpora.
    scale = np.where(y, min(5.0, max(1.0, (1 - y.mean()) / y.mean() / 2)), 1.0)
    reg = np.diag([1.0] * (len(weights) - 1) + [1e-5])
    for _ in range(32):
        p = 1 / (1 + np.exp(-np.clip(x @ weights, -30, 30)))
        gradient = x.T @ (scale * (p - y)) + reg @ weights
        curvature = x.T @ ((scale * p * (1 - p))[:, None] * x) + reg
        step = np.linalg.solve(curvature, gradient)
        weights -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return weights


def fit(data):
    dim = len(features("", np.zeros(encoder.DIMENSION))) + 1
    gram, rhs = np.zeros((dim, dim)), np.zeros((dim, 3))
    seen = set()
    pairs, targets = [], []
    for group in encode_groups(data):
        x = np.array([np.r_[features(u.text, u.vector), 1.0] for u, k, r in group])
        y = np.eye(len(KINDS))[[KINDS.index(k) for u, k, r in group]]
        gram += x.T @ x
        rhs += x.T @ y
        for i, (unit, kind, ref) in enumerate(group):
            seen.add(kind)
            if kind == "other":
                continue
            # Keep positive pairs and the closest negative neighbors, including topic matches.
            neg = []
            for j in range(max(0, i - WINDOW), i):
                previous, k, root = group[j]
                if k == "other":
                    continue
                pair = pair_features(unit, previous)
                if ref is not None and ref == (j if root is None else root):
                    pairs.append(pair)
                    targets.append(1)
                else:
                    neg.append(pair)
            for pair in sorted(neg, key=lambda row: -row[0])[:5]:
                pairs.append(pair)
                targets.append(0)
    if seen != set(KINDS):
        raise ValueError("训练组必须包含 fact、opinion 和 other 三类")
    kind_weights = np.linalg.solve(gram + np.diag([0.35] * (dim - 1) + [1e-5]), rhs)
    return kind_weights, _fit_pair(pairs, targets)


def evaluate(data, weights):
    matrix = np.zeros((3, 3), dtype=int)
    ref_count = found = correct = exact_correct = exact_found = 0
    for group in encode_groups(data):
        outputs = predict([u for u, k, r in group], weights, deque(maxlen=WINDOW))
        exact = {}
        for i, ((unit, kind, ref), result) in enumerate(zip(group, outputs)):
            matrix[KINDS.index(kind), KINDS.index(result["kind"])] += 1
            ref_count += int(ref is not None)
            predicted = result["duplicate_of"]
            found += int(predicted is not None)
            correct += int(predicted is not None and predicted == ref)
            if unit.key in exact:
                exact_found += 1
                exact_correct += int(exact[unit.key] == ref)
            exact.setdefault(unit.key, i)

    def links(count, tp):
        return {
            "predicted": count,
            "correct": tp,
            "gold": ref_count,
            "precision": round(tp / max(1, count), 4),
            "recall": round(tp / max(1, ref_count), 4),
            "f1": round(2 * tp / max(1, count + ref_count), 4),
        }

    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
    return {
        "groups": len(data),
        "items": int(matrix.sum()),
        "order": KINDS,
        "confusion": matrix.tolist(),
        "kind_macro_f1": round(float(f1.mean()), 4),
        "links": links(found, correct),
        "exact_text_links": links(exact_found, exact_correct),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练与评估中文语义分类和复述识别模型")
    parser.add_argument("source", nargs="+", type=Path, help="一个或多个分句标注 JSONL")
    parser.add_argument("--eval", type=Path, help="独立评测集，永不参与训练")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", type=Path, required=True, help="新建 JSON 权重文件")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("输出已存在，请使用新路径")
        groups = read_groups(args.source)
        if args.eval:
            valid = read_groups([args.eval])
            if not groups or not valid or groups.keys() & valid.keys():
                raise ValueError("训练集和评测集必须非空，且组号不能重叠")
        else:
            if len(groups) < 2:
                raise ValueError("需至少两组会话，或显式传入独立评测集 --eval")
            held = random.Random(args.seed).sample(sorted(groups), max(1, round(len(groups) * 0.2)))
            valid = {name: groups.pop(name) for name in held}
        weights = fit(groups)
        stats = evaluate(valid, weights)
        result = {
            "version": VERSION,
            "encoder": encoder.MODEL_ID,
            "kinds": KINDS,
            "kind_weights": weights[0].tolist(),
            "pair_weights": weights[1].tolist(),
        }
        with open(
            args.output, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)
        ) as f:
            json.dump(result, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
        print(
            json.dumps(
                {
                    "training_groups": len(groups),
                    "training_items": sum(map(len, groups.values())),
                    "evaluation": stats,
                },
                indent=2,
            )
        )
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
