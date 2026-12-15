"""Fit the five-way v0.3 information classifier and local paraphrase detector."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from . import encoder, value
from .meaning import WINDOW, clean
from .train_semantic import read_groups
from .value import KINDS, ROLES, VERSION


def load_corpus(path):
    rows = []
    names = set()
    texts = set()
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("group"), str)
            or not r["group"]
            or r["group"] in names
            or not isinstance(r.get("text"), list)
            or len(r["text"]) != 2
        ):
            raise ValueError("句对的编号或文本无效")
        names.add(r["group"])
        for t in r["text"]:
            if not isinstance(t, str) or len(t) > 256:
                raise ValueError("句子格式或长度无效")
            key = re.sub(r"[\W_]", "", clean(t))
            if not key or key in texts:
                raise ValueError("语料含空句或重复原文")
            texts.add(key)
        for name in ("intent", "q25", "q3", "q4"):
            if name == "q4" and name not in r:
                continue
            v = r.get(name)
            if (
                not isinstance(v, list)
                or len(v) != 3
                or any(x not in ROLES for x in v[:2])
                or type(v[2]) is not bool
            ):
                raise ValueError(f"{r['group']} 的 {name} 标签无效")
        a, b, same = r["intent"]
        if same and (a != b or a == "other"):
            raise ValueError("生成意图中的引用无效")
        rows.append(r)
    if not rows:
        raise ValueError("语料为空")
    return rows


def load_seed(paths, role_path):
    """Supplement the short synthetic pairs with diverse multi-turn conversations."""
    groups = read_groups(paths)
    extra = {}
    for line in role_path.read_text(encoding="utf8").splitlines():
        key, *roles = line.split("\t")
        if key in extra or key not in groups or len(roles) != len(groups[key]):
            raise ValueError("角色表与训练会话不一致")
        for i, ((_, kind, ref), role) in enumerate(zip(groups[key], roles)):
            if KINDS.get(role) != kind or (ref is not None and role != roles[ref]):
                raise ValueError(f"{key} 第 {i} 句的角色不一致")
        extra[key] = roles
    if groups.keys() != extra.keys():
        raise ValueError("角色表缺少训练会话")
    return {
        key: [(t, role, ref) for (t, kind, ref), role in zip(group, extra[key])]
        for key, group in groups.items()
    }


def _ridge(x, y, scale):
    x = np.asarray(x)
    weighted = x.T * np.asarray(scale)
    reg = np.diag([0.5] * (x.shape[1] - 1) + [1e-5])
    return np.linalg.solve(weighted @ x + reg, weighted @ np.asarray(y))


def _logistic(x, y, scale, *, overlap_penalty=1.0):
    x = np.asarray(x)
    y = np.asarray(y)
    if not (np.any(y > 0.5) and np.any(y < 0.5)):
        raise ValueError("训练需要正反例")
    scale = np.asarray(scale)
    reg = np.diag([1.0] * (x.shape[1] - 1) + [1e-5])
    # Unusually high word overlap is common in the synthetic hard negatives.
    reg[1, 1] = reg[2, 2] = overlap_penalty
    w = np.zeros(x.shape[1])
    for _ in range(32):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ (scale * (p - y)) + reg @ w
        hessian = (x.T * (scale * p * (1 - p))) @ x + reg
        step = np.linalg.solve(hessian, grad)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return w


def load_supplement(path):
    groups = read_groups([path])
    result = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        name = data["group"]
        rows = []
        for item, (text, kind, ref) in zip(data["items"], groups[name]):
            role = item.get("role")
            if KINDS.get(role) != kind or (ref is not None and rows[ref][1] != role):
                raise ValueError(f"{name} 中的角色不一致")
            rows.append((text, role, ref))
        result[name] = rows
    return result


def _held_roles(x, y, weights, folds):
    """Avoid feeding a pair the classifier's in-sample predictions or true roles."""
    x, y, weights, folds = map(np.asarray, (x, y, weights, folds))
    result = np.empty(len(x), dtype=int)
    for fold in np.unique(folds):
        held = folds == fold
        w = _ridge(x[~held], y[~held], weights[~held])
        result[held] = np.argmax(x[held] @ w, axis=1)
    return [ROLES[i] for i in result]


# The two small teachers have substantially different label biases on this
# corpus. Prefer the stronger signal, leaving half the teacher mass to the
# larger adjudicator when present. These are training choices, not probabilities.
_TEACHER_MASS = {"q25": 2, "q3": 5, "q4": 7}


def targets(row, *, intent_only=False):
    """Return two five-way soft targets and the fractional paraphrase label."""
    sources = [name for name in _TEACHER_MASS if name in row]
    total = sum(_TEACHER_MASS[name] for name in sources)
    mix = {"intent": 1.0}
    if not intent_only:
        mix = {"intent": 0.65, **{k: 0.35 * _TEACHER_MASS[k] / total for k in sources}}
    labels = np.zeros((2, len(ROLES)))
    repeat = 0.0
    for name, mass in mix.items():
        left, right, same = row[name]
        labels[0, ROLES.index(left)] += mass
        labels[1, ROLES.index(right)] += mass
        repeat += mass * same
    return labels, repeat


def fit(
    rows,
    seed,
    *,
    design=value,
    intent_only=False,
    labeler=None,
    positive_weight=1.0,
    overlap_penalty=1.0,
):
    classes = dict(zip(ROLES, np.eye(len(ROLES))))
    units, role_y, role_w, folds = [], [], [], []
    candidates = []
    for n, row in enumerate(rows):
        start = len(units)
        if labeler is None:
            soft, repeat = targets(row, intent_only=intent_only)
            factors = (0.075, 0.075, 0.05 if "other" not in row["intent"][:2] else 0.0)
        else:
            soft, repeat, factors = labeler(row)
        for i, unit in enumerate(design.encode_claims([clean(t) for t in row["text"]])):
            units.append(unit)
            folds.append(n % 5)
            role_y.append(soft[i])
            role_w.append(factors[i])
        if factors[2]:
            candidates.append((start, start + 1, repeat, factors[2]))

    for n, group in enumerate(seed.values()):
        start = len(units)
        units.extend(design.encode_claims([t for t, _, _ in group]))
        for _, role, _ in group:
            role_y.append(classes[role])
            role_w.append(1.0)
            folds.append(n % 5)
        # A reviewed stream may contain thousands of segments. Mirror
        # the runtime retrieval window instead of allocating quadratic pairs.
        for j, (_, earlier, root) in enumerate(group):
            if earlier == "other":
                continue
            for i in range(j + 1, min(len(group), j + 1 + WINDOW)):
                _, role, ref = group[i]
                if role == "other":
                    continue
                same = ref is not None and ref == (j if root is None else root)
                candidates.append(
                    (start + j, start + i, float(same), positive_weight if same else 1.0)
                )

    role_x = np.asarray([design.role_features(u) for u in units])
    held = _held_roles(role_x, role_y, role_w, folds)
    pair_x, pair_y, pair_w = [], [], []
    for i, j, target, weight in candidates:
        a, b = units[i], units[j]
        sim = float(a.vector @ b.vector)
        if sim >= 0.55 and not design.conflict(a, b):
            # Inference compares the incoming clause to a past candidate.
            # Direction matters when an abbreviated recap follows a long turn.
            pair_x.append(design.pair_features(b, a, held[j], held[i], sim))
            pair_y.append(target)
            pair_w.append(weight)
    return _ridge(role_x, role_y, role_w), _logistic(
        pair_x, pair_y, pair_w, overlap_penalty=overlap_penalty
    )


def save_weights(path, roles, pairs, conversation=None, *, version=VERSION):
    obj = {
        "version": version,
        "encoder": encoder.MODEL_ID,
        "roles": ROLES,
        "role_weights": roles.round(9).tolist(),
        "pair_weights": pairs.round(9).tolist(),
    }
    if conversation is not None:
        obj["conversation_weights"] = conversation.round(9).tolist()
    with open(
        path, "x", encoding="utf8", opener=lambda p, flags: os.open(p, flags, 0o600)
    ) as stream:
        json.dump(obj, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path("corpus/mandarin.jsonl"))
    p.add_argument("--roles", type=Path, default=Path("examples/value.roles.tsv"))
    p.add_argument(
        "--seed",
        nargs="+",
        type=Path,
        default=[Path("examples/semantic.seed.jsonl"), Path("examples/semantic.reviewed.jsonl")],
    )
    p.add_argument("--supplement", type=Path, default=Path("examples/value.supplement.jsonl"))
    p.add_argument(
        "--intent-only",
        action="store_true",
        help="对照实验，去掉新句对的教师票，保留预设语义和多轮种子",
    )
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("输出已存在，请使用新路径")
        rows = load_corpus(args.corpus)
        seed = load_seed(args.seed, args.roles)
        extra = load_supplement(args.supplement)
        if extra.keys() & seed.keys():
            raise ValueError("训练会话编号重复")
        seed.update(extra)
        if any(row["group"] in seed for row in rows):
            raise ValueError("训练会话编号重复")
        roles, pairs = fit(rows, seed, intent_only=args.intent_only)
        save_weights(args.output, roles, pairs)
        print(
            f"{len(rows)} 对交叉标注语料，另有 {len(seed)} 组共 {sum(map(len, seed.values()))} 句多轮对话"
        )
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
