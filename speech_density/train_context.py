"""Fit the v0.4 release recipe or add locally reviewed full conversations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .meaning import clean
from .train_semantic import read_groups
from .train_value import fit, load_corpus, load_seed, load_supplement, save_weights
from .value import ROLES, VERSION


def attach_decisions(rows, path):
    """Join by ID *and* original text. Do not silently reuse votes after an edit."""
    expected = {r["group"]: r for r in rows if "q4" in r}
    for line in path.read_text(encoding="utf8").splitlines():
        entry = json.loads(line)
        key = entry.get("group") if isinstance(entry, dict) else None
        row = expected.pop(key, None)
        if row is None or any(row[k] != entry.get(k) for k in ("text", "intent", "q4")):
            raise ValueError("复核数据与原句、分组或教师结果不符")
        decision = entry.get("decision")
        if (
            not isinstance(decision, list)
            or len(decision) != 3
            or any(v is not None and v not in ROLES for v in decision[:2])
        ):
            raise ValueError("无效的复核标签")
        a, b, repeat = decision
        if repeat is not None and (
            type(repeat) is not bool
            or a in (None, "other")
            or b in (None, "other")
            or (repeat and a != b)
        ):
            raise ValueError("无效的复核引用")
        row["decision"] = decision
    if expected:
        raise ValueError("缺少有争议句对的复核结果")


def labels(row):
    """Use the majority only on audited examples. Ignore abstentions task by task."""
    audited = "decision" in row
    a, b, repeat = row.get("decision", row["intent"])
    # Give multi-turn utterances substantially more influence than templated ones.
    targets = np.zeros((2, len(ROLES)))
    w = 0.3 if audited else 0.05
    scales = [0.0, 0.0, 0.0]
    for i, role in enumerate((a, b)):
        if role is not None:
            targets[i, ROLES.index(role)] = 1.0
            scales[i] = w
    if repeat is not None and "other" not in (a, b):
        scales[2] = 0.20 if audited else 0.04
    return targets, float(bool(repeat)), scales


def _key(t):
    return re.sub(r"[\W_]", "", clean(t))


def training_data(root, reviewed=(), holdout=(), *, use_audit=True):
    ex = root / "examples"
    rows = load_corpus(root / "corpus/mandarin.jsonl")
    if use_audit:
        attach_decisions(rows, root / "corpus/adjudicated.jsonl")
    seed = load_seed(
        [ex / "semantic.seed.jsonl", ex / "semantic.reviewed.jsonl"], ex / "value.roles.tsv"
    )
    signatures = {tuple(_key(t) for t, _, _ in group) for group in seed.values()}
    ids = {r["group"] for r in rows}
    for path in (ex / "value.supplement.jsonl", ex / "context.seed.jsonl", *reviewed):
        extra = load_supplement(path)
        if not extra:
            raise ValueError(f"{path.name} 没有标注会话")
        for name, group in extra.items():
            signature = tuple(_key(t) for t, _, _ in group)
            if name in seed or name in ids or signature in signatures:
                raise ValueError(f"{path.name} 中的会话编号或完整转写重复")
            signatures.add(signature)
            seed[name] = group
    if holdout:
        valid = read_groups(holdout)
        if not valid or valid.keys() & (seed.keys() | ids):
            raise ValueError("独立评测数据为空或会话编号重叠")
        signatures.update(tuple(_key(t) for t in row["text"]) for row in rows)
        training_texts = {key for group in signatures for key in group if len(key) >= 8}
        for group in valid.values():
            signature = tuple(_key(t) for t, _, _ in group)
            if signature in signatures or training_texts.intersection(signature):
                raise ValueError("评测与训练出现相同会话或较长原句，请独立拆分")
    return rows, seed


def train(rows, seed):
    return fit(rows, seed, labeler=labels, positive_weight=1.55, overlap_penalty=4.0)


def run(argv, trainer, description, *, extra=(), version=VERSION):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="包含 corpus 和 examples 的仓库路径"
    )
    parser.add_argument(
        "--reviewed",
        type=Path,
        action="append",
        default=[],
        help="新增复核后的标注 JSONL，可重复指定",
    )
    parser.add_argument(
        "--holdout",
        type=Path,
        action="append",
        default=[],
        help="只检查训练与独立评测是否有重叠，不拟合该文件",
    )
    parser.add_argument(
        "--no-audit", action="store_true", help="对照实验，保留原始生成意图，不使用争议复审"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("输出已存在，请使用新路径")
        rows, seed = training_data(
            args.root,
            [*(args.root / name for name in extra), *args.reviewed],
            args.holdout,
            use_audit=not args.no_audit,
        )
        save_weights(args.output, *trainer(rows, seed), version=version)
        print(
            f"{len(rows)} 对短句，{len(seed)} 组多轮对话，共 {2 * len(rows) + sum(map(len, seed.values()))} 句。"
        )
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


def main(argv=None):
    run(argv, train, __doc__)


if __name__ == "__main__":
    main()
