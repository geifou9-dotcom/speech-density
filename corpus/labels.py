"""Combine independent token likelihoods with the semantics used during generation.

Each teacher sees text only. Standardization is per model and per answer position;
it needs no gold labels. Keep the separate votes, including disagreements.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .generate import ROLES, SEED, blind_input, generate


def classify(scores):
    """Correct verbalizer preferences before choosing an answer (no target labels)."""
    by_label = scores - scores.mean(axis=1, keepdims=True)
    sd = by_label.std(axis=0)
    if np.any(sd < 1e-6):
        raise ValueError("constant teacher scores")
    return np.argmax((by_label - by_label.mean(axis=0)) / sd, axis=1)


def read_votes(path, rows):
    lines = [line.split("\t") for line in path.read_text(encoding="utf8").splitlines()]
    if [r[0] for r in lines] != [r["group"] for r in rows]:
        raise ValueError(f"{path}: missing or misaligned teacher output")
    logits = np.asarray([r[1:] for r in lines], dtype=float)
    if logits.shape != (len(rows), 12) or not np.isfinite(logits).all():
        raise ValueError(f"{path}: invalid teacher logits")
    left = classify(logits[:, :5])
    right = classify(logits[:, 5:10])
    same = classify(logits[:, 10:])
    return {
        row["group"]: [ROLES[a], ROLES[b], bool(y == 0)]
        for row, a, b, y in zip(rows, left, right, same)
    }


def disputed(rows):
    # Sample disagreements deterministically, balancing both types of dispute
    # and both directions of the intended relation. Selection is NOT random QA.
    strata = {}
    for row in rows:
        a, b = row["q25"], row["q3"]
        if a == b:
            continue
        key = (a[2] != b[2], row["intent"][2])
        strata.setdefault(key, []).append(row)
    rng = random.Random(SEED)
    if len(strata) != 4:
        raise ValueError("missing dispute types")
    sample = [row for key in sorted(strata) for row in rng.sample(strata[key], 36)]
    rng.shuffle(sample)
    return sample


def assemble(directory, audit_only=False):
    rows = generate()
    saved = (directory / "blind.sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(blind_input(rows)).hexdigest() != saved:
        raise ValueError("待标注文本或顺序已经变化，请重新运行教师模型")
    for name in ("q25", "q3"):
        votes = read_votes(directory / f"{name}.tsv", rows)
        for row in rows:
            row[name] = votes[row["group"]]
    selected = disputed(rows)
    if audit_only:
        return selected
    votes = read_votes(directory / "q4.tsv", selected)
    for r in selected:
        r["q4"] = votes[r["group"]]
    return rows


def stats(rows):
    counts = Counter()
    for r in rows:
        for i in range(3):
            task = "role" if i < 2 else "repeat"
            counts[task] += 1
            both = r["q25"][i] == r["q3"][i]
            counts[f"{task}_both"] += both
            counts[f"{task}_unanimous"] += both and r["intent"][i] == r["q3"][i]
            for name in ("q25", "q3", "q4"):
                if name in r:
                    counts[f"{task}_{name}_intent"] += r[name][i] == r["intent"][i]
    print(dict(sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--disputes", action="store_true")
    args = parser.parse_args()
    rows = assemble(args.directory, args.disputes)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        for r in rows:
            if args.disputes:
                print(r["group"], *r["text"], file=out, sep="\t")
            else:
                print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=out)
    stats(rows)


if __name__ == "__main__":
    main()
