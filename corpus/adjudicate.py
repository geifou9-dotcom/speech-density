"""Resolve v0.3's 144 contested pairs using two model families and a text review."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .generate import ROLES
from .labels import assemble, read_votes


def review(path, rows):
    data = [line.split("\t") for line in path.read_text(encoding="utf8").splitlines()]
    if [fields[0] for fields in data] != [row["group"] for row in rows]:
        raise ValueError("复核分组或顺序不匹配")
    votes = {}
    for group, a, b, same in data:
        if (
            a not in ROLES
            or b not in ROLES
            or same not in ("0", "1")
            or (same == "1" and (a != b or a == "other"))
        ):
            raise ValueError(f"复核标签无效 {group}")
        votes[group] = [a, b, same == "1"]
    return votes


def decision(votes):
    """Require a majority *per task*. Never manufacture a label for a 3-way tie."""
    out = []
    for column in zip(*votes, strict=True):
        winner, count = Counter(column).most_common(1)[0]
        out.append(winner if count >= 2 else None)
    a, b, same = out
    if a in (None, "other") or b in (None, "other") or (same and a != b):
        out[2] = None
    return out


def adjudicate(directory):
    full = assemble(directory)
    by_id = {r["group"]: r for r in full}
    selected = assemble(directory, audit_only=True)
    yi = read_votes(directory / "yi.tsv", selected)
    codex = review(directory / "codex.tsv", selected)
    for item in selected:
        key = item["group"]
        q4 = by_id[key]["q4"]
        votes = [q4, yi[key], codex[key]]
        yield {
            "group": key,
            "text": item["text"],
            "intent": item["intent"],
            "q4": q4,
            "yi9": yi[key],
            "codex": codex[key],
            "decision": decision(votes),
        }


def stats(rows):
    for key in ["q4", "yi9", "codex", "decision"]:
        print(
            key,
            {
                task: sum(row[key][i] == row["intent"][i] for row in rows for i in idx)
                for task, idx in [("role", (0, 1)), ("repeat", (2,))]
            },
        )
    for task, cols in (("role", (0, 1)), ("repeat", (2,))):
        decisions = [(r["decision"][i], r["intent"][i]) for r in rows for i in cols]
        print(
            task,
            "omitted",
            sum(v is None for v, _ in decisions),
            "changed",
            sum(v is not None and v != t for v, t in decisions),
        )
        for left, right in [("q25", "q3"), ("yi9", "q4"), ("yi9", "codex"), ("q4", "codex")]:
            if left in rows[0]:
                print(left, right, sum(r[left][i] == r[right][i] for r in rows for i in cols))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(adjudicate(args.directory))
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)
    stats(rows)
