"""Measure agreement between two independent annotations of the same meetings."""

import argparse
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _read(path):
    groups = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        group = json.loads(line)
        name, items = group["group"], group["items"]
        if not name or name in groups or not items:
            raise ValueError(f"{path.name} 存在重复分组或空分组")
        groups[name] = items
    if not groups:
        raise ValueError(f"{path.name} 标注文件不能为空")
    return groups


def _ratio(numerator, denominator):
    # An empty overlap cannot establish agreement or disagreement.
    return round(numerator / denominator, 4) if denominator else None


def _agreement(left, right):
    assert left.keys() == right.keys()
    same = sum(value == right[key] for key, value in left.items())
    return {"total": len(left), "same": same, "agreement": _ratio(same, len(left))}


def _links(left, right):
    count = len(left & right)
    return {
        "left": len(left),
        "right": len(right),
        "intersection": count,
        "f1": _ratio(2 * count, len(left) + len(right)),
    }


def _support(items, i):
    label = items[i]["support"]
    kind, source = label["type"], label["source_id"]
    if kind == "none" and source is None:
        return kind, source
    if (
        kind in ("reason", "evidence")
        and type(source) is int
        and 0 <= source < len(items)
        and abs(i - source) <= 2
        and items[source]["duplicate_of"] is None
        and items[source]["role"] != "other"
        and all(
            item["speaker"] == items[i]["speaker"]
            for item in items[min(i, source) : max(i, source) + 1]
        )
    ):
        return kind, source
    raise ValueError(f"第 {i} 项依据来源无效")


def _annotations(groups):
    roles, duplicates, support = {}, set(), {}
    for name, items in groups.items():
        for i, row in enumerate(items):
            key = (name, i)
            role = row["role"]
            if role not in ("evidence", "action", "insight", "proposal", "other"):
                raise ValueError(f"{name} 第 {i} 项角色无效")
            roles[key] = role
            if (ref := row["duplicate_of"]) is not None:
                if (
                    type(ref) is not int
                    or not 0 <= ref < i
                    or role == "other"
                    or items[ref]["role"] != role
                    or items[ref]["duplicate_of"] is not None
                ):
                    raise ValueError(f"{name} 第 {i} 项复述引用无效")
                duplicates.add((key, ref))
            elif role in ("insight", "proposal"):
                support[key] = _support(items, i)
                continue
            if "support" in row:
                raise ValueError(f"{name} 第 {i} 项只有非复述观点或建议可以标注依据")
    return roles, duplicates, support


def compare(first, second):
    left, right = _read(first), _read(second)
    if list(left) != list(right):
        raise ValueError("两份标注的分组或顺序不一致")
    for name, items in left.items():
        if len(items) != len(right[name]):
            raise ValueError(f"{name} 分句数量不一致")
        for i, (a, b) in enumerate(zip(items, right[name])):
            if a["text"] != b["text"]:
                raise ValueError(f"{name} 第 {i} 项文本或顺序不一致")
            if (
                type(a.get("speaker")) is not int
                or type(b.get("speaker")) is not int
                or a["speaker"] <= 0
                or a["speaker"] != b["speaker"]
            ):
                raise ValueError(f"{name} 第 {i} 项说话人无效或不一致")

    roles_a, duplicates_a, support_a = _annotations(left)
    roles_b, duplicates_b, support_b = _annotations(right)
    # Even if insight vs proposal differs, assess support when both marked an opinion.
    shared = support_a.keys() & support_b.keys()

    def types(labels):
        return {key: labels[key][0] for key in shared}

    def positive(labels):
        return {(key, labels[key]) for key in shared if labels[key][0] != "none"}

    return {
        "groups": len(left),
        "roles": _agreement(roles_a, roles_b),
        "duplicates": _links(duplicates_a, duplicates_b),
        "shared_opinions": {
            "types": _agreement(types(support_a), types(support_b)),
            "links": _links(positive(support_a), positive(support_b)),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", type=Path, default=EXAMPLES / "meeting.eval.jsonl")
    parser.add_argument("second", nargs="?", type=Path, default=EXAMPLES / "meeting.peer.jsonl")
    args = parser.parse_args(argv)
    try:
        result = compare(args.first, args.second)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
