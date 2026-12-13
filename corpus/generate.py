"""Generate the public synthetic corpus and a blind TSV for constrained labeling."""

import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

from corpus import community, knowledge, life, work

ROLES = ("evidence", "action", "insight", "proposal", "other")
SEED = 20261213


def key(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum()).lower()


def generate():
    rows = []
    seen = set()
    for i, module in enumerate((community, knowledge, life, work)):
        n = 0
        for scene, a, x, b, y, same in module.generate(SEED + i):
            u, v = key(a), key(b)
            if u == v or u in seen or v in seen:
                continue
            assert x in ROLES and y in ROLES and (not same or x == y != "other"), (a, x, b, y)
            assert not any(ch in a + b for ch in "\n\t\r")
            seen.update((u, v))
            rows.append(
                {
                    "group": f"{module.__name__.split('.')[-1]}-{n:04d}",
                    "scene": scene,
                    "text": [a, b],
                    "intent": [x, y, bool(same)],
                }
            )
            n += 1
            if n == 1350:
                break
        if n < 1350:
            raise ValueError("Not enough unique utterances")
    random.Random(SEED).shuffle(rows)
    return rows


def blind_input(rows):
    return "".join("\t".join([r["group"], *r["text"]]) + "\n" for r in rows).encode("utf8")


def write_inputs(d, rows):
    d.mkdir(exist_ok=True, parents=True)
    raw = blind_input(rows)
    parts = {
        "blind.tsv": raw,
        "blind.sha256": (hashlib.sha256(raw).hexdigest() + "\n").encode("ascii"),
        "intent.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(
            "utf8"
        ),
    }
    if any((d / name).exists() for name in parts):
        raise FileExistsError("语料文件已存在，请使用新目录")
    for name, content in parts.items():
        with (d / name).open("xb") as f:
            f.write(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    d = p.parse_args().output
    rows = generate()
    write_inputs(d, rows)
    print(
        len(rows),
        Counter(r["scene"] for r in rows),
        Counter(x for r in rows for x in r["intent"][:2]),
    )
