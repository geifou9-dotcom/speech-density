"""Flatten released synthetic labels and training targets, one utterance per line."""

import argparse
import csv
from pathlib import Path

from speech_density.train_value import load_corpus, targets
from speech_density.value import ROLES


def export(rows, stream):
    keys = ("intent", "q25", "q3", "q4")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "group",
            "index",
            "scene",
            "text",
            *(f"{key}_role" for key in keys),
            *(f"{key}_repeat" for key in keys),
            "target_repeat",
            *(f"target_{role}" for role in ROLES),
        ]
    )
    for row in rows:
        soft, repeat = targets(row)
        for i, text in enumerate(row["text"]):
            if text.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
                raise ValueError("spreadsheet formula prefix")
            writer.writerow(
                [
                    row["group"],
                    i,
                    row["scene"],
                    text,
                    *(row[key][i] if key in row else "" for key in keys),
                    *(int(row[key][2]) if i and key in row else "" for key in keys),
                    f"{repeat:.3f}" if i else "",
                    *(f"{n:.3f}" for n in soft[i]),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load_corpus(Path(__file__).with_name("mandarin.jsonl"))
    with args.output.open("x", encoding="utf8", newline="") as out:
        export(data, out)
