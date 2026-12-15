"""Measure manual-review coverage separately from automatic duplicate detection."""

import argparse
import json
from collections import deque
from pathlib import Path

from speech_density import candidates, evaluate, meeting
from speech_density.meaning import WINDOW
from speech_density.train_value import load_supplement


def coverage(path):
    groups = load_supplement(path)
    weights = meeting.load_weights(meeting.DEFAULT)
    hits = misses_found = gold = missed = offered = total = 0
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        items = raw["items"]
        group = groups[raw["group"]]
        units = meeting.encode_claims([t for t, _, _ in group])
        history, previous = deque(maxlen=WINDOW), deque(maxlen=WINDOW)
        for start, end, speaker in evaluate._spans(items):
            batch = units[start:end]
            results = meeting.predict(batch, weights, history, start=start, speaker=speaker)
            candidates.suggest(previous, batch, results)
            for (_, _, ref), result in zip(group[start:end], results, strict=True):
                choices = result.get("related_ids", [])
                offered += bool(choices)
                total += 1
                if ref is not None:
                    gold += 1
                    hits += ref in choices
                    if result["duplicate_of"] != ref:
                        missed += 1
                        misses_found += ref in choices
    return {
        "items": total,
        "offered": offered,
        "gold": gold,
        "in_top_three": hits,
        "automatic_misses": missed,
        "misses_in_top_three": misses_found,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    paths = parser.parse_args().datasets
    print(json.dumps({str(path): coverage(path) for path in paths}, indent=2))


if __name__ == "__main__":
    main()
