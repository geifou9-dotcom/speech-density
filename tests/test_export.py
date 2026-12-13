import csv
import io
from pathlib import Path

from corpus.export import export
from speech_density.train_value import load_corpus
from speech_density.value import ROLES


def test_review_table_matches_model_targets():
    root = Path(__file__).resolve().parents[1] / "corpus"
    buf = io.StringIO()
    export(load_corpus(root / "mandarin.jsonl"), buf)
    assert buf.getvalue() == (root / "utterances.tsv").read_text(encoding="utf8")
    buf.seek(0)
    n = 0
    for n, row in enumerate(csv.DictReader(buf, delimiter="\t"), 1):
        assert int(row["index"]) == (n - 1) % 2
        assert (row["target_repeat"] == "") == bool(n % 2)
        assert round(sum(float(row[f"target_{r}"]) for r in ROLES), 4) == 1
    assert n == 10800
