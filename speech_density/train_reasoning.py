"""Train v0.5 locally from the audited pairs, dialogue seeds and optional reviews."""

from . import reasoning
from .train_context import labels, run
from .train_value import fit


def train(rows, seed):
    return fit(
        rows, seed, design=reasoning, labeler=labels, positive_weight=1.55, overlap_penalty=8.0
    )


def main(argv=None):
    run(
        argv,
        train,
        __doc__,
        extra=("examples/reasoning.seed.jsonl", "examples/field.seed.jsonl"),
        version=reasoning.VERSION,
    )


if __name__ == "__main__":
    main()
