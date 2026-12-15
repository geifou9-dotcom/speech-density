"""Train the local v0.6 meeting classifier and directional paraphrase scorer."""

from . import meeting
from .meaning import WINDOW
from .train_context import labels, run
from .train_value import _logistic, fit

EXTRA = (
    "examples/reasoning.seed.jsonl",
    "examples/field.seed.jsonl",
    "examples/meeting.seed.jsonl",
)


def train(rows, seed):
    base = fit(
        rows, seed, design=meeting, labeler=labels, positive_weight=2.2, overlap_penalty=12.0
    )

    return (*base, fit_conversation(seed))


def fit_conversation(seed):
    """Train a separate reranker only on authentic public meeting discussions."""
    features, targets, scales = [], [], []
    for name, group in seed.items():
        if not name.startswith(("train6-s", "field-s")):
            continue
        units = meeting.encode_claims([text for text, _, _ in group])
        for i, (current, (_, role, ref)) in enumerate(zip(units, group, strict=True)):
            if role == "other":
                continue
            for j in range(max(0, i - WINDOW), i):
                prior = units[j]
                _, earlier_role, root = group[j]
                sim = float(prior.vector @ current.vector)
                if earlier_role == "other" or sim < 0.55 or meeting.conflict(prior, current):
                    continue
                positive = ref == (j if root is None else root)
                features.append(meeting.conversation_features(current, prior, i - j, sim))
                targets.append(float(positive))
                scales.append(9.0 if positive else 1.0)
    return _logistic(features, targets, scales)


def main(argv=None):
    run(argv, train, __doc__, extra=EXTRA, version=meeting.VERSION)


if __name__ == "__main__":
    main()
