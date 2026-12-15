"""Retrieve editable source sentences, without assigning a duplicate or changing scores."""

from __future__ import annotations

import numpy as np


def suggest(history, units, outputs):
    """Rank prior originals by embedding cosine, breaking ties in favor of recency.

    Unlike automatic matching, manual review can compare different roles, quantities
    and conditions. Eligibility is rechecked after the user edits any source.
    """
    for unit, item in zip(units, outputs, strict=True):
        scores = []
        for index, vector in history:
            if vector is None:
                continue
            sim = float(unit.vector @ vector)
            if sim >= 0.55:
                scores.append((sim, index))
        if scores:
            item["related_ids"] = [i for _, i in sorted(scores, reverse=True)[:3]]
        original = item["duplicate_of"] is None and item["role"] != "other"
        # A row must not keep the rest of a large batch alive. Count every
        # clause, including ineligible ones, toward the 128-clause horizon.
        history.append((item["id"], np.copy(unit.vector) if original else None))
