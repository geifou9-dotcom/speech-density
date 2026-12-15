"""Suggested sources must not turn into model decisions or leak across sessions."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from speech_density import candidates, encoder
from speech_density.report import build_report
from speech_density.review import Correction, apply_corrections


def test_suggestions_are_recent_originals_only_and_leave_scores_untouched():
    history = deque(maxlen=6)
    items = [
        {
            "id": i,
            "role": "other" if i == 4 else "evidence",
            "text": "模板",
            "value_weight": 1.0,
            "duplicate_of": 0 if i == 5 else None,
        }
        for i in range(8)
    ]
    units = [SimpleNamespace(vector=np.array([1.0])) for _ in items]
    expected = [item.copy() for item in items]
    candidates.suggest(history, units[:6], items[:6])
    candidates.suggest(history, units[6:], items[6:])
    assert "related_ids" not in items[0]
    assert items[6]["related_ids"] == [3, 2, 1]
    assert items[7]["related_ids"] == [6, 3, 2]
    assert [{k: v for k, v in i.items() if k != "related_ids"} for i in items] == expected
    changes = [
        Correction(id=3, role="other", text="模板", duplicate_of=None),
        Correction(id=6, role="evidence", text="模板", duplicate_of=2),
    ]
    fixed = apply_corrections([items], changes)[0]
    assert fixed[7]["related_ids"] == [2]
    assert items[7]["related_ids"] == [6, 3, 2]


@pytest.mark.skipif(not encoder.ready(), reason="需要本地语义编码器")
def test_changed_scope_can_be_compared_without_being_silently_merged(monkeypatch):
    for key in (
        "SPEECH_DENSITY_NLI",
        "SPEECH_DENSITY_VALUE_MODEL",
        "SPEECH_DENSITY_SEMANTIC_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    report = build_report(
        [
            {"start": 0, "end": 10, "speaker": 1, "text": "北区的系统昨晚已经恢复了。"},
            {"start": 10, "end": 20, "speaker": 2, "text": "南区的系统昨晚已经恢复了。"},
        ]
    )
    first, second = [row["semantic"]["items"][0] for row in report["segments"]]
    assert not first.get("related_ids")
    assert second["related_ids"] == [0] and second["duplicate_of"] is None
    assert report["overall"]["semantic"]["repeats"] == 0
