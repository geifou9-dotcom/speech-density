import json
from pathlib import Path

import pytest

from speech_density.scoring import FEATURES, VERSION, load_model, score
from speech_density.train import train

DEMO = Path(__file__).resolve().parents[1] / "examples" / "ratings.demo.jsonl"
TEXT = "今天我们发布了新版本，将单次加载时间从四秒缩短到两秒，新增用户三千名。"


def test_baseline_and_pace_saturation():
    report = score(TEXT, 10)
    assert report == {
        "score": 77,
        "grade": "A",
        "units": 32,
        "rate": 192,
        "filler_ratio": 0,
        "repeat_ratio": 0,
        "novelty": 1,
        "low_sample": False,
    }
    assert score(TEXT, 2)["score"] == score(TEXT, 6.4)["score"] == 100
    assert 90 < score(TEXT, 7.3)["score"] < 100
    english = "Last quarter revenue doubled while costs fell by twelve percent"
    assert score(english, 10 / 3)["score"] == 100
    assert score(english, 4)["score"] < 100
    assert score(TEXT, 15)["score"] < report["score"]


def test_fillers_repetition_and_dual_language_tokenization():
    assert score("嗯呃嗯呃", 3)["score"] == 0
    assert score("那个孩子明天回家", 3)["filler_ratio"] == 0
    assert score("那个，那个，嗯，明天回家", 3)["filler_ratio"] == 0.5556
    report = score("嗯，明天回家，明天回家，呃。", 4)
    assert report["filler_ratio"] == 0.2
    assert report["repeat_ratio"] == 0.4
    assert report["novelty"] == round(4 / 7, 4)
    mixed = score("Ｕｍ, costs fell ３.５%, 很 好！", 3)
    assert mixed["units"] == 6
    assert mixed["rate"] == 120
    assert mixed["filler_ratio"] == 0.1667


def test_repeat_overlap_and_expiration():
    assert score("哈哈哈哈", 2)["repeat_ratio"] == 0.25
    report = score("新产品" + " ".join(map(str, range(130))) + "新产品", 40)
    assert report["repeat_ratio"] == 0
    assert report["novelty"] == 1


@pytest.mark.parametrize(
    ("text", "seconds"), [("", 12), ("... !", 2), ("好的", 5), (TEXT, 0.8), (TEXT, 0)]
)
def test_no_grade_without_evidence(text, seconds):
    result = score(text, seconds)
    assert result["score"] is None
    assert result["grade"] == "—"
    assert result["low_sample"]
    assert score("明天回家", 2)["low_sample"]


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), 1e-320, True, "10"])
def test_invalid_duration(seconds):
    with pytest.raises(ValueError):
        score(TEXT, seconds)


@pytest.mark.parametrize(
    ("value", "level"),
    [(110, "S"), (90, "S"), (89, "A"), (75, "A"), (60, "B"), (40, "C"), (-5, "D")],
)
def test_model_grades_and_clipping(value, level):
    result = score(TEXT, 10, model={"weights": [0] * len(FEATURES), "intercept": value})
    assert result["grade"] == level
    assert result["score"] == min(100, max(value, 0))


def test_training_groups_and_model_round_trip(tmp_path):
    output = tmp_path / "weights.json"
    report = train(DEMO, output)
    assert report["train_rows"] == 8
    assert report["validation_rows"] == 2
    assert report["validation_groups"] == 1
    assert 0 <= report["baseline_mae"] <= 100 and 0 <= report["model_mae"] <= 100
    model = load_model(output)
    assert set(model) == {"weights", "intercept", "features", "version"}
    assert train(DEMO, output) == report
    assert load_model(output) == model
    assert (
        score(TEXT, 10, model)["score"] > score("那个，那个，嗯，就是说，呃。", 10, model)["score"]
    )


def test_training_rejects_bad_rows_and_data_leakage(tmp_path):
    rows = tmp_path / "ratings.jsonl"
    output = tmp_path / "weights.json"
    rows.write_text(DEMO.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="覆盖"):
        train(rows, rows)
    with pytest.raises(ValueError, match="group"):
        train(rows, output)
    rows.write_text(
        rows.read_text(encoding="utf-8") + '{"score": 101, "group":"b"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="第 2 行"):
        train(rows, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"features": []},
        {"weights": [0]},
        {"intercept": float("nan")},
        {"intercept": True},
    ],
)
def test_load_rejects_incompatible_model(tmp_path, changes):
    path = tmp_path / "bad.json"
    model = {
        "version": VERSION,
        "features": list(FEATURES),
        "weights": [0] * len(FEATURES),
        "intercept": 50,
    }
    path.write_text(json.dumps({**model, **changes}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model(path)
