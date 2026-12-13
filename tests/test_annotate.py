"""Test teacher calls without a model download or real network requests."""

import json
import os
from types import SimpleNamespace

import pytest

from speech_density import annotate


@pytest.fixture
def mock_teacher(monkeypatch):
    calls, replies = [], []

    class Connection:
        def __init__(self, host, port, timeout):
            self.address = (host, port, timeout)

        def request(self, method, path, body, headers):
            calls.append((self.address, method, path, json.loads(body), headers))

        def getresponse(self):
            result = replies.pop(0)
            status = result if isinstance(result, int) else 200
            text = result if isinstance(result, str) else json.dumps(result)
            raw = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            return SimpleNamespace(status=status, read=lambda limit: raw[:limit])

        def close(self):
            pass

    monkeypatch.delenv("SPEECH_DENSITY_TEACHER_KEY", raising=False)
    monkeypatch.setattr(annotate.http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(annotate.http.client, "HTTPSConnection", Connection)
    return calls, replies


def test_labels_in_order_and_group_isolation(mock_teacher, tmp_path):
    calls, replies = mock_teacher
    rows = [
        {"group": "private-A", "items": [{"text": t} for t in ["签约五家", "好", "已签了五家"]]},
        {"group": "private-B", "items": [{"text": "建议先试销", "speaker": "private-name"}]},
    ]
    source = tmp_path / "inputs.jsonl"
    output = tmp_path / "training.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    replies.extend(
        [[[0, "fact", None], [1, "other", None], [2, "other", 0]], [[0, "opinion", None]]]
    )
    argv = [str(source), "--model", "local", "-o", str(output)]
    annotate.main(argv)
    groups = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["group"] for row in groups] == ["private-A", "private-B"]
    assert groups[0]["items"][2] == {"text": "已签了五家", "kind": "fact", "duplicate_of": 0}
    assert groups[1]["teacher"] == "local"
    assert len(calls) == 2
    for address, method, path, body, headers in calls:
        assert address == ("127.0.0.1", 11435, 180)
        assert method == "POST" and path == "/v1/chat/completions"
        assert body["model"] == "local" and body["temperature"] == 0
        assert "private-" not in str(body) and "Authorization" not in headers
        assert json.loads(body["messages"][1]["content"])["history"] == []
    if os.name == "posix":
        assert output.stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit):
        annotate.main(argv)
    assert len(calls) == 2


def test_report_and_remote_opt_in(mock_teacher, tmp_path, monkeypatch):
    calls, replies = mock_teacher
    monkeypatch.setenv("SPEECH_DENSITY_TEACHER_KEY", "dedicated-key")
    source = tmp_path / "report.json"
    output = tmp_path / "labels.jsonl"
    segment = {"text": "secret", "semantic": {"items": [{"text": "日期未定", "kind": "other"}]}}
    source.write_text(json.dumps({"segments": [segment]}), encoding="utf-8")
    replies.append([[0, "fact", None]])
    annotate.main(
        [
            "--report",
            str(source),
            "--group",
            "audit",
            "--model",
            "teacher",
            "-o",
            str(output),
            "--allow-remote",
            "--base-url",
            "https://example.invalid/api/v1/",
        ]
    )
    address, _, path, body, headers = calls[0]
    assert address[0] == "example.invalid" and path == "/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer dedicated-key"
    assert json.loads(body["messages"][1]["content"])["candidates"] == [[0, "日期未定"]]
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["group"] == "audit"
    assert row["items"] == [{"text": "日期未定", "kind": "fact", "duplicate_of": None}]


@pytest.mark.parametrize(
    "url, allow_remote",
    [
        ("https://example.invalid/v1", False),
        ("http://example.invalid/v1", True),
        ("http://127.0.0.1.example.invalid/v1", False),
        ("http://127.0.0.1@example.invalid/v1", True),
        ("https://key@example.invalid/v1", True),
        ("http://localhost:999999/v1", False),
        ("http://localhost:11435/v1?apikey=secret", False),
    ],
)
def test_unsafe_url(url, allow_remote):
    with pytest.raises(ValueError):
        annotate.Teacher(url, "test", allow_remote, 10)


@pytest.mark.parametrize(
    "bad", [302, 500, "malformed SECRET", "SECRET" * 50000, [[0, "SECRET", None]]]
)
def test_no_redirect_or_sensitive_errors(bad, mock_teacher, tmp_path, capsys):
    calls, replies = mock_teacher
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "labels.jsonl"
    row = {"group": "secret", "items": [{"text": "SECRET"}]}
    source.write_text(json.dumps(row), encoding="utf-8")
    replies.append(bad)
    with pytest.raises(SystemExit) as exc:
        annotate.main([str(source), "-o", str(output), "--model", "local"])
    assert exc.value.code == 1
    assert len(calls) == 1 and not output.exists()
    assert "SECRET" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[0, "fact"]],
        [[1, "fact", None]],
        [[False, "fact", None]],
        [[0, "bad", None]],
        [[0, "opinion", 0]],
        [[0, "opinion", False]],
        [[0, "fact", -1]],
    ],
)
def test_misaligned_output_rejected(bad, mock_teacher):
    _, replies = mock_teacher
    replies.append(bad)
    teacher = annotate.Teacher(annotate._LOCAL, "local", False, 20)
    with pytest.raises(ValueError):
        annotate._annotate(["完成验收"], teacher, 4)


def test_bounded_windows(mock_teacher):
    calls, replies = mock_teacher
    replies.extend(
        [
            [[i, "fact", None] for i in range(4)],
            [[4, "fact", 2], [5, "fact", None]],
            [[6, "fact", 0]],
        ]
    )
    teacher = annotate.Teacher(annotate._LOCAL, "local", False, 20)
    with pytest.raises(ValueError, match="窗口"):
        annotate._annotate(["今天交付"] * 7, teacher, 4)
    request = json.loads(calls[1][3]["messages"][1]["content"])
    assert request["history"] == [[2, "今天交付", "fact"], [3, "今天交付", "fact"]]
    assert request["candidates"] == [[4, "今天交付"], [5, "今天交付"]]


def test_validate_whole_input_before_first_call(mock_teacher, tmp_path):
    calls, _ = mock_teacher
    source = tmp_path / "raw.jsonl"
    row = {"group": "team", "items": [{"text": "周五交付"}]}
    source.write_text("\n".join(map(json.dumps, [row, row])), encoding="utf-8")
    with pytest.raises(SystemExit):
        annotate.main([str(source), "-o", str(tmp_path / "out.jsonl"), "--model", "local"])
    assert not calls


def test_legacy_report_fallback():
    report = {"segments": [{"text": "明天上线。销售额增长了吗？"}]}
    row = annotate._report(report, None)
    assert row["items"] == [{"text": "明天上线。"}, {"text": "销售额增长了吗？"}]
    assert row["group"].startswith("report-")


def test_repeated_other_has_no_training_link(mock_teacher):
    _, replies = mock_teacher
    replies.append([[0, "other", None], [1, "other", 0], [2, "fact", 1]])
    teacher = annotate.Teacher(annotate._LOCAL, "local", False, 20)
    items = annotate._annotate(["嗯", "嗯", "嗯"], teacher, 4)
    assert all(item["duplicate_of"] is None and item["kind"] == "other" for item in items)


def test_retry_is_per_window_and_atomic(mock_teacher, tmp_path):
    calls, replies = mock_teacher
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    texts = ["建议先回访", "签了五家", "五家已签约"]
    source.write_text(json.dumps({"group": "test", "items": [{"text": t} for t in texts]}))
    replies.extend(
        [
            [[0, "other", None], [1, "fact", 1]],
            [[0, "opinion", None], [1, "fact", None]],
            "private-teacher-reply",
            [[2, "fact", 1]],
        ]
    )
    annotate.main(
        [str(source), "-o", str(target), "--model", "local", "--retry-invalid", "--window", "2"]
    )
    items = json.loads(target.read_text(encoding="utf-8"))["items"]
    assert [item["text"] for item in items] == texts
    assert items[0]["kind"] == "opinion" and items[2]["duplicate_of"] == 1
    first, second, third, fourth = [call[3]["messages"] for call in calls]
    assert first[1] == second[1] and third[1] == fourth[1]
    assert first[0]["content"] == third[0]["content"] == annotate._PROMPT
    assert "第 1 项" in second[0]["content"] and "不能指向自己" in second[0]["content"]
    assert "签了五家" not in second[0]["content"]
    assert "private-teacher-reply" not in str(fourth)


@pytest.mark.parametrize("bad, expected", [(500, 1), (302, 1), ([[0, "fact", 0]], 2)])
def test_no_http_or_second_correction_retry(bad, expected, mock_teacher, tmp_path):
    calls, replies = mock_teacher
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    source.write_text(json.dumps({"group": "test", "items": [{"text": "签了五家"}]}))
    replies.extend([bad, bad])
    with pytest.raises(SystemExit) as exc:
        annotate.main([str(source), "-o", str(target), "--model", "local", "--retry-invalid"])
    assert exc.value.code == 1 and len(calls) == expected and not target.exists()
