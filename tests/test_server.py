"""Report, privacy boundary, WebSocket framing and end-of-stream tests without model downloads."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from speech_density import server
from speech_density.report import build_report
from speech_density.scoring import score

ORIGIN = {"Origin": "http://testserver"}
TURN = {"start": 0, "end": 5.5, "speaker": 1, "text": "今天新增三百个用户。"}
client = TestClient(server.app)


def test_scoring_excludes_gaps_and_retains_per_speaker_history():
    turns = [TURN, dict(TURN, speaker=2, start=6, end=11.5), dict(TURN, start=71, end=76.5)]
    report = build_report(turns)
    assert report["overall"]["seconds"] == 16.5
    assert report["speakers"][0]["seconds"] == 11.0
    assert report["speakers"][0]["score"] == score((TURN["text"] + " ") * 2, 11)["score"]
    assert report["speakers"][0]["repeat_ratio"] == 0.5
    assert report["speakers"][1]["repeat_ratio"] == 0
    assert report["speakers"][0]["score"] < report["speakers"][1]["score"]
    assert build_report([])["overall"]["score"] is None


def test_model_free_ui_and_correction(monkeypatch):
    monkeypatch.setattr(server.models, "ready", lambda: False)
    monkeypatch.setattr(server, "model", None)
    assert client.get("/api/status").json()["ready"] is False
    assert "声析" in client.get("/").text
    turns = client.get("/demo.json").json()
    response = client.post("/api/report", json=turns, headers=ORIGIN)
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == build_report(turns)
    turns[0]["speaker"] = 3
    assert len(client.post("/api/report", json=turns).json()["speakers"]) == 3
    with client.websocket_connect("/api/stream", headers=ORIGIN) as ws:
        assert "speech_density.models" in ws.receive_json()["error"]


@pytest.mark.parametrize("changes", [{"end": 0}, {"speaker": -1}, {"start": 6}, {"text": " "}])
def test_reject_invalid_turns(changes):
    assert client.post("/api/report", json=[{**TURN, **changes}]).status_code == 422


def test_cross_origin_blocked(monkeypatch):
    monkeypatch.delenv("SPEECH_DENSITY_ORIGIN", raising=False)
    headers = {"Origin": "https://elsewhere.invalid"}
    assert client.post("/api/report", json=[TURN], headers=headers).status_code == 403
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/api/stream", headers=headers),
    ):
        pytest.fail("cross-origin client accepted")


@pytest.fixture
def stub(monkeypatch):
    class FakeSession:
        def feed(self, samples, final):
            assert samples.dtype == np.float32
            if final:
                assert len(samples) == 0
                return [dict(TURN, speaker=2, start=6, end=8)]
            assert samples[0] == -1
            return [TURN] if len(samples) == 16000 else []

    monkeypatch.setattr(server.models, "ready", lambda: True)
    monkeypatch.setattr(server, "new_session", FakeSession)


def test_stream_incremental_and_flush(stub):
    with client.websocket_connect("/api/stream", headers=ORIGIN) as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(b"\x00\x80" * 48000)
        assert ws.receive_json() == {"type": "update", "processed": 3, "report": None}
        ws.send_bytes(b"\x00\x80" * 48000)
        assert ws.receive_json()["processed"] == 6
        ws.send_bytes(b"\x00\x80" * 16000)
        assert ws.receive_json()["report"]["segments"][0]["speaker"] == 1
        ws.send_bytes(b"\x00\x80" * 32000)
        assert ws.receive_json()["processed"] == 9
        ws.send_text("finish")
        done = ws.receive_json()
        assert done["type"] == "done"
        assert len(done["report"]["speakers"]) == 2


def test_invalid_frame(stub):
    with client.websocket_connect("/api/stream", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00")
        assert "PCM16" in ws.receive_json()["error"]
