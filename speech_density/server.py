"""Single-user local API. Audio and voice embeddings live only for the connection."""

import asyncio
import logging
import os
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from starlette.concurrency import run_in_threadpool

from . import encoder, models
from .report import build_report
from .review import Correction, ReviewError, ReviewUnavailable
from .scoring import load_model
from .semantic import SemanticSession

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
logger = logging.getLogger("uvicorn.error")
web = Path(__file__).parent / "web"
model_path = os.getenv("SPEECH_DENSITY_MODEL")
model = load_model(model_path) if model_path else None
engine = None
engine_lock = Lock()
RATE = 16_000
MAX_SECONDS = 3600


def new_session():
    global engine
    from .audio import Engine

    with engine_lock:
        if engine is None:
            engine = Engine()
        return engine.session()


def same_origin(conn):
    origin = conn.headers.get("origin", "")
    if os.getenv("SPEECH_DENSITY_ORIGIN") == origin:
        return True
    try:
        url = urlsplit(origin)
        return url.scheme in ("http", "https") and url.netloc == conn.headers.get("host")
    except ValueError:
        return False


@app.middleware("http")
async def guard(request: Request, call_next):
    from fastapi.responses import Response

    if request.method == "POST":
        if request.headers.get("origin") and not same_origin(request):
            return Response(status_code=403)
        size = request.headers.get("content-length", "")
        if not size.isdigit() or len(size) > 8 or int(size) > 2_000_000:
            return Response(status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/status")
def status():
    return {
        "ready": models.ready(),
        "semantic": encoder.ready(),
        "entailment": os.getenv("SPEECH_DENSITY_NLI") == "1" and models.entailment_ready(),
        "method": "custom" if model else "baseline",
    }


class Turn(BaseModel):
    start: FiniteFloat = Field(ge=0, le=MAX_SECONDS)
    end: FiniteFloat = Field(gt=0, le=MAX_SECONDS + 1)
    speaker: int = Field(ge=1, le=999)
    text: str = Field(min_length=1, max_length=4000)


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turns: list[Turn]
    corrections: list[Correction]


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path != "/api/review":
        return await request_validation_exception_handler(request, exc)
    # Pydantic errors can include entire transcripts. Return fixed messages only.
    detail = "请检查发言记录和纠正列表的格式"
    first = exc.errors()[0]
    location = first.get("loc", ())
    if "corrections" in location:
        detail = "每项纠正都须填写分句编号、原文、类别和复述来源"
        if location[-1] in ("id", "duplicate_of"):
            detail = "分句编号须为非负整数，复述来源须为更早的编号或 null"
    return JSONResponse({"detail": detail}, status_code=422)


def validate_turns(turns: list[Turn]) -> list[dict]:
    if len(turns) > 8000 or any(
        t.end <= t.start or not t.text.strip() or (i and t.start < turns[i - 1].start)
        for i, t in enumerate(turns)
    ):
        raise HTTPException(422, "请检查分段时间、顺序和转写文本")
    return [turn.model_dump() for turn in turns]


@app.post("/api/report")
def report(turns: list[Turn]):
    return build_report(validate_turns(turns), model)


@app.post("/api/review")
def review(request: ReviewRequest):
    turns = validate_turns(request.turns)
    try:
        return build_report(turns, model, corrections=request.corrections)
    except ReviewUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    except ReviewError as exc:
        raise HTTPException(422, str(exc)) from exc


def transcribe(session, turns, data, final, semantics):
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    # Never run two calls on the shared native inference engine concurrently.
    with engine_lock:
        new = session.feed(samples, final=final)
    if new:
        turns.extend(new)
    if new or final:
        return build_report(turns, model, session=semantics)
    return None


@app.websocket("/api/stream")
async def stream(ws: WebSocket):
    if not same_origin(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        if not models.ready():
            await ws.send_json(
                {"error": "尚未安装语音模型，请运行 python -m speech_density.models"}
            )
            return
        session = await run_in_threadpool(new_session)
        semantics = await run_in_threadpool(SemanticSession)
        turns = []
        total = 0
        await ws.send_json({"type": "ready"})
        while True:
            message = await asyncio.wait_for(ws.receive(), timeout=90)
            if message["type"] == "websocket.disconnect":
                return
            final = message.get("text") == "finish"
            data = message.get("bytes", b"")
            if not final and (not data or len(data) % 2 or len(data) > 6 * RATE):
                await ws.send_json({"error": "需要 1 至 48000 个 16 kHz 单声道 PCM16 样本"})
                return
            total += len(data) // 2
            if total > MAX_SECONDS * RATE:
                await ws.send_json({"error": "单次最长分析 60 分钟"})
                return
            result = await run_in_threadpool(transcribe, session, turns, data, final, semantics)
            await ws.send_json(
                {
                    "type": "done" if final else "update",
                    "processed": total / RATE,
                    "report": result,
                }
            )
            if final:
                return
    except WebSocketDisconnect:
        return
    except asyncio.TimeoutError:
        await ws.send_json({"error": "音频连接空闲超时"})
    except Exception:
        logger.exception("Audio processing failed")
        await ws.send_json({"error": "语音处理失败，请检查模型和服务日志"})
    finally:
        try:
            await ws.close()
        except (RuntimeError, OSError):
            pass


app.mount("/", StaticFiles(directory=web, html=True), name="web")
