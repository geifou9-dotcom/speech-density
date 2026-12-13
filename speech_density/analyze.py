"""Stream a local recording through the same analysis pipeline as the web app."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .report import build_report
from .scoring import load_model

_RATE = 16000
# Keep playlist demuxers and network protocols out of the input pipeline.
_FORMATS = "wav,mp3,aac,ogg,flac,mov,matroska,webm,asf,aiff,amr,caf,wv"


def _new_session():
    from .audio import Engine

    return Engine().session()


def analyze_file(
    path: str | Path, *, start: float = 0.0, end: float | None = None, model=None
) -> dict:
    """Return a report with clip-relative timestamps and a source offset in seconds."""
    if not math.isfinite(start) or start < 0:
        raise ValueError("起点需为非负秒数")
    if end is not None and (not math.isfinite(end) or end <= start):
        raise ValueError("终点需为大于起点的有限秒数")
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"请输入存在的本地文件：{path}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("请安装 FFmpeg 并将 ffmpeg 加入 PATH")

    # Leave a second of pre-roll for compressed frames that use prior packets.
    seek = max(0.0, start - 1.0)
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        _FORMATS,
        "-ss",
        f"{seek:.6f}",
        "-i",
        str(source),
        "-ss",
        f"{start - seek:.6f}",
    ]
    if end is not None:
        command.extend(["-t", f"{end - start:.6f}"])
    command.extend(["-map", "0:a:0", "-ac", "1", "-ar", str(_RATE), "-f", "s16le", "pipe:1"])

    turns = []
    session = None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        try:
            # Two seconds of 16-bit PCM per call; stdout only carries audio.
            while data := process.stdout.read(2 * _RATE * 2):
                if session is None:
                    session = _new_session()
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                turns.extend(session.feed(pcm))
            if process.wait() != 0:
                raise RuntimeError("FFmpeg 解码失败，请检查文件格式和音轨")
        finally:
            if process.poll() is None:
                process.kill()
    if session is None:
        raise ValueError("所选时段没有音频样本，请检查起点和终点")
    turns.extend(session.feed(np.empty(0, dtype=np.float32), final=True))

    report = build_report(turns, model=model)
    report["offset"] = start
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="用 FFmpeg 读取本地文件，输出语音信息密度报告")
    parser.add_argument("input", type=Path, help="本地音频或视频文件")
    parser.add_argument("--start", type=float, default=0.0, help="起点秒数，默认 0")
    parser.add_argument("--end", type=float, help="终点秒数，默认读至文件末尾")
    parser.add_argument("--model", type=Path, help="训练所得的评分模型 JSON")
    parser.add_argument("-o", "--output", type=Path, help="新建 JSON 文件，默认输出到终端")
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"报告文件已存在，请改用新文件名：{args.output}")
        model = load_model(args.model) if args.model else None
        report = analyze_file(args.input, start=args.start, end=args.end, model=model)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            # Reports contain transcripts. Restrict access even with a permissive umask.
            with open(
                args.output,
                "x",
                encoding="utf-8",
                opener=lambda path, flags: os.open(path, flags, 0o600),
            ) as out:
                print(payload, file=out)
        else:
            print(payload)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"分析失败：{exc}\n")


if __name__ == "__main__":
    main()
