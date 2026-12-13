"""Launch the single-user UI."""

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="声析 · 语音信息密度检测器")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机可访问")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    uvicorn.run(
        "speech_density.server:app",
        host=args.host,
        port=args.port,
        ws_max_size=128_000,
        ws_max_queue=8,
        access_log=False,
    )


if __name__ == "__main__":
    main()
