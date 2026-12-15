"""Fetch pinned CPU models. No network access during inference."""

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_ASR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
_ARCHIVE_HASH = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"
_ASR_FILES = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}
# The upstream release tag is spelled "recongition".
_STANDALONE = {
    "speaker.onnx": (
        "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
    ),
    "silero_vad.onnx": (
        "asr-models/silero_vad.onnx",
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    ),
}
_REPO = "Xenova/bge-small-zh-v1.5"
_REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
_SEMANTIC_BASE = f"https://huggingface.co/{_REPO}/resolve/{_REVISION}"
_SEMANTIC_FILES = {
    "model_quantized.onnx": (
        "onnx/model_quantized.onnx",
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
}
SEMANTIC_ID = f"{_REPO}@{_REVISION}/onnx/model_quantized.onnx"
_ENTAILMENT_REPO = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
_ENTAILMENT_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
_ENTAILMENT_BASE = f"https://huggingface.co/{_ENTAILMENT_REPO}/resolve/{_ENTAILMENT_REVISION}"
_ENTAILMENT_FILES = {
    "model_quantized.onnx": (
        "onnx/model_quantized.onnx",
        "27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    ),
}
ENTAILMENT_ID = f"{_ENTAILMENT_REPO}@{_ENTAILMENT_REVISION}/onnx/model_quantized.onnx"


def directory() -> Path:
    return Path(os.environ.get("SPEECH_DENSITY_MODEL_DIR", "~/.cache/speech-density")).expanduser()


@lru_cache(maxsize=16)
def _digest(path: Path, mtime_ns: int, size: int) -> str:
    # Invalidate on change without reading hundreds of MB on every health check.
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _verified(path: Path, expected: str) -> bool:
    try:
        stat = path.stat()
        return _digest(path.resolve(), stat.st_mtime_ns, stat.st_size) == expected
    except OSError:
        return False


def ready() -> bool:
    root = directory()
    return all(_verified(root / name, sha) for name, sha in _ASR_FILES.items()) and all(
        _verified(root / name, sha) for name, (_, sha) in _STANDALONE.items()
    )


def semantic_directory() -> Path:
    return directory() / "bge-small-zh-v1.5"


def semantic_ready() -> bool:
    root = semantic_directory()
    return all(_verified(root / name, sha) for name, (_, sha) in _SEMANTIC_FILES.items())


def entailment_directory() -> Path:
    return directory() / "mDeBERTa-v3-base-mnli-xnli"


def entailment_ready() -> bool:
    root = entailment_directory()
    return all(_verified(root / name, sha) for name, (_, sha) in _ENTAILMENT_FILES.items())


def _download(asset: str, target: Path, sha: str, base: str = _RELEASES) -> None:
    print(f"下载 {asset} …", flush=True)
    with urlopen(f"{base}/{asset}", timeout=90) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    if not _verified(target, sha):
        raise ValueError(f"{asset} 的 SHA-256 校验失败")


def _install_asr(tmp: Path, root: Path) -> None:
    archive = tmp / "sensevoice.tar.bz2"
    _download(f"asr-models/{_ASR}.tar.bz2", archive, _ARCHIVE_HASH)
    print("正在解压 SenseVoiceSmall …", flush=True)
    # Read only these two regular files. Never use an archive path as a destination.
    wanted = {f"{_ASR}/{name}": name for name in _ASR_FILES}
    with tarfile.open(archive, mode="r|bz2") as package:
        for entry in package:
            if entry.name in wanted and entry.isfile():
                dest = tmp / wanted[entry.name]
                with package.extractfile(entry) as source, dest.open("wb") as out:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
    for name, sha in _ASR_FILES.items():
        if not _verified(tmp / name, sha):
            raise ValueError(f"{name} 的 SHA-256 校验失败")
    for name in _ASR_FILES:
        (tmp / name).replace(root / name)


def _install_files(tmp: Path, root: Path, files: dict[str, tuple[str, str]], base: str) -> None:
    for name, (asset, sha) in files.items():
        if not _verified(root / name, sha):
            _download(asset, tmp / name, sha, base)
            (tmp / name).replace(root / name)


def install() -> None:
    """Install audio assets only, independent of the semantic model."""
    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        tmp = Path(staging)
        if not all(_verified(root / name, sha) for name, sha in _ASR_FILES.items()):
            _install_asr(tmp, root)
        _install_files(tmp, root, _STANDALONE, _RELEASES)


def _install_text_model(root: Path, files: dict[str, tuple[str, str]], base: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        _install_files(Path(staging), root, files, base)


def install_semantic() -> None:
    _install_text_model(semantic_directory(), _SEMANTIC_FILES, _SEMANTIC_BASE)


def install_entailment() -> None:
    _install_text_model(entailment_directory(), _ENTAILMENT_FILES, _ENTAILMENT_BASE)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="安装并校验本地模型，默认安装语音和语义模型")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audio-only", action="store_true", help="仅安装语音模型")
    group.add_argument("--semantic-only", action="store_true", help="仅安装语义模型")
    group.add_argument("--entailment-only", action="store_true", help="仅安装可选的语义蕴含模型")
    args = parser.parse_args(argv)
    try:
        if args.entailment_only:
            print(f"使用 {_ENTAILMENT_REPO}，模型采用 MIT 许可。")
            install_entailment()
        if not args.semantic_only and not args.entailment_only:
            print("使用 Alibaba Group 的 SenseVoiceSmall，模型许可请见 docs/audio.md。")
            install()
        if not args.audio_only and not args.entailment_only:
            print("使用 BAAI 的 BGE-small-zh-v1.5，模型许可请见 docs/encoder.md。")
            install_semantic()
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SystemExit(f"模型安装失败，请检查网络、缓存目录和可用磁盘后重试。{error}") from error
    print(f"模型校验完成，缓存目录为 {directory()}")


if __name__ == "__main__":
    main()
