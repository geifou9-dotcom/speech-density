"""Local, normalized Chinese sentence embeddings. Cache weights, never transcripts."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import models

MODEL_ID = f"{models.SEMANTIC_ID}#cls-l2-v1"
DIMENSION = 512
_MAX_CHARS = 4096
_MAX_TOKENS = 512


def ready() -> bool:
    return models.semantic_ready()


@lru_cache(maxsize=1)
def _runtime(root: Path):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=_MAX_TOKENS)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def encode(texts: list[str]) -> np.ndarray:
    """Return an (n, 512) float32 matrix, one unit vector per utterance."""
    return _encode(texts, None)


def encode_tokens(texts: list[str]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Reuse each forward pass to compare content within, as well as between, clauses."""
    tokens = []
    return _encode(texts, tokens), tokens


def _encode(texts, content):
    if isinstance(texts, str) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("语义编码需要非空文本列表")
    vectors = np.empty((len(texts), DIMENSION), dtype=np.float32)
    if not texts:
        return vectors
    if not ready():
        raise RuntimeError("请先运行 python -m speech_density.models --semantic-only 安装语义模型")
    tokenizer, session = _runtime(models.semantic_directory().resolve())
    # Dynamic quantization uses a batch's activation range. Batch size one keeps
    # the result stable between live, offline and training runs of differing sizes.
    for index, text in enumerate(texts):
        tokens = tokenizer.encode(text[:_MAX_CHARS])
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        hidden = session.run(["last_hidden_state"], inputs)[0]
        cls = hidden[0, 0]
        norm = np.linalg.norm(cls)
        if not np.isfinite(norm) or norm <= 0:
            raise RuntimeError("语义模型输出异常，请检查模型和运行环境")
        vectors[index] = cls / norm
        if content is not None:
            # Bound the cost of late interaction on long ASR segments. Ignore
            # punctuation and special tokens. Copies cannot retain the full batch.
            keep = [
                j
                for j, (word, special) in enumerate(zip(tokens.tokens, tokens.special_tokens_mask))
                if not special and any(c.isalnum() for c in word)
            ]
            if len(keep) > 64:
                keep = keep[:32] + keep[-32:]
            words = hidden[0, keep or [0]]
            norms = np.linalg.norm(words, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms <= 0):
                raise RuntimeError("语义模型输出异常，请检查模型和运行环境")
            content.append(words / norms)
    return vectors
