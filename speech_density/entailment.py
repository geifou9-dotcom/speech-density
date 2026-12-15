"""Optional local inference for the directional claim that a premise entails a hypothesis."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import models

_MAX_CHARS = 4096
_MAX_TOKENS = 256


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


def probability(premise: str, hypothesis: str) -> float:
    """Score one ordered pair. Only the local tokenizer and session are cached."""
    if any(not isinstance(t, str) or not t.strip() for t in (premise, hypothesis)):
        raise ValueError("语义蕴含判断需要两段非空文本")
    if not models.entailment_ready():
        raise RuntimeError(
            "请先运行 python -m speech_density.models --entailment-only 安装蕴含模型"
        )
    tokenizer, session = _runtime(models.entailment_directory().resolve())
    tokens = tokenizer.encode(premise[:_MAX_CHARS], hypothesis[:_MAX_CHARS])
    inputs = {
        "input_ids": np.asarray([tokens.ids], dtype=np.int64),
        "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
    }
    logits = session.run(None, inputs)[0]
    if logits.shape != (1, 3) or not np.isfinite(logits).all():
        raise RuntimeError("语义蕴含模型输出异常，请检查模型和运行环境")
    # The pinned model's config.json maps 0/1/2 to entailment/neutral/contradiction.
    scores = np.exp(logits[0] - logits.max())
    return float(scores[0] / scores.sum())
