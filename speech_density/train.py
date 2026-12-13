"""Fit a tiny, inspectable ridge regression to human density ratings."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean

import numpy as np

from .scoring import FEATURES, VERSION, _finite, _measure, _predict


def _read_rows(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("每行应为一个 JSON 对象")
                label, group = row["score"], row["group"]
                if not _finite(label) or not 0 <= label <= 100:
                    raise ValueError("人工评分应为 0 到 100 的数值")
                if not isinstance(group, str) or not group.strip():
                    raise ValueError("group 应为非空的分组代号")
                metrics, features = _measure(row["text"], row["seconds"])
                if metrics["units"] < 4 or row["seconds"] < 1:
                    raise ValueError("每段至少需要 4 个单位和 1 秒语音")
                yield group.strip(), features, float(label)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"第 {line_no} 行数据无效，{error}") from error


def _fit(rows: list) -> dict:
    x = np.array([features for _, features, _ in rows])
    y = np.array([label for _, _, label in rows])
    # Centering keeps the intercept out of the regularization penalty.
    x0 = x - x.mean(axis=0)
    weights = np.linalg.solve(x0.T @ x0 + 0.1 * np.eye(x.shape[1]), x0.T @ (y - y.mean()))
    return {
        "version": VERSION,
        "features": list(FEATURES),
        "intercept": float(y.mean() - x.mean(axis=0) @ weights),
        "weights": weights.tolist(),
    }


def _mae(rows, model=None) -> float:
    return mean(abs(_predict(features, model) - label) for _, features, label in rows)


def train(source: Path, output: Path, seed: int = 42) -> dict:
    """Hold out whole groups for comparison, then refit on all available rows."""
    if output.exists() and output.samefile(source):
        raise ValueError("模型输出不能覆盖标注数据")
    rows = list(_read_rows(source))
    groups = sorted({row[0] for row in rows})
    if len(groups) < 2:
        raise ValueError("至少需要两个独立的 group 才能进行分组验证")
    held_out = set(random.Random(seed).sample(groups, max(1, round(0.2 * len(groups)))))
    training = [row for row in rows if row[0] not in held_out]
    validation = [row for row in rows if row[0] in held_out]
    report = {
        "train_rows": len(training),
        "validation_rows": len(validation),
        "validation_groups": len(held_out),
        "baseline_mae": round(_mae(validation), 2),
        "model_mae": round(_mae(validation, _fit(training)), 2),
    }
    output.write_text(json.dumps(_fit(rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="按分组验证并训练小型信息密度回归模型")
    parser.add_argument("ratings", type=Path, help="人工评分文件，格式见 docs/scoring.md")
    parser.add_argument("--output", type=Path, default=Path("density-model.json"))
    parser.add_argument("--seed", type=int, default=42, help="固定划分验证组的随机种子")
    args = parser.parse_args()
    try:
        report = train(args.ratings, args.output, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    print(f"已使用全部样本重新训练并保存至 {args.output}")


if __name__ == "__main__":
    main()
