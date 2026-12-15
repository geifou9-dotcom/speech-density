# 本地中文语义编码器

语义编码器把每段转写转换为 512 维向量，用来比较两段发言在语义上有多相似。向量接近可能表示换了说法重复原意，也可能表示就同一件事补充了数字、改了时间或作出否定。请结合转写和上下文核对。

## 安装和缓存

安装项目依赖后，按需选择一条命令。

| 命令 | 内容 | 下载量 | 缓存占用 |
| --- | --- | ---: | ---: |
| `python -m speech_density.models` | [语音模型](audio.md)和语义编码器 | 约 216 MB | 约 293 MB |
| `python -m speech_density.models --audio-only` | 仅转写、语音检测和说话人模型 | 约 192 MB | 约 269 MB |
| `python -m speech_density.models --semantic-only` | 仅语义编码器和分词器 | 约 24.45 MB | 约 24.45 MB |
| `python -m speech_density.models --entailment-only` | 可选的[本地语义蕴含复核](meeting.md#可选的本地复核) | 约 355 MB | 约 355 MB |

首次安装需要联网。命令会校验 SHA-256，跳过已经通过校验的文件。默认语义模型保存在 `~/.cache/speech-density/bge-small-zh-v1.5/`。如设置 `SPEECH_DENSITY_MODEL_DIR`，会改用该目录下的 `bge-small-zh-v1.5/` 子目录。无法连接 Hugging Face 时，可先在联网设备上安装，再复制该子目录到运行环境。推理使用本机 CPU，不需要访问远程模型接口。编码器缓存分词器和模型运行时，不在全局缓存转写文本或发言向量。

## 使用和解释

```python
from speech_density import encoder

vectors = encoder.encode([
    "会议改到周五上午十点。",
    "我们将于星期五上午十点开会。",
    "会议改到周六上午十点。",
])
print(vectors.shape)  # (3, 512)
print(vectors @ vectors.T)  # 逐对余弦相似度
```

在本项目使用的量化模型上，首句与第二句的相似度约为 0.83，与第三句则约为 0.97。第三句只改了一个字，实际约定的会议日期却发生了变化。相似度不能直接换算为重复概率或信息密度分数。不同硬件和推理库版本也可能造成小幅数值差异。

- 模型以中文为主，跨语言、口语省略和转写错误都会影响结果。
- `encoder.encode` 按输入顺序返回每个非空文本的 `float32` 单位向量。空列表返回形状为 `(0, 512)` 的矩阵。每条先截取前 4096 个字符，再由分词器限制在 512 个词元以内，包含特殊标记。长文本请按发言或句子拆分。
- 每条独立推理，避免动态量化范围因同一批次的其他发言而改变。使用最后一层的首个标记 `[CLS]` 并做 L2 归一化。模型文件、修订版本和处理方式由 `encoder.MODEL_ID` 标识。
- 运行 `python -m pytest tests/test_encoder.py -q` 可验证下载选项、校验失败和输入检查。安装模型后还会运行真实中文句子的推理测试。

## 来源与许可

原始权重来自北京智源人工智能研究院（BAAI）的 [bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)，其模型卡标注 [MIT](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE)。量化 ONNX 权重和分词器来自 [Xenova 的转换版本](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)。固定的文件修订号及 SHA-256 摘要见 [models.py](../speech_density/models.py)。模型文件由安装命令另行获取，再分发时请遵循上游许可并保留相应版权声明。
