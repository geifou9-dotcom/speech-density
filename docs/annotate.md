# 用大模型标注中文分句

这里介绍如何给自己的录音转写标注三类内容和重复引用。若要复现 v0.3 的 10,800 句训练语料和多模型标注，请看[语料复现指南](corpus.md)。将这里的结果用于新版训练前，需复核并补齐五类角色，详见[适配自己的会话](semantics.md#适配自己的会话)。

`python -m speech_density.annotate` 把已有转写分句交给教师模型，生成可复核的训练标注。只有执行这个命令才会请求教师。分析录音时无需启动大模型。请先获得录音、转写和用于训练的授权。

## 1. 启动本机教师服务

如果已有兼容 OpenAI Chat Completions 的服务，可跳到下一步。下面以 Linux x86-64 CPU、[llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) 和 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 为例。使用 [Unsloth 的 Q4_K_M 量化版](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)，模型采用 Apache-2.0 许可证。下载量约 2.52 GB，请在项目目录外准备空目录，校验通过后再运行。

```sh
(
  set -e
  curl -fL -o llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-x64.tar.gz
  echo '9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b  llama.tar.gz' | sha256sum --check
  tar xzf llama.tar.gz
  curl -fL -o qwen.gguf https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
  echo '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  qwen.gguf' | sha256sum --check
  ./llama-b13171/llama-server -m qwen.gguf -a qwen3-4b-instruct-2507 \
    --host 127.0.0.1 --port 11435 -c 8192 -np 1 -t 4 -tb 4 -ngl 0 \
    --no-webui --no-slots --cache-ram 0 --poll 0 --log-disable
)
```

在另一终端执行 `curl http://127.0.0.1:11435/health`，确认返回 `{"status":"ok"}`。上面的服务仅监听本机，未启用鉴权。标注完成后用 Ctrl+C 结束服务。

## 2. 选择输入

回到已安装项目的 Python 环境。可先用仓库自带的[合成样本](../examples/semantic.raw.jsonl)试跑。命令会新建输出文件，拒绝覆盖已有文件。

```sh
python -m speech_density.annotate examples/semantic.raw.jsonl \
  --model qwen3-4b-instruct-2507 --retry-invalid -o labels.jsonl
```

自备输入使用 UTF-8 JSONL，每行代表一场独立会话，`group` 在文件内唯一。按说话顺序排列分句，尽量让每个分句只表达一件事，并保留数字、否定、时间和主体。单个文件上限 32 MiB，每个分句 1 至 256 字符。

```json
{"group":"meeting-01","items":[{"text":"昨日签约五家客户"},{"text":"建议下周逐一回访"},{"text":"昨天签约的客户共五家"},{"text":"挺好的"}]}
```

也可以直接读取一次分析导出的 JSON 报告。优先使用 `segments[].semantic.items[].text`，旧版报告按 `segments[].text` 自动分句。若不传 `--group`，会按有序分句内容生成稳定标识。

```sh
python -m speech_density.annotate --report report.json --group meeting-01 \
  --model qwen3-4b-instruct-2507 -o meeting-labels.jsonl
```

## 3. 复核标注

对应上述四个分句，期望输出如下。文本和顺序始终取自输入，教师只返回编号、类别和重复引用。每个会话单独编号，从 0 开始。

```json
{"group":"meeting-01","items":[{"text":"昨日签约五家客户","kind":"fact","duplicate_of":null},{"text":"建议下周逐一回访","kind":"opinion","duplicate_of":null},{"text":"昨天签约的客户共五家","kind":"fact","duplicate_of":0},{"text":"挺好的","kind":"other","duplicate_of":null}],"teacher":"qwen3-4b-instruct-2507"}
```

| 字段值 | 判断依据 |
| --- | --- |
| `fact` | 可核查的陈述，如具体指标、事件和明确承诺。标注不核实真假。 |
| `opinion` | 具体建议、方案，或有依据的判断。 |
| `other` | 寒暄、填充、泛泛赞同、不含具体建议的提问。 |
| `duplicate_of` | 同一事实或观点的改写指向更早的分句编号，并继承其类别。新内容填 `null`。校验时，若教师指向此前的 `other`，当前项也归为 `other`，引用清为空值 `null`。 |

教师可能误判。重点复核数字、时间、主体或否定发生变化的句子，以及跨说话人的同义复述。用独立会话做评估，避免同一段对话出现在训练和验证两侧。自动标签不能代替人工评测。

## 上下文和隐私

- 默认每次最多 16 句，下一批最多带回上一个窗口末尾的 8 句。每次请求最多含 2048 个原文字符，历史部分不超过 1024 个字符。较远的重复可能漏掉。可用 `--window 32` 调整总句数上限，允许 2 到 64。若服务上下文不足，可减小窗口。网络超时默认 180 秒，可用 `--timeout 300` 延长。
- 默认直连 `http://127.0.0.1:11435/v1/chat/completions`。可用 `--base-url http://127.0.0.1:1234/v1` 指向其他本机服务。客户端不跟随重定向。
- 默认遇到无效标注就终止。示例中的可选参数 `--retry-invalid` 允许在标注 JSON、条数、编号、类别或重复引用校验失败时，带上校验原因，向同一服务重发当前窗口一次。再次失败就终止，整次任务不写出文件。连接错误、HTTP 错误和响应截断不重试。启用此选项可能增加调用费用。
- 只有显式指定 `--base-url https://受信任的服务域名/v1` 和 `--allow-remote` 才会向远端发送数据。请求包含分句原文、编号、历史类别、提示词和模型名，不附带录音、说话人字段或会话标识。**原文本身可能包含隐私。** 远程使用前请脱敏并确认服务方的数据处理条款和费用。
- 服务需要密钥时，用密钥管理器为本次命令设置 `SPEECH_DENSITY_TEACHER_KEY`。它会作为 Bearer 凭据发送到指定的教师服务，包括本机服务。用完请清除此变量。生成的 JSONL 含完整原文，请保存在受限目录并避免提交到代码仓库。
