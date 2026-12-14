# 复现 v0.3 中文合成语料

> 本文保留 v0.3 的数据与复现路径。语义纠错与标签复核见 [v0.4 指南](context.md)。当前模型与评测见 [v0.5 指南](reasoning.md)。

发布文件 [mandarin.jsonl](../corpus/mandarin.jsonl) 含 5,400 个句对、10,800 个中文短句。每个句对都保留生成时的意图和两位教师各自的判断，另有 144 个存在分歧的句对获得第三份判断。原始分数见 [corpus/votes](../corpus/votes/)。

希望在表格中逐句检查时，可下载 [utterances.tsv](../corpus/utterances.tsv)，用 UTF-8 和制表符分隔打开。表头之外有 10,800 行。`index` 为 0 的行是甲句，1 为乙句。复述列仅乙句有值，1 表示重复，0 表示不同。空白表示不适用或该模型没有评阅。五个 `target_角色` 列为分布，总和为 1。`target_repeat` 为加权复述目标，过滤候选前即已计算。具体比例见[训练说明](semantics.md#为什么保留生成意图)。

只想核对发布数据时，运行第一节即可。重跑三位教师才需要下载 GGUF 和编译工具。给自己的录音转写做标注，参见[转写标注指南](annotate.md)。

## 1. 用已发布的分数重建语料

从仓库根目录运行下列命令。复现环境使用 Python 3.12 和 NumPy。后续命令沿用同一个终端中的 `R` 临时目录，每次从头重跑时新建目录。脚本会检查行顺序、分数数量和有限性，拒绝覆盖已有的汇总文件。

```sh
set -e
R=$(mktemp -d)
python -m corpus.labels corpus/votes "$R/rebuilt.jsonl"
cmp corpus/mandarin.jsonl "$R/rebuilt.jsonl"
python -m corpus.export "$R/utterances.tsv"
cmp corpus/utterances.tsv "$R/utterances.tsv"
python - "$R/rebuilt.jsonl" <<'PY'
import json, sys
from collections import Counter
from corpus.generate import generate

with open(sys.argv[1], encoding="utf8") as f:
    rows = [json.loads(line) for line in f]
assert len(rows) == len({r["group"] for r in rows}) == 5400
assert len({s for r in rows for s in r["text"]}) == 10800
assert sum("q4" in r for r in rows) == 144
for actual, source in zip(rows, generate(), strict=True):
    assert all(actual[k] == v for k, v in source.items())
    assert "q4" not in actual or actual["q25"] != actual["q3"]
print(Counter(r["group"].split("-")[0] for r in rows))
PY
```

### 每行如何解读

`group` 是唯一句对标识，`scene` 是场景，`text` 按甲、乙顺序存两句话。`intent`、`q25`、`q3` 和可选的 `q4` 均按 `[甲的类别, 乙的类别, 乙是否完整复述甲]` 排列。缺少 `q4` 表示这个句对没有送交第三位教师。

| 字母 | 类别 | 语义 | 生成时的短句数 |
| --- | --- | --- | ---: |
| A | `evidence` | 可核查的事实、数据或状态 | 3,294 |
| B | `action` | 决定或明确的行动承诺 | 1,730 |
| C | `insight` | 有依据的分析或因果解释 | 1,652 |
| D | `proposal` | 可执行的建议或提议 | 2,080 |
| E | `other` | 提问、寒暄、空泛表达 | 2,044 |

例如，甲说“建议给第一次听的人单开一场古城保护讲座”，乙说“不如就古城保护专门给第一次听的人讲一次”。生成意图为 `["proposal","proposal",true]`。同一话题下，人物、时间、数字或立场改变都可能带来新信息。

## 2. 从模板生成教师输入

[generate.py](../corpus/generate.py) 按顺序调用社区服务与行业、知识分享、日常生活、职场四个生成器，种子分别为 20261213 到 20261216。模板替换场景、对象、数字和时间等，并构造同义改写及措辞近似但含义不同的对照。程序用 NFKC 规范化文本，仅保留字母和数字并转小写，按此键跨模块去重。每个模块保留 1,350 对，最后用种子 20261213 打乱。

这批数据覆盖 38 个场景。按生成意图，1,926 对为完整复述，3,474 对有差异。完整复述要求甲乙类别相同且均有信息。上述统计只描述生成器，教师可给出不同判断。

```sh
python -m corpus.generate "$R"
wc -l "$R/blind.tsv" "$R/intent.jsonl"
```

`intent.jsonl` 保存场景和预设语义。`blind.tsv` 只有标识、甲句、乙句三列。标注程序只把两句话填入提示词，标识用于对齐输出。文件 blind.sha256 记录这次输入的摘要，汇总前会对照重新生成的文本和顺序。修改模板后请用新目录重跑全部教师，避免沿用旧分数。

## 3. 固定推理引擎和模型版本

示例适用于 Linux x86-64 CPU，需有 `curl`、`tar`、`sha256sum` 和支持 C++17 的 `g++`。三个模型合计约 3.39 GB，均采用 Apache-2.0 许可。以下下载固定到具体提交，并校验 SHA-256。编译使用 [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) 的预编译库和[同一提交的头文件](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa)。

| 文件标识 | 教师 | Q4_K_M 权重 | 范围 |
| --- | --- | --- | ---: |
| `q25` | Qwen2.5-0.5B-Instruct | [Qwen 官方](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 5,400 对 |
| `q3` | Qwen3-0.6B | [Unsloth](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) | 5,400 对 |
| `q4` | Qwen3-4B-Instruct-2507 | [Unsloth](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) | 144 对 |

```sh
REV=88405c1afe4557e6e90e078650d94d61a3a568aa
D="$R/llama.cpp-$REV"
L="$R/llama-b13171"
curl -fL -o "$R/src.tar.gz" "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV"
curl -fL -o "$R/bin.tar.gz" https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-x64.tar.gz
echo "6d0d668d61d3fd223a78890ed6685cd412f3c118df8092ec5f45b9fea9c11759  $R/src.tar.gz" | sha256sum --check
echo "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b  $R/bin.tar.gz" | sha256sum --check
tar xzf "$R/src.tar.gz" -C "$R"
tar xzf "$R/bin.tar.gz" -C "$R"
export LD_LIBRARY_PATH="$L"
g++ -std=c++17 -O3 -I"$D/include" -I"$D/ggml/include" corpus/vote.cpp \
  -L"$L" -Wl,-rpath,"$L" -lllama -lggml -lggml-base -o "$L/vote"

curl -fL -o "$R/q25.gguf" https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf
curl -fL -o "$R/q3.gguf" https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf
curl -fL -o "$R/q4.gguf" https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
echo "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  $R/q25.gguf" | sha256sum --check
echo "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a  $R/q3.gguf" | sha256sum --check
echo "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  $R/q4.gguf" | sha256sum --check
```

## 4. 逐个运行教师并汇总

[vote.cpp](../corpus/vote.cpp) 直接读取 GGUF，在本机对下一词元打分。下列命令使用四个 CPU 线程，无需启动聊天服务。标准输出保存原始分数，进度写到标准错误。

```sh
mkdir "$R/votes"
cp "$R/blind.sha256" "$R/votes/"
"$L/vote" "$R/q25.gguf" 4 < "$R/blind.tsv" > "$R/votes/q25.tsv"
"$L/vote" "$R/q3.gguf" 4 < "$R/blind.tsv" > "$R/votes/q3.tsv"
python -m corpus.labels "$R/votes" "$R/disputes.tsv" --disputes
"$L/vote" "$R/q4.gguf" 4 < "$R/disputes.tsv" > "$R/votes/q4.tsv"
python -m corpus.labels "$R/votes" "$R/mandarin.jsonl"
wc -l "$R/votes/"*.tsv "$R/mandarin.jsonl"
cmp corpus/mandarin.jsonl "$R/mandarin.jsonl"
```

### 模型能看到什么

程序把任务说明和六个演示句对作为共享前缀，只计算一次。每批最多 24 个句对，各有独立的序列编号，批次完成后清除前缀之后的缓存。一个句对看不到其他待标注句对。句对内部遵循因果顺序，甲的分类只看甲，乙的分类可见甲乙，最后判断复述关系。程序用 `?` 占据先前答案的位置，不回填任何标签。

每行 TSV 包含标识和 12 个保留四位小数的原始分数（logits），依次为甲的 A–E、乙的 A–E、同义判断的 Y 和 N。程序检查每个候选字母都恰好对应一个词元，直接读取等号后的候选分数。这里没有自由生成、聊天模板或模型间的答案传递。

### 校准与分歧抽样

[labels.py](../corpus/labels.py) 对每个模型分别处理甲、乙、复述三个位置。先在每行减去该位置所有候选的均值，再按列减去跨样本均值并除以总体标准差，选择标准化得分最高的字母。这样可减弱模型偏好某个字母的影响。校准不使用目标标签，得分也未经概率校准。两位小模型各用完整的 5,400 对计算统计量，第三位仅用送交它的 144 对。

只要两位小模型对三个判断中的任何一个意见不同，该句对就进入候选池。程序按“对复述关系是否有分歧”和“生成时是否预设为复述”交叉分成四层，以固定种子从每层抽取 36 对，再打乱交给 `q4`。生成意图参与抽样，教师只接收文本。输出保留每一票及原有分歧，第三位教师的意见没有覆盖前两票。

完整重跑时，CPU 指令集和浮点误差可能改变接近并列的判定，进而影响抽样。若最后一步 `cmp` 发现差异，先比较 `q25.tsv` 和 `q3.tsv`，再核对第三份 TSV 的首列。对不同候选池生成的第三份分数不能按行混用。使用仓库已发布的分数可以跳过推理差异。

## 解读边界

- 模板和词表会重复。即使短句逐字去重，随机拆分后仍可能共享句式。检验泛化时，应另用没见过的场景、句式和经授权的真实会话。
- 两句样本无法覆盖长距离指代、插话、语气、转写错误和多人重叠。事实类别描述表达形式，不能证明内容真实。
- 三位教师同属 Qwen 系列，可能共享偏差。生成意图也可能和实际语义不符。脚本报告的一致数只能反映不同来源是否给出相同判断。第三位只看分层挑选的争议样本，不能据此推断总体准确率。
