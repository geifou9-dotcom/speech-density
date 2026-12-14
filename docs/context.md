# v0.4 · 语义纠错与本地重训

> 本文保留 v0.4 的训练与评测方法。校对和导出操作仍然适用。更新权重、观点依据和独立测试见 [v0.5 指南](reasoning.md)。

分析结束后，点击「分段转写」里任意一个类别标签。比如系统把“我们决定周五上线”归为之前某条建议的重复，选择「独立分句」，把角色改为「决策/承诺」，然后确认重算。新决定会获得 1.2 个加权要点。要合并语义相同的表达，选择「复述前文」，再选更早的原句。复述继承原句类别，贡献为零。

![语义标签校对](review.png)

## 从纠错到训练

1. **先校对原文与说话人。** 修改原文会改变分句编号，修改说话人会改变部分承诺的归属。两者都会触发全场重新分析并清空人工语义校正。已有标注时先导出备份。
2. **逐句检查类别和来源。** 原句改类时对应复述跟着更新。若原句改为其他，系统会尝试把第一条自动复述提升为独立要点。手动建立的引用要求目标有效，必要时需先解除引用。支持恢复单句自动标注或全部恢复。
3. **导出语义训练文件。** 选择「JSONL · 全场语义训练标注」。先核对沿用自动判断的分句，确认已经获得训练授权。即使筛选了单个说话人也导出全场，防止跨人的复述链接丢失。旧的表达密度评分模板不能用于语义重训。
4. **分开保存训练和测试会话。** 同一会议、相邻录音和改写版本放在同一侧。每份文件只用于一种用途。复核完成后，在已安装依赖和语义编码器的仓库根目录运行以下命令。

```sh
python -m speech_density.train_context --reviewed meeting-01.jsonl --reviewed meeting-02.jsonl \
  --holdout unseen.jsonl -o local.json
python -m speech_density.evaluate unseen.jsonl --model local.json
SPEECH_DENSITY_VALUE_MODEL=./local.json python -m speech_density
```

`--reviewed` 将会话加入公开训练集。完整转写或编号重复会被拒绝。`--holdout` 只检查编号、整场文本，以及规范化后至少 8 个字符的原句重合，不参与拟合。不同措辞的近似内容仍需人工排查。评测命令分别输出旧版与自训练模型的结果。只有独立测试符合使用要求后再切换模型。Windows PowerShell 可先设置 `$env:SPEECH_DENSITY_VALUE_MODEL = "./local.json"`。清除环境变量并重启即可恢复默认模型。

JSONL 每行一场会话，分句顺序即引用编号，首句从 0 开始。包含文本、五类角色、三类汇总和引用，不包含音频、声纹及说话人身份。导出的文本本身仍可能包含隐私。请在授权范围内使用并保存在受控目录。工作台不会在后台重训、上传训练文件或自动安装新权重。

```json
{"group":"meeting-01","items":[{"text":"建议周五发版","role":"proposal","kind":"opinion","duplicate_of":null},{"text":"不如星期五上线新版本","role":"proposal","kind":"opinion","duplicate_of":0},{"text":"我们决定周五发版","role":"action","kind":"fact","duplicate_of":null}]}
```

### API

`POST /api/review` 接收与 `/api/report` 相同格式的 turns 以及整场 corrections。每次发送当前仍要保留的全部人工更正，空列表恢复自动判断。各编号为从 0 开始的全场分句编号。每项必须携带原始分句文本，避免对错句应用旧标注。直接更正的分句会标记 `reviewed: true`。当前会话中的其他自动分句也可能因引用关系而更新。

```json
{"turns":[{"start":0,"end":6,"speaker":1,"text":"建议周五发版。我们决定周五发版。"}],"corrections":[{"id":1,"text":"我们决定周五发版。","role":"action","duplicate_of":null}]}
```

编号错误、原文不符或复述链冲突返回 422。没有编码器或使用旧三分类模型时返回 409。文件、实时与定时分析保持原有工作方式。五类角色、语义评分公式及报告的 `semantic_version = 2` 与 [v0.3](semantics.md) 一致。

## 为什么重做标注

v0.3 的两个小型教师对角色的判断一致率仅为 24.3%。其投票在独立评测中没有稳定增益。v0.4 保留同一套原始合成句对，对其中 144 对已经抽出的分歧样本做跨模型复核。

- 复用原 Qwen3-4B-Instruct-2507 的分数。新增 Yi-1.5-9B-Chat 对这 144 对的独立候选词打分，两者只接收中文句子。每款模型、每个答案位置分别按原方案消除候选偏好。
- Codex 另外阅读只有编号和原文的盲表并逐对判断。该复核者曾参与部分生成器开发，存在先验偏差。这些标签未经独立人工确认。
- 两个角色和一个复述关系分别取三方多数票。三种不同角色则该位置训练权重为零。角色不确定、含其他类或复述与角色不一致时跳过关系训练。[复核结果](../corpus/adjudicated.jsonl)保留每一票和弃权值 null。
- 其余 5,256 对保留生成意图，不再混入两款弱教师的软标签。v0.3 的[逐句表格](../corpus/utterances.tsv)留作旧实验的输入记录。新增[多轮训练集](../examples/context.seed.jsonl)含 40 组 320 句和 80 处跨句复述。本版合计输入 11,790 句，过滤规则会使两项任务实际使用的样本数不同。

同一批争议样本中，Yi 9B 和 Qwen3-4B 对 288 个角色的判断有 214 个一致（74.3%），对 144 个复述关系有 127 个一致（88.2%）。原来的 Qwen2.5-0.5B 与 Qwen3-0.6B 在这批样本上分别为 70 个（24.3%）和 72 个（50.0%）。这批数据是根据两个小模型的分歧选取的，不能用来比较各模型总体能力。三方多数票相对原始生成意图改动 8 个角色、4 个复述判断。另有 5 个角色和 37 个关系未使用，后者包含涉及其他类的句对。

[训练代码](../speech_density/train_context.py)复用 512 维本地编码器与两个小型分类器，推理时不需要教师。以多轮句的权重 1 为基准，模板句的角色权重为 0.05，复核后的角色为 0.3。模板句对的关系权重为 0.04，复核后为 0.2。多轮复述正例的权重为 1.55，负例为 1。将字符和二元组重合度的正则化系数调到 4，减轻对字面相似性的过度依赖。五折分组预测、语义冲突检查和 128 句回溯窗口沿用前版。这些是训练选择，类别计分权重未变。

## 本地复现

使用已发布的标注和编码器可以直接重训。无需下载 9B 模型。独立测试文件只用于检查训练重叠以及最终评估。

```sh
python -m speech_density.models --semantic-only
python -m speech_density.train_context --holdout examples/context.eval.jsonl -o trained.json
python -m speech_density.evaluate examples/context.eval.jsonl examples/value.eval.jsonl examples/semantic.eval.jsonl --model trained.json
python -m speech_density.train_context --no-audit -o control.json
python -m speech_density.evaluate examples/context.eval.jsonl --model control.json
python -m corpus.adjudicate corpus/votes rebuilt.jsonl
cmp corpus/adjudicated.jsonl rebuilt.jsonl
```

若需重跑 9B 模型，先按[语料指南](corpus.md)下载并编译标注器，设置 R、L 和 LD_LIBRARY_PATH。直接复用发布的三个 Qwen 原始打分文件和 Codex 复核表即可。下列命令使用 Linux x86-64、四线程和固定版本的 Q4_K_M 量化权重。下载约 5.33 GB。[原模型](https://huggingface.co/01-ai/Yi-1.5-9B-Chat/blob/1a0fc698cf883c4f5c325f026ca79f0ebd9955a5/README.md)与[量化版](https://huggingface.co/bartowski/Yi-1.5-9B-Chat-GGUF/blob/818987823fe7567eb636bd17c49e9a17567e25d8/README.md)均标注 Apache-2.0。

```sh
set -e
mkdir "$R/recheck"
cp corpus/votes/q*.tsv corpus/votes/codex.tsv corpus/votes/blind.sha256 "$R/recheck/"
python -m corpus.labels "$R/recheck" "$R/contested.tsv" --disputes
FILE=Yi-1.5-9B-Chat-Q4_K_M.gguf
REV=818987823fe7567eb636bd17c49e9a17567e25d8
curl -fL -o "$R/$FILE" "https://huggingface.co/bartowski/Yi-1.5-9B-Chat-GGUF/resolve/$REV/$FILE"
echo "9bfda34f9343785f9cfb040dd63a215d0ca8781cb38d5b8825c12e6e1d8230f9  $R/$FILE" | sha256sum --check
"$L/vote" "$R/$FILE" 4 < "$R/contested.tsv" > "$R/recheck/yi.tsv"
python -m corpus.adjudicate "$R/recheck" "$R/rechecked.jsonl"
```

## 评测结果

三套评测使用预先分句的合成中文文本。新增的[独立挑战集](../examples/context.eval.jsonl)在本版开发期间单独编写，共 26 组、235 句、57 条复述。五个角色各 46 至 48 句。旧 222 句和 108 句已有公开结果。三组均未参与训练。

| 数据集 | 模型 | 三分类宏 F1 | 五分类宏 F1 | 复述正确 / 预测 / 总数 | 精确率 | 召回率 | 定位 F1 | 权重 MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 235 句 | v0.3 | 0.8726 | 0.8083 | 26 / 34 / 57 | 0.7647 | 0.4561 | 0.5714 | 0.2047 |
| 235 句 | 不复核争议对 | 0.8846 | 0.8119 | 28 / 39 / 57 | 0.7179 | 0.4912 | 0.5833 | 0.2017 |
| 235 句 | v0.4 | 0.8775 | 0.8032 | 27 / 37 / 57 | 0.7297 | 0.4737 | 0.5745 | 0.2111 |
| 222 句 | v0.3 | 0.9204 | 0.8638 | 34 / 40 / 55 | 0.8500 | 0.6182 | 0.7158 | 0.1437 |
| 222 句 | 不复核争议对 | 0.9264 | 0.8922 | 38 / 50 / 55 | 0.7600 | 0.6909 | 0.7238 | 0.1468 |
| 222 句 | v0.4 | 0.9301 | 0.8923 | 38 / 49 / 55 | 0.7755 | 0.6909 | 0.7308 | 0.1423 |
| 108 句 | v0.3 | 0.9270 | — | 13 / 15 / 18 | 0.8667 | 0.7222 | 0.7879 | — |
| 108 句 | 不复核争议对 | 0.9701 | — | 15 / 18 / 18 | 0.8333 | 0.8333 | 0.8333 | — |
| 108 句 | v0.4 | 0.9701 | — | 15 / 18 / 18 | 0.8333 | 0.8333 | 0.8333 | — |

定位正确要求复述与首次原句的编号均匹配。三套评测合并计算，v0.3 的 89 个预测中 73 个正确，v0.4 的 104 个预测中 80 个正确。共 130 条标注复述，定位 F1 从 0.6667 升至 0.6838。召回率从 56.2% 升至 61.5%，精确率从 82.0% 降至 76.9%。本版能找回更多复述，也更容易把新信息误合并。可在工作台把误判改回独立分句。

新增挑战集上的五分类宏 F1 从 0.8083 小幅下降到 0.8032，复述正确数仅增加 1 条。去掉复核步骤的对照在该集合上定位 F1 较高，在 222 句集合上较低，在 108 句集合上持平。此对照同时移除了复核标签和对应的样本赋权，不能分离二者的影响。没有证据证明跨模型复核在所有场景都能提高准确率。保留测试前确定的训练配置，以便后续收集真实人工标注重新验证。

权重 MAE 是单句预测贡献与预设贡献之差的绝对值均值，越低越好。它衡量模型与既定评分表的一致性。训练、复核和测试均未使用私人录音，指标不代表真实会议中的转写、说话人分离或信息价值判断效果。随附双人 MP3 经过实际转写得到 2 位说话人、6 条广义事实、2 条具体建议和 1 次复述。
