# 声析 · Speech Density

会议里有多少独立事实、具体建议和换了说法的重复内容？声析在本机转写、区分说话人，逐段标出新要点，点击重复旁的时间即可回听原句。

**v0.5** 可以追溯观点的依据。点击「理由」或「证据」查看原话，带音频的报告还可以回听。模型会对照主体、条件和行动状态，区分“建议周五发布”“已决定周五发布”和“周五已发布”。可以逐句改正标签并在本机重训。

[快速开始](#快速开始) · [观点依据与评测](docs/reasoning.md) · [语义校对](docs/context.md) · [合成语料与交叉标注](docs/corpus.md) · [语音模型与许可](docs/audio.md) · [命令行与定时任务](docs/cli.md)

![声析工作台，展示双人波形、分段转写和每位说话人的评分](docs/workbench.png)

图中使用[双人合成音频](speech_density/web/demo.mp3)和[带时间戳的原稿](speech_density/web/demo.json)。在页面导入这个 MP3 可以测试实际的语音识别效果。

## 快速开始

推荐使用 Python 3.12 和近期版本的 Chrome 或 Edge。CPU 即可运行，无需 API 密钥。

```sh
git clone https://github.com/geifou9-dotcom/speech-density.git
cd speech-density
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m speech_density.models
python -m speech_density
```

Windows PowerShell 中将激活命令换为 `.\.venv\Scripts\Activate.ps1`。部分系统需要用 `python3` 创建虚拟环境。

打开 [http://127.0.0.1:3000](http://127.0.0.1:3000)。首次下载约 216 MB 的模型并校验 SHA-256，之后可离线运行。从 v0.2 至 v0.4 升级只需更新代码、重新安装并重启服务。已装 v0.1 的用户更新代码并重新执行 `python -m pip install .` 后，运行 `python -m speech_density.models --semantic-only` 即可补齐约 24 MB 的[语义编码器](docs/encoder.md)。跳过模型下载仍能回放示例、校对文本并查看表达分。

只想试用语义分析时，可以仅安装语义编码器并启动网页，点击「文本试算」，输入中文发言和实际时长。也可以直接切换同义复述、建议与决定、数字与单位、因果判断和观点依据五组示例。

## 使用方式

| 目标 | 操作 |
| --- | --- |
| 选取已有音频 | 选择「导入音频」，拖动波形或填起止秒数，支持试听。可以立即分析，也可勾选「定时分析这段音频」。 |
| 实时分析 | 选择「开始监听」，设置时长并授权麦克风。每秒送入音频，停顿或连续讲话约 6 秒后分段更新。实际延迟还包含推理时间。 |
| 定时采集 | 选择「定时监听」，填写设备本地的开始时间与时长。首次使用时需在场授权麦克风。可提前取消或随时停止。 |
| 复核结果 | 按说话人筛选，点击转写文字回听。用笔形按钮修改转写或调整说话人，保存后重新算分。 |
| 修改标签 | 分析结束后点击分句类别。可以修改角色、指定复述原句、恢复模型标注。先校对原文与说话人，避免重新分析时丢失已改标签。 |
| 保存与标注 | 导出 TXT 转写、JSON 完整报告、JSONL 表达评分模板或全场语义训练标注。时间戳相对于选段起点，JSON 的 `offset` 记录原文件起始秒数。 |

网页一次分析最长 60 分钟，文件不超过 150 MB。定时任务为一次性，需保持页面打开、设备唤醒。关闭或刷新页面会清除任务，晚于计划时间超过 30 秒会跳过。浏览器会在内存中解码整个文件，长录音或周期任务建议用[命令行与系统定时器](docs/cli.md)。

安装 FFmpeg 后，也可直接用命令行选段。下面的命令将分析原文件第 10 至 30 秒。

```sh
python -m speech_density.analyze speech_density/web/demo.mp3 --start 10 --end 30 -o report.json
```

## 分数代表什么

**语义密度**同时显示每分钟新增要点和加权信息量。首次出现的事实计 1.0，决定或承诺计 1.2，判断或因果解释计 1.1，具体建议计 0.8，其他和重复计 0。这组权重是经验设定。复述通常只给第一次陈述记分，两个说话人各自承诺会尽量分开计算。[查看公式与重复判定](docs/reasoning.md)。

**观点依据**是实验性提示。比如「2/3」表示系统在 3 条独立判断或建议中，为 2 条找到了可能的理由或证据。引用可能出错或遗漏，不影响评分。打开「文本试算」中的「观点依据」即可试用。

**表达密度**根据内容语速、内容占比和词组新颖度估算，填充词和近期重复片段会降低得分。[查看公式与示例](docs/scoring.md)。

| 等级 | S | A | B | C | D |
| --- | --- | --- | --- | --- | --- |
| 分数 | 90–100 | 75–89 | 60–74 | 40–59 | 0–39 |

- 支持按发言、按人、按整场查看。每人分数合并其转写与发言时长后重算，忽略片段间的静音。
- 短于 8 秒或不足 20 个单位的结果标为短样本。短于 1 秒或不足 4 个单位暂不评分。
- 语义密度主要面向中文，表达密度支持中文和英文。事实标签只表示可以核查，系统没有验证真伪。提问、澄清和必要的重复也可能对听众有价值。请勿据此给人定性或考核绩效。
- Silero VAD 分段，SenseVoiceSmall 转写，CAM++ 特征做会话内在线聚类。每场重新以「说话人 1、2…」编号。多人抢话、相似声线、转写漏掉语气词和数字误识别都会影响评分。

## 训练本地语义模型

发布包已带[本地权重](speech_density/reasoning-v1.json)，无需自行训练。想适配特定场景时，先获得授权，复核整场语义标签并导出。下面示例把一场已复核的对话加入训练，并留出另一场独立评估。需要克隆或下载项目源码，在仓库根目录运行。

```sh
python -m speech_density.train_reasoning --reviewed meeting.jsonl --holdout unseen.jsonl -o my-value.json
python -m speech_density.evaluate unseen.jsonl --model my-value.json
SPEECH_DENSITY_VALUE_MODEL=./my-value.json python -m speech_density
```

本版训练输入共 12,489 句，包含 10,800 句[多场景合成语料](corpus/mandarin.jsonl)、1,342 句合成对话及来自 23 场公开活动的 [347 句逐字稿](docs/field-training.md)。沿用 v0.4 对 144 个争议句对的[多模型复核](corpus/adjudicated.jsonl)。本轮新增材料由 Codex 单独标注，未做人工复标。

**在独立留出的 12 场公开会议逐字稿上**，与 v0.4 相比，五类角色宏 F1 从 0.383 升至 0.523。14 处复述两版都只命中 4 处，误报从 34 处降至 15 处。在另一套新合成对话上，角色识别有所改善，复述定位 F1 从 0.655 降至 0.593，41 处依据中仅 6 处准确定位。请结合原话复核。[查看全部数据、局限与复现步骤](docs/reasoning.md#评测结果)

## 自定义表达密度权重（可选）

在工作台导出人工标注模板，按场景独立打分。训练程序用五个可解释特征拟合岭回归，按会话留出验证组，对比默认规则与模型的平均绝对误差。训练仅改变评分权重。

```sh
# 先用随附的合成标签跑通流程
python -m speech_density.train examples/ratings.demo.jsonl --output density-model.json
# 在 Linux 或 macOS 上用训练结果启动
SPEECH_DENSITY_MODEL=./density-model.json python -m speech_density
```

示例标签仅演示程序。默认分数尚未用真实会议的人工评价校准。请用你获准使用的独立会话标注验证，再决定是否启用。详见[标注格式、分组验证与 Windows 配置](docs/scoring.md)。

## 隐私与部署

录音和分析前请获得所有参与者的同意。浏览器会把选段或麦克风音频发送给**当前连接的服务**。默认只监听本机回环地址，服务端不保存录音和跨会话声纹。页面保留当前会话供回放，开始新会话前请导出需要保留的结果。

本项目面向单人本机使用，没有内置登录。请勿直接暴露到公网。远程部署时应在受信环境中配置 HTTPS、访问控制及 WebSocket 转发。若代理重写 Host，可设置 `SPEECH_DENSITY_ORIGIN` 为完整可信来源，如 `https://example.org`。请妥善保护报告和标注，勿将真实录音、转写或密钥提交到仓库。

## 开发与测试

```sh
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -q
```

测试默认不联网。已安装模型和 FFmpeg 时，会额外运行合成双人音频的真实推理测试。浏览器端的完整检查需要启动本机服务、安装语音模型和 FFmpeg，再从另一个终端运行以下命令。

```sh
python -m pip install playwright
python -m playwright install chromium
python scripts/browser_smoke.py
```

也可用 `--chromium` 指定现有 Chromium 路径。脚本用合成录音模拟麦克风，检查选段、分人、校对、导出、定时和停止操作。欢迎提交可复现的问题、合成测试用例和改进建议。

## 许可证

项目代码、项目生成的合成语料与随包分类器采用 [MIT 许可证](LICENSE)。[公开训练逐字稿](docs/field-training.md)与[公开评测逐字稿](docs/public-corpus.md)原文适用 CC0 1.0。另行下载的模型适用各自的许可条款。转写使用 Alibaba Group 的 SenseVoiceSmall。语义编码使用 BAAI 的 BGE-small-zh-v1.5。详见[语音模型和合成样例](docs/audio.md)、[语义编码器](docs/encoder.md)及[原始教师模型](docs/corpus.md)和[复核模型](docs/context.md#本地复现)。
