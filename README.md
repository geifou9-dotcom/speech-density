# 声析 · Speech Density

把一段对话拆成每个人的发言，看看有限时间里传达了多少新内容。适合复盘会议、练习汇报，或对比同一段讲解的不同版本。

[快速开始](#快速开始) · [评分与训练](docs/scoring.md) · [语音模型与许可](docs/audio.md) · [命令行与定时任务](docs/cli.md)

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

打开 [http://127.0.0.1:3000](http://127.0.0.1:3000)。首次下载约 192 MB 的语音模型并校验 SHA-256，安装后可离线运行。跳过模型下载也能回放示例、校对文本并查看评分。遇到下载问题请看[模型安装说明](docs/audio.md)。

## 使用方式

| 目标 | 操作 |
| --- | --- |
| 选取已有音频 | 选择「导入音频」，拖动波形或填起止秒数，支持试听。可以立即分析，也可勾选「定时分析这段音频」。 |
| 实时分析 | 选择「开始监听」，设置时长并授权麦克风。每秒送入音频，停顿或连续讲话约 6 秒后分段更新。实际延迟还包含推理时间。 |
| 定时采集 | 选择「定时监听」，填写设备本地的开始时间与时长。首次使用时需在场授权麦克风。可提前取消或随时停止。 |
| 复核结果 | 按说话人筛选，点击转写文字回听。用笔形按钮修改转写或调整说话人，保存后重新算分。 |
| 保存与标注 | 导出 TXT 转写、JSON 完整报告或 JSONL 人工标注模板。时间戳相对于选段起点，JSON 的 `offset` 记录原文件起始秒数。 |

网页一次分析最长 60 分钟，文件不超过 150 MB。定时任务为一次性，需保持页面打开、设备唤醒。关闭或刷新页面会清除任务，晚于计划时间超过 30 秒会跳过。浏览器会在内存中解码整个文件，长录音或周期任务建议用[命令行与系统定时器](docs/cli.md)。

安装 FFmpeg 后，也可直接用命令行选段。下面的命令将分析原文件第 10 至 30 秒。

```sh
python -m speech_density.analyze speech_density/web/demo.mp3 --start 10 --end 30 -o report.json
```

## 分数代表什么

默认规则根据**内容语速、内容占比和词组新颖度**估算表达密度。语速有封顶，填充词、近期重复片段会降低得分。例如同样说 10 秒，一段带具体进展的汇报可得到 77 分，换成多次重复的表述后为 20 分。[查看原文、公式与可复算示例](docs/scoring.md)。

| 等级 | S | A | B | C | D |
| --- | --- | --- | --- | --- | --- |
| 分数 | 90–100 | 75–89 | 60–74 | 40–59 | 0–39 |

- 支持按发言、按人、按整场查看。每人分数合并其转写与发言时长后重算，忽略片段间的静音。
- 短于 8 秒或不足 20 个单位的结果标为短样本。短于 1 秒或不足 4 个单位暂不评分。
- 评分以中英文为主。系统无法验证事实、识别所有同义反复或判断表达对听众的价值。请勿据此给人定性或考核绩效。
- Silero VAD 分段，SenseVoiceSmall 转写，CAM++ 特征做会话内在线聚类。每场重新以「说话人 1、2…」编号。多人抢话、相似声线、转写漏掉语气词和数字误识别都会影响评分。

## 可选的小模型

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

项目代码采用 [MIT 许可证](LICENSE)。模型单独下载，适用各自的许可条款。转写使用 Alibaba Group 的 SenseVoiceSmall。权重来源、上游许可和合成样例出处见[语音说明](docs/audio.md)。
