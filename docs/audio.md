# 语音模型与说话人区分

## 首次安装

按[快速开始](../README.md)安装 Python 依赖，在同一个虚拟环境中运行

```sh
python -m speech_density.models --audio-only
```

这条命令从 [sherpa-onnx 的 GitHub Releases](https://github.com/k2-fsa/sherpa-onnx/releases) 下载约 192 MB 的文件，并校验 SHA-256。安装后约占 269 MB，解压期间建议至少留出 500 MB 可用空间。重复执行会跳过校验通过的模型。安装完成后，语音推理使用 CPU，支持离线运行。

默认缓存目录为 `~/.cache/speech-density`。如需更换目录，在下载和启动应用前为同一个用户设置环境变量。例如在 Linux 或 macOS 终端执行

```sh
export SPEECH_DENSITY_MODEL_DIR="$HOME/models/speech-density"
python -m speech_density.models --audio-only
```

Windows PowerShell 中可用 `$env:SPEECH_DENSITY_MODEL_DIR = "$HOME\models\speech-density"`。离线设备可以从联网设备复制整个缓存目录，使用相同的项目版本启动。若模型下载中断，可直接重新运行安装命令。若出现校验失败，先检查代理和上游文件是否有变更，保留校验步骤。

## 模型来源与许可

项目代码的 MIT 许可证仅覆盖项目代码。以下预训练权重由用户单独下载。请在使用、修改或再分发前查阅各自的协议，并保留相应署名。

| 环节 | 上游模型与许可 | 所用发行文件 |
| --- | --- | --- |
| 语音活动检测 | [Silero VAD](https://github.com/snakers4/silero-vad)，[MIT](https://github.com/snakers4/silero-vad/blob/master/LICENSE) | [silero_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| 语音转写 | Alibaba Group / FunAudioLLM 的 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)，[FunASR 模型开源协议](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) | [2024-07-17，INT8](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2) |
| 说话人特征 | [3D-Speaker CAM++ 中英文模型](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced)，模型卡标注 Apache 2.0 | [CAM++ ONNX](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx) |

推理库使用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)。固定的文件路径和摘要见 [models.py](../speech_density/models.py)。

## 一段声音如何变成发言记录

1. 音频以 16 kHz 单声道送入语音检测器。先用 160 毫秒静音预热，返回的时间戳已扣除这段静音。静音约 350 毫秒通常触发一次转写。连续讲话约 5 秒后更积极地寻找停顿，连续检测到语音约 6 秒后强制分段。端到端延时还包括客户端分块、传输、排队和 CPU 推理时间。
2. 对至少 3 秒的片段，比较首尾各 1.5 秒的说话人向量。如果余弦相似度低于 0.34，找出相邻窗口差异最大的位置，在附近低能量处再切一次。这一步只能发现部分没有明显停顿的换人情况。
3. SenseVoiceSmall 自动检测语言并转写。关闭逆文本规范化，尽量保留如“三百”这样的原始说法，输出可能不带标点。当前[信息密度算法](scoring.md)主要面向中文和英文。
4. CAM++ 为每段有效发言提取向量。按余弦相似度匹配本次会话的说话人中心。至少 2 秒的片段使用 0.48 的匹配阈值，较短的片段使用 0.38。低于阈值时新建编号。小于 0.9 秒且匹配不确定的插话优先沿用上一位。至少 1.5 秒的已匹配发言以 20% 的权重更新中心。

这些阈值是初始经验值。多人抢话、环境噪声、远场回声和声线相近都可能导致说话人合并或拆分，短回应也可能被漏掉。转写可能省略语气词、误认数字或在长句边界漏字，影响评分。建议回听关键片段并核对转写、分人结果。当前实现不分离同时说话的声源。

每次分析独立编号，从 1 开始。说话人向量只在该会话的处理进程内存中使用，不跨会话匹配，也不推断真实身份。浏览器音频会发送给所连接的服务进程，处理敏感内容时请在自己的电脑上运行并连接本机服务。请先征得所有参与者同意，妥善保管含有发言内容的报告。

## 验证

安装开发依赖后运行 `python -m pytest tests/test_audio.py -q`。单元测试检查模型校验与修复、持续讲话的分段、尾帧时间戳和编号隔离。本地已装语音模型及 FFmpeg 时，还会解码仓库内的双人合成示例，验证分段顺序、说话人编号和部分转写。这个检查无法代表真实会议的识别准确率。

## 示例音频

[产品周会](../speech_density/web/demo.mp3) 是一段约 32 秒的原创虚构对话，用 [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) 的 `zf_001` 和 `zm_010` 两种合成音色在本机生成。合成模型采用 Apache 2.0 许可证，使用 [sherpa-onnx 的量化版本](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2)。仓库不包含模型权重。

启动页面使用[生成原稿和计时](../speech_density/web/demo.json)计算示例分数。将同一个 MP3 导入页面会重新运行语音模型，转写和分段可能与原稿不同。例如“新版”可能识别成“心版”。这段录音只有清晰、无重叠的普通话，无法评估嘈杂会议或口音较重的情况。
