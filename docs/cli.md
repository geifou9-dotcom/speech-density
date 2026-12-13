# 选段与定时分析本地文件

按 [快速开始](../README.md) 安装项目并下载语音模型。命令行读取文件还需要 [FFmpeg](https://ffmpeg.org/download.html)，可用 `ffmpeg -version` 检查。无需启动网页服务。

## 手动选择片段

```sh
# 从第 90.5 秒分析到第 150 秒，将结果写入新文件
python -m speech_density.analyze "周会.m4a" --start 90.5 --end 150 -o report.json

# 分析整段，输出到终端
python -m speech_density.analyze "周会.mp3"

# 从第 60 秒开始，使用自己训练的评分模型
python -m speech_density.analyze recording.wav --start 60 --model density-model.json
```

- 输入为本地文件，支持 WAV、MP3、M4A、FLAC、OGG、WebM、MP4 等常见格式。只读取第一条音轨，禁止网络协议和播放列表。建议使用来源可信的文件和更新过的 FFmpeg。
- 时间单位为秒，可带小数。`--end` 是原文件上的结束位置，省略时读取至文件末尾。超过文件长度时以实际读到的音频为准。压缩音频的定位精度取决于格式和索引。
- 音频按两秒一块解码为 16 kHz 单声道，持续更新同一会话的说话人编号。编号只对本次分析有效。报告在结束后统一输出。
- 默认输出 UTF-8 终端环境下可直接读取的 JSON。`-o` 或 `--output` 写入 UTF-8 文件，需要已有目录且不会覆盖同名文件。解码失败或所选时段没有音频样本会返回非零退出码。若有音频但没检测到有效发言，`segments` 为空。
- `segments` 包含发言原文、说话人编号、起止时间和评分。时间相对所选片段起点，`offset + segments[i].start` 即原文件中的起始秒数。`speakers` 按编号汇总，`overall` 汇总整场发言，`method` 标明评分方法。安装中文语义编码器时，另有 `semantic` 对象，详见[语义密度](semantics.md)和[表达密度](scoring.md)。
- 自动转写可能漏字或误识别数字，说话人也可能被错误拆分或合并。对重要内容请回听原音核实。

## 每天分析一次已有录音

以 Linux 用户的 `crontab -e` 为例，下面的任务每天按系统时区在 18:30 读取已录完的 `meeting.wav` 前 15 分钟。请先替换项目、输入和报告路径，并在该用户下安装模型、建好报告目录。任务仅分析文件，不会开启麦克风。

```cron
PATH=/usr/local/bin:/usr/bin:/bin
30 18 * * * umask 077 && /home/me/speech-density/.venv/bin/python -m speech_density.analyze /home/me/audio/meeting.wav --end 900 -o "/home/me/reports/meeting-$(date +\%Y\%m\%d).json"
```

先手动运行一遍分析命令确认能找到 FFmpeg 和模型。`date` 中对百分号的转义是 crontab 语法，直接在终端执行时请去掉反斜杠。报告含转写文本，录音及分析前应取得所有参与者同意，并限制报告目录权限。
