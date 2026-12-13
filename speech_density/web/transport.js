const RATE = 16000;

export async function decode(blob) {
  try {
    const decoder = new OfflineAudioContext(1, 1, RATE);
    const audio = await decoder.decodeAudioData(await blob.arrayBuffer());
    if (!audio.length) throw new Error();
    const mono = audio.getChannelData(0);
    if (audio.numberOfChannels > 1) {
      for (let c = 1; c < audio.numberOfChannels; c++) {
        const channel = audio.getChannelData(c);
        for (let i = 0; i < mono.length; i++) mono[i] += channel[i];
      }
      for (let i = 0; i < mono.length; i++) mono[i] /= audio.numberOfChannels;
    }
    return mono;
  } catch {
    throw new Error("浏览器无法解码该音频，请检查文件或转换为 WAV、MP3 后重试。");
  }
}

function pcm16(samples, offset = 0) {
  const view = new DataView(new ArrayBuffer(offset + samples.length * 2));
  for (let i = 0; i < samples.length; i++) {
    const value = Math.round(samples[i] * 32768);
    view.setInt16(offset + i * 2, Math.min(32767, Math.max(-32768, value)), true);
  }
  return view;
}

// The caller owns this URL and should revoke it when replacing the recording.
export function wavURL(samples) {
  const wav = pcm16(samples, 44);
  wav.setUint32(0, 0x52494646); // RIFF
  wav.setUint32(4, wav.byteLength - 8, true);
  wav.setUint32(8, 0x57415645); // WAVE
  wav.setUint32(12, 0x666d7420); // fmt
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true);
  wav.setUint16(22, 1, true);
  wav.setUint32(24, RATE, true);
  wav.setUint32(28, RATE * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  wav.setUint32(36, 0x64617461); // data
  wav.setUint32(40, wav.byteLength - 44, true);
  return URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
}

function stopTracks(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

async function microphone(context, lifetime, maxSeconds) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true },
    });
  } catch (error) {
    if (error.name === "NotAllowedError") throw new Error("请允许此页面使用麦克风后重试。");
    if (error.name === "NotFoundError") throw new Error("没有找到麦克风，请检查设备。");
    throw new Error("无法打开麦克风，请检查系统权限或设备占用情况。");
  }
  // Permission prompts can outlive a cancelled request.
  if (lifetime.aborted) {
    stopTracks(stream);
    lifetime.throwIfAborted();
  }
  lifetime.addEventListener("abort", () => stopTracks(stream), { once: true });
  await context.audioWorklet.addModule(new URL("./recorder.js", import.meta.url));
  await context.resume();
  lifetime.throwIfAborted();
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, "mono-recorder", {
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: { maxSeconds },
  });
  if (context.sampleRate > RATE) {
    const filter = context.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 6800;
    source.connect(filter).connect(node);
  } else {
    source.connect(node);
  }
  node.connect(context.destination);
  return { node, stream };
}

// One outstanding packet at a time. A user stop drains the recorder and all
// queued audio before the server flushes its pending VAD/ASR state.
export async function analyze({ samples = null, maxSeconds = 3600, onStart, onProgress, signal }) {
  const live = samples === null;
  signal?.throwIfAborted();
  if (live && (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)) {
    throw new Error("此页面无法使用麦克风，请使用新版浏览器并通过 localhost 或 HTTPS 打开。");
  }
  if (!live && (!samples.length || samples.length > RATE * 3600)) {
    throw new Error("请选择有效的音频片段，最长 60 分钟。");
  }
  const url = new URL("/api/stream", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const context = live ? new AudioContext() : null;
  const lifetime = new AbortController();
  const queue = [];
  let socket, recorder, pending, timer, flushTimer;
  let started = false,
    ended = false,
    finishing = false;
  let count = 0;

  try {
    socket = new WebSocket(url);
    return await new Promise((resolve, reject) => {
      function timeout(message = "语音处理超时，请检查服务或缩短音频。", ms = 60000) {
        clearTimeout(timer);
        timer = setTimeout(() => reject(new Error(message)), ms);
      }

      function pump() {
        if (pending || finishing) return;
        if (live) {
          pending = queue.shift();
          if (!pending && !ended) {
            timeout("未收到麦克风音频，请检查设备并保持页面运行。", 10000);
            return;
          }
        } else if (!ended && count < samples.length) {
          pending = samples.subarray(count, count + RATE * 3);
        }
        finishing = !pending;
        timeout();
        socket.send(finishing ? "finish" : pcm16(pending));
      }

      function stop() {
        if (!started) {
          reject(new DOMException("已取消分析", "AbortError"));
        } else if (live && !ended) {
          stopTracks(recorder.stream);
          recorder.node.port.postMessage("stop");
          flushTimer = setTimeout(() => reject(new Error("麦克风未能正常结束。")), 4000);
        } else {
          ended = true;
          pump();
        }
      }

      async function start() {
        if (live) {
          recorder = await microphone(context, lifetime.signal, maxSeconds);
          const { node, stream } = recorder;
          const track = stream.getAudioTracks()[0];
          if (track.readyState !== "live") throw new Error("麦克风已断开，请检查设备。");
          track.onended = () => reject(new Error("麦克风已断开，录音中止。"));
          node.onprocessorerror = () => reject(new Error("麦克风音频处理异常，请重试。"));
          node.port.onmessage = ({ data }) => {
            if (data === "overflow") {
              reject(new Error("处理速度跟不上录音，已停止。请关闭其他任务或改用文件。"));
              return;
            }
            if (data === null) {
              stopTracks(stream);
              ended = true;
              clearTimeout(flushTimer);
            } else {
              queue.push(data);
            }
            pump();
          };
        }
        started = true;
        onStart?.();
        pump();
      }

      signal?.addEventListener("abort", stop, { once: true, signal: lifetime.signal });
      window.addEventListener(
        "pagehide",
        () => {
          lifetime.abort();
          reject(new DOMException("页面已关闭", "AbortError"));
        },
        { signal: lifetime.signal },
      );
      timeout();
      socket.onerror = socket.onclose = () => reject(new Error("语音服务连接中断，请检查服务和网络。"));
      socket.onmessage = ({ data }) => {
        try {
          const message = JSON.parse(data);
          if (message.error) throw new Error(message.error);
          clearTimeout(timer);
          if (message.type === "ready" && !started) {
            timeout(live ? "麦克风启动超时，请检查录音权限并重试。" : undefined);
            start().catch(reject);
          } else if (message.type === "update" && pending) {
            count += pending.length;
            if (message.processed !== count / RATE) throw new Error("返回的音频进度异常。");
            recorder?.node.port.postMessage("ack");
            onProgress?.(message.processed, message.report, pending);
            pending = null;
            pump();
          } else if (message.type === "done" && finishing) {
            resolve(message.report);
          } else {
            throw new Error("语音服务返回了意外的消息，请刷新页面。");
          }
        } catch (error) {
          reject(error);
        }
      };
    });
  } finally {
    clearTimeout(timer);
    clearTimeout(flushTimer);
    lifetime.abort();
    recorder?.node.port.close();
    context?.close();
    socket?.close();
  }
}
