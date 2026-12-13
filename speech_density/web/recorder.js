// Runs on the audio thread. Deliver one-second packets, plus the final partial one.
const RATE = 16000;

class MonoRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.packet = new Float32Array(RATE);
    this.position = 0;
    // The audio thread must respect the user's limit even when browser timers are throttled.
    this.remaining = Math.round(Math.min(3600, options.processorOptions.maxSeconds) * RATE);
    this.unacked = 0;
    this.weight = 0;
    this.sum = 0;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data === "stop") this.finish();
      if (data === "ack") this.unacked--;
    };
  }

  sendPacket() {
    const chunk = this.packet.subarray(0, this.position);
    this.port.postMessage(chunk, [chunk.buffer]);
    this.position = 0;
    this.unacked++;
  }

  finish() {
    if (this.stopped) return;
    this.stopped = true;
    if (this.position) this.sendPacket();
    this.port.postMessage(null);
  }

  process(inputs) {
    if (this.stopped) return false;
    const channel = inputs[0][0];
    if (!channel) return true;

    // Average the pre-filtered samples over output periods. Integer time units
    // preserve the fractional input sample crossing each boundary at 44.1 kHz.
    for (const sample of channel) {
      let width = RATE;
      while (width > 0) {
        const take = Math.min(width, sampleRate - this.weight);
        this.sum += sample * take;
        this.weight += take;
        width -= take;
        if (this.weight < sampleRate) continue;
        this.packet[this.position++] = this.sum / sampleRate;
        this.sum = this.weight = 0;
        if (--this.remaining <= 0) {
          this.finish();
          return false;
        }
        if (this.position < RATE) continue;
        this.sendPacket();
        // Bound the queue even if the browser's main thread has stalled.
        if (this.unacked >= 12) {
          this.stopped = true;
          this.port.postMessage("overflow");
          return false;
        }
        this.packet = new Float32Array(RATE);
      }
    }
    return true; // The output is silent, preventing microphone feedback.
  }
}

registerProcessor("mono-recorder", MonoRecorder);
