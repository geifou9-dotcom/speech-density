"""On-device transcription and online speaker clustering for mono 16 kHz PCM."""

import threading

import numpy as np
import sherpa_onnx

from . import models

RATE = 16_000
_WINDOW = 512
_PREROLL = 5 * _WINDOW  # Warm up VAD with 160 ms silence for clips starting mid-speech.
_MAX_ACTIVE = 188  # 6.016 s after VAD activation, before transport and inference.
_MIN_CLIP = RATE // 4


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


class _Speakers:
    """Session-local cosine clustering. Keep only one centroid per voice."""

    def __init__(self) -> None:
        self.centers: list[np.ndarray] = []
        self.last = 1

    def assign(self, voice: np.ndarray, seconds: float) -> int:
        best = 0
        if self.centers:
            scores = np.asarray(self.centers) @ voice
            best = int(np.argmax(scores))
            # Very short interjections have unreliable embeddings.
            if seconds < 0.9 and scores[best] < 0.4:
                return self.last
            threshold = 0.48 if seconds >= 2 else 0.38
            if scores[best] < threshold:
                best = len(self.centers)
        if best == len(self.centers):
            self.centers.append(voice)
        elif seconds >= 1.5:
            self.centers[best] = _unit(0.8 * self.centers[best] + 0.2 * voice)
        self.last = best + 1
        return self.last


class Engine:
    """Share heavyweight models across sessions, serializing native inference."""

    def __init__(self) -> None:
        if not models.ready():
            raise RuntimeError("请先运行 python -m speech_density.models 下载或修复语音模型")
        self._lock = threading.Lock()
        root = models.directory()
        self._vad_path = str(root / "silero_vad.onnx")
        self._asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(root / "model.int8.onnx"),
            tokens=str(root / "tokens.txt"),
            language="auto",
            use_itn=False,  # Keep spoken numbers so Chinese unit counts are stable.
            num_threads=2,
        )
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(root / "speaker.onnx"))
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def session(self) -> "Session":
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = self._vad_path
        config.silero_vad.min_silence_duration = 0.35
        config.silero_vad.max_speech_duration = 5.0
        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=16)
        return Session(self, vad)

    def _embed(self, samples: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise RuntimeError("音频过短，无法提取说话人特征")
        return _unit(np.asarray(self._extractor.compute(stream)))

    def _split(self, samples: np.ndarray) -> list[np.ndarray]:
        """Check for a change of voice even when there was no clear pause."""
        width = int(1.5 * RATE)
        if len(samples) < 2 * width:
            return [samples]
        first = self._embed(samples[:width])
        last = self._embed(samples[-width:])
        if first @ last >= 0.34:
            return [samples]

        # Find the most dissimilar adjacent windows, then a quiet seam nearby.
        def similarity(i: int) -> float:
            return float(self._embed(samples[i - width : i]) @ self._embed(samples[i : i + width]))

        positions = range(width, len(samples) - width + 1, RATE // 3)
        cut = min(positions, key=similarity)
        radius = RATE // 5
        frame = RATE // 50
        neighborhood = samples[cut - radius : cut + radius].reshape(-1, frame)
        quiet = int(np.argmin(np.sum(neighborhood**2, axis=1)))
        cut = cut - radius + quiet * frame + frame // 2
        return [samples[:cut], samples[cut:]]

    def transcribe(self, samples: np.ndarray, start: int, speakers: _Speakers) -> list[dict]:
        turns = []
        with self._lock:
            for clip in self._split(samples):
                stream = self._asr.create_stream()
                stream.accept_waveform(RATE, clip)
                self._asr.decode_stream(stream)
                text = stream.result.text.strip()
                end = start + len(clip)
                if text and any(ch.isalnum() for ch in text):
                    speaker = speakers.assign(self._embed(clip), len(clip) / RATE)
                    turns.append(
                        {
                            "start": start / RATE,
                            "end": end / RATE,
                            "speaker": speaker,
                            "text": text,
                        }
                    )
                start = end
        return turns


class Session:
    """Pass ordered float32 chunks to feed(), then flush with final=True once."""

    def __init__(self, engine: Engine, vad: sherpa_onnx.VoiceActivityDetector):
        self._engine = engine
        self._vad = vad
        self._speakers = _Speakers()
        self._tail = np.zeros(_PREROLL, dtype=np.float32)
        self._active = 0
        self._total = 0
        self._closed = False

    def _drain(self) -> list[dict]:
        turns = []
        while not self._vad.empty():
            # front is only valid until the next call on this VAD instance.
            segment = self._vad.front
            offset = segment.start - _PREROLL
            start = max(0, offset)
            samples = np.array(segment.samples, dtype=np.float32)[
                start - offset : self._total - offset
            ]
            self._vad.pop()
            if len(samples) >= _MIN_CLIP:
                turns.extend(self._engine.transcribe(samples, start, self._speakers))
        return turns

    def feed(self, pcm: np.ndarray, final: bool = False) -> list[dict]:
        if self._closed:
            raise ValueError("本次语音分析已结束")
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("输入应为单声道且采样值必须有限")
        self._total += len(pcm)
        data = np.concatenate((self._tail, pcm))
        if final and len(data) % _WINDOW:
            data = np.pad(data, (0, -len(data) % _WINDOW))
        stop = len(data) // _WINDOW * _WINDOW
        self._tail = data[stop:].copy()
        turns = []
        for pos in range(0, stop, _WINDOW):
            self._vad.accept_waveform(data[pos : pos + _WINDOW])
            self._active = self._active + 1 if self._vad.is_speech_detected() else 0
            # Native max_speech_duration only relaxes the silence threshold.
            if self._active >= _MAX_ACTIVE:
                self._vad.flush()
                self._active = 0
            if not self._vad.empty():
                turns.extend(self._drain())
        if final:
            self._closed = True
            self._vad.flush()
            turns.extend(self._drain())
        return turns
