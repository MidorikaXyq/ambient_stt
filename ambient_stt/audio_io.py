import queue
import time
import wave
from dataclasses import dataclass
from io import BytesIO
from typing import Optional, Iterator

import numpy as np
import sounddevice as sd

from .config import AudioConfig


@dataclass
class AudioChunk:
    wav_bytes: bytes
    mono_pcm_i16: np.ndarray   # shape (frames,)
    start_time: float          # monotonic seconds
    end_time: float            # monotonic seconds


def pcm_to_wav_bytes(pcm_i16_mono: np.ndarray, sample_rate: int) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16_mono.tobytes())
    return buf.getvalue()


class MicrophoneChunker:
    """
    连续录音 -> 重叠分块。
    设计点：
      - rolling buffer 保存最近一段 int16 PCM
      - 每 hop 发一个 chunk（chunk_seconds 长度，带 overlap）
    """
    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stream: Optional[sd.InputStream] = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            # 可在这里打印 status
            pass
        self._q.put(indata.copy())

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            dtype=self.cfg.dtype,
            callback=self._callback,
            device=self.cfg.device,
            blocksize=0,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def chunks(self) -> Iterator[AudioChunk]:
        chunk_frames = int(self.cfg.chunk_seconds * self.cfg.sample_rate)
        hop_frames = int((self.cfg.chunk_seconds - self.cfg.overlap_seconds) * self.cfg.sample_rate)
        if hop_frames <= 0:
            raise ValueError("overlap_seconds must be smaller than chunk_seconds")

        rolling = np.zeros((0, self.cfg.channels), dtype=np.int16)

        while True:
            block = self._q.get()  # (frames, channels)
            if block.dtype != np.int16:
                block = (block * 32767.0).astype(np.int16)

            rolling = np.concatenate([rolling, block], axis=0)

            while rolling.shape[0] >= chunk_frames:
                now = time.monotonic()
                end_time = now
                start_time = end_time - self.cfg.chunk_seconds

                chunk_pcm = rolling[-chunk_frames:, :]  # newest chunk
                mono = chunk_pcm[:, 0].copy()
                wav_bytes = pcm_to_wav_bytes(mono, self.cfg.sample_rate)

                yield AudioChunk(
                    wav_bytes=wav_bytes,
                    mono_pcm_i16=mono,
                    start_time=start_time,
                    end_time=end_time,
                )

                # advance by hop (keep overlap)
                rolling = rolling[hop_frames:, :]
