import queue
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd


@dataclass
class AudioFrame:
    pcm16_bytes: bytes
    t_capture: float  # perf counter timestamp


class MicrophoneStreamer:
    """
    Captures mono PCM16 audio frames from microphone using sounddevice.
    Produces frames into a thread-safe queue.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        channels: int = 1,
        frame_ms: int = 20,
        device: Optional[int] = None,
        max_queue: int = 200,
    ):
        if channels != 1:
            raise ValueError("This implementation assumes mono input (channels=1).")

        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_ms = frame_ms
        self.blocksize = int(round(sample_rate * (frame_ms / 1000.0)))
        if self.blocksize <= 0:
            raise ValueError("Invalid blocksize computed from frame_ms/sample_rate.")

        self.device = device
        self.q: "queue.Queue[AudioFrame]" = queue.Queue(maxsize=max_queue)
        self._stream: Optional[sd.InputStream] = None

    def start(self) -> None:
        def callback(indata, frames, time_info, status):
            # indata: numpy array with dtype int16 if configured
            if status:
                # Drop status to stderr-like behavior; main thread can also log if needed
                # Avoid heavy printing here to keep callback real-time safe
                pass

            # Ensure mono int16
            data = indata
            if data.ndim == 2 and data.shape[1] == 1:
                data = data[:, 0]
            data = np.asarray(data, dtype=np.int16)

            try:
                self.q.put_nowait(AudioFrame(pcm16_bytes=data.tobytes(), t_capture=time.perf_counter()))
            except queue.Full:
                # If queue is full, drop frame to preserve real-time behavior
                pass

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=self.blocksize,
            device=self.device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None
