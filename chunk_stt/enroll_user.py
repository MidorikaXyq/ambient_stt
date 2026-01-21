import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from .config import AudioConfig, OpenAIConfig


def record_user_reference(
    out_path: Path,
    seconds: float = 6.0,
    sample_rate: int = 16000,
):
    if not (2.0 <= seconds <= 10.0):
        raise ValueError("Reference clip must be between 2 and 10 seconds.")

    print(f"Recording user reference for {seconds:.1f}s... Please speak naturally.")
    frames = int(seconds * sample_rate)

    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    pcm = audio[:, 0].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    print(f"Saved user reference wav to: {out_path.resolve()}")


def main():
    # 默认写到项目根目录的 user_ref.wav（和 config 对齐）
    cfg = OpenAIConfig()
    record_user_reference(cfg.known_user_ref_wav, seconds=6.0)


if __name__ == "__main__":
    main()
