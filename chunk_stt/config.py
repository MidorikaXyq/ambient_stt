from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "int16"
    chunk_seconds: float = 6.0
    overlap_seconds: float = 0.6
    device: Optional[int] = None


@dataclass(frozen=True)
class OpenAIConfig:
    model: str = "gpt-4o-transcribe-diarize"
    response_format: str = "diarized_json"
    chunking_strategy: str = "auto"
    language: Optional[str] = "zh"
    stream: bool = True

    known_user_name: str = "xyq"
    known_user_ref_wav: Path = Path("user_ref.wav")
