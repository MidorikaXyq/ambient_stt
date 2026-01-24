import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Config:
    extra_headers = None

    openai_api_key: str

    # Realtime transcription 会话：通常使用 intent=transcription，然后 session.update 里指定 session.type=transcription
    ws_url: str = "wss://api.openai.com/v1/realtime?intent=transcription"

    # Realtime transcription 目前要求 audio/pcm + 24kHz mono
    sample_rate: int = 24000
    channels: int = 1

    # 20ms 一帧：24kHz * 0.02 = 480 samples
    frame_ms: int = 20

    # transcription config
    transcribe_model: str = os.getenv("REALTIME_TRANSCRIBE_MODEL", "gpt-4o-transcribe-latest")
    language: str = os.getenv("REALTIME_TRANSCRIBE_LANGUAGE", "zh")
    prompt: str = os.getenv("REALTIME_TRANSCRIBE_PROMPT", "")

    # server_vad
    vad_threshold: float = float(os.getenv("VAD_THRESHOLD", "0.5"))
    vad_prefix_ms: int = int(os.getenv("VAD_PREFIX_MS", "300"))
    vad_silence_ms: int = int(os.getenv("VAD_SILENCE_MS", "500"))

def load_config() -> Config:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY. Put it in environment or .env (see .env.example).")
    return Config(openai_api_key=key)
