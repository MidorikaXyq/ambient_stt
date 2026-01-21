import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from openai import OpenAI

from .config import OpenAIConfig


@dataclass
class StreamSegment:
    segment_id: str
    speaker: str
    start: float
    end: float
    text: str


def wav_file_to_data_url(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return "data:audio/wav;base64," + b64


def _get(event: Any, key: str, default=None):
    if isinstance(event, dict):
        return event.get(key, default)
    return getattr(event, key, default)


def _event_to_dict(event: Any) -> Dict[str, Any]:
    if isinstance(event, dict):
        return event
    # openai SDK objects usually implement model_dump()
    md = getattr(event, "model_dump", None)
    if callable(md):
        return md()
    # fallback
    return {k: getattr(event, k) for k in dir(event) if not k.startswith("_")}


class OpenAIStreamingDiarizeTranscriber:
    """
    使用 /v1/audio/transcriptions
      - model=gpt-4o-transcribe-diarize
      - response_format=diarized_json
      - stream=True -> transcript events
    diarized_json + stream 会产生 transcript.text.segment（带 speaker）事件。:contentReference[oaicite:1]{index=1}
    """
    def __init__(self, cfg: OpenAIConfig):
        self.cfg = cfg
        self.client = OpenAI()
        self._known_user_data_url: Optional[str] = None

        if cfg.known_user_ref_wav.exists():
            self._known_user_data_url = wav_file_to_data_url(cfg.known_user_ref_wav)

    def transcribe_stream(self, wav_bytes: bytes) -> Iterator[Tuple[str, Any]]:
        """
        Yields (event_type, payload)
          - "delta": incremental text
          - "segment": finalized diarized segment (speaker/start/end/text)
          - "done": final full transcript text
          - "raw": raw event dict (for debugging)
        """
        fh = BytesIO(wav_bytes)
        fh.name = "chunk.wav"

        extra_body = None
        if self._known_user_data_url is not None:
            # known speaker references are passed via extra_body in Python docs.:contentReference[oaicite:2]{index=2}
            extra_body = {
                "known_speaker_names": [self.cfg.known_user_name],
                "known_speaker_references": [self._known_user_data_url],
            }

        stream = self.client.audio.transcriptions.create(
            model=self.cfg.model,
            file=fh,
            response_format=self.cfg.response_format,
            chunking_strategy=self.cfg.chunking_strategy,
            language=self.cfg.language,
            stream=True,
            extra_body=extra_body,
        )

        for event in stream:
            d = _event_to_dict(event)
            etype = d.get("type") or _get(event, "type")

            # The guide states transcript.text.delta, transcript.text.segment, transcript.text.done.:contentReference[oaicite:3]{index=3}
            if etype == "transcript.text.delta":
                yield ("delta", d)
            elif etype == "transcript.text.segment":
                # diarized segment event
                yield ("segment", d)
            elif etype == "transcript.text.done":
                yield ("done", d)
            else:
                yield ("raw", d)
