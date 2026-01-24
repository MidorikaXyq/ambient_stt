# ambient_stt/realtime_sentence_stream.py
import asyncio
import base64
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, AsyncIterator

import websocket  # websocket-client

# 复用你现有的实现（路径按 ambient_stt 项目内实际位置调整）
from config import load_config, Config
from audio_capture import MicrophoneStreamer, AudioFrame


def make_session_update(cfg: Config) -> Dict[str, Any]:
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": cfg.sample_rate},
                    "noise_reduction": {"type": "near_field"},
                    "transcription": {
                        "model": cfg.transcribe_model,
                        "language": cfg.language,
                        "prompt": cfg.prompt or "",
                    },
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": cfg.vad_threshold,
                        "prefix_padding_ms": cfg.vad_prefix_ms,
                        "silence_duration_ms": cfg.vad_silence_ms,
                    },
                }
            },
        },
    }


@dataclass(frozen=True)
class SentenceEvent:
    item_id: str
    text: str
    t_received: float  # perf_counter
    speaker: Optional[str] = None


class RealtimeSentenceStream:
    """
    将 OpenAI Realtime Transcription 的 `completed` 句子事件转换为 asyncio 可消费的事件流。

    - 内部仍使用 websocket-client（阻塞）+ 麦克风采集线程；
    - 对外提供 async 迭代 sentences() / get_sentence()；
    - 适合在主项目里用一个 async task 不断读句子并 push 到 ExternalSignalBuffer。
    """

    def __init__(
        self,
        cfg: Optional[Config] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        queue_maxsize: int = 256,
        ping_interval: int = 20,
        ping_timeout: int = 10,
    ):
        self.cfg = cfg or load_config()
        self.loop = loop or asyncio.get_event_loop()

        self._queue: asyncio.Queue[SentenceEvent] = asyncio.Queue(maxsize=queue_maxsize)
        self._stop = threading.Event()

        self._ws: Optional[websocket.WebSocketApp] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._sender_thread: Optional[threading.Thread] = None

        self._mic = MicrophoneStreamer(
            sample_rate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            frame_ms=self.cfg.frame_ms,
        )

        self._speaker_by_item: Dict[str, str] = {}

        self._ping_interval = ping_interval
        self._ping_timeout = ping_timeout

    def start(self) -> None:
        """启动 websocket + 麦克风采集；非阻塞。"""
        if self._ws_thread and self._ws_thread.is_alive():
            return

        headers = ["Authorization: Bearer " + self.cfg.openai_api_key]

        self._ws = websocket.WebSocketApp(
            self.cfg.ws_url,
            header=headers,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )

        def run_ws():
            assert self._ws is not None
            try:
                self._ws.run_forever(
                    ping_interval=self._ping_interval,
                    ping_timeout=self._ping_timeout,
                )
            finally:
                # 确保停止
                self.stop()

        self._ws_thread = threading.Thread(target=run_ws, daemon=True)
        self._ws_thread.start()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()

        try:
            self._mic.stop()
        except Exception:
            pass

        try:
            if self._ws:
                self._ws.close()
        except Exception:
            pass

    def is_running(self) -> bool:
        return not self._stop.is_set()

    async def get_sentence(self) -> SentenceEvent:
        return await self._queue.get()

    async def sentences(self) -> AsyncIterator[SentenceEvent]:
        while self.is_running():
            ev = await self.get_sentence()
            yield ev

    # ---------------- internal: websocket callbacks ----------------

    def _on_open(self, ws: websocket.WebSocketApp) -> None:
        # 1) session.update
        ws.send(json.dumps(make_session_update(self.cfg)))

        # 2) start microphone & sender loop
        self._mic.start()
        self._sender_thread = threading.Thread(target=self._audio_sender_loop, daemon=True)
        self._sender_thread.start()

    def _audio_sender_loop(self) -> None:
        assert self._ws is not None
        while not self._stop.is_set():
            try:
                frame: AudioFrame = self._mic.q.get(timeout=0.1)
            except Exception:
                continue

            b64 = base64.b64encode(frame.pcm16_bytes).decode("ascii")
            evt = {"type": "input_audio_buffer.append", "audio": b64}
            try:
                self._ws.send(json.dumps(evt))
            except Exception:
                return

    def _on_message(self, ws: websocket.WebSocketApp, message: str) -> None:
        try:
            data = json.loads(message)
        except Exception:
            return

        t = data.get("type")

        if t == "conversation.item.input_audio_transcription.segment":
            item_id = data.get("item_id")
            spk = data.get("speaker")
            if item_id and spk:
                self._speaker_by_item[item_id] = spk
            return

        # 只把 completed 句子推给主项目
        if t == "conversation.item.input_audio_transcription.completed":
            item_id = data.get("item_id") or ""
            transcript = (data.get("transcript") or "").strip()
            if not item_id or not transcript:
                return

            spk = self._speaker_by_item.get(item_id)
            ev = SentenceEvent(
                item_id=item_id,
                text=transcript,
                t_received=time.perf_counter(),
                speaker=spk,
            )

            def _put():
                try:
                    self._queue.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

            try:
                self.loop.call_soon_threadsafe(_put)
            except Exception:
                pass

    def _on_error(self, ws: websocket.WebSocketApp, error: Exception) -> None:
        pass

    def _on_close(self, ws: websocket.WebSocketApp, code, msg) -> None:
        self.stop()
