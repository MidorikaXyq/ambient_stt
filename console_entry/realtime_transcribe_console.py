import base64
import json
import threading
import time
from typing import Any, Dict, Optional

import websocket  # websocket-client

from ambient_stt.config import load_config
from ambient_stt.audio_capture import MicrophoneStreamer, AudioFrame
from ambient_stt.console_render import LiveConsoleRenderer


def make_session_update(cfg) -> Dict[str, Any]:
    # Realtime transcription session shape & fields (session.type="transcription")
    # audio.input.format must be audio/pcm with 24000 rate for PCM. :contentReference[oaicite:2]{index=2}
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


class RealtimeTranscriberApp:
    def __init__(self):
        self.cfg = load_config()
        self.renderer = LiveConsoleRenderer()

        self.mic = MicrophoneStreamer(
            sample_rate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            frame_ms=self.cfg.frame_ms,
        )

        self.ws: Optional[websocket.WebSocketApp] = None
        self._stop = threading.Event()
        self._sender_thread: Optional[threading.Thread] = None

        # for crude latency estimation
        self._last_capture_time: Optional[float] = None

    def run(self) -> None:
        headers = [
            "Authorization: Bearer " + self.cfg.openai_api_key,
        ]
        if getattr(self.cfg, "extra_headers", None):
            headers += self.cfg.extra_headers

        self.ws = websocket.WebSocketApp(
            self.cfg.ws_url,
            header=headers,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )

        # websocket-client blocks; run it in current thread
        try:
            self.ws.run_forever(ping_interval=20, ping_timeout=10)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()

        try:
            self.mic.stop()
        except Exception:
            pass

        try:
            if self.ws:
                self.ws.close()
        except Exception:
            pass

    def _on_open(self, ws: websocket.WebSocketApp) -> None:
        print("Connected. Initializing transcription session...")

        # 1) send session.update
        evt = make_session_update(self.cfg)
        ws.send(json.dumps(evt))

        # 2) start microphone & sender loop
        self.mic.start()
        self._sender_thread = threading.Thread(target=self._audio_sender_loop, daemon=True)
        self._sender_thread.start()

        print(
            f"Streaming mic @ {self.cfg.sample_rate}Hz mono PCM16, frame={self.cfg.frame_ms}ms. "
            "Speak now (Ctrl+C to stop)."
        )

    def _audio_sender_loop(self) -> None:
        assert self.ws is not None
        while not self._stop.is_set():
            try:
                frame: AudioFrame = self.mic.q.get(timeout=0.1)
            except Exception:
                continue

            self._last_capture_time = frame.t_capture
            b64 = base64.b64encode(frame.pcm16_bytes).decode("ascii")
            evt = {"type": "input_audio_buffer.append", "audio": b64}

            try:
                self.ws.send(json.dumps(evt))
            except Exception:
                # 关键：别静默退出，让系统进入一致的“停止态”
                self.shutdown()
                return

    def _on_message(self, ws: websocket.WebSocketApp, message: str) -> None:
        try:
            data = json.loads(message)
        except Exception:
            return

        t = data.get("type")

        # Incremental transcript deltas :contentReference[oaicite:4]{index=4}
        if t == "conversation.item.input_audio_transcription.delta":
            item_id = data.get("item_id")
            delta = data.get("delta", "")
            if item_id:
                self.renderer.on_delta(item_id, delta)

        # Final transcript for a turn :contentReference[oaicite:5]{index=5}
        elif t == "conversation.item.input_audio_transcription.completed":
            item_id = data.get("item_id")
            transcript = data.get("transcript", "")
            if item_id:
                # crude latency measurement: last audio frame captured -> completed received
                if self._last_capture_time is not None:
                    latency_ms = (time.perf_counter() - self._last_capture_time) * 1000.0
                    # 这里不强行打印每次延迟，避免污染输出；你要的话可打开
                    # print(f"\n[debug] approx end-to-end latency: {latency_ms:.0f}ms")

                self.renderer.on_completed(item_id, transcript)

        # Optional segment events include speaker label :contentReference[oaicite:6]{index=6}
        elif t == "conversation.item.input_audio_transcription.segment":
            item_id = data.get("item_id")
            spk = data.get("speaker")
            if item_id and spk:
                self.renderer.set_speaker(item_id, spk)

        elif t == "error":
            # Keep it visible
            print("\n[error]", json.dumps(data, ensure_ascii=False))

        # else: ignore other events

    def _on_error(self, ws: websocket.WebSocketApp, error: Exception) -> None:
        print("\nWebSocket error:", error)

    def _on_close(self, ws, code, msg) -> None:
        print("\nDisconnected.", code, msg)
        self._stop.set()
        try:
            self.mic.stop()
        except Exception:
            pass


if __name__ == "__main__":
    RealtimeTranscriberApp().run()
