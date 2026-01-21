import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

from .audio_io import MicrophoneChunker, AudioChunk
from .assembler import BoundaryCommitter
from .config import AudioConfig, OpenAIConfig
from .openai_transcribe_stream import OpenAIStreamingDiarizeTranscriber


@dataclass
class Job:
    chunk: AudioChunk


def worker(
    job_q: "queue.Queue[Job]",
    stop_flag: threading.Event,
    transcriber: OpenAIStreamingDiarizeTranscriber,
    committer: BoundaryCommitter,
    chunk_seconds: float,
):
    while not stop_flag.is_set():
        try:
            job = job_q.get(timeout=0.2)
        except queue.Empty:
            continue

        chunk = job.chunk
        chunk_start = chunk.start_time
        chunk_id = f"{chunk_start:.2f}"

        # 新 chunk 开始：先做超时 flush（非常关键：保证旧的边界片段最终能输出）
        flushed = committer.start_new_chunk(chunk_abs_start=chunk_start)
        for fs in flushed:
            ts = f"{fs.abs_start:10.2f}-{fs.abs_end:10.2f}"
            print(f"\n[{ts}] {fs.speaker}: {fs.text}")

        partial_printed = False
        try:
            for kind, payload in transcriber.transcribe_stream(chunk.wav_bytes):
                if kind == "delta":
                    delta = payload.get("delta", "")
                    if delta:
                        if not partial_printed:
                            print(f"\n--- chunk@{chunk_id} streaming ---")
                            partial_printed = True
                        print(delta, end="", flush=True)

                elif kind == "segment":
                    # diarized segment event: speaker/start/end/text
                    seg_id = payload.get("segment_id") or payload.get("id")
                    speaker = payload.get("speaker", "unknown")
                    rel_start = float(payload.get("start", 0.0))
                    rel_end = float(payload.get("end", 0.0))
                    text = (payload.get("text") or "").strip()

                    # 关键：交给 committer 做“危险区暂存 + 续接合并 + 提交”
                    committed = committer.ingest_segment(
                        speaker=speaker,
                        rel_start=rel_start,
                        rel_end=rel_end,
                        text=text,
                        segment_id=str(seg_id) if seg_id is not None else None,
                    )

                    for cs in committed:
                        ts = f"{cs.abs_start:10.2f}-{cs.abs_end:10.2f}"
                        print(f"\n[{ts}] {cs.speaker}: {cs.text}")

                elif kind == "done":
                    pass

        except Exception as e:
            print(f"\n[WARN] chunk@{chunk_id} transcription failed: {e}")


def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set in .env or environment variables.")

    audio_cfg = AudioConfig(
        sample_rate=16000,
        channels=1,
        chunk_seconds=6.0,
        overlap_seconds=0.6,
        device=None,
    )

    openai_cfg = OpenAIConfig(
        model="gpt-4o-transcribe-diarize",
        response_format="diarized_json",
        chunking_strategy="auto",
        language="zh",
        stream=True,
    )

    if not openai_cfg.known_user_ref_wav.exists():
        print(
            f"[INFO] user reference not found: {openai_cfg.known_user_ref_wav.resolve()}\n"
            f"       Run enroll_user.py first to improve diarization (user vs others)."
        )

    mic = MicrophoneChunker(audio_cfg)
    transcriber = OpenAIStreamingDiarizeTranscriber(openai_cfg)
    committer = BoundaryCommitter(
        chunk_seconds=audio_cfg.chunk_seconds,
        danger_head=0.30,
        danger_tail=1.00,
        epsilon=0.25,
        merge_gap=0.60,
        flush_lag_chunks=1,
    )

    job_q: "queue.Queue[Job]" = queue.Queue(maxsize=6)
    stop_flag = threading.Event()

    t = threading.Thread(
        target=worker,
        args=(job_q, stop_flag, transcriber, committer, audio_cfg.chunk_seconds),
        daemon=True,
    )

    print("Starting microphone (Ctrl+C to stop)...")
    mic.start()
    t.start()
    print("Microphone started...")
    try:
        for chunk in mic.chunks():
            # backpressure：若网络慢，丢最旧 chunk，保持“实时性优先”
            if job_q.full():
                try:
                    _ = job_q.get_nowait()
                except queue.Empty:
                    pass
            print("Chunk Recorded.")
            job_q.put(Job(chunk=chunk))
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_flag.set()
        # flush remaining staging
        for fs in committer.finalize():
            ts = f"{fs.abs_start:10.2f}-{fs.abs_end:10.2f}"
            print(f"\n[{ts}] {fs.speaker}: {fs.text}")
        mic.stop()


if __name__ == "__main__":
    main()
