"""Bounded background Moonshine transcription; microphone capture never waits for ASR."""
import queue
import threading

import numpy as np

from voice_assistant.config import SAMPLE_RATE
from voice_assistant.telemetry import emit


class StreamingASR:
    def __init__(self, backend, *, on_event=None):
        self.backend, self.on_event = backend, on_event
        self.audio = queue.Queue(maxsize=1024)  # ~2 MiB: one bounded utterance, including fast buffered replay.
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.error, self.text = None, ""
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def feed(self, samples):
        if self.done.is_set():
            raise RuntimeError("Streaming ASR stopped before capture finished") from self.error
        try:
            self.audio.put_nowait(np.asarray(samples, dtype=np.float32).copy())
        except queue.Full as error:
            raise RuntimeError("Streaming ASR cannot keep up; utterance was not submitted") from error

    def finish(self):
        if self.cancelled.is_set():
            raise RuntimeError("Streaming ASR was cancelled; utterance was not submitted")
        if not self.done.is_set():
            self.audio.put(None, timeout=5)
        if not self.done.wait(30):
            self.cancelled.set()
            raise TimeoutError("Streaming ASR did not finalize")
        if self.error:
            raise RuntimeError("Streaming ASR failed; utterance was not submitted") from self.error
        return self.text

    def cancel(self):
        self.cancelled.set()
        try:
            self.audio.put_nowait(None)
        except queue.Full:
            pass

    def _run(self):
        stream = None
        try:
            # This lock prevents idle offload or another call using the same native model.
            with self.backend._lock:
                self.backend._cancel_offload_timer()
                try:
                    stream = self.backend.asr.create_stream(update_interval=0.25)
                    def partial(event):
                        if event.line is not None and event.line.text.strip():
                            emit(self.on_event, "asr_partial", transcript=event.line.text.strip())
                    stream.add_listener(partial)
                    stream.start()
                    emit(self.on_event, "asr_start", mode="streaming")
                    while not self.cancelled.is_set():
                        samples = self.audio.get()
                        if samples is None:
                            break
                        stream.add_audio(samples.tolist(), SAMPLE_RATE)
                    if not self.cancelled.is_set():
                        result = stream.stop()
                        if result is None:
                            raise RuntimeError("Moonshine returned no final transcript")
                        self.text = " ".join(line.text.strip() for line in result.lines if line.text.strip())
                finally:
                    try:
                        if stream is not None:
                            stream.close()
                    finally:
                        self.backend._reset_offload_timer()
        except Exception as error:
            self.error = error
        finally:
            self.done.set()
