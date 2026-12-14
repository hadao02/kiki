"""Local 16 kHz speech detection and one-owner utterance capture.

Silero v6.2.1 ONNX state contract: https://github.com/snakers4/silero-vad
Model weights are MIT licensed; this adapter uses NumPy and ONNX Runtime only.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import numpy as np

from voice_assistant.config import MAX_RECORD_DURATION, SAMPLE_RATE, VAD_ENDPOINT_SECONDS
from voice_assistant.telemetry import emit

FRAME_SAMPLES = 512
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE


class SileroVAD:
    def __init__(self, model_path, *, session=None):
        if session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.inter_op_num_threads = options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(Path(model_path)), options,
                                           providers=["CPUExecutionProvider"])
        self.session = session
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def probability(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (FRAME_SAMPLES,) or not np.all(np.isfinite(frame)):
            raise ValueError("VAD requires 512 finite mono samples at 16 kHz")
        joined = np.concatenate([self.context, frame[None, :]], axis=1)
        probability, state = self.session.run(None, {"input": joined, "state": self.state,
                                                    "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        value = float(np.asarray(probability).ravel()[0])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("VAD returned an invalid speech probability")
        self.state = state
        self.context = joined[:, -64:].copy()
        return value


class SpeechRecorder:
    """Wait for speech and return one bounded utterance, optionally feeding ASR."""
    def __init__(self, detector, *, endpoint_seconds=VAD_ENDPOINT_SECONDS, onset_seconds=0.096, turn_detector=None):
        if not 0.1 <= endpoint_seconds <= 3 or not FRAME_SECONDS <= onset_seconds <= 0.5:
            raise ValueError("Invalid speech timing")
        self.detector = detector
        self.turn_detector = turn_detector
        self._semantic_pool = ThreadPoolExecutor(max_workers=1) if turn_detector else None
        self._inflight = None
        self.end_frames = math.ceil(endpoint_seconds / FRAME_SECONDS)
        self.onset_frames = math.ceil(onset_seconds / FRAME_SECONDS)

    def __call__(self, microphone, *, start_timeout, on_event=None, on_audio=None, on_frame=None):
        self.detector.reset()
        pre_roll = deque(maxlen=math.ceil(0.512 / FRAME_SECONDS))
        frames, positive, quiet = [], 0, 0
        last_voice_at = None
        started = False
        prediction = None
        last_prediction_quiet = 0
        start_limit = max(1, math.ceil(start_timeout / FRAME_SECONDS))
        max_frames = math.ceil(MAX_RECORD_DURATION / FRAME_SECONDS)
        for _ in range(start_limit + max_frames):
            raw = microphone.read(FRAME_SAMPLES, exception_on_overflow=False)
            frame = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
            if len(frame) != FRAME_SAMPLES:
                raise ValueError("Microphone returned an incomplete VAD frame")
            if on_frame:
                on_frame(frame)
            probability = self.detector.probability(frame)
            if not started:
                pre_roll.append(frame)
                positive = positive + 1 if probability >= 0.5 else 0
                if positive >= self.onset_frames:
                    started = True
                    frames.extend(pre_roll)
                    last_voice_at = time.perf_counter()
                    emit(on_event, "speech_start")
                    if on_audio:
                        on_audio(np.concatenate(frames))
                elif _ + 1 >= start_limit:
                    return np.array([], dtype=np.float32)
                continue
            frames.append(frame)
            if on_audio:
                on_audio(frame)
            if probability >= 0.35:
                quiet = 0
                last_voice_at = time.perf_counter()
                # A prediction for an earlier pause cannot end newly resumed speech.
                if prediction is not None:
                    prediction.cancel()
                    prediction = None
                last_prediction_quiet = 0
            else:
                quiet += 1
            if len(frames) >= max_frames:
                break
            if quiet >= self.end_frames:
                if self.turn_detector is None:
                    break
                if prediction is not None and prediction.done():
                    if prediction.result():
                        break
                    prediction = None
                # Never block capture on semantic inference. Retry unfinished pauses
                # at a measured cadence, and eventually close an abandoned utterance.
                if quiet >= math.ceil(3 / FRAME_SECONDS):
                    emit(on_event, "turn_fallback", reason="maximum_silence")
                    break
                if (prediction is None and quiet - last_prediction_quiet >= self.end_frames
                        and (self._inflight is None or self._inflight.done())):
                    prediction = self._semantic_pool.submit(self.turn_detector.is_complete,
                                                            np.concatenate(frames)[-128_000:])
                    self._inflight = prediction
                    last_prediction_quiet = quiet
        emit(on_event, "speech_end", at=last_voice_at)
        delay = time.perf_counter() - last_voice_at
        emit(on_event, "speech_endpoint", delayMs=round(delay * 1000), detector="silero")
        if prediction is not None:
            prediction.cancel()
        return np.concatenate(frames)

    def close(self):
        if self._semantic_pool:
            self._semantic_pool.shutdown(wait=True, cancel_futures=True)
