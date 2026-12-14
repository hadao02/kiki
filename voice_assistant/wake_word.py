"""Wake word detection using Vosk keyword spotting for 'computer'."""

import json
import math
import os

import numpy as np

from voice_assistant.config import WAKE_WORD_VARIANTS, VOSK_MODEL_PATH, SAMPLE_RATE, SILENCE_THRESHOLD

class WakeWordDetector:
    """Detects the 'computer' wake word using Vosk keyword spotting."""

    def __init__(self):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        if not os.path.exists(VOSK_MODEL_PATH):
            raise FileNotFoundError(
                f"Vosk model not found at '{VOSK_MODEL_PATH}'. "
                "Download it from https://alphacephei.com/vosk/models"
            )
        model = Model(VOSK_MODEL_PATH)
        # Grammar restricted to wake word + unknown — very fast and accurate
        grammar = json.dumps([*WAKE_WORD_VARIANTS, "[unk]"])
        self.rec = KaldiRecognizer(model, 16000, grammar)

    def detect(self, audio_chunk: np.ndarray) -> bool:
        """Feed an int16 audio chunk, return True if wake word detected."""
        pcm = audio_chunk.tobytes()
        if self.rec.AcceptWaveform(pcm):
            result = json.loads(self.rec.Result())
            text = result.get("text", "").lower()
            if is_wake_word(text):
                return True
        return False

    def finalize(self):
        return is_wake_word(json.loads(self.rec.FinalResult()).get('text', ''))

    def reset(self):
        self.rec.Reset()


class WakeCommandListener:
    """Bounded PCM handoff, with fresh recognizer timestamps after every reset.

    A finalized wake utterance yields (detected, post-wake PCM). Never reconstruct
    a command from Vosk's grammar-limited text; the PCM must go through actual ASR.
    Missing/invalid timestamps or overflow discard the handoff, not wake detection.
    """
    def __init__(self, recognizer_factory, *, max_seconds=32):
        if not 1 <= max_seconds <= 32:
            raise ValueError("Wake capture must be bounded to 1–32 seconds")
        self.factory = recognizer_factory
        self.max_bytes = int(max_seconds * SAMPLE_RATE) * 2
        self.reset()

    def reset(self):
        # Vosk Reset need not restart its timestamp clock. Recreate against the
        # already-loaded model so sample positions always start at zero.
        self.rec = self.factory()
        self.rec.SetWords(True)
        self.pcm = bytearray()
        self.samples = 0

    def partial_text(self):
        return json.loads(self.rec.PartialResult()).get("partial", "").strip()

    def feed(self, raw):
        if len(raw) % 2:
            raise ValueError("Wake capture requires int16 mono PCM")
        self.pcm.extend(raw)
        self.samples += len(raw) // 2
        if len(self.pcm) > self.max_bytes:
            del self.pcm[:-self.max_bytes]
        if not self.rec.AcceptWaveform(raw):
            return None
        result = json.loads(self.rec.Result())
        detected = is_wake_word(result.get("text", ""))
        command = self._command(result) if detected else b""
        self.reset()
        return detected, command

    def _command(self, result):
        words = result.get("result")
        if not isinstance(words, list):
            return b""
        wakes = [word for word in words if isinstance(word, dict)
                 and word.get("word", "").lower() in WAKE_WORD_VARIANTS]
        if not wakes:
            return b""
        # Preserve names inside the request ("what is computer science?"). The
        # restricted grammar cannot distinguish a repeated wake from a name.
        start, end = wakes[0].get("start"), wakes[0].get("end")
        if (not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end)
                or not 0 <= start < end <= self.samples / SAMPLE_RATE):
            return b""
        buffer_start = self.samples - len(self.pcm) // 2
        # Do not replay a truncated utterance whose wake has left the ring.
        if round(start * SAMPLE_RATE) < buffer_start:
            return b""
        offset = round(end * SAMPLE_RATE) - buffer_start
        tail = bytes(self.pcm[offset * 2:])
        audio = np.frombuffer(tail, dtype=np.int16).astype(np.float32)
        # Require sustained post-wake activity, not one noisy sample or a wake
        # consonant. Silence from wake-only endpoints must not become a command.
        frames = len(audio) // 512
        if frames < 3:
            return b""
        rms = np.sqrt(np.mean(audio[:frames * 512].reshape(-1, 512) ** 2, axis=1))
        if not any(np.all(rms[index:index + 3] >= SILENCE_THRESHOLD)
                   for index in range(frames - 2)):
            return b""
        return tail


def is_wake_word(text: str) -> bool:
    """Return whether recognized text contains an accepted wake-word spelling."""
    words = text.lower().split()
    return any(variant in words for variant in WAKE_WORD_VARIANTS)
