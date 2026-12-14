"""Exercise the audio path with generated speech and no microphone."""
from pathlib import Path
import io
import threading
import wave
import argparse
import numpy as np
from voice_assistant.config import (SAMPLE_RATE, PIPER_MODEL_PATH, PIPER_CONFIG_PATH,
                                    VAD_MODEL_PATH, MOONSHINE_CACHE_DIR)
from voice_assistant.vad import SileroVAD, SpeechRecorder
from voice_assistant.streaming_asr import StreamingASR
from voice_assistant.wake_word import WakeWordDetector
from demo import respond

TTS_SPEED = 1.0


class _PiperTTS:
    def __init__(self):
        missing = [
            path
            for path in (PIPER_MODEL_PATH, PIPER_CONFIG_PATH)
            if not Path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing Piper model assets: "
                + ", ".join(missing)
                + ". Run python fetch.py."
            )
        if TTS_SPEED <= 0:
            raise ValueError("KIKI_TTS_SPEED must be greater than zero")

        from piper import PiperVoice, SynthesisConfig

        self.voice = PiperVoice.load(PIPER_MODEL_PATH, PIPER_CONFIG_PATH)
        self.synthesis_config = SynthesisConfig(length_scale=1 / TTS_SPEED)

    def create(self, text: str) -> tuple[np.ndarray, int]:
        chunks = list(self.voice.synthesize(text, syn_config=self.synthesis_config))
        if not chunks:
            raise ValueError("Piper produced no audio")
        sample_rate = chunks[0].sample_rate
        if any(chunk.sample_rate != sample_rate for chunk in chunks):
            raise ValueError("Piper returned inconsistent sample rates")
        return (
            np.concatenate([chunk.audio_float_array for chunk in chunks]),
            sample_rate,
        )


class Backend:
    """Single-use replay owns its model until process exit."""
    def __init__(self):
        from moonshine_voice import Transcriber, ModelArch
        self._lock = threading.Lock()
        paths = list(MOONSHINE_CACHE_DIR.rglob("small-streaming-en/*/streaming_config.json"))
        if len(paths) != 1:
            raise RuntimeError("Expected one small-streaming-en model. See README.")
        self.asr = Transcriber(model_path=str(paths[0].parent), model_arch=ModelArch.SMALL_STREAMING)

    def _cancel_offload_timer(self):
        pass

    def _reset_offload_timer(self):
        pass


class Source(io.BytesIO):
    def read(self, samples, **kwargs):
        return super().read(samples * 2).ljust(samples * 2, b"\0")


def speech(tts, text):
    audio, rate = tts.create(text)
    indices = np.arange(0, len(audio), rate / SAMPLE_RATE)
    mono = np.interp(indices, np.arange(len(audio)), audio)
    pcm = (np.clip(mono, -1, 1) * 32767).astype("<i2")
    return np.pad(pcm, (3200, SAMPLE_RATE * 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expense", action="store_true")
    parser.add_argument("--output", help="New WAV file for the synthesized response")
    args = parser.parse_args()
    tts = _PiperTTS()
    detector = WakeWordDetector()
    wake = speech(tts, "Computer")
    if not any(detector.detect(wake[i:i+1600]) for i in range(0, len(wake), 1600)) and not detector.finalize():
        raise RuntimeError("Wake word missed")
    print("Wake word detected")
    request = "I spent 120 on lunch." if args.expense else "When am I free?"
    source = Source(speech(tts, request).tobytes())
    recorder = SpeechRecorder(SileroVAD(VAD_MODEL_PATH))
    stream = StreamingASR(Backend())
    try:
        if not recorder(source, start_timeout=3, on_audio=stream.feed).size:
            raise RuntimeError("No speech detected")
        text = stream.finish()
    finally:
        stream.cancel()
        recorder.close()
    print("Recognized:", text)
    answer = respond(text)
    print("Kiki:", answer)
    reply = speech(tts, answer)
    if args.output:
        with open(args.output, "xb") as file, wave.open(file, "wb") as out:
            out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "NONE"))
            out.writeframes(reply.tobytes())


if __name__ == "__main__":
    main()
