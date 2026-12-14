from pathlib import Path
import os

ROOT = Path(os.environ.get("KIKI_MODELS", "models"))
VOSK_MODEL_PATH = os.environ.get("KIKI_VOSK", str(ROOT / "vosk-model-small-en-us-0.15"))
WAKE_WORD_VARIANTS = ("computer",)
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 1200
MAX_RECORD_DURATION = 30
VAD_ENDPOINT_SECONDS = 0.6
ASR_MODEL_ARCH = "small-streaming"
MOONSHINE_CACHE_DIR = ROOT / "moonshine"
PIPER_MODEL_PATH = str(ROOT / "en_US-joe-medium.onnx")
PIPER_CONFIG_PATH = PIPER_MODEL_PATH + ".json"
VAD_MODEL_PATH = ROOT / "silero-vad-v6.2.1.onnx"
