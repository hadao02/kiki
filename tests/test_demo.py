import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from demo import respond
from replay import Source
from voice_assistant.vad import SpeechRecorder, FRAME_SAMPLES


def test_intents():
    assert "9:16" in respond("When,  am I free?!")
    assert "Try asking" in respond("Am I free next Friday?")
    assert "120 Taiwan dollars" in respond("I spent one hundred twenty on lunch.")
    assert "120 Taiwan dollars" in respond("Record 120 for lunch")
    assert "No expense" in respond("I never paid 120 for lunch")
    assert "No expense" in respond("I might spend 120 on lunch.")


class Detector:
    def reset(self):
        pass

    def probability(self, frame):
        return float(frame.max() > 0)


def test_bounded_capture():
    recorder = SpeechRecorder(Detector(), endpoint_seconds=0.1)
    assert not recorder(Source(), start_timeout=0.2).size
    signal = np.ones(3 * FRAME_SAMPLES, dtype="<i2")
    blocks = []
    samples = recorder(Source(signal.tobytes()), start_timeout=0.2, on_audio=blocks.append)
    np.testing.assert_array_equal(np.concatenate(blocks), samples)
    assert len(samples) == 7 * FRAME_SAMPLES


@pytest.mark.skipif(os.getenv("KIKI_AUDIO_TESTS") != "1", reason="requires local models")
@pytest.mark.parametrize("args, expected", [([], "9:16"), (["--expense"], "120 Taiwan dollars")])
def test_local_models(tmp_path, args, expected):
    output = tmp_path / "answer.wav"
    log = subprocess.check_output([sys.executable, str(Path(__file__).resolve().parents[1] / "replay.py"),
                                   *args, "--output", str(output)], text=True, timeout=90)
    assert expected in log
    with wave.open(str(output)) as audio:
        assert audio.getframerate() == 16000
        assert audio.getnframes() > 16000
