# Kiki · Local voice assistant

What should a voice assistant do when it hears “I might spend 120 on lunch”? Try it alongside “I spent 120 on lunch.” Both contain a price. Only the second should produce an expense preview.

This standalone edition uses Kiki’s wake detector, speech recorder, streaming recognizer, calendar readback and selected expense rules. A small command router and fictional calendar replace the private agent and account connections. No microphone, accounts or API keys are required.

## Try the decisions first

From this directory on Linux, use Python 3.11 and Node.js 24 or newer. The text path needs no package installation.

```sh
python3 demo.py
python3 demo.py "I might spend 120 on lunch" "I spent 120 on lunch"
```

- **Calendar** — “When am I free?” returns 9:16 to 10 a.m. Taipei time. The fictional clock reads 9:15:14, so the first available full minute starts at 9:16.
- **Expense** — The example purchase gets a preview. The demo covers simple first-person payments and explicit record requests only. A hypothetical purchase gets none. Neither writes anything to a ledger.

## Replay both voice requests

Setup requires internet access. Use the model providers’ terms when downloading weights. The repository contains code only.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py
```

The fetch script retrieves [Silero VAD](https://github.com/snakers4/silero-vad), [Piper Joe](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/joe/medium) and [Moonshine](https://github.com/moonshine-ai/moonshine) Small Streaming English. It checks the Silero and Piper assets against pinned SHA-256 hashes. Verification of Moonshine and Vosk weights is left to the installer. Separately download [Vosk small US English 0.15](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip) and extract it so that `models/vosk-model-small-en-us-0.15/am/` exists. To reuse existing downloads, set `KIKI_MODELS` to the model root and `KIKI_VOSK` to the extracted Vosk folder.

```sh
python replay.py --output calendar.wav
python replay.py --expense --output expense.wav
KIKI_AUDIO_TESTS=1 python -m pytest -q
```

Use new output filenames or omit the output flag. The default test command `python -m pytest -q` skips the two tests that need downloaded models.

## Follow a turn

1. [Piper generates](replay.py) “Computer” and a separate request. [Vosk](voice_assistant/wake_word.py) must detect the wake word before the request proceeds.
2. [Silero](voice_assistant/vad.py) processes 512-sample frames at 16 kHz. A short buffer preserves the opening words while the detector waits for sustained speech.
3. [Moonshine](voice_assistant/streaming_asr.py) consumes frames on a worker thread. A bounded queue prevents unlimited accumulation when recognition falls behind.
4. [The router](demo.py) chooses a [calendar readback](voice_assistant/calendar_speech.py) or a [TypeScript expense check](extensions/finance_policy.ts). Piper synthesizes the response.

The tests check two generated utterances end to end. They do not measure live microphone accuracy, latency, speaker diversity or the full agent’s performance. Unexpected calendar wording can trigger a help message. Use fictional text only. Shell history and terminal output can retain requests. The optional streaming observer can receive partial transcripts and is disabled here.

## Where can a turn fail?

```text
Piper request → Vosk wake gate → Silero endpoint → Moonshine transcript
                                                        ↓
Piper reply ← calendar readback or expense preview ← command router
```

Run `python3 evaluate.py` for ten fictional transcript checks without downloading models. These cover calendar rounding, unsupported requests, spoken numbers, denial, hypothetical payments, questions and conflicting amounts. In the reference run, all ten checks passed. The two optional audio tests additionally exercise wake detection, transcription and response audio generation.

Try changing “I spent one hundred twenty on lunch” to “I paid two thousand dollars”. The second request yields no preview because the demo deliberately rejects unsupported magnitudes. A passing transcript test says nothing about whether a microphone captured the amount correctly. The demo never commits a transaction.
