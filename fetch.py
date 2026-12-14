"""Prefetch Kiki's local detection and inference-model assets."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from voice_assistant.config import (
    ASR_MODEL_ARCH,
    MOONSHINE_CACHE_DIR,
    PIPER_CONFIG_PATH,
    PIPER_MODEL_PATH,
    VAD_MODEL_PATH,
)


@dataclass(frozen=True)
class ModelAsset:
    url: str
    path: Path
    sha256: str


VAD_ASSET = ModelAsset(
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx",
    Path(VAD_MODEL_PATH),
    "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
)


TTS_ASSETS = (
    ModelAsset(
        "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
        "en/en_US/joe/medium/en_US-joe-medium.onnx",
        Path(PIPER_MODEL_PATH),
        "58afce0321b8d9c46d7cdf9c16500cc55a793b4220212dba6b70fb788b3baf06",
    ),
    ModelAsset(
        "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
        "en/en_US/joe/medium/en_US-joe-medium.onnx.json",
        Path(PIPER_CONFIG_PATH),
        "3d6d5410b3795cb1950595247ef8f06190719e6fdbfa3a2356d8ec368e1aad33",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_asr() -> None:
    from moonshine_voice import ModelArch, get_model_for_language

    arch_name = ASR_MODEL_ARCH.upper().replace("-", "_")
    try:
        model_arch = ModelArch[arch_name]
    except KeyError as error:
        raise ValueError(f"Unsupported KIKI_ASR_MODEL: {ASR_MODEL_ARCH}") from error

    print(f"[Download] Moonshine {ASR_MODEL_ARCH} ASR...", flush=True)
    get_model_for_language(
        "en",
        model_arch,
        cache_root=Path(MOONSHINE_CACHE_DIR),
    )


def _download_asset(asset: ModelAsset, session) -> None:
    if asset.path.is_file() and _sha256(asset.path) == asset.sha256:
        print(f"[Download] Already verified: {asset.path}", flush=True)
        return

    asset.path.parent.mkdir(parents=True, exist_ok=True)
    temporary = asset.path.with_name(f"{asset.path.name}.part")
    print(f"[Download] {asset.path.name}...", flush=True)
    response = session.get(asset.url, stream=True, timeout=300)
    try:
        response.raise_for_status()
        digest = hashlib.sha256()
        with temporary.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != asset.sha256:
            raise ValueError(f"Model checksum failed for {asset.path.name}")
        os.replace(temporary, asset.path)
    finally:
        temporary.unlink(missing_ok=True)
        close = getattr(response, "close", None)
        if close:
            close()


if __name__ == "__main__":
    with requests.Session() as session:
        for asset in (VAD_ASSET, *TTS_ASSETS):
            _download_asset(asset, session)
    _download_asr()
