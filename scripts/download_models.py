#!/usr/bin/env python3
from pathlib import Path

import requests
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8"
MODEL_DIR = ROOT / "models" / "parakeet-ja-int8"
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
VAD_PATH = ROOT / "models" / "silero_vad.onnx"


def download_vad() -> None:
    if VAD_PATH.is_file():
        print(f"VAD exists: {VAD_PATH}")
        return

    VAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading VAD: {VAD_URL}")
    with requests.get(VAD_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with VAD_PATH.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Saved VAD: {VAD_PATH}")


def download_asr() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ASR from Hugging Face: {MODEL_REPO}")
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=MODEL_DIR,
        allow_patterns=["*.onnx", "tokens.txt", "test_wavs/*"],
    )
    print(f"Saved ASR model: {MODEL_DIR}")


def main() -> None:
    download_asr()
    download_vad()
    print("Done.")


if __name__ == "__main__":
    main()
