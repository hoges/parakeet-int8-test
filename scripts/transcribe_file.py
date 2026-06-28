#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "parakeet-ja-int8"
DEFAULT_VAD_MODEL = ROOT / "models" / "silero_vad.onnx"


@dataclass
class Segment:
    start: float
    duration: float
    text: str = ""

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Japanese Parakeet 0.6B int8 ONNX with Silero VAD on a local audio/video file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Audio/video file readable by ffmpeg.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-speech-duration", type=float, default=20.0)
    parser.add_argument("--min-silence-duration", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", help="Print JSON segments.")
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path}\nRun: .venv/bin/python scripts/download_models.py")


def create_recognizer(model_dir: Path, num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    model = model_dir / "model.int8.onnx"
    tokens = model_dir / "tokens.txt"
    require_file(model, "ASR model")
    require_file(tokens, "Tokens")
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model),
        tokens=str(tokens),
        num_threads=num_threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )


def create_vad(args: argparse.Namespace) -> tuple[sherpa_onnx.VoiceActivityDetector, int]:
    require_file(args.vad_model, "VAD model")
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(args.vad_model)
    config.silero_vad.threshold = args.threshold
    config.silero_vad.min_silence_duration = args.min_silence_duration
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = args.max_speech_duration
    config.sample_rate = args.sample_rate
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)
    return vad, config.silero_vad.window_size


def pcm_from_ffmpeg(input_path: Path, sample_rate: int) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required.")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def decode_segments(
    recognizer: sherpa_onnx.OfflineRecognizer,
    vad: sherpa_onnx.VoiceActivityDetector,
    sample_rate: int,
) -> list[Segment]:
    streams = []
    segments = []
    while not vad.empty():
        samples = vad.front.samples
        segment = Segment(
            start=vad.front.start / sample_rate,
            duration=len(samples) / sample_rate,
        )
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        streams.append(stream)
        segments.append(segment)
        vad.pop()

    if streams:
        recognizer.decode_streams(streams)
        for segment, stream in zip(segments, streams):
            segment.text = stream.result.text.strip()
    return [s for s in segments if s.text]


def fmt_ts(seconds: float) -> str:
    return str(dt.timedelta(seconds=round(seconds, 3)))


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")
    if args.sample_rate != 16000:
        raise SystemExit("Silero VAD path currently expects --sample-rate 16000.")

    recognizer = create_recognizer(args.model_dir, args.num_threads)
    vad, window_size = create_vad(args)
    process = pcm_from_ffmpeg(args.input, args.sample_rate)

    start_t = dt.datetime.now()
    processed = 0
    buffer = np.array([], dtype=np.float32)
    results: list[Segment] = []
    frames_per_read = args.sample_rate * 30

    assert process.stdout is not None
    while True:
        data = process.stdout.read(frames_per_read * 2)
        if not data:
            vad.flush()
            results.extend(decode_segments(recognizer, vad, args.sample_rate))
            break

        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        processed += len(samples)
        buffer = np.concatenate([buffer, samples])

        while len(buffer) > window_size:
            vad.accept_waveform(buffer[:window_size])
            buffer = buffer[window_size:]
            results.extend(decode_segments(recognizer, vad, args.sample_rate))

    ret = process.wait()
    if ret != 0:
        raise SystemExit(f"ffmpeg failed with exit code {ret}")

    elapsed = (dt.datetime.now() - start_t).total_seconds()
    duration = processed / args.sample_rate if processed else 0.0

    if args.json:
        print(json.dumps([s.__dict__ | {"end": s.end} for s in results], ensure_ascii=False, indent=2))
    else:
        for i, segment in enumerate(results, 1):
            print(f"{i:03d} [{fmt_ts(segment.start)} - {fmt_ts(segment.end)}] {segment.text}")
        if duration:
            print(f"\nAudio: {duration:.2f}s  Elapsed: {elapsed:.2f}s  RTF: {elapsed / duration:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
