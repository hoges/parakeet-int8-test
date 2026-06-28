#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import sherpa_onnx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "parakeet-ja-int8"
DEFAULT_VAD_MODEL = ROOT / "models" / "silero_vad.onnx"


class PrefixFst:
    def __init__(self) -> None:
        self.next_state = 1
        self.transitions: dict[tuple[int, str], int] = {}
        self.outputs: dict[int, str] = {}

    def add(self, phrase: str, output: str) -> None:
        normalized = normalize_text(phrase)
        if not normalized:
            return

        state = 0
        for ch in normalized:
            key = (state, ch)
            if key not in self.transitions:
                self.transitions[key] = self.next_state
                self.next_state += 1
            state = self.transitions[key]
        self.outputs[state] = output

    def match_prefix(self, text: str) -> tuple[str | None, int]:
        state = 0
        best_output = None
        best_len = 0
        consumed = 0

        for ch in normalize_text(text):
            key = (state, ch)
            if key not in self.transitions:
                break
            state = self.transitions[key]
            consumed += 1
            if state in self.outputs:
                best_output = self.outputs[state]
                best_len = consumed

        return best_output, best_len


class SuffixFst:
    def __init__(self) -> None:
        self.next_state = 1
        self.transitions: dict[tuple[int, str], int] = {}
        self.outputs: dict[int, str] = {}

    def add(self, phrase: str, output: str) -> None:
        normalized = normalize_text(phrase)
        if not normalized:
            return

        state = 0
        for ch in reversed(normalized):
            key = (state, ch)
            if key not in self.transitions:
                self.transitions[key] = self.next_state
                self.next_state += 1
            state = self.transitions[key]
        self.outputs[state] = output

    def match_suffix(self, text: str) -> str | None:
        state = 0
        best_output = None

        for ch in reversed(normalize_text(text)):
            key = (state, ch)
            if key not in self.transitions:
                break
            state = self.transitions[key]
            if state in self.outputs:
                best_output = self.outputs[state]

        return best_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run microphone Japanese ASR with Silero VAD and Parakeet int8 ONNX.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL)
    parser.add_argument("--device", type=int, default=None, help="sounddevice input device index.")
    parser.add_argument(
        "--backend",
        choices=["auto", "sounddevice", "pulse", "alsa"],
        default="auto",
        help="Microphone capture backend.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="default",
        help="Pulse/ALSA input source. For PulseAudio/PipeWire, use pactl source name.",
    )
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-silence-duration", type=float, default=0.35)
    parser.add_argument("--max-speech-duration", type=float, default=20.0)
    parser.add_argument(
        "--wake-word",
        action="append",
        default=[],
        help="Wake word to listen for after ASR, e.g. ポチ. Can be repeated.",
    )
    parser.add_argument(
        "--wake-variant",
        action="append",
        default=[],
        help="Accepted ASR variant for the wake word, e.g. ポッチ. Can be repeated.",
    )
    parser.add_argument(
        "--wake-timeout",
        type=float,
        default=8.0,
        help="Seconds to keep merging VAD chunks after a wake word or incomplete sentence.",
    )
    parser.add_argument(
        "--complete-ending",
        action="append",
        default=[],
        help="Sentence-final phrase treated as grammatically complete. Can be repeated.",
    )
    parser.add_argument(
        "--incomplete-ending",
        action="append",
        default=[],
        help="Sentence-final phrase treated as grammatically incomplete. Can be repeated.",
    )
    parser.add_argument(
        "--sentence-scope",
        choices=["wake", "always"],
        default="wake",
        help="When to run sentence endpointing. wake requires a wake word; always tracks every VAD chunk.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path}\nRun: .venv/bin/python scripts/download_models.py")


def create_recognizer(args: argparse.Namespace) -> sherpa_onnx.OfflineRecognizer:
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(args.model_dir / "model.int8.onnx"),
        tokens=str(args.model_dir / "tokens.txt"),
        num_threads=args.num_threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )
    return recognizer


def create_vad(args: argparse.Namespace) -> tuple[sherpa_onnx.VoiceActivityDetector, int]:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(args.vad_model)
    config.silero_vad.threshold = args.threshold
    config.silero_vad.min_silence_duration = args.min_silence_duration
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = args.max_speech_duration
    config.sample_rate = args.sample_rate
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)
    return vad, config.silero_vad.window_size


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    chars = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        elif ch.isalnum() or 0x30A0 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF:
            chars.append(ch)
    return "".join(chars).lower()


def default_wake_variants(wake_word: str) -> list[str]:
    normalized = normalize_text(wake_word)
    variants = [wake_word]
    if normalized == "ポチ":
        variants.extend(["ポチッ", "ポッチ", "ポっチ", "ぽち", "ぽちっ", "ぽっち"])
    return variants


def normalized_prefix_len(original: str, normalized_prefix_len: int) -> int:
    consumed = 0
    for i, ch in enumerate(unicodedata.normalize("NFKC", original)):
        if normalize_text(ch):
            consumed += 1
        if consumed >= normalized_prefix_len:
            return i + 1
    return len(original)


class WakeState:
    def __init__(
        self,
        wake_words: list[str],
        wake_variants: list[str],
        timeout: float,
        sentence_endpoint: "SentenceEndpoint",
        sentence_scope: str,
    ):
        self.wake_words = wake_words
        self.wake_fst = PrefixFst()
        for wake_word in wake_words:
            variants = default_wake_variants(wake_word)
            variants.extend(wake_variants)
            for variant in variants:
                self.wake_fst.add(variant, wake_word)
        self.timeout = timeout
        self.armed_until = 0.0
        self.pending_sentence = ""
        self.sentence_endpoint = sentence_endpoint
        self.sentence_scope = sentence_scope

    @property
    def enabled(self) -> bool:
        return len(self.wake_words) > 0

    def match(self, text: str) -> tuple[str | None, str]:
        original = unicodedata.normalize("NFKC", text).strip()
        normalized = normalize_text(original)
        if not normalized:
            return None, ""

        wake_word, consumed = self.wake_fst.match_prefix(original)
        if wake_word is None:
            return None, ""

        if consumed == len(normalized):
            return wake_word, ""

        end = normalized_prefix_len(original, consumed)
        sentence = original[end:].strip(" 、,。.!！?？ッっ")
        return wake_word, sentence

    def handle(self, index: int, text: str) -> int:
        if not self.enabled:
            print(f"{index}: {text}", flush=True)
            return index

        now = time.monotonic()
        matched_word, sentence = self.match(text)

        if matched_word:
            self.armed_until = now + self.timeout
            self.pending_sentence = ""
            print(f"{index}: [wake:{matched_word}] {text}", flush=True)
            if sentence:
                self.handle_sentence(index, sentence)
            return index

        if now <= self.armed_until:
            sentence = text
            if self.pending_sentence:
                sentence = f"{self.pending_sentence} {text}"
            self.handle_sentence(index, sentence)
            return index

        if self.sentence_scope == "always":
            sentence = text
            if self.pending_sentence:
                sentence = f"{self.pending_sentence} {text}"
            self.handle_sentence(index, sentence)
            return index

        print(f"{index}: [ignored] {text}", flush=True)
        return index

    def handle_sentence(self, index: int, sentence: str) -> None:
        status = self.sentence_endpoint.classify(sentence)
        if status == "complete":
            print(f"{index}: [sentence:complete] {sentence}", flush=True)
            self.pending_sentence = ""
            self.armed_until = 0.0
            return

        print(f"{index}: [sentence:partial] {sentence}", flush=True)
        self.pending_sentence = sentence
        self.armed_until = time.monotonic() + self.timeout


class SentenceEndpoint:
    DEFAULT_COMPLETE_ENDINGS = [
        "です",
        "でした",
        "ですね",
        "ですよ",
        "ですか",
        "ます",
        "ました",
        "ますね",
        "ますよ",
        "ますか",
        "だ",
        "だった",
        "だね",
        "だよ",
        "だな",
        "でしょう",
        "でしょうか",
        "よ",
        "ね",
        "な",
        "か",
        "して",
        "してください",
        "して下さい",
        "してくれ",
        "してくれる",
        "してくれる?",
        "してくれる？",
        "来て",
        "きて",
        "来い",
        "こい",
        "来なさい",
        "きなさい",
        "なさい",
        "おいで",
        "つけて",
        "付けて",
        "消して",
        "止めて",
        "やめて",
        "開けて",
        "閉めて",
        "始めて",
        "終わって",
        "教えて",
        "見せて",
        "探して",
        "呼んで",
        "行って",
        "戻って",
        "座って",
        "待って",
        "取って",
        "持ってきて",
        "ちょうだい",
        "お願い",
        "ありがとう",
        "ありがと",
    ]
    DEFAULT_INCOMPLETE_ENDINGS = [
        "を",
        "が",
        "は",
        "に",
        "へ",
        "と",
        "で",
        "の",
        "も",
        "から",
        "まで",
        "より",
        "そして",
        "それで",
        "あと",
        "それでさ",
        "でさ",
        "あとさ",
        "だから",
        "えっと",
        "あの",
        "あのさ",
    ]

    def __init__(self, complete_endings: list[str], incomplete_endings: list[str]):
        complete = self.DEFAULT_COMPLETE_ENDINGS + complete_endings
        incomplete = self.DEFAULT_INCOMPLETE_ENDINGS + incomplete_endings
        self.complete_fst = SuffixFst()
        self.incomplete_fst = SuffixFst()
        for ending in complete:
            self.complete_fst.add(ending, "complete")
        for ending in incomplete:
            self.incomplete_fst.add(ending, "partial")

    def classify(self, text: str) -> str:
        stripped = unicodedata.normalize("NFKC", text).strip()
        normalized = normalize_text(text)
        if not normalized:
            return "partial"

        incomplete = self.incomplete_fst.match_suffix(text)
        if incomplete:
            return incomplete

        if stripped.endswith(("。", ".", "!", "！", "?", "？")):
            return "complete"

        complete = self.complete_fst.match_suffix(text)
        if complete:
            return complete

        # Short noun-like fragments often need the next phrase. Longer utterances
        # without an obvious dangling particle are usable as complete sentences.
        if len(normalized) >= 8:
            return "complete"

        return "partial"


def decode_ready_segments(
    recognizer: sherpa_onnx.OfflineRecognizer,
    vad: sherpa_onnx.VoiceActivityDetector,
    sample_rate: int,
    index: int,
    wake_state: WakeState,
) -> int:
    while not vad.empty():
        offline_stream = recognizer.create_stream()
        offline_stream.accept_waveform(sample_rate, vad.front.samples)
        vad.pop()
        recognizer.decode_stream(offline_stream)
        text = offline_stream.result.text.strip()
        if text:
            index += 1
            wake_state.handle(index, text)
    return index


def run_sounddevice(
    args: argparse.Namespace,
    recognizer,
    vad,
    window_size: int,
    wake_state: WakeState,
) -> None:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        raise RuntimeError(str(e)) from e

    if args.device is not None:
        sd.default.device = (args.device, None)

    devices = sd.query_devices()
    if len(devices) == 0:
        raise SystemExit("No audio devices found.")
    print(devices)
    buffer = np.array([], dtype=np.float32)
    samples_per_read = int(0.1 * args.sample_rate)
    print("Started with sounddevice. Speak into the microphone; press Ctrl+C to stop.", file=sys.stderr)

    with sd.InputStream(channels=1, dtype="float32", samplerate=args.sample_rate) as stream:
        index = 0
        while True:
            samples, _ = stream.read(samples_per_read)
            buffer = np.concatenate([buffer, samples.reshape(-1)])

            while len(buffer) > window_size:
                vad.accept_waveform(buffer[:window_size])
                buffer = buffer[window_size:]
            index = decode_ready_segments(recognizer, vad, args.sample_rate, index, wake_state)


def ffmpeg_mic_process(args: argparse.Namespace) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required.")

    if args.backend == "alsa":
        fmt = "alsa"
        source = args.source if args.source != "default" else "default"
    else:
        fmt = "pulse"
        source = args.source

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        fmt,
        "-i",
        source,
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(args.sample_rate),
        "-",
    ]
    print(f"Capturing microphone with ffmpeg {fmt} source={source}", file=sys.stderr)
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def run_ffmpeg(
    args: argparse.Namespace,
    recognizer,
    vad,
    window_size: int,
    wake_state: WakeState,
) -> None:
    process = ffmpeg_mic_process(args)
    assert process.stdout is not None

    buffer = np.array([], dtype=np.float32)
    frames_per_read = int(0.1 * args.sample_rate)
    index = 0
    print("Started with ffmpeg. Speak into the microphone; press Ctrl+C to stop.", file=sys.stderr)

    while True:
        data = process.stdout.read(frames_per_read * 2)
        if not data:
            vad.flush()
            decode_ready_segments(recognizer, vad, args.sample_rate, index, wake_state)
            raise SystemExit("Microphone capture stopped.")

        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        buffer = np.concatenate([buffer, samples])
        while len(buffer) > window_size:
            vad.accept_waveform(buffer[:window_size])
            buffer = buffer[window_size:]
        index = decode_ready_segments(recognizer, vad, args.sample_rate, index, wake_state)


def main() -> None:
    args = parse_args()
    require_file(args.model_dir / "model.int8.onnx", "ASR model")
    require_file(args.model_dir / "tokens.txt", "Tokens")
    require_file(args.vad_model, "VAD model")

    print("Creating recognizer...", file=sys.stderr)
    recognizer = create_recognizer(args)
    vad, window_size = create_vad(args)
    sentence_endpoint = SentenceEndpoint(args.complete_ending, args.incomplete_ending)
    wake_state = WakeState(
        args.wake_word,
        args.wake_variant,
        args.wake_timeout,
        sentence_endpoint,
        args.sentence_scope,
    )
    if wake_state.enabled:
        print(f"Wake words: {', '.join(args.wake_word)}", file=sys.stderr)

    if args.backend in ("pulse", "alsa"):
        run_ffmpeg(args, recognizer, vad, window_size, wake_state)
        return

    try:
        run_sounddevice(args, recognizer, vad, window_size, wake_state)
    except RuntimeError as e:
        if args.backend == "sounddevice":
            raise SystemExit(
                "sounddevice/PortAudio is required for --backend sounddevice.\n"
                "Ubuntu/Debian OS deps: sudo apt-get install libportaudio2\n"
                f"Original error: {e}"
            )
        print(f"sounddevice unavailable, falling back to ffmpeg/pulse: {e}", file=sys.stderr)
        args.backend = "pulse"
        run_ffmpeg(args, recognizer, vad, window_size, wake_state)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
