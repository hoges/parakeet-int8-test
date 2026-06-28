# Japanese Parakeet 0.6B int8 ONNX + VAD

ローカルCPUで、NVIDIA Parakeet日本語0.6B由来のint8 ONNXモデルとSilero VADを使う最小構成です。

モデル:

- ASR: `csukuangfj/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8`
- 変換元: `nvidia/parakeet-tdt_ctc-0.6b-ja`
- VAD: `silero_vad.onnx`

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
```

## File transcription

```bash
.venv/bin/python scripts/transcribe_file.py models/parakeet-ja-int8/test_wavs/test_ja_1.wav
```

`ffmpeg` が読める音声/動画ならそのまま渡せます。

```bash
.venv/bin/python scripts/transcribe_file.py /path/to/audio_or_video.mp4 --num-threads 4
```

## Microphone + VAD

PortAudioが入っている環境では、そのまま `sounddevice` で録音できます。

```bash
.venv/bin/python scripts/mic_vad_asr.py --num-threads 4
```

この環境のようにPortAudioが未導入でも、`ffmpeg` のPulseAudio/PipeWire入力でマイクを読めます。

```bash
.venv/bin/python scripts/mic_vad_asr.py \
  --backend pulse \
  --source alsa_input.pci-0000_00_1f.3.analog-stereo \
  --num-threads 4
```

呼び出し語を使う場合:

```bash
.venv/bin/python scripts/mic_vad_asr.py \
  --backend pulse \
  --source alsa_input.pci-0000_00_1f.3.analog-stereo \
  --wake-word ポチ \
  --sentence-scope always \
  --wake-timeout 8 \
  --num-threads 4
```

`ポチ` を検出すると `[wake:ポチ]` を表示し、その後のVAD区間を文末FSTで結合します。文章として未完なら `[sentence:partial]`、完了なら `[sentence:complete]` として表示します。`ポチ` が出ていない発話は `[ignored]` になります。

`--sentence-scope always` を付けると、`ポチ` の有無に関係なく全VAD区間を文末FSTで追跡します。VADが途中で切っても、文として未完なら次の区間と結合します。

内部ではテキストFSTを使っています。

- wake prefix FST: `ポチ`, `ポチッ`, `ポッチ`, `ポっチ` などをwake扱いし、`こっち`, `どっち`, `ポーチン` は除外
- sentence endpoint suffix FST: `です`, `ます`, `でした`, `来い`, `来て`, `つけて`, `教えて` などで終われば `[sentence:complete]`、`を`, `に`, `は` などで終われば `[sentence:partial]`

文法終端を追加する場合:

```bash
--complete-ending 実行して --incomplete-ending について
```

入力デバイスを指定する場合:

```bash
.venv/bin/python scripts/mic_vad_asr.py --device 3
```

入力ソース一覧:

```bash
pactl list short sources
```

## Notes

- この構成は既にint8量子化済みのONNXをHugging Faceから取得します。元のNeMoチェックポイントから自前でONNX export/int8化したい場合は、`k2-fsa/sherpa-onnx` の `scripts/nemo/parakeet-tdt_ctc-0.6b-ja` が対応する変換スクリプトです。
- VADは発話区間ごとにASRへ渡すため、長尺音声やマイク入力でも無音区間を避けて処理できます。
