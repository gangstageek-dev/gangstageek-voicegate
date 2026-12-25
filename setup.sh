#!/usr/bin/env bash
# VoiceGate setup: venv + dependencies + model downloads.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

mkdir -p models
if [ ! -f models/nemo_en_titanet_small.onnx ]; then
  echo "Downloading TitaNet-small speaker model..."
  curl -L -o models/nemo_en_titanet_small.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx
fi
if [ ! -d models/sherpa-onnx-whisper-base.en ]; then
  echo "Downloading Whisper base.en (sherpa-onnx export)..."
  curl -L -o models/sherpa-onnx-whisper-base.en.tar.bz2 \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-base.en.tar.bz2
  tar xjf models/sherpa-onnx-whisper-base.en.tar.bz2 -C models
  rm models/sherpa-onnx-whisper-base.en.tar.bz2
fi

echo
echo "Setup done. Next:"
echo "  .venv/bin/python scripts/record_enrollment.py enroll"
echo "  .venv/bin/python scripts/record_enrollment.py test"
echo "  .venv/bin/python scripts/bench.py --model models/nemo_en_titanet_small.onnx --enroll clips/enroll --test clips/test --save-enrollment enrollment/speaker-titanet.npy"
echo "  .venv/bin/python scripts/voicegate.py"
