#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLI="$ROOT/build/assistvoxflow"
MODELS="$ROOT/data/models"
AUDIO="$ROOT/data/audio"

echo "=== CLI E2E: info ==="
"$CLI" info

echo "=== CLI E2E: tts (EN & TR) ==="
"$CLI" tts -m "$MODELS/supertonic-3-q8_0.gguf" -t "AssistVoxFlow CLI verification." -o "$AUDIO/cli_en.wav"
"$CLI" tts -m "$MODELS/supertonic-3-q8_0.gguf" -t "Merhaba AssistVoxFlow." -o "$AUDIO/cli_tr.wav"

echo "=== CLI E2E: vad ==="
"$CLI" vad -m "$MODELS/ggml-silero-v6.2.0.bin" -i "$AUDIO/tts_supertonic-3-q8_0_auto_en_16k.wav"

echo "=== CLI E2E: denoise ==="
"$CLI" denoise -m "$MODELS/gtcrn_streaming.safetensors" -i "$AUDIO/noisy_en_16k.wav" -o "$AUDIO/cli_denoised_en.wav"

echo "=== CLI E2E: stt (EN & TR with JSON) ==="
"$CLI" stt -m "$MODELS/ggml-large-v3-turbo-q5_0.bin" -i "$AUDIO/tts_supertonic-3-q8_0_auto_en_16k.wav" --lang en --json
"$CLI" stt -m "$MODELS/ggml-large-v3-turbo-q5_0.bin" -i "$AUDIO/tts_supertonic-3-q8_0_auto_tr_16k.wav" --lang tr --json

echo "CLI E2E PASSED."
