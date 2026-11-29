# AssistVoxFlow Hardware Benchmark Suite

Dedicated, configurable performance benchmarking (`benchmarks/run_benchmark.py`), cleanly separated from functional E2E tests (`tools/e2e/`).

## Quick Start

```bash
# 1. Build AssistVoxFlow & download models
make build
make download-models

# 2. Run default full benchmark (all local models, 1 warmup, 3 measured runs)
make benchmark

# 3. Fine-grained custom benchmark runs
make benchmark ARGS="--suite tts,stt --backends gpu,cpu --runs 5 --warmup 2"
make benchmark ARGS="--suite stt --stt-models ggml-large-v3-turbo-q5_0.bin --stt-lang en --stt-beam-size 1"
make benchmark ARGS="--suite tts --tts-models supertonic-3-f16.gguf --tts-steps 5 --no-tts-prewarm"
make benchmark ARGS="--compare benchmarks/reports/<previous>.json --no-save"
```

## Measured Metrics (Schema v2)
- `cold_load_ms`: Model initialization + backend/shader setup time.
- `latency_ms` (`min`, `mean`, `p50`, `p95`, `max`): Warm inference latency percentiles.
- `rtf` / `batch_rtf`: Real-Time Factor (`inference_time / audio_duration`, lower is faster).
- `stream_ttfa_ms`: Time-To-First-Audio for chunked streaming TTS.
- `similarity`: Text normalization similarity against reference transcript for STT.

## Report Naming
`<UTC_TIMESTAMP>_<OS>_<ARCH>_<PRIMARY_DEVICE>.{json,md}` in `benchmarks/reports/`.
