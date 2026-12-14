# AssistVoxFlow Hardware Benchmark Suite

Dedicated, configurable performance benchmarking (`benchmarks/run_benchmark.py`) for AssistVoxFlow (and consumed externally by [AssistFlowStudio](https://github.com/TahsinCr/assistflow-studio)).

## Quick Start

```bash
# 1. Ensure AssistVoxFlow runtime is built or installed via pip/npm and models are available (data/models or ASSISTFLOW_MODELS_DIR)
# 2. Run default full benchmark (all local models, 1 warmup, 3 measured runs)
python3 benchmarks/run_benchmark.py

# 3. Fine-grained custom benchmark runs
python3 benchmarks/run_benchmark.py --suite tts,stt --backends gpu,cpu --runs 5 --warmup 2
python3 benchmarks/run_benchmark.py --suite stt --stt-models ggml-large-v3-turbo-q5_0.bin --stt-lang en --stt-beam-size 1
python3 benchmarks/run_benchmark.py --suite tts --tts-models supertonic-3-f16.gguf --tts-steps 5 --no-tts-prewarm
python3 benchmarks/run_benchmark.py --compare benchmarks/reports/<previous>.json --no-save
```

## Measured Metrics (Schema v2)
- `cold_load_ms`: Model initialization + backend/shader setup time.
- `latency_ms` (`min`, `mean`, `p50`, `p95`, `max`): Warm inference latency percentiles.
- `rtf` / `batch_rtf`: Real-Time Factor (`inference_time / audio_duration`, lower is faster).
- `stream_ttfa_ms`: Time-To-First-Audio for chunked streaming TTS.
- `similarity`: Text normalization similarity against reference transcript for STT.
- `error_rates` reports WER and CER per recording. `stt_corpus` pools edit counts by model, backend, and language.
- `cpu_time_ms` measures STT process CPU time across all threads during each decode.
- `process_peak_rss_mib` measures peak resident memory for the whole run on Linux and macOS. Run each model, backend, and thread setting in a separate process for memory comparisons.
- `stream_max_inter_chunk_ms` and `stream_max_boundary_sample_step` measure the largest delivery gap and sample discontinuity in multi-chunk TTS runs.

## Recorded speech and longer streams

Create a UTF-8 JSONL manifest with one recording and human transcript per line. Audio paths are relative to the manifest. Use `auto` for code-switching cases and keep a separate result group for those cases.
For automatic language detection on a monolingual clip, set `"language": "auto"` and `"reference_language": "tr"` or `"reference_language": "en"`. The latter controls scoring only.

```json
{"id":"tr-01","audio":"recordings/tr-01.wav","reference":"Bugün hava çok güzel.","language":"tr"}
```

```bash
python benchmarks/run_benchmark.py --suite stt --stt-corpus corpus.jsonl --backends cpu --threads 4 --runs 20
python benchmarks/run_benchmark.py --suite tts --tts-text-file long-tr.txt --tts-lang tr --backends cpu --threads 4 --runs 20
```

Use the same corpus and settings in separate processes for each thread count. Compare Balbal with and without `--balbal-turkish-prefix-search` before adopting it. Run longer measurements for stable tail latency. Energy consumption requires hardware counters. Evaluate natural phrasing and chunk joins by listening to recordings.

## Report Naming
`<UTC_TIMESTAMP>_<OS>_<ARCH>_<PRIMARY_DEVICE>.{json,md}` in `benchmarks/reports/`.
