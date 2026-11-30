# Changelog

All notable changes to AssistVoxFlow (`assistvoxflow.cpp`) are documented in this file.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initialize repository structure with `GPL-3.0-only` license, third-party `NOTICE` attributions, `manifests/licenses/`, `manifests/upstream.lock.json`, shared `manifests/models.catalog.json`, and GitHub Actions CI (`.github/workflows/ci.yml`).
- Add single-engine `QVAC GGML v0.27.0` inference foundation (`Vulkan` + `NoBLAS` CPU default, `GGML_LLAMAFILE=ON`).
- Add modular C99 ABI (`include/assistvoxflow/types.h`, `include/assistvoxflow/assistvoxflow.h`) with `avf_` prefix, capability discovery (`avf_get_capabilities`), and hardware auto-selection policy (`NPU > GPU > iGPU > CPU` with zero silent CPU fallback).
- Add modular CMake build system (`CMakeLists.txt`) with `AVF_ENABLE_*` feature toggles and `GNUInstallDirs` install targets.
- Integrate pruned `whisper.cpp v1.9.4` (preserving QVAC mobile/GPU patches) for `avf_stt_t` (Whisper STT + file transcription + beam/temperature/prompt tuning) and `avf_vad_t` (Silero VAD).
- Integrate pruned `qvac-speech` Supertonic 3 engine (`avf_tts_t` with `stream_chunk_tokens=80`, `stream_first_chunk_tokens=45`, `stream_min_chunk_tokens=30`, `stream_chunk_tolerance_pct=20` adaptive text chunking, `prewarm`, and `NoBLAS` CPU auto-policy, excluding LavaSR).
- Upgrade Engineering Workbench (`tools/workbench/`) with TTS Just-in-Time backpressure pacing (`just_in_time` vs `burst`), instant stream cancellation (`cmd: stop`), live chunk timeline telemetry, loaded model `size_mb` status, and non-blocking async PCM worker queue in `/ws/duplex`.
- Add Workbench **Resources** tab and `/api/system/usage` + `/api/models/reload` endpoints: live process RSS/CPU/threads, system RAM/CPU/load, NVIDIA GPU VRAM/util/temp/power, and per-model RAM/VRAM load deltas, threads, uptime, ops and 10 s duty with one-click Reload/Unload.
- Port minimal `audio.cpp` GTCRN neural denoiser closure (`third_party/gtcrn` + `avf_gtcrn_shim.cpp`) onto `QVAC GGML v0.27.0` with stateful STFT (`avf_denoiser_process_stft_frame`), streaming 16 kHz PCM (`avf_denoiser_process_pcm`), and offline denoising (`avf_denoiser_denoise_offline`).
- Add native `balbal-v2` / `balbal-v2-manas` GGML + Vulkan/CPU STT engine (`src/models/avf_balbal.cpp`, `avf_balbal_*` C99 API, Python `avf.BalbalSTT`, `tools/models/convert-balbal-to-gguf.py`) as an independent STT interface alongside Whisper, and add `tests/balbal_stt_test.cpp`.
- Add CTest suites (`backend_smoke_test.cpp`, `c_api_test.cpp`, `gtcrn_denoiser_test.cpp`, `audio_io_test.cpp`, `webrtc_ap_test.cpp`, `session_test.cpp`).
- Add `tools/check_updates.py`, `tools/sync_upstream.py`, and `tools/validation_run_all.sh` for manifest-driven upstream update checking, staged syncing, and full C/C++/Python/Node.js regression validation.
- Add shared `data/models/` downloader (`tools/models/download.py` + `convert-supertonic2-to-gguf.py`), real-model Python/Node.js/CLI E2E benchmark suite (`tools/run_e2e.py`, `tools/run_e2e.mjs`, `tools/run_cli_e2e.sh`), `VoiceSession.on_partial_transcript` / `on_utterance` Python callbacks, `avf_stt_stream` immediate audio-window trimming fix, and archived hardware benchmark reports under `benchmarks/reports/`.
- Add configurable barge-in strategies (`AVF_BARGE_IN_IMMEDIATE`, `AVF_BARGE_IN_SUSTAINED`, `AVF_BARGE_IN_HIGH_THRESHOLD`, `AVF_BARGE_IN_STT_CONFIRMED`) across the C99/C++ session runtime and Python bindings, and add the dark engineering Workbench UI (`tools/workbench/server.py` + `tools/workbench/web/` + `make workbench`).
- Add zero-dependency `mini_json` (`src/core/mini_json.hpp`) with unit tests (`tests/mini_json_test.cpp`) replacing `nlohmann/json`.
- Add dedicated model CTest suites (`tests/whisper_stt_test.cpp`, `tests/supertonic_tts_test.cpp`) and shared test fixtures under `tests/fixtures/`.
- Add Workbench server worker host abstraction (`tools/workbench/server/src/workerHost.ts`) and expose full STT streaming/model controls (Balbal ITN, temperature, blank bias, AlignAtt tail, adaptive refinement) in Workbench.

### Changed

- Skip memory probes in device counting and backend selection, retain only the CPU frontend data Balbal inference uses, and reduce filesystem and GPU telemetry queries in Workbench.

- Reorganize `src/models/` into clean per-model modules (`balbal/`, `whisper/`, `supertonic/`, `gtcrn/`), migrating pruned `whisper.cpp` and `gtcrn` sources directly under `src/models/` on the shared `QVAC GGML` engine.
- Improve Supertonic TTS streaming quality and naturalness: conjunction-aware chunk breaks (`scan_for_conjunction`), punctuation-aware pause preservation (300 ms sentence end, 160 ms clause, ~28 ms crossfade on mid-sentence splits), punctuation-aware median speech-rate stabilization (`utterance_ref_spl`) with single-sentence adaptive ceiling (160–170 chars), and stateful studio EQ (`+0.9 dB @ 220 Hz`, `+1.4 dB @ 3.2 kHz`, `-0.8 dB @ 6.8 kHz`).
- Optimize Balbal mel-filter edge skipping, denoiser streaming FFT buffer reuse, Workbench WAV chunk encoding, and browser capture resampler phase continuity.
- Trim only digital silence around Balbal utterances, transfer token IDs between refiner stages, and use a bounded CTC search for uncertain English final results.

### Fixed

- Honor explicit model quantization requests in native recommendations and SDK catalog fallbacks.
- Compare benchmark rows only when their model, backend and input match. Keep Workbench catalog responses consistent when model files disappear during listing.

- Return the decoder language in streaming STT results and wait for native TTS cancellation before Python stream cleanup completes.
- Honor explicit Balbal language requests, preserve ambiguous Turkish number phrases, and keep the unfinished rightmost word provisional during streaming.
- Preserve numeric precision when writing model and runtime JSON, and scope Workbench file operations to temporary audio files or local model filenames.
- Reuse Supertonic duration previews and enforce the adaptive chunk ceiling on both cold and busy devices.
- Wait for the asynchronous STT worker in end-to-end tests and timestamp the actual session callback in benchmarks.
- Release Node session error callbacks during explicit close.

- Start `stt_worker` asynchronously in `avf_session_start` (`src/pipeline/session.cpp`) even when `enable_audio_io` is false, preventing synchronous Whisper inference from blocking WebSocket capture frames, freezing VAD at 100%, and stalling live transcription.
- Disable destructive `-42 dB` `trimChunkTail` override on streaming TTS chunks in Workbench (`tools/workbench/server/src/worker.ts` and `tools/workbench/web/src/App.tsx`) so C++ punctuation pauses are preserved.
- Preserve resampling and live STT stream boundaries across session resets and benchmark language selection.

### Removed

- Remove `third_party/nlohmann/json.hpp`, `third_party/whisper.cpp/`, and `third_party/gtcrn/` after migrating and pruning required runtime sources into `src/`; update `NOTICE` and `README.md` accordingly.
