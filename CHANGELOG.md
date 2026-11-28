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
- Add Phase 1–3 CTest suites (`phase1_smoke.cpp`, `phase2_c_api_test.cpp`, `phase3_gtcrn_test.cpp`).
- Integrate `miniaudio v0.11.24` (`third_party/miniaudio/miniaudio.h`) in `src/audio/avf_audio_io.cpp` for zero-allocation real-time capture/playback/duplex audio streams, lock-free SPSC ring buffers, resampling (`avf_resampler_t`), and WAV/MP3/FLAC file I/O.
- Integrate `webrtc-audio-processing v2.1` (`third_party/webrtc-ap`) via pure CMake (`avf_webrtc_ap`) in `src/audio/avf_webrtc_ap.cpp` for `10 ms` frame-aligned High-Pass Filter, AEC3 echo cancellation, and AGC2 adaptive gain control.
- Add Phase 4–5 CTest suites (`phase4_audio_io_test.cpp`, `phase5_webrtc_ap_test.cpp`).
- Add `avf_stt_stream_t` (`src/models/avf_stt_stream.cpp`) supporting `AVF_STT_STREAM_NONE`, `AVF_STT_STREAM_AUTO` (discrete `GPU`/`NPU` -> `AlignAtt`; `iGPU`/`CPU` -> `LocalAgreement-2`), `AVF_STT_STREAM_LOCAL_AGREEMENT`, and `AVF_STT_STREAM_ALIGN_ATT`.
- Add composable full-duplex `avf_session_t` (`src/pipeline/avf_session.cpp`) orchestrating `Miniaudio -> WebRTC AEC3/AGC2/HPF -> GTCRN (OFF/VAD_ONLY/STT_ONLY/FULL) -> Silero VAD (512-sample windows) -> Whisper STT` and `Supertonic 3 TTS -> Playback + AEC3 Render Reference` with instant barge-in cancellation.
- Add header-only C++17 RAII wrapper (`include/assistvoxflow/assistvoxflow.hpp`), zero-dependency native CLI (`src/cli/main.cpp`), and Phase 6 CTest (`tests/phase6_session_test.cpp`).
- Add Python 3.10+ bindings (`bindings/python/`) backed by C99 `ctypes` (`_native.py`), required `numpy>=1.24` zero-copy arrays (`_compat.py`), and hardware-aware `ModelRegistry` (`_models.py`) reading `manifests/models.catalog.json`.
- Add Node.js 18+ / TypeScript N-API bindings (`bindings/node/`) with zero-dependency C11 `avf_napi.c`, thread-safe session callbacks, `Float32Array` zero-copy views, `index.d.ts`, and shared `ModelRegistry` (`_models.mjs`).
- Add project `README.md` with badges, architecture table, modular CMake flags, and C99/C++17/CLI/Python/Node.js quick-start examples.
- Add `tools/upstream/check_updates.py`, `tools/upstream/sync_upstream.py`, and `tools/validation/run_all.sh` for manifest-driven upstream update checking, staged syncing, and full C/C++/Python/Node.js regression validation.
- Add root `COPYRIGHT`, developer `Makefile`, `.editorconfig`, and full `CMakePresets.json` (`configurePresets`, `buildPresets`, `testPresets`), and silence CMake deprecation warning in `third_party/whisper.cpp/CMakeLists.txt`.
- Add shared `data/models/` downloader (`tools/models/download.py` + `convert-supertonic2-to-gguf.py`), real-model Python/Node.js/CLI E2E benchmark suite (`tools/e2e/`), `VoiceSession.on_partial_transcript` / `on_utterance` Python callbacks, `avf_stt_stream` immediate audio-window trimming fix, and archived hardware benchmark reports under `benchmarks/reports/`.
- Add configurable barge-in strategies (`AVF_BARGE_IN_IMMEDIATE`, `AVF_BARGE_IN_SUSTAINED`, `AVF_BARGE_IN_HIGH_THRESHOLD`, `AVF_BARGE_IN_STT_CONFIRMED`) across the C99/C++ session runtime and Python bindings, and add the dark engineering Workbench UI (`tools/workbench/server.py` + `tools/workbench/web/` + `make workbench`).
