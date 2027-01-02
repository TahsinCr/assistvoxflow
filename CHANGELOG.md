# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Separate native ABI 2.0.0 from the product version. Rebuild clients and bindings together. The new loader identity prevents reuse of the incompatible 1.5 audio device layout.
- Avoid temporary device arrays, embedded catalog copies and unused mono WebRTC scratch allocations.

### Fixed

- Reject mismatched SDK and runtime ABIs before accessing native records. Check device offsets, array strides and by-value config layouts. Restore strict C99 header compatibility.
- Contain native discovery exceptions and Rust callback panics. Protect Rust session handlers across workers and retain callback storage if destruction cannot join workers.
- Handle device list allocation failures and shrinking device counts in Node.js.

- Fixed `.github/workflows/crates.yml` to restore/build the pinned Abseil prefix (`CMAKE_PREFIX_PATH`) needed by WebRTC AEC3/AGC2 during `cargo package --verify` and `cargo publish`, and added a `publish` input to `workflow_dispatch`.

## [1.5.1] - 2027-01-01

### Added

- Added `default_cache_root()` / `avf_model_default_cache_root()` (`~/.cache/assistvoxflow` base root; `default_model_cache_dir()` returns `/models`).
- Added `.verified` sidecar metadata (`size`, `mtime_ns`, `sha256`) and explicit `verify` flag on `resolve_cached_model()` / `avf_model_resolve_cached()` / Rust `ModelManager::resolve_cached_with_verify()` to avoid re-hashing large Whisper/Balbal models on every lookup.
- Added `is_loopback` field to `avf_audio_device_info_t` (C/Rust/Python/Node `isLoopback`) and loopback/monitor device detection in `avf_audio_list_devices()`.
- Added automatic silence/lowest-RMS chunking and transcript stitching in `avf_balbal_transcribe_ex()` for audio longer than 60 seconds (`balbal_max_single_pass_samples`).
- Added adaptive parallel native HTTP downloader (`src/core/http_downloader.{hpp,cpp}`, `src/core/http_downloader_apple.mm`, `tests/http_downloader_test.cpp`): single-thread event-driven `curl_multi` (Linux/macOS/Android, with `RTLD_DEFAULT` / dynamic `dlopen` / optional `AVF_USE_LINKED_CURL`), native `WinHTTP` parallel workers (Windows), and native `NSURLSession` (iOS/tvOS/watchOS); dynamic hardware- and multi-download concurrency scaling; work-stealing chunk queue with HTTP keep-alive reuse, direct offset writes, disk free-space check, and file preallocation; crash-safe ETag-validated `.part.meta` resume; automatic single-stream fallback on Range-ignoring servers; `429`/`503` backoff throttling; and presigned redirect re-probe recovery.

### Changed

- Changed cached model destination layout to `<cache_root>/<kind>/<model_name>/<filename>` (`safe_segment`) for collision-free storage.
- Refactored `src/core/model_manager.cpp` to delegate model downloads to `core::detail::http_download_file()` (removing legacy inline single-stream WinHTTP/libcurl code) and clean up `.part.meta` sidecars on model deletion and checksum mismatch.
- Consolidated `src/core/http_downloader.cpp` and `src/core/http_downloader_apple.mm` with RAII `WinHttpHandle`, shared parallel session setup/finalization, unified probe retry, shared `atomic_replace_file()`, and compact symbol/option helpers (cutting ~1,160 lines of boilerplate).
- Removed legacy `ASSISTVOXFLOW_CACHE` fallback across C++, Python, Node.js, benchmarks, E2E scripts, and `docs/API.md` in favor of unified `ASSISTVOXFLOW_CACHE_DIR` and collision-free `<cache_dir>/<kind>/<name>/<filename>` paths.

### Fixed

- Hardened `src/core/http_downloader.cpp` and `src/core/http_downloader_apple.mm`: discard `3xx` redirect bodies cleanly instead of aborting/corrupting `.part`, validate `Content-Range` start offsets on `206 Partial Content`, delete sparse preallocated `.part` and force offset `0` when falling back from parallel to single-stream (preventing stale-file `416` silent corruption, covered by `/badproxy.bin` regression test), skip redundant `Range` probes after `401`/`404`/`410`, and track `active_download_count()` plus disk-space/retry handling on iOS `NSURLSession`.
- Guarded all `avf_model_*` `extern "C"` entrypoints (`src/api/c_api.cpp`) and `avf_balbal_transcribe_ex()`'s long-audio chunking branch (`src/models/balbal/balbal.cpp`) against uncaught C++ exceptions and throwing `std::filesystem` calls; defensively freed partial results on error and avoided locking detected language on leading silent chunks.
- Fixed `avf_audio_list_devices()` (`src/audio/audio_io.cpp`) so `is_loopback` is only set for capture devices and uses case-insensitive matching covering `monitor of `, `.monitor`, `loopback`, `stereo mix`, `what u hear`, `wave out mix`, `blackhole`, `vb-cable`, and `soundflower`.
- Ignored `SIGPIPE` (and used `MSG_NOSIGNAL` on Linux) in `tests/http_downloader_test.cpp`'s mock HTTP server so mid-download cancel/probe aborts never raise `SIGPIPE` on macOS/POSIX.
- Switched default `avf_webrtc_ap_src` `FetchContent` source in `cmake/Deps.cmake` from GitLab web archive URL (`/-/archive/...tar.gz`) to direct upstream `GIT_REPOSITORY` (`https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing.git`) pinned to `AVF_WEBRTC_AP_VERSION` (preserving `AVF_WEBRTC_AP_ARCHIVE` SHA-256 verification for offline builds) so CI runners avoid unstable/throttled GitLab archive responses.

## [1.5.0] - 2026-12-22

### Added

- Upgraded `manifests/models.catalog.json` to `schema_version: 2` with official `languages` (Whisper 99/100 exact `whisper.cpp` codes, Supertonic 3 31 codes, Balbal `["tr", "en"]`), `language_count`, `auto_language_detection`, `estimated_vram_mb`, `estimated_ram_mb`, and `capabilities` (`streaming`, `file`, `pcm`, `timestamps`, `voices`, `itn`, `translate`) while preserving all v1 fields.
- Added standalone C++ `model_manager` (`src/core/model_manager.hpp`, `src/core/model_manager.cpp`) reusing `mini_json.hpp` (with added `as_bool()` accessor), embedded catalog byte array, OS-standard shared cache dir (`ASSISTVOXFLOW_CACHE_DIR` / legacy `ASSISTVOXFLOW_CACHE`), FIPS 180-4 SHA-256 verification, atomic `.part` downloads with `Range` resume and file locking, platform-native HTTPS (`WinHTTP` / dynamic `libcurl`), cancel tokens, and progress callbacks (`AVF_ENABLE_MODEL_DOWNLOAD`).
- Extended C99 ABI to `1.5.0` (`ABI 1.5.0`, API/source-compatible with new two-part SONAME `libassistvoxflow.so.1.5` / `libassistvoxflow.1.5.dylib` since `avf_session_config_t` grew from 472 to 536 bytes and `avf_session_config_default()` returns by value): added `AVF_ERR_OOM`, `AVF_ERR_NETWORK`, `AVF_ERR_CHECKSUM`, `AVF_ERR_DEVICE_DISCONNECTED`; `max_vram_mb`/`max_threads` advisory budget fields on `avf_stt_config_t`, `avf_tts_config_t`, and `avf_balbal_config_t`; standalone `on_processed_pcm` callback (works with `enable_stt = false`), enriched `on_vad_event` (`FRAME`, `SPEECH_START`, `SPEECH_END`, silence/speech durations), `on_device_event` (Miniaudio `notificationCallback` disconnect/reroute/interruption events), timestamped `on_stream_event`, `avf_session_flush`, `avf_session_reset`, `avf_session_get_telemetry`, `avf_get_resource_usage`, `avf_estimate_model_memory`, and `avf_model_*` / `avf_cancel_token_*` APIs.
- Added general-purpose idiomatic Rust SDK workspace with root `Cargo.toml` / `Cargo.lock` and single flat crate `bindings/rust/assistvoxflow/` (including `sys.rs` FFI bindings, ABI layout tests, `ModelManager`, standalone `SttEngine`/`SttStream` wrappers, `VoiceSession` with `.language()`, `.tts_language()`, `.voice()`, `on_processed_pcm`, `on_vad_event`, `on_device_event`, `on_stream_event`, `flush`, `reset`, `telemetry`, and optional `async`/`serde` features).
- Added backward-compatible v2 catalog metadata fields (`estimated_vram_mb`, `estimated_ram_mb`, `languages`, `language_count`, `auto_language_detection`, `capabilities`) to Python `ModelSpec` (`bindings/python/src/models.py`).
- Added `tests/abi_1_5_test.cpp`, a root-workspace `rust-sdk` CI job, and ignored `target/` and `bindings/rust/target/` in `.gitignore`.
- Added crates.io publishing preparation matching `webapi-provider`: standalone `Cargo.toml` metadata, `DOCS_RS` + vendored CMake static build fallback in `build.rs`, `tools/package_rust_crates.py`, Rust crate version parity check in `tools/package_release.py`, and disabled `.github/workflows/crates.yml` (`workflow_dispatch` only, `publish.if: false`) ready to enable after the initial manual publish.
- Added Linux and Windows CUDA 12.6 backend plugin build/packaging CI jobs (`07ca9b2`).

### Changed

- Configured Windows CUDA builds to use `Ninja` + MSVC (`c99f328`), scoped `/utf-8` to `C`/`CXX` compile languages for `nvcc` compatibility, and targeted `75-virtual;86-real` CUDA architectures (`f3eb262`).
- Bumped CMake project version to `1.5.0`.

### Fixed

- Enforced `max_threads` clamping and advisory `max_vram_mb` budget checks (auto CPU fallback on `AVF_BACKEND_AUTO` without explicit `device_index`; `AVF_ERR_OOM` on explicit GPU backends) across `stt.cpp`, `tts.cpp`, and `balbal.cpp`, and forwarded both fields from `avf_stt_create` to Balbal.
- Fixed `rust-sdk` CI job to extract `package/lib` from `native-dist/tahsincr-assistvoxflow-linux-*.tgz` before linking and running Rust tests.
- Fixed Windows CUDA 12.6 toolkit setup and missing Linux `cuda-nvml-dev-12-6` header (`fe3c8b8`).

## [1.4.0] - 2026-12-16

### Added

- Support dynamically loaded GGML backend plugins (`AVF_BACKEND_DL=ON`) via registry dispatch, `GGML_BACKEND_PATH` / `AVF_BACKEND_DIR` plugin resolution, and `package-vulkan`, `package-cuda`, and `package-metal` CMake presets.
- Add platform-specific Python wheels and npm `optionalDependencies` packages with zero-config packaging (`tools/package_release.py`, `tools/ci_sdk.py`), optional CUDA plugins (`assistvoxflow[cuda]` / `assistvoxflow-cuda` and `@tahsincr/assistvoxflow-cuda-*`), and automatic CUDA discovery in Python and Node.js.
- Add strict static type verification in CI (`sdk-types`) using `pyright --verifytypes assistvoxflow` (`bindings/python/tests/typecheck_api.py`) and TypeScript `tsc` (`bindings/node/tests/types.mts`).

### Changed

- Move `qvac-ggml`, `miniaudio`, and `webrtc-audio-processing` dependencies from vendored trees to pinned SHA-256 CMake `FetchContent` (`cmake/Deps.cmake`, `cmake/webrtc-ap.cmake`), and update `NOTICE`, `manifests/upstream.lock.json`, and `qvac-fabric-llm.cpp` archive hashes accordingly.
- Extract the Workbench UI into the standalone `assistflow-studio` repository while hosting the portable `benchmarks/` suite and fixtures inside the runtime repository.
- Update `README.md`, `README-TR.md`, and package badges for zero-config installs and `v1.4.0` release links.
- Remove dead upstream Supertonic CoreML, memory-fit, trace, and scalar CPU reference paths, unused capability/profile test seams, and unused Python imports (`test_python_api.py`, `convert-supertonic3-to-gguf.py`).

### Removed

- Remove the extracted Workbench UI (`tools/workbench`) and obsolete pre-FetchContent `tools/sync_upstream.py` script.

### Fixed

- Install Windows backend plugin DLLs into `bin/` and propagate staged DLL, `AVF_BACKEND_DIR`, and `VULKAN_SDK` paths during `ctest`, `ci_sdk.py`, and Windows CI.
- Preserve two-part `SOVERSION` shared libraries (`libassistvoxflow.so.1.3`, `libassistvoxflow.1.3.dylib`) alongside major `.dylib` symlinks in release packages.
- Import the optional `assistvoxflow_cuda` module dynamically for strict `pyright` checks, default-initialize `SessionPlayback` fields in `session.cpp`, and drop stale `/tmp/qvac_spike` and `avf_ggml_compat.h` references.

## [1.3.0] - 2026-12-06

### Added

- Add GTCRN PCM flush to C, C++, Python and Node.js to drain the streaming tail.
- Report playback frames explicitly discarded by a clear without changing the existing C telemetry structure.

### Changed

- Align GTCRN streaming PCM to its input and require a reset when switching between PCM and STFT.
- Bound live utterance duration, pre-roll and STT queue entries within the native replay budget.
- Require ABI 1.3.0 with matched native libraries and SDKs. Use `avf_session_destroy(&session)` for terminal C cleanup and `await session.close()` in Node.js. DSP reset functions report their status.
- Name Whisper's streaming commit mode `token_timestamps` across the native API, SDKs and Workbench.
- Validate speech sample magnitudes at standalone VAD, denoising, resampling and audio-processing boundaries.
- Run Workbench browser synthesis on a dedicated worker so capture can continue during inference.
- Pin catalog artifacts and verify SHA-256 on each cache resolution. Record source hashes, converter source identity and source precision in converted Balbal GGUF files.
- Reduce redundant work in the Balbal mel frontend while preserving whole-window normalization.
- Reuse stable Balbal log-mel frames across streaming updates while recomputing the current window's normalization.
- Resample decoded audio in blocks and reuse the playback resampling buffer across chunks of a synthesis.
- Skip unused sinc interpolation at exact phases and process both stereo channels together at fractional phases.
- Retain only the latest callback result during Python streaming STT calls.

### Fixed

- Compile MSVC sources as UTF-8 and use encoding-independent Turkish regression fixtures.
- Propagate capture finalization and DSP reset failures through session stop. Publish final STT callbacks after allocating their result.
- Stop pending Python synthesis at the native lifecycle boundary before releasing the session.
- Keep browser playback visible until queued audio drains and load only current Workbench setting values.
- Keep Python session handles alive until native calls settle, even when an async caller is cancelled.
- Reject invalid Silero probabilities, protect empty Whisper and streaming Balbal result ownership, and require consecutive high-confidence refinement passes for Balbal early stopping.
- Compare Turkish case and common composed and decomposed spellings in Balbal partial agreement without changing emitted spelling.
- Retain session handles until workers stop and report cleanup errors through the SDKs.
- Contain native VAD, audio and TTS exceptions at the public C boundary. Reset streaming STT after inference failures.
- Match browser duplex PCM and completion messages to their synthesis request.
- Preserve stream state when an STT transcript callback attempts a reentrant operation.
- Keep the session STT queue's sample count and replay state consistent when queuing a final utterance fails.
- Keep the first streaming STT deadline when a step arrives before the model's minimum audio window.
- Drain final utterances and retain accepted transcripts during Node.js `VoiceSession.close()`.
- Skip unused phase interpolation for mono sinc output at exact phases and decode directly into available PCM storage when sample rates match.
- Match the Balbal ONNX frontend's mel-frame normalization and preserve headroom while rejecting invalid STT and session PCM before neural processing.
- Report terminal session cleanup failures through the SDKs and contain exceptions at native speech and audio entry points.
- Avoid a second full PCM allocation when transferring decoded audio to the caller.
- Reject non-finite PCM at STT and session injection boundaries.
- Process oversized duplex sinc capture bursts in blocks using fixed scratch space.
- Reject MP3 files that end early when their headers provide a frame count.
- Poll Workbench browser cancellation at native synthesis checkpoints, including between CPU estimator steps.
- Validate Supertonic duration and step limits, check cancellation between per-step estimator graphs, and limit cache teardown to workers that used the closing model.
- Validate additional Balbal tensor types and finite runtime options, and select devices supported by Balbal.
- Report the initialized Whisper and Supertonic backends.
- Finish in-flight native capture and drain the render reference during stop, contain worker errors, and prevent stale STT results from interrupting newer synthesis.
- Propagate explicitly requested DSP initialization failures and require reset after a streaming GTCRN inference error.
- Preserve accepted Python final transcripts with bounded async delivery and report live iterator overflow in Python and Node.js.
- Bound browser duplex PCM in flight and report completed, cancelled, and rejected synthesis separately.
- Preserve accepted Python transcripts and wake waiting iterators after a terminal stop failure. Serialize STT operations and close Python streams before freeing their parent model.
- Guard Node session operations during close and return the typed cancellation status from native synthesis.
- Replay failed streaming recognition from the retained final PCM and give the final callback the same trimmed utterance sent for recognition.
- Preserve playback errors, use the actual device stream rate for synthesis and AEC, and downmix render taps using their channel count. Reject decoder failures and truncated RIFF audio.
- Validate Balbal exporter weights and architecture. Pin Hugging Face Whisper inputs, support indexed safetensors shards and reject incompatible output projections.

### Known limitations

- Full-duplex sessions and barge-in remain experimental. Validate interruption behavior with the target audio routing and devices.

## [1.2.0-beta] - 2026-12-03

### Added

- Expose sample-rate-aware native audio telemetry in C, Python, Node.js, and Workbench.
- Add `VoiceSession.speakAsync()` to the Node.js SDK so native synthesis can run without blocking the event loop.
- Add `AVF_WHISPER_FULL_AUDIO_CTX=1` to use Whisper's full audio context for short batch and streaming inputs.

### Changed

- Route local-device Workbench duplex through native VoiceSession capture and playback, and serialize model and session lifecycle operations.
- Make Linux glibc allocator tuning opt-in through `AVF_TUNE_ALLOCATOR=1`.
- Limit individual Balbal inference windows to 60 seconds. Use streaming for longer recordings.
- Document that agreed streaming transcripts can be revised until the final event.
- Allow manual PyPI and npm publishing from the release workflow alongside tag-triggered publishing.
- Update the Workbench to Lucide React 1.84.0 and simplify the PyPI and npm badge labels in both READMEs.

### Fixed

- Preserve linear resampler state on output-capacity errors and bound streaming GTCRN buffering.
- Check Balbal's selected backend, GGUF metadata and tensor shapes, and release graph and worker resources on inference failure.
- Distinguish playback end from underruns, account for queued playback during barge-in, and acknowledge ring clearing before new PCM writes.
- Report DSP and VAD errors to session callers and enforce the utterance limit across the entire captured span.
- Roll back voice session startup if a worker or audio device fails to start.
- Preserve valid audio configuration defaults and smoke tests in reduced-feature builds.
- Use the same Whisper log-probability filtering in batch and streaming recognition, and preserve spoken repetitions.
- Require agreed or final text for STT-confirmed interruption and reject overlapping TTS inference and option changes on the same handle.
- Release Supertonic graph caches held by live synthesis workers before freeing their model backend.
- Bound Node.js callback queues, reserve space to finish delivering queued final transcripts on stop, and report final transcript overload to callers.
- Scope Workbench synthesis cancellation to the requesting connection and prevent callbacks from closed sessions reaching new sessions.
- Validate Silero thresholds and reset recurrent state before screening each independently transcribed file.
- Correct the Python SDK type check for `ctypes` field descriptors in audio telemetry.
- Publish the verified npm tarball by absolute path and attach npm provenance through Trusted Publishing.
- Allow extra startup time for virtual PulseAudio devices in Linux CI and print audio counters when the duplex smoke test times out.

### Security

- Restrict Workbench browser WebSocket upgrades to loopback origins.

## [1.1.0-beta] - 2026-12-02

### Changed

- GitHub Releases are published manually using the verified workflow artifacts. Tag pushes still trigger automated publishing to PyPI and npm.
- Read Balbal acoustic-memory score tensors in place when the backend exposes host-accessible buffers, eliminating duplicate score arrays.
- Reuse the Workbench resampler's window coefficients across phases during initialization.

### Fixed

- Align the raw and GTCRN capture paths on the same PCM samples and drain both paths when a session stops.
- Reject reentrant session capture and synthesis calls, and finalize Node.js sessions off the event loop.
- Enforce Supertonic's configured Unicode chunk limit, including the first chunk and closing punctuation.
- Prefer a low-energy STT boundary for continuous speech when the window contains no quiet span.
- Score automatic-language corpus runs against the independently declared reference language.

- Limit requests to Workbench settings, model management, and benchmark routes. Allow one benchmark process at a time and stop it when its streaming client disconnects.
- Calculate Balbal acoustic-memory tensor dimensions in 64-bit arithmetic.
- Reject audio stream ring buffers beyond miniaudio's byte capacity before narrowing their frame counts or opening an audio device.
- Bound audio ring-buffer read and write requests before miniaudio converts frame counts to bytes.
- Preserve explicit session denoise and STT streaming modes. Finalize active speech and drain the denoiser tail on stop. Guard the session lifecycle against reentrant callbacks.
- Finalize long STT windows near quiet boundaries and retain undecoded PCM for the next window.
- Capture Workbench audio with AudioWorklet when available and use phase-continuous, band-limited resampling for non-16 kHz input.

### Added

- Add opt-in Turkish CTC prefix search for uncertain Balbal final results across the C, Python, and Node.js SDKs.
- Add transcript corpora, WER/CER, multi-chunk TTS input and timing, and process memory reporting to the benchmark suite.

## [1.0.0-beta] - 2026-12-01

### Added

- Established the GPL-3.0-only repository, third-party attribution and license inventory, pinned upstream sources, model catalog, build presets, and continuous integration.
- Added a C99 ABI with capability and device discovery, hardware profiles, model recommendation, and deterministic handle cleanup. Added C++17 RAII wrappers, the native CLI, and typed Python and ESM Node.js SDKs.
- Integrated GGML-based Whisper, bilingual Balbal v2 and v2 Manas, and Supertonic 3. Added model-specific recognition controls, runtime STT/TTS updates, incremental PCM recognition with LocalAgreement and Whisper AlignAtt, and streamed synthesis.
- Added Silero VAD, GTCRN streaming and offline denoising, miniaudio file and device I/O, linear and polyphase Kaiser-sinc resampling, and WebRTC AEC3, AGC2, and high-pass filtering.
- Added duplex voice sessions with microphone and playback routing, VAD hysteresis, configurable pre-roll and utterance windows, asynchronous recognition, interim and final transcript callbacks, and four barge-in strategies. Added asyncio and Node async-iterator support.
- Added runtime controls for decoding prompts, timestamps, beam size, language, temperature, Balbal blank bias and number normalization, and Supertonic voice, sampling steps, speed, seed, and adaptive chunk limits.
- Added the React Workbench with a Node.js worker, persistent settings, model management, live transcription and synthesis, playback pacing, audio effect comparisons, resource telemetry, and benchmark reports.
- Added shared model downloads with checksum verification, standalone Supertonic and Balbal GGUF converters, and catalog entries for available Whisper, Supertonic, Balbal, Silero, and GTCRN weights.
- Added local speech and synthesis CLI commands, microphone sessions, device discovery, and VAD and denoising commands for audio files.
- Added native and SDK tests, real-model Python/Node/CLI end-to-end checks, configurable hardware and latency benchmarks, and upstream audit tools.
- Added Linux, macOS, and Windows C/C++ checks and an installed SDK matrix for Python 3.10–3.15 and Node.js 18, 20, 22, 24, and 26. Native builds are shared across SDK jobs, and CI and CodeQL use the same pinned Abseil source.
- Added CodeQL, dependency review, and tag-gated publishing to PyPI, npm, and GitHub Releases. Beta tags publish to the npm beta channel and create GitHub prereleases.
- Exposed release version information through the C and C++ APIs, Python, Node.js, and the CLI. The numeric native ABI version is available separately.
- Added installed CMake package targets, a portable Linux CPU packaging preset, standalone SDK builds with bundled model catalogs, and installed-artifact checks.
- Added a hosted smoke test for Workbench startup and client-side route fallback.
- Added a Turkish README, language navigation, and PyPI and npm badges. Documented first-time registry setup and C/C++ distribution options.

### Changed

- Linked the README package badges to their exact registry versions, added the GitHub logo to the CI badge, and removed the standalone version badge.

- Unified Whisper and Balbal behind the same STT interface and organized the native model code by engine. Kept configuration defaults available independently of compiled model support.
- Added typed standalone streams in Python and Node, named backend and mode options, and engine-specific runtime settings. Matched Node's TypeScript subpath declarations to its exports. Exposed SDK controls for reset and stream delay.
- Improved Balbal with FFT-based mel extraction, cached embeddings, memory-mapped PKM values, parallel bounded selection, compact refiner transfers, bounded CTC search for uncertain English results, and configurable idle memory release.
- Improved Supertonic loading with memory mapping, parallel conversion and Vulkan uploads, smaller retained CPU weight formats, and lightweight GPU warm-up. Limited streamed audio buffering, kept punctuation and quoted phrases together, and smoothed gain and speaking-rate transitions across chunks.
- Set the default Supertonic speaking speed to `1.0`.
- Reduced audio and session buffer copies, reused denoiser FFT state and GTCRN processing buffers, preserved resampler phase, and aligned the AEC3 reference with playback.
- Deferred unnecessary hardware probes, consolidated Workbench file and telemetry queries, and applied model-specific default quantization consistently.
- Added configuration and timing metadata to benchmark reports, including active backends, first-audio latency, real-time factor, and compatible-input comparisons. The Workbench also exposes audio effect comparisons and model resource snapshots.
- Updated documentation, package metadata, release validation, and package discovery for SDKs installed outside the repository.
- Updated the Workbench frontend to Lucide React 1, Vite 8, and the Vite React plugin 6.
- Updated GitHub Actions and Workbench build dependencies. The server now uses Express 5 and Multer 2, and both Workbench packages build with TypeScript 7.

### Fixed

- Validate device, model, PCM, and audio file boundaries, preserve JSON numeric precision, and propagate native DSP and inference errors through the CLI and SDKs.
- Preserve live recognition window and audio queue boundaries, language results, listener restarts, and VAD thresholds. Prevent unfinished Balbal words from being committed early and preserve ambiguous Turkish number phrases.
- Honor explicit model quantization and locale choices, validate model downloads before caching, and keep native symbols loadable in reduced-feature builds.
- Fix TTS stop/restart and cancellation handling, native callback cleanup, long-running graph cache release, and streaming output seams. Remove speculative duration work before the first Supertonic chunk.
- Keep the Workbench catalog consistent when files are removed during listing. Scope file operations to valid audio and model assets, and keep browser PCM resampling and playback state continuous.
- Compare benchmark runs only when their inputs, backend, and settings match. Record actual session callback timing and avoid loading references for unused benchmark suites.
- Reject SDK/native ABI mismatches and prevent out-of-bounds device result iteration when the reported device count changes.
- Configured an install destination for public GGML headers when packaging shared backends.
- Switched the npm tag workflow to Trusted Publishing, documented the one-time initial package publication, and pinned the npm packaging toolchain for integrity checks.
- Provisioned virtual duplex audio for Linux CI and used a current Python interpreter for archive extraction while retaining Python 3.10 and 3.11 as SDK test targets.

### Known limitations

- Full-duplex sessions and barge-in remain experimental. Validate interruption behavior with the target microphone, playback device, and audio routing before relying on it.

[Unreleased]: https://github.com/TahsinCr/assistvoxflow/compare/v1.4.0...main
[1.4.0]: https://github.com/TahsinCr/assistvoxflow/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/TahsinCr/assistvoxflow/compare/v1.2.0-beta...v1.3.0
[1.2.0-beta]: https://github.com/TahsinCr/assistvoxflow/compare/v1.1.0-beta...v1.2.0-beta
[1.1.0-beta]: https://github.com/TahsinCr/assistvoxflow/releases/tag/v1.1.0-beta
[1.0.0-beta]: https://github.com/TahsinCr/assistvoxflow/releases/tag/v1.0.0-beta
