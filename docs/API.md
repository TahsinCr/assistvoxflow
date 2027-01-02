# API guide

## Runtime and ownership

| Surface | Entry point | Lifetime |
| --- | --- | --- |
| C99 | `assistvoxflow/assistvoxflow.h` | Create opaque handles with `avf_*_create` and release them with the matching `avf_*_free`. |
| C++17 | `assistvoxflow/assistvoxflow.hpp` | RAII handles and owning result objects. A `SttStream` retains its STT model. |
| Python | `assistvoxflow` | Context managers or explicit `close()`. PCM output is a NumPy `float32` array. |
| Node.js | `assistvoxflow` and typed subpaths | Explicit `close()` or `using` on runtimes that support it. PCM output is a `Float32Array`. |

Use a single thread at a time per inference handle unless an operation is explicitly documented as safe from another thread. C input buffers and strings belong to the caller. Free C PCM and transcript results with `avf_audio_buffer_free` and `avf_stt_result_free`. C streaming callback data is borrowed for the duration of the callback. Check the status before using output values and read `avf_last_error()` on the calling thread for details.

Discover the compiled features, compute devices, and model variants through the runtime API. Status-returning entry points for disabled engines report `AVF_ERR_DISABLED_FEATURE`. CPU and Vulkan are the locally verified execution paths. Accelerator availability depends on the build and device.

## Version information

| Surface | Release version | Native ABI |
| --- | --- | --- |
| C99 | `AVF_VERSION_STRING` in the headers and `avf_version()` in the loaded runtime | `avf_abi_version()` |
| C++17 | `avf::version()` | `avf::capabilities().abi_version` |
| Python | `assistvoxflow.__version__` in PEP 440 format | `assistvoxflow.capabilities().abi_version` |
| Node.js and TypeScript | Named `version` export from `assistvoxflow` | `capabilities().abiVersion` from `assistvoxflow/runtime` |
| Rust | `version()` | `abi_version()` |
| CLI | `assistvoxflow --version` | |

### Native ABI policy

The unreleased headers target ABI **2.0.0** (`0x020000`). Product releases may share an ABI. Rebuild native applications and bindings together when the ABI changes. The loader identifies this generation as `libassistvoxflow.so.2`, `libassistvoxflow.2.dylib` or `assistvoxflow-2.dll`. Never redirect an older loader name to this library.

- Dynamic C loaders and Rust raw `sys` callers must compare `avf_abi_version()` with `AVF_ABI_VERSION` before any layout-dependent call. The high-level SDKs check this themselves. Keep the number unchanged for compatible releases. Breaks require a new ABI major and loader identity.
- Use natural alignment, one-byte booleans and four-byte enums. Array elements have fixed offsets and stride. Device enumeration returns the available count and writes at most the supplied capacity. Consume the smaller count if devices change between calls.
- In 1.5.1 the loopback flag moved the device name from byte 7 to byte 8 without changing the 264-byte stride. ABI 2 fixes the flag at 7 and the name at 8. Treat field moves, padding reuse, enum width changes and changes to embedded or by-value records as ABI breaks.
- Initialize configurations with their default functions. For sized output records set `struct_size` to the caller's size. The size validates available storage. It cannot negotiate a by-value return or an array stride. Future pointer-only extensions must preserve the existing prefix and bound each access by the supplied size.
- Rust session handlers can run on different native threads. With panic unwinding enabled, a panicking session or STT handler is disabled. A panicking download progress handler requests cancellation.

## Speech recognition

`STT` selects the engine from the model file. Use `WhisperOptions` and `BalbalOptions` for load-time settings. Change individual settings on a loaded model with `set_options` in Python or `setOptions` in Node. Whisper and Balbal updates live under separate nested option objects.

```python
from assistvoxflow import STT, BalbalRuntimeOptions

with STT("data/models/balbal-v2-manas-q8_0.gguf", language="tr") as stt:
    stt.set_options(balbal=BalbalRuntimeOptions(itn=False))
    with stt.stream(mode="local_agreement") as stream:
        update = stream.push_pcm([0.0] * 1600)
        result = stream.flush()
```

The standalone stream consumes mono 16 kHz PCM. A push returns a partial transcript when an inference step runs. `flush()` returns the final result and resets the utterance. Closing a Python STT model also closes its streams. Keep the model open while using any of its streams. Balbal accepts `tr` and `en` and reports `und` when automatic text-based language inference is inconclusive.

Balbal offers opt-in bounded CTC prefix search on uncertain Turkish final results through `turkish_prefix_search` in C and Python and `turkishPrefixSearch` in Node.js. The default decoder and the partial transcript path retain their existing settings.

## Synthesis and audio

`TTS` offers batch synthesis, chunk callbacks in C/C++/Node, and a Python chunk iterator. Voice, language, speed, inference steps, and chunk limits can be changed on a loaded model. Keep callback work brief to avoid delaying the next chunk. Interrupted synthesis reports `AVF_ERR_CANCELLED` in C, status `7` in Python and error code `AVF_7` in Node.js.

Audio buffers contain interleaved float32 PCM with their sample rate and channel count. Low-level C and C++ resampler and audio processor APIs use frame counts, while Python and Node accept interleaved sample arrays. Flush a resampler after its final input block to emit buffered samples. WebRTC audio processing accepts 10 ms blocks.

Offline file loading returns the entire decoded output as a PCM buffer. Decoder errors are propagated. WAV, FLAC and MP3 with a declared frame count also have a length check, and RIFF WAV has a declared data-size check. The completeness checks for formats without a reliable declared length depend on the decoder. STT and session PCM injection expect normalized float PCM, nominally in [-1, 1]. Finite samples up to magnitude 16 are accepted as headroom. Out-of-range samples are rejected without clipping. Real-time device callbacks and low-level DSP calls expect finite input from the caller.

`VoiceSession` combines optional STT, TTS, VAD, denoising, audio processing, and device I/O. Configure barge-in independently of language and backend selection. With text-confirmed barge-in, a recognition result can interrupt the playback generation active at the speech onset. Use the asynchronous iterator for turn-based applications, or register callbacks for partial transcripts, speech state, VAD probability, completed utterances, and errors. Session iterators retain up to 64 accepted final utterances and report overflow after delivering them. Python iterators already waiting for a final result receive a terminal stop failure after draining their accepted results.

Session settings preserve explicit `NONE` streaming and `OFF` denoising. Select `AUTO` or a concrete streaming mode to receive partial transcripts. Whisper's `TOKEN_TIMESTAMPS` mode commits text using token timing and a configurable tail margin. Select a denoise mode to load and apply a denoiser. Invoke lifecycle, capture and synthesis calls from outside the C session's callbacks. In Node.js, `await session.stop()` finalizes speech off the event loop and delivers queued final utterances before closing or restarting. `await session.close()` also drains final utterances from a running session and leaves accepted results available to the iterator. Speech-state, VAD and partial callbacks are dispatched independently.

In C, use `avf_session_stop()` when the session may be restarted. For terminal cleanup call `avf_session_destroy(&session)` with no concurrent operations. A null handle on return means that ownership was consumed. If the handle remains valid, retry cleanup. C++, Python and Node.js surface cleanup errors. Node.js uses `await session.close()` for terminal cleanup, including from an async resource scope. Match the runtime, headers and SDK ABI.

Terminal destruction uses a version-specific contract with its own symbol, `avf_session_destroy`. C++ destructors and Node.js finalizers attempt cleanup once. If a worker cannot be joined, resources it can still access are retained. Use explicit close to observe the outcome.

## Models and versions

The model registry resolves local paths, cached model entries, and then configured downloads. Explicit model and quantization requests are checked against the catalog. The registry streams a full SHA-256 check before accepting a download and each time it returns a cached catalog model. Using the returned path assumes the cache and its parent directories remain writable only by trusted processes between verification and model load. An explicit file path gives the caller responsibility for verification.

C clients can use `avf_tts_synthesize_stream_polled()` and Node clients can pass `shouldCancel` to `synthesizeStream()`. The callback runs on the synthesis thread before emitting PCM and between CPU estimator steps. Fused accelerator kernels can complete their current dispatch before cancellation is observed.

Start a voice session before pushing capture PCM or synthesizing speech. Node.js `speakAsync()` leaves the event loop available for interruption. Its `stop()` drains pending final callbacks and rejects with `AVF_SESSION_OVERLOAD` if final events could not be queued. The async iterator reports its own backlog overflow after delivering buffered results.

The `confirmed` field is the current agreed transcript and may be revised until the final event. Silero retains context across streaming frames. File transcription resets its optional VAD before screening each recording. Use a separate handle for live streaming when that stream must retain its state.

Native audio telemetry is available through `avf_audio_stream_get_telemetry()`, `VoiceSession.audio_telemetry()` in Python and `VoiceSession.audioTelemetry()` in Node.js. Capture input, capture output and playback counters each report their sample rate. For a standalone playback stream, mark whether more PCM is expected to measure underruns. Native duplex uses device capture, playback and the AEC render tap through VoiceSession.

Duplex sinc capture allocates about 200 ms of conversion scratch plus a 256-frame margin. Larger device callbacks are processed in blocks using the same scratch. With the linear converter, a burst larger than the available scratch can drop input. Check `capture_resampler_errors`, `capture_input_frames_dropped` and `capture_ring_frames_dropped` to distinguish conversion and ring-buffer pressure.

Balbal supports up to 60 seconds per inference window. Use the streaming API to process longer recordings in bounded windows. GTCRN streaming accepts up to 16 seconds per call and at most two seconds of pending input. Drain output and retry a rejected batch without advancing the input.

Python session iterators preserve accepted final transcripts in order and raise `OverflowError` when the consumer falls behind. The async Python subscriber has room for 64 results and at most one scheduled wakeup. The Node.js iterator reports overflow after delivering its accepted results. Use `await session.close()` in Node.js when the caller must wait for native cleanup.

Supertonic checks cancellation between estimator steps when it runs per-step graphs. A fused GPU graph runs to completion before cancellation can be observed. A synthesis chunk may produce up to 120 seconds of audio. Use streaming for long text. Wait for active TTS calls to finish before closing a TTS handle.

The playback discard counter measures frames intentionally removed by a playback clear. Take the totals after the stream has stopped when reconciling written, rendered and discarded frames. The new counter uses its own C accessor and retains the existing telemetry structure layout.

Standalone Silero VAD, GTCRN PCM, WebRTC capture/render and the resampler accept finite float32 PCM in `[-16, 16]` without clipping over-unity input. The GTCRN STFT API accepts finite per-component magnitudes up to `8192`, the unnormalized 512-sample FFT bound for that PCM range. Streaming STT discards the buffered utterance after a processing failure. Replay the utterance to retry. Input validation errors leave the accepted stream state intact.

GTCRN streaming PCM holds one 256-sample hop of lookahead. Process returns aligned output, then `avf_denoiser_flush_pcm()`, `Denoiser.flush_pcm()` or Node's `Denoiser.flushPcm()` emits the remainder and resets the recurrent state. The total output length equals the input length. Reset before changing from PCM to STFT and after an inference error. Reported samples from a failed process call remain valid. Serialize WebRTC APM capture and render on each handle. Check the status returned by native VAD, GTCRN and WebRTC resets before processing further samples. A session reports terminal capture finalization and reset errors through stop or destroy.

Session utterance limits range from 1 to 30,000 ms, with a maximum pre-roll of 2,000 ms. The STT queue bounds both retained PCM and work items. An overloaded partial can be skipped and its final utterance replayed. If a final utterance arrives while the bounded queue is full, the session reports the drop.

Cancelling a Python coroutine awaiting `aspeak()` does not interrupt native synthesis. Use `interrupt()` to stop speech. Close waits for active native uses of the handle, including calls whose coroutine has been cancelled. Invoke lifecycle operations outside session callbacks.

Set `ASSISTVOXFLOW_CACHE_DIR` to share a cache root (`<root>/models`) between SDKs. Override native discovery with `ASSISTVOXFLOW_LIB` in Python and `ASSISTVOXFLOW_NODE_ADDON` in Node.js. Use a native runtime from the same SDK version.
