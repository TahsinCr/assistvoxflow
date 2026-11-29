#pragma once

// --- export.h ---

// TTS_CPP_API marks symbols that are part of the public C++ surface.
// Annotating a class / function / variable with TTS_CPP_API guarantees:
//
//   - on Windows + MSVC, when the library is built / consumed as a DLL
//     (TTS_CPP_SHARED defined), the symbol gets the right
//     dllexport / dllimport modifier.
//   - on GCC / clang, the symbol stays at default ELF visibility even
//     when the library target sets CXX_VISIBILITY_PRESET=hidden + 
//     VISIBILITY_INLINES_HIDDEN=ON (which we do, mirroring parakeet),
//     and even in static builds.
//
// The visibility("default") fallback in the static-build case is what
// lets a host project that vendors libtts-cpp.a inside its own .so
// (e.g. a Bare addon / a Node native module) re-export the API
// surface to its own consumers without having to rewrap every
// function in a wrapper marked __attribute__((visibility("default"))).
//
// TTS_CPP_SHARED  define when linking against or building libtts-cpp as a
//                 DLL / shared object.  Set automatically as a PUBLIC
//                 compile definition on the tts-cpp target when the
//                 library is built shared, so consumers picking the
//                 target up via find_package(tts-cpp) inherit it
//                 transparently.
//
// TTS_CPP_BUILD   define only inside translation units that compile the
//                 library itself (set as a PRIVATE compile definition on
//                 the tts-cpp target).  Flips Windows from `dllimport`
//                 (consumer side) to `dllexport` (library side).

#ifdef TTS_CPP_SHARED
#  if defined(_WIN32) && !defined(__MINGW32__)
#    ifdef TTS_CPP_BUILD
#      define TTS_CPP_API __declspec(dllexport)
#    else
#      define TTS_CPP_API __declspec(dllimport)
#    endif
#  else
#    define TTS_CPP_API __attribute__((visibility("default")))
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define TTS_CPP_API __attribute__((visibility("default")))
#  else
#    define TTS_CPP_API
#  endif
#endif
// --- log.h ---

// Install a ggml_log_callback for libtts-cpp; nullptr restores stderr.
//
// Forwards to ggml_log_set so ggml and tts-cpp share one sink.  Today
// the call is a thin pass-through: tts-cpp doesn't yet have an internal
// log_impl that fans out from chatterbox / supertonic source code, so
// the only consumer of the (cb, user_data) pair is ggml itself.  When
// such an internal site lands we'll mirror parakeet-cpp's
// std::atomic<std::shared_ptr<sink>> pattern; until then, the
// thread-safety guarantee is whatever ggml_log_set provides on the
// host's ggml build (upstream stores the cb and user_data in two
// separate static globals, so concurrent installers can transiently
// observe a (new_cb, old_user_data) mismatch - host code that calls
// tts_cpp_log_set from multiple threads should serialise externally).
//
// Default behaviour, when this function is NEVER called: ggml uses its
// own default sink (writes to stderr unconditionally), and any
// chatterbox/supertonic-internal log sites that fan out through ggml
// inherit that default.  Hosts that want gated / structured logging
// (telemetry pipelines, Bare addons, ...) install their own callback
// here.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

TTS_CPP_API void tts_cpp_log_set(ggml_log_callback cb, void * user_data);

#ifdef __cplusplus
}
#endif
// --- backend.h ---

namespace tts_cpp {

enum class BackendDevice : int {
    CPU = 0,
    GPU = 1,
    CoreML = 2,
};

}
// --- voice_controls.h ---

// Canonical cross-engine conditioning vocabulary. One vocabulary is defined
// here; each engine declares the subset it supports and rejects the rest.


#include <string>
#include <vector>

namespace tts_cpp {
namespace controls {

// Identifies an engine for a capability query, so a host can enumerate what
// is settable before loading a model. Append new engines at the end.
enum class EngineId : int {
    Parler = 0,
    CosyVoice,
    Supertonic,
    Chatterbox,
    Audio8,
};

// Stable lowercase wire name: parler | cosyvoice | supertonic | chatterbox |
// audio8.
TTS_CPP_API const char * engine_name(EngineId engine);

// Every EngineId in declaration order, so a binding can walk the capability
// matrix without hard-coding the enum on its own side.
TTS_CPP_API const std::vector<EngineId> & all_engines();

// Case-insensitive inverse of engine_name(). Throws std::invalid_argument
// listing the known names.
TTS_CPP_API EngineId engine_from_name(const std::string & name);

// The canonical emotion vocabulary, in model-card order. "anger" is the
// canonical spelling; "angry" is not a member and is not accepted as an alias.
TTS_CPP_API const std::vector<std::string> & all_emotions();

// The subset `engine` supports, ordered as in all_emotions(). Empty means the
// engine has no emotion control at all.
TTS_CPP_API const std::vector<std::string> & supported_emotions(EngineId engine);

// Case-insensitive; returns the canonical spelling. Throws
// std::invalid_argument naming the engine and listing its supported set.
TTS_CPP_API std::string canon_emotion(EngineId engine, const std::string & value);

TTS_CPP_API bool is_supported_emotion(EngineId engine, const std::string & value);

// The canonical speaking-rate steps. Enum steps only; an engine that also has
// a continuous rate multiplier keeps that as a separate, exact knob.
TTS_CPP_API const std::vector<std::string> & all_paces();

TTS_CPP_API const std::vector<std::string> & supported_paces(EngineId engine);

TTS_CPP_API std::string canon_pace(EngineId engine, const std::string & value);

TTS_CPP_API bool is_supported_pace(EngineId engine, const std::string & value);

// Rate multiplier for a canonical pace step, relative to an engine's own
// default rate. "moderate" is exactly 1.0f, so it is a no-op by construction
// and a checkpoint keeps its own idea of a natural rate. Throws on a
// non-canonical step.
TTS_CPP_API float pace_rate_factor(const std::string & canonical_pace);

} // namespace controls
} // namespace tts_cpp
// --- coreml_options.h ---

// Core ML options for tts-cpp engines that load sidecars through the shared
// Core ML runtime (today: the Parler DAC decoder, and the Chatterbox S3Gen
// encoder, CFM estimator and HiFT decoder).
//
// Every field is unset by default. An engine resolves them once, at
// construction (or once per call for direct pipeline callers), in this order
// per field: the explicit field, then the model family's environment variable
// (<FAMILY>_COREML_STRICT -> use = require; <FAMILY>_COREML_COMPUTE_UNITS,
// e.g. PARLER_ or CHATTERBOX_), then QVAC_COREML_CACHE_DIR (cache directory
// only), then the default. <FAMILY>_COREML_DISABLE forces use = off and
// overrides everything.
//
// Defaults: use automatic, generate background, wait none on macOS and call on
// iOS, prewarm predicted, no cache directory (no generation and no warm
// hints), the stage's own compute units, strict waits unbounded, no memory
// budget.
//
// Builds without TTS_CPP_COREML accept these options; an explicit invalid
// compute_units still throws there, and everything else is ignored.

#include <cstdint>
#include <optional>
#include <string>

namespace tts_cpp {

struct CoremlOptions {
    enum class Use      { unset, automatic, off, require };
    enum class Generate { unset, never, background };
    enum class Wait     { unset, none, construct, call };
    enum class Prewarm  { unset, none, minimal, predicted, all };

    // automatic: a stage runs on its Core ML sidecar once the sidecar is
    // loaded, on ggml until then. off: ggml only. require: like wait = call,
    // but a sidecar that cannot serve a call (failed to generate or load,
    // failed a prediction, an input wider than its widest function, no usable
    // function) makes the call fail instead of falling back to ggml. An
    // explicit value wins over an engine's legacy aliases (Chatterbox's
    // coreml_strict / coreml_disabled).
    Use use = Use::unset;
    // background: with a cache directory and no prebuilt sidecar next to the
    // GGUF, build the sidecar from the GGUF in the background (on a supported
    // OS) and run the stage on ggml until it is ready (Parler). never: no
    // generation; prebuilt sidecars still load. Chatterbox loads only the
    // prebuilt sidecars next to its S3Gen GGUF today, so this has no effect
    // there yet.
    Generate generate = Generate::unset;
    // none: never block, apart from a short bounded wait for a load this host
    //       finished quickly before (a warm hint), and only while it fits the
    //       time the stage would take on ggml.
    // construct: the constructor waits until its construction group (its
    //       sidecars) finished: ready or failed.
    // call: each call waits until the sidecar functions it needs are ready or
    //       have failed, unless an already loaded function covers it
    //       (Chatterbox's wider widths).
    Wait wait = Wait::unset;
    // Which sidecars are requested at construction: none (only on first use);
    // minimal (each engine's minimal set: Parler the DAC; Chatterbox HiFT plus
    // the encoder and CFM widths this host loaded most recently); predicted
    // (minimal at construction, then each call requests what it needs:
    // Chatterbox's widths for its sentences); or all (every function). See
    // the engine's documentation.
    Prewarm prewarm = Prewarm::unset;
    // Where generated sidecars (Parler) and warm hints are kept. Unset ->
    // QVAC_COREML_CACHE_DIR -> "" (no generation, no hints, so no bounded
    // wait).
    std::optional<std::string> cache_dir;
    // all | cpu_and_ane | cpu_and_gpu | cpu_only
    std::optional<std::string> compute_units;
    // Longest wait of a strict (use = require) acquisition; unset -> unbounded.
    std::optional<int64_t> strict_wait_ms;
    // Bytes fit was assessed against; unset -> no memory-degrade.
    std::optional<int64_t> memory_budget_bytes;
};

}  // namespace tts_cpp
// --- coreml_exit.h ---

// Process exit and Core ML (libtts-cpp: Parler, Supertonic, Chatterbox, Pocket).
//
// A Core ML compile or load cannot be cancelled, and exit() destroys
// framework state a running one still reads. When exit starts on the main
// thread and the main thread is armed, this library first waits for the job
// its Core ML worker is running (automatic default bound: 15 s on macOS, 2 s
// on iOS; one deadline for the library), before every static destructor and
// atexit handler. The main thread is armed automatically when it makes a
// Core ML stage or requests a load. A host that makes its engines on another
// thread (a Bare or Node addon whose load runs on a worker) arms it with
// coreml_arm_exit_guard() on its main thread, or calls
// coreml_shutdown_for_exit() right before it exits. Without either, a process
// that exits while a load runs can crash inside the frameworks.
//
// In builds without Core ML these do nothing (and return false / true).


#include <cstdint>

namespace tts_cpp {

// Call on the main thread (the JS thread of a Bare or Node host when that is
// the process's main thread, e.g. where the addon instance is created).
// Returns true when the guard is armed; false, doing nothing, on another
// thread, once process finalization has begun, or in a build without Core ML.
TTS_CPP_API bool coreml_arm_exit_guard();

// Terminal, for every user of this library in the process: stops new Core ML
// work for good (reloading the addon does not reopen it), then waits up to
// timeout_ms for the running job (clamped to one hour; 0 or less only stops
// new work). Returns true when no job is running; false on timeout or when
// called from inside a Core ML job. Call it right before the process exits,
// from any thread; not on an addon unload in a process that goes on, and not
// from an atexit handler or a static destructor (too late: it only reports).
TTS_CPP_API bool coreml_shutdown_for_exit(int64_t timeout_ms);

// Per library. false: an automatically armed guard does not wait, whenever
// this is called (one armed by coreml_arm_exit_guard() still does). For hosts
// whose main thread may end with pthread_exit() while the process goes on
// (dispatch_main()): on Apple platforms, after an armed main thread ends,
// later Core ML requests fail with "the process is exiting". Such hosts call
// coreml_shutdown_for_exit() right before they exit.
TTS_CPP_API void coreml_set_automatic_exit_guard(bool on);

}  // namespace tts_cpp
// --- fit.h ---

// Memory-fit preflight types shared by the tts-cpp engines (audio8,
// chatterbox): project whether a model set + workload fits the device memory
// available right now, WITHOUT reading any weight data.
//
// A fitter opens each GGUF metadata-only (`no_alloc`), wires the tensor
// handles exactly as a real load would, and prices every allocation the real
// engine makes -- weight buffers, persistent caches (KV slabs), and the
// compute graphs of one synthesis -- through ggml's size-only allocator APIs
// (ggml_backend_alloc_ctx_tensors_from_buft_size, ggml_gallocr_reserve_n_size,
// ggml_backend_sched_reserve_size). Nothing is allocated on the device and no
// graph runs, so a fit call is cheap (milliseconds + metadata reads) and safe
// to run before committing to a full Engine load.
//
// Status semantics follow the SDK's @qvac/model-fit contract:
//   Success -- a projection was made and it fits (result.fits == true).
//   Failure -- a projection was made and it does NOT fit. This is a valid
//              answer, not an error.
//   Error   -- no projection could be made (unreadable model, no backend
//              device registered, measurement failure). An empty device
//              registry is always Error, never Success: a projection made
//              against a machine the fitter cannot see is worse than none.
//
// Per-engine entry points live in tts-cpp/audio8/fit.h and
// tts-cpp/chatterbox/fit.h, tts-cpp/supertonic/fit.h, and tts-cpp/pocket/fit.h.


#include <cstdint>
#include <string>

namespace tts_cpp {

enum class FitStatus : int {
    Success = 0,
    Failure = 1,
    Error   = 2,
};

TTS_CPP_API const char * fit_status_name(FitStatus status);

// Projected bytes on the resolved compute device.
struct FitBreakdown {
    uint64_t weights_bytes       = 0;  // weight buffers of every sub-model the pipeline loads
    uint64_t state_bytes         = 0;  // persistent state: KV-cache slabs, conditioning buffers
    uint64_t lm_compute_bytes    = 0;  // language-model / acoustic-model graphs
    uint64_t codec_compute_bytes = 0;  // codec / vocoder graphs
    uint64_t total_bytes         = 0;  // sum of the above
};

// The Core ML part of a projection, for engines whose stages run on the
// shared Core ML runtime (Parler's DAC today). The route is decided from the
// options, OS, build, template match and prebuilt presence, never from the
// cache, so a projection is the same before and after the first generation.
struct FitCoreml {
    std::string route = "none";  // "prebuilt" | "generate" | "none"
    // The Core ML-inclusive verdict: the ggml projection (its residency kept)
    // plus the stage's Core ML envelope.
    bool        fits  = true;
    uint64_t    bytes = 0;       // the envelope: resident + one transient, with its margin
    bool        validated = false;  // the envelope was measured for the resolved compute units
    // "memory" when memory-degrade (a budget, coreml.memory_budget_bytes,
    // that only the ggml projection fits) makes the engine resolve use = off.
    std::string disabled_reason;
    bool        ggml_only_fits = true;  // today's verdict
};

struct FitResult {
    FitStatus   status = FitStatus::Error;
    bool        fits   = false;  // status == Success
    // "fits" | "does-not-fit" | "model-unreadable" | "no-backend-device" |
    // "measurement-failed" | "invalid-arguments" | "workload-too-large"
    std::string reason;

    // Which pipeline the projection is for (e.g. "audio8",
    // "chatterbox-t3-mtl", "chatterbox-t3-turbo").
    std::string model_variant;

    // Resolved compute device, after the same registry walk and runtime
    // fallbacks a real load applies (validated-backend allowlists, Adreno
    // tier policy, missing GPU build, ...). Its ggml device name, as
    // ggml_backend_dev_by_name finds it: "CPU", "CUDA0", "MTL0", "GPUOpenCL".
    std::string device_name;
    bool        device_is_cpu = false;
    // True when the device's memory pool IS system RAM (the CPU backend,
    // integrated GPUs, Apple Metal unified memory, Hexagon, Android's OpenCL
    // GPUs): host_bytes then competes with `device` for the same physical
    // memory and the verdict charges both against the free figure. False only
    // for discrete-VRAM devices.
    bool        device_shares_host_memory = false;
    // The device's free and total memory. A device that shares host memory
    // and reports none of its own carries the CPU's figures.
    uint64_t    device_free_bytes  = 0;
    uint64_t    device_total_bytes = 0;

    FitBreakdown device;

    // Host-side memory the workload needs in addition to `device`: waveform
    // and latent slabs that scale with the synthesis length, staging buffers,
    // and the CPU-fallback portion of scheduler-dispatched graphs. When
    // device_shares_host_memory these compete with `device` for the same
    // physical RAM and the fit test accounts for both.
    uint64_t host_bytes = 0;

    // Human-readable projection table (multi-line, suitable for logging).
    std::string report;

    // Engines on the shared Core ML runtime only; route "none" elsewhere.
    FitCoreml coreml;
};

}  // namespace tts_cpp
// --- tts-cpp.h ---

// Top-level entry point for the multi-engine tts-cpp library.
//
// Persistent synthesis engines are exposed by:
//   <tts-cpp/chatterbox/engine.h>
//   <tts-cpp/supertonic/engine.h>
//   <tts-cpp/parler/engine.h>
//   <tts-cpp/cosyvoice/engine.h>
//   <tts-cpp/audio8/engine.h>
//   <tts-cpp/pocket/engine.h>
//   <tts-cpp/moss/engine.h>
// Sound-effect generation is exposed by <tts-cpp/moss/sound_effect.h>.
// Speech enhancement is exposed by <tts-cpp/lavasr/denoiser.h> and
// <tts-cpp/lavasr/enhancer.h>.
//
// Two layers of API are exposed today:
//
//   1. Persistent struct-based Engine APIs in the per-engine headers above.
//
//   2. The tts-cli argv dispatcher below and lower-level per-engine APIs such
//      as <tts-cpp/chatterbox/s3gen_pipeline.h>.


#ifdef __cplusplus
extern "C" {
#endif

TTS_CPP_API int tts_cpp_cli_main(int argc, char ** argv);

#ifdef __cplusplus
}
#endif
// --- engine.h ---

// Persistent Supertonic engine.
//
// Loads the Supertonic GGUF once, validates the requested voice / language /
// step count, and keeps the model resident so subsequent calls to
// `synthesize()` only pay the per-call preprocess + duration + text-encoder +
// vector-estimator + vocoder cost - not the GGUF tensor load.
//
// Usage:
//
//     using tts_cpp::supertonic::Engine;
//     using tts_cpp::supertonic::EngineOptions;
//
//     EngineOptions opts;
//     opts.model_gguf_path = "models/supertonic.gguf";
//     opts.n_gpu_layers    = 0;                      // 0 = CPU; >0 enables Metal
//                                                    // on macOS / CUDA / Vulkan /
//                                                    // OpenCL when compiled in.
//                                                    // Metal on Apple silicon is the
//                                                    // fastest backend as of 2026-05-12
//                                                    // (~35× realtime on M2, beats
//                                                    // ggml-CPU, ONNX-CPU and ONNX-CoreML
//                                                    // on every stage that matters).
//                                                    // See PROGRESS_SUPERTONIC.md.
//
//     Engine engine(opts);
//     for (const auto & line : lines) {
//         auto result = engine.synthesize(line);
//         write_wav(result.pcm, result.sample_rate);
//     }
//
// Threading model:
//   - synthesize() on the same Engine instance is NOT safe to call
//     concurrently - the per-stage thread_local caches and the seeded
//     RNG are per-instance shared state.
//   - synthesize() on different Engine instances from different
//     threads is safe.  The supertonic generation_id (set per Engine
//     ctor) keys the stage-internal caches so two Engines don't collide.
//   - cancel() is safe from any thread.
//
// Implemented in src/supertonic_engine.cpp on top of the library-internal
// helpers in src/supertonic_internal.h.


#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tts_cpp::supertonic {

// Resident storage policy for model weights. Auto is the production default:
// Vulkan retains source Q8_0/F16 storage for the validated vector-estimator
// matmul roster; other tensors and backends use F32.
enum class Precision {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Auto = 3,
};

struct EngineOptions {
    // Required.
    std::string model_gguf_path;

    // Empty / zero values use the defaults stored in the GGUF metadata.
    std::string voice;

    // external (cloned) voice injection. A Supertonic voice
    // is just two small float tensors (`style_ttl` timbre + `style_dp`
    // pacing); the baked-in presets are these tensors stored in the GGUF.
    // When an external voice is supplied here it overrides the `voice`
    // name lookup, letting the engine synthesize an arbitrary (e.g.
    // cloned) voice while synthesis stays fully on-device and
    // format-agnostic.  Resolution precedence, highest first:
    //
    //   1. voice_style_ttl + voice_style_dp  (both non-empty: in-memory tensors)
    //   2. voice_json_path                   (load a voice JSON from disk)
    //   3. voice                             (baked-in preset name)
    //
    // The flattened element order of the tensors / JSON `data` arrays is
    // the same row-major layout the synthesis pipeline consumes, so
    // injecting a preset's tensors is bit-for-bit identical to selecting
    // that preset by name.  Element counts are validated against the
    // model's baked voice tensors at construction time (a mismatch throws).
    //
    // Path to a voice JSON:
    //   { "style_ttl": { "data": [...] }, "style_dp": { "data": [...] },
    //     "metadata": { ... } }
    std::string voice_json_path;
    // Or inject the style tensors directly (flattened, row-major).  Both
    // must be non-empty to take effect; takes precedence over
    // voice_json_path.
    std::vector<float> voice_style_ttl;
    std::vector<float> voice_style_dp;

    std::string language = "en";
    int   steps    = 0;

    // Exact rate multiplier on the predicted duration; 0 => the GGUF's
    // supertonic.default_speed.  The precise knob; `pace` does not replace it.
    float speed    = 0.0f;

    // Canonical 3-step speaking rate: slow | moderate | fast (see
    // <tts-cpp/voice_controls.h>).  Scales default_speed rather than replacing
    // it, so "moderate" is bit-identical to leaving both this and `speed`
    // unset, and a checkpoint keeps its own idea of a natural rate.  Mutually
    // exclusive with `speed`: setting both throws, because honouring one and
    // dropping the other silently ignores a request.
    // Empty (default) = no pace conditioning.
    std::string pace;

    int   seed     = 42;
    int   n_threads     = 0;
    int   n_gpu_layers  = 0;

    // Explicit compute device. Empty or "auto" (default) keeps the
    // n_gpu_layers policy walk. "cpu", "opencl", "hexagon" (the
    // Snapdragon HTP0 NPU) or an exact ggml device name select that
    // device and override n_gpu_layers; there is no fallback, so the
    // constructor throws when it is missing. The automatic walk never
    // picks Hexagon.
    std::string backend;

    // desired output sample rate in Hz. Supertonic natively
    // emits at the model's metadata rate (typically 44.1 kHz); when this is a
    // positive rate other than the native one the engine resamples the final
    // PCM (Kaiser-windowed sinc) and reports it on
    // SynthesisResult::sample_rate.  Honoured on both the batch and streaming
    // paths.  0 keeps the native rate (default; zero behaviour change).
    // Validated at construction to 0 or [8000, 192000] Hz.
    int   output_sample_rate = 0;

    // Resident weight storage policy. Auto retains source Q8_0/F16 storage for
    // validated vector-estimator matmuls on Vulkan and uses F32 elsewhere.
    Precision precision = Precision::Auto;

    // F16 K/V flash-attention in the vector estimator.  When -1, the
    // engine auto-enables this on GPU backends (non-CPU) and disables
    // it on CPU; pass 1 / 0 to force the setting regardless of the
    // resolved backend.  Triggers the OpenCL `flash_attn_f32_f16`
    // path on Adreno; mirrors chatterbox's `--cfm-f16-kv-attn`.  No
    // effect on CPU (the cblas attention path is already efficient).
    // On Vulkan dispatches `kernel_flash_attn_f32_f16_*` (head_dim=64
    // satisfies the `HSK % 8 == 0` supports_op gate; see
    // `ggml-vulkan.cpp:GGML_OP_FLASH_ATTN_EXT`).
    int f16_attn = -1;

    // Vulkan adapter index. Passed verbatim to
    // `ggml_backend_vk_init(idx)` when the build is compiled with
    // `GGML_VULKAN=ON` and `n_gpu_layers > 0`.  Range-checked
    // against `ggml_backend_vk_get_device_count()` at load; an
    // out-of-range value throws (no silent CPU fallback — that
    // would mask CLI typos / wrong-machine config).  Default 0
    // (the historical hard-coded value).  Negative values are
    // reserved for a future "auto-pick best device" policy.
    int vulkan_device = 0;

    // F16 storage type for the audit-identified hot matmul /
    // pointwise-conv weights (vector-estimator attention W_*,
    // pwconv1/pwconv2 across every convnext block, vocoder
    // head linear, text-encoder linears, …).  Same -1/0/1 tri-state
    // as `f16_attn`; 0 or 1 force.  -1 auto enables F16 only on a GPU
    // backend that accepts an F16 weight in both mul_mat operand
    // orders (the conv-via-im2col sites dispatch it as the second) --
    // ggml-vulkan and ggml-metal qualify; CUDA, OpenCL, padded-matmul
    // Mali and the CPU keep F32 storage.
    // Halves the GPU read bandwidth into those ops with a small
    // (≤ 2e-3 abs / 5e-3 cosine) numerical drift on the end-to-end
    // synth.  Mirrors chatterbox's CHATTERBOX_F16_CFM gate.
    // Explicit precision modes may combine this curated materialization with
    // their storage policy. Precision::Auto is authoritative and ignores this
    // legacy selector.
    int f16_weights = -1;

    // round 6 — extra deny-list for F16 weight
    // materialization, layered ON TOP of the curated allow-list
    // in `should_materialise_f16_weight()`.  Each entry is a
    // substring; if ANY non-empty entry is found inside a
    // tensor's source name, that tensor stays at its native
    // storage type (typically F32) even when `f16_weights` is
    // on.  Empty strings are skipped (no-op) so a stray empty
    // entry from a config-file typo doesn't silently disable F16
    // weights for the whole model.
    //
    // Use cases:
    //   - A/B testing a specific tensor pattern without recompiling.
    //   - Force-keeping a tensor as F32 if drift on a particular
    //     adapter / driver / shape is observed.
    //   - Safety net for new tensor patterns added in future
    //     GGUFs that the curated allow-list inadvertently scoops in.
    //
    // Default empty (zero behaviour change for every existing
    // operator config).  No effect when `f16_weights == 0`.
    std::vector<std::string> f16_weights_deny_list;

    // round 4 — multi-dtype K/V flash-attention dispatch
    // for the vector estimator's attention sites.  Generalises the
    // round-1 `f16_attn` boolean (F16 vs F32 only) to:
    //
    //   -1 → auto (default — falls back to `f16_attn`'s value;
    //              identical behaviour to round 1 / 2 / 3 / 5 / 6
    //              for every existing operator config)
    //    0 → f32  (force F32 K/V — useful for parity-harness runs
    //              and for triaging a perf cliff caused by F16
    //              underflow on a specific model + adapter combo)
    //    1 → f16  (same as `f16_attn=1`; OpenCL adreno fast path,
    //              Vulkan `kernel_flash_attn_f32_f16_*`)
    //    2 → bf16 (Vulkan coopmat2 — wider exponent range than F16,
    //              same precision; identical bandwidth to F16, no
    //              underflow on small attention scores; falls back
    //              to f32 on adapters without coopmat2)
    //    3 → q8_0 (Vulkan + half the K/V upload bandwidth on
    //              workloads that are upload-bound; falls back to
    //              f32 on backends without Q8_0 K/V flash-attn)
    //
    // Probe-gated graceful fallback to F32 on adapters that don't
    // support the requested dtype — same advisory-probe semantics
    // as `f16_attn`'s round-1 auto-policy, so an operator config
    // setting `--kv-attn-type bf16` works on both NVIDIA Ampere+
    // and Intel ARC (BF16 effective on the former; silent F32 on
    // the latter) without crashing.  Out-of-range values throw
    // loudly to surface CLI typos.
    //
    // When the resolved value is non-f32, the legacy
    // `model.use_f16_attn` boolean is ALSO updated to
    // `(resolved == f16)` so any code path still keying on the
    // boolean (text-encoder / duration / vocoder; not the vector
    // estimator) sees the historically-correct value.
    int kv_attn_type = -1;

    // Directory to scan for dynamically-loaded ggml backends
    // (`libspeech-ggml-vulkan.so`, `libspeech-ggml-opencl.so`,
    // `libspeech-ggml-cpu-android_armv8.2_1.so`, ...). Forwarded to
    // `ggml_backend_load_all_from_path()` on the first Engine
    // construction in the process; subsequent constructions reuse the
    // already-populated registry.
    //
    // Leave empty to fall back to ggml's default search path
    // (`ggml_backend_load_all()`). Embedded host applications built
    // with `GGML_BACKEND_DL=ON` (the Android / Linux non-Apple
    // default; see CMakeLists.txt) should pass an explicit dir so the
    // .so files ship next to the host's binary in a per-module
    // folder rather than relying on `LD_LIBRARY_PATH` / `dlopen()`
    // heuristics. No-op on `GGML_BACKEND_DL=OFF` (static-link)
    // builds.
    std::string backends_dir;

    // Sets `$GGML_OPENCL_CACHE_DIR` before the first backend init so
    // ggml-opencl persists `clCreateProgramWithBinary` blobs across
    // process restarts. Strongly recommended on Android where the
    // cold `clBuildProgram` cost dominates first-utterance latency;
    // pass a writable per-app directory (typically the app's
    // `cacheDir` from the host platform).
    //
    // Honoured only on `__ANDROID__` builds; ignored elsewhere.
    std::string opencl_cache_dir;

    // Optional path to a .npy file containing the initial noise tensor of
    // shape [1, latent_channels, latent_len] (float32).  When provided,
    // latent_len is taken from the npy file (overriding the duration-
    // predicted length) and the seeded RNG is bypassed.  Useful for
    // byte-exact reproduction of an ONNX/PyTorch reference run.
    std::string noise_npy_path;

    // ---------------- Streaming synthesis ----------------------------
    //
    // When `stream_chunk_tokens > 0` AND a non-empty callback is passed
    // to synthesize(), the engine splits `text` into chunks of roughly
    // `stream_chunk_tokens` Unicode code points (Supertonic's text-token
    // grain — see supertonic_text_to_ids), runs the full pipeline per
    // chunk, and invokes the callback with each chunk's PCM as it's
    // produced.  The returned SynthesisResult.pcm still contains the
    // concatenated audio (the callback is an *addition*, not a
    // replacement).  Streaming is disabled when stream_chunk_tokens == 0
    // OR the callback is empty — both paths fall through to the batch
    // path with no per-chunk overhead.
    //
    //   stream_chunk_tokens         Target chunk size in text tokens.
    //                               ~50 ≈ 1-3 s English audio; CJK
    //                               languages are denser so a lower
    //                               target (~25-30) tends to feel
    //                               better.  0 disables streaming.
    //
    //   stream_first_chunk_tokens   Override for the *first* chunk so
    //                               first audio lands early while later
    //                               chunks stay at the larger target
    //                               for steady-state throughput.
    //                               0 = same as stream_chunk_tokens.
    //
    //   stream_chunk_tolerance_pct  Boundary-snap window for CLAUSE and
    //                               WHITESPACE fallbacks (±N% of target).
    //                               Sentence-end is searched on a much
    //                               wider implicit window (target/2 to
    //                               3× target) because sentence-aligned
    //                               chunks let the per-chunk duration
    //                               predictor and attention phrase
    //                               naturally; mid-clause cuts work
    //                               (continuation flag in preprocess
    //                               avoids the artificial trailing
    //                               period that would otherwise make
    //                               the model speak the stub as a
    //                               complete sentence) but produce
    //                               audible pauses + rate shifts at
    //                               seams since the model is not
    //                               streaming-trained.  Default 20.
    //
    //   stream_min_chunk_tokens     Hard floor on every chunk's size.
    //                               Effective targets are
    //                               max(target, min) — below the floor
    //                               the model glitches on stub input
    //                               (dropped / muddled phonemes,
    //                               verified empirically).  Trailing
    //                               chunks shorter than the floor are
    //                               merged into the previous chunk.
    //                               Default 30.
    int stream_chunk_tokens        = 0;
    int stream_first_chunk_tokens  = 0;
    int stream_chunk_tolerance_pct = 20;
    int stream_min_chunk_tokens    = 30;

    // follow-up — first-synth-latency pre-warming.
    //
    // When non-empty, the Engine ctor invokes `warm_up(prewarm_text)`
    // immediately after the GGUF load + voice validation, running one
    // throwaway synth on the supplied text.  On Vulkan / OpenCL this
    // forces the GPU shader pipelines for every Supertonic stage to
    // compile up-front (the in-tree thread_local graph caches handle
    // every subsequent call but can't avoid the first pipeline-compile
    // cost — measured ~hundreds of ms on first synth on Adreno + RADV
    // in chatterbox PROGRESS.md), so the operator-visible first synth
    // call sees ~steady-state latency.  On a CPU backend with a Core ML
    // vocoder sidecar attached the pre-warm still runs, absorbing Core
    // ML's first-prediction device specialization; without one, CPU has
    // no shader-compilation cost and warm_up returns immediately.
    //
    // Pre-warm text should be similar in length to representative
    // production input — the per-stage graph caches are keyed on
    // (text_len, latent_len) tuples, so a too-short pre-warm leaves
    // a graph-rebuild on the first real call (still saves the
    // shader-compile cost; only the cgraph allocation is repeated).
    // Default empty (no pre-warming).
    std::string prewarm_text;

    // round 7 — Vulkan env-var passthrough.
    //
    // Applied to the process environment via `set_env_if_unset`
    // semantics just before `init_supertonic_backend()` runs.
    // Each key MUST start with `GGML_VK_` (operator-config typo
    // guard — invalid keys throw at engine-construction time, no
    // partial-application).
    //
    // Operator-set env vars (already present in the environment
    // when the Engine ctor runs) WIN over these overrides — lets
    // a debugging operator force-disable a setting from the shell
    // without recompiling, while still letting an EngineOptions
    // configuration set the same knob in production.
    //
    // Example use cases (the round-7 CLI flags map onto these):
    //   {"GGML_VK_PREFER_HOST_MEMORY",      "1"}  // --vulkan-prefer-host-memory
    //   {"GGML_VK_DISABLE_COOPMAT2",        "1"}  // --vulkan-disable-coopmat2
    //   {"GGML_VK_DISABLE_BFLOAT16",        "1"}  // --vulkan-disable-bfloat16
    //   {"GGML_VK_PERF_LOGGER",             "1"}  // --vulkan-perf-logger
    //   {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE","1"}  // --vulkan-async-transfer
    //
    // Default empty (zero behaviour change for every existing
    // operator config).
    std::map<std::string, std::string> vulkan_env_overrides;
};

// Per-chunk PCM callback for streaming synthesis.  Receives a pointer to
// `samples` consecutive float32 mono samples at SynthesisResult::sample_rate
// (typically 44.1 kHz — read from model metadata, not hard-coded).  The
// buffer is owned by the engine and must not be retained past the
// callback; copy out if you need the data.
//   `chunk_index`  0-based index of the chunk within the current synth.
//   `is_last`      true on the final chunk (after which synthesize() returns).
// Throwing from this callback aborts synthesis (the exception propagates
// out of synthesize()).
using StreamCallback = std::function<void(
    const float * pcm, std::size_t samples, int chunk_index, bool is_last)>;

struct SynthesisResult {
    std::vector<float> pcm;
    int   sample_rate = 44100;
    float duration_s  = 0.0f;
    // "ggml", the Core ML sidecar's compute-unit label (e.g. "coreml-all"),
    // or "mixed" when streamed chunks used different vocoder paths.
    std::string vocoder_synthesis_backend = "ggml";
    // Actual encoder/vector paths; "mixed" for streaming across paths.
    std::string text_encoder_synthesis_backend = "ggml";
    std::string vector_estimator_synthesis_backend = "ggml";
};

// Persistent engine.  Loads the GGUF once at construction; subsequent
// synthesize() calls reuse the resident model.
class TTS_CPP_API Engine {
public:
    // Loads the Supertonic GGUF, initialises the backend, validates
    // opts.voice / opts.language up front.  Throws std::runtime_error
    // on any hard failure (GGUF not found, GGUF malformed, unsupported
    // voice).
    explicit Engine(const EngineOptions & opts);

    // Frees the backend + all ggml contexts.
    ~Engine();

    Engine(const Engine &)            = delete;
    Engine & operator=(const Engine &) = delete;

    Engine(Engine &&) noexcept;
    Engine & operator=(Engine &&) noexcept;

    // Synthesize `text` into PCM (44.1 kHz mono float32 by default;
    // see SynthesisResult::sample_rate).  Throws std::runtime_error
    // on failure.  Empty `text` is rejected.
    //
    // Not safe to call concurrently on the same Engine instance.
    SynthesisResult synthesize(const std::string & text);

    // Same as above, but when `options().stream_chunk_tokens > 0` and
    // `on_chunk` is non-empty, runs the chunked pipeline and invokes
    // `on_chunk` with each chunk's PCM in order.  The returned
    // SynthesisResult.pcm still contains the concatenated audio (the
    // callback is an *addition*, not a replacement).  Falls through to
    // the batch path when either condition is false.
    SynthesisResult synthesize(const std::string & text,
                               const StreamCallback & on_chunk);

    // Synthesize one caller-selected sentence or clause without splitting it.
    // Non-terminated clauses retain continuation intonation instead of gaining
    // an implicit terminal period. The optional callback receives one PCM chunk.
    // Resampling, cancellation, and returned PCM follow the streaming API above.
    SynthesisResult synthesize_segment(const std::string & text,
                                      const StreamCallback & on_chunk = {});

    // Best-effort cancel of an in-flight synthesize() call on another
    // thread. The flag is checked at synthesis stage and chunk boundaries.
    // An active vector-estimator loop can run to completion before the next
    // check; cancellation is not checked between its individual steps.
    // A subsequent synthesize() starts a new request with cancellation cleared.
    void cancel();

    // Release inference caches on the calling thread while this engine is alive.
    // Call after its last synthesis on a worker, before that worker exits.
    void release_thread_resources() noexcept;

    // follow-up — first-synth-latency pre-warming.
    //
    // Runs one throwaway synth on `text` to force every per-stage
    // GPU graph cache to populate and every Vulkan / OpenCL shader
    // pipeline to compile up-front.  The PCM result is discarded.
    // Subsequent `synthesize()` calls hit the warmed caches +
    // pre-compiled pipelines, so the operator-visible first synth
    // sees steady-state latency.
    //
    // No-op on CPU backends without a Core ML vocoder sidecar (no
    // pipeline cache to warm; an attached sidecar still warms).  Auto-
    // invoked by the ctor when `EngineOptions::prewarm_text` is
    // non-empty; callers can also invoke explicitly mid-life when
    // they need to warm a different shape (e.g. switching from a
    // short-prompt to a long-prompt workload).
    //
    // Throws on the same conditions as `synthesize()` — if the
    // throwaway synth fails for any reason, the failure surfaces
    // here rather than being swallowed.
    void warm_up(const std::string & text);

    // Return the options the engine was constructed with (convenience
    // for callers that want to introspect the resolved n_gpu_layers /
    // n_threads after defaults are applied).
    const EngineOptions & options() const;

    // Return the registered name of the backend the engine actually
    // resolved to during construction (e.g. "CPU", "Metal").  Returns
    // "(unknown)" when the backend is unset.
    std::string backend_name() const;

    // Resolved compute device.  CPU when the build has no GPU backend
    // compiled in, when no GPU was requested (n_gpu_layers <= 0), or
    // when the requested GPU backend refused to initialise.  GPU
    // otherwise.  Stable for the lifetime of the Engine.
    BackendDevice backend_device() const;

    // True when a GPU device was present but unusable (outside the validated
    // allowlist), so we fell back to CPU. Always false when backend_device() == GPU.
    bool gpu_unsupported() const;

    // True when a Core ML vocoder sidecar (`<model>-vocoder.mlmodelc` next
    // to the GGUF) loaded at construction.  Load status only — a call can
    // still fall back to the ggml vocoder graph; the per-call truth is
    // SynthesisResult::vocoder_synthesis_backend.  Always false when the build is not
    // compiled with TTS_CPP_COREML or SUPERTONIC_COREML_DISABLE is set.
    bool vocoder_on_coreml() const;
    // Load status of the optional <model>-encoder.mlmodelc sidecar.
    bool encoder_on_coreml() const;
    // Load status only; individual shapes/predictions can fall back to ggml.
    bool vector_estimator_on_coreml() const;

private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};

// Convenience one-shot wrapper around Engine.  Equivalent to:
//   Engine e(opts); return e.synthesize(text);
// Use the Engine class directly for any host that synthesizes more
// than once - this wrapper pays the full GGUF load + free per call.
TTS_CPP_API SynthesisResult synthesize(const EngineOptions & opts, const std::string & text);

} // namespace tts_cpp::supertonic
