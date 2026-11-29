#pragma once

// Internal header for the Supertonic 3 TTS engine.
// Public callers must use assistvoxflow/assistvoxflow.h or models/tts_internal.hpp.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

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

// === Header: backend_util.h ===

// Backend-introspection helpers that work uniformly under both
// GGML_BACKEND_DL=ON and GGML_BACKEND_DL=OFF. The legacy
// ggml_backend_is_cpu / ggml_backend_is_metal entry points live in
// the per-backend shared libraries (libggml-cpu.* / libggml-metal.*),
// so they are unlinkable from libtts-cpp under the dynamic-loader
// build mode embedded host applications typically ship with. Routing
// through the registry (ggml_backend_get_device + ggml_backend_dev_*)
// reaches the same answer in both modes.
//
// Mirrors parakeet-cpp/src/backend_util.h 1:1 (same QVAC speech-stack
// pattern); kept in a tts-cpp namespace so the two libraries can be
// vendored side-by-side without ODR collisions on the helpers.

#include "ggml-backend.h"

#include <cstring>

namespace tts_cpp::detail {

inline const char * backend_reg_name(ggml_backend_t b) {
    if (!b) return "";
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev) return "";
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return "";
    const char * n = ggml_backend_reg_name(reg);
    return n ? n : "";
}

inline bool backend_is_cpu(ggml_backend_t b) {
    if (!b) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// Registry feature lookup via ggml_backend_get_features ("AVX2", "NEON", "LLAMAFILE", ...).
inline bool backend_reg_has_feature(ggml_backend_reg_t reg, const char * name) {
    if (!reg || !name) return false;
    auto get_features = (ggml_backend_get_features_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!get_features) return false;
    for (const ggml_backend_feature * f = get_features(reg); f && f->name; ++f) {
        if (std::strcmp(f->name, name) == 0) return true;
    }
    return false;
}

inline bool backend_has_feature(ggml_backend_t b, const char * name) {
    if (!b) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    return dev && backend_reg_has_feature(ggml_backend_dev_backend_reg(dev), name);
}

inline bool cpu_backend_has_feature(const char * name) {
    return backend_reg_has_feature(ggml_backend_reg_by_name("CPU"), name);
}

// False with tinyBLAS (GGML_LLAMAFILE), whose GEMM rounding depends on the operand shapes.
inline bool cpu_matmul_is_shape_exact() {
    return !cpu_backend_has_feature("LLAMAFILE");
}

// The name-level predicates exist because device selection knows a registry name
// before it has a backend handle to ask, and both readings have to agree.
inline bool reg_name_is_metal(const char * n) {
    // ggml-metal's registry name is "MTL" (GGML_METAL_NAME); older ggml reported "Metal".
    return n && (std::strcmp(n, "MTL") == 0 || std::strcmp(n, "Metal") == 0);
}

inline bool reg_name_is_vulkan(const char * n) {
    return n && std::strcmp(n, "Vulkan") == 0;
}

inline bool reg_name_is_opencl(const char * n) {
    return n && std::strcmp(n, "OpenCL") == 0;
}

inline bool reg_name_is_cuda(const char * n) {
    return n && std::strcmp(n, "CUDA") == 0;
}

// ggml-webgpu registers as "WebGPU" (GGML_WEBGPU_NAME) and names its single
// device the same way.
inline bool reg_name_is_webgpu(const char * n) {
    return n && std::strcmp(n, "WebGPU") == 0;
}

inline bool reg_name_is_hexagon(const char * n) {
    return n && std::strcmp(n, "HTP") == 0;
}

// Which backend a resident tensor's buffer belongs to. Graph builders see the
// weight but not the backend that holds it, and the buffer carries the answer.
inline const char * buft_reg_name(ggml_backend_buffer_type_t buft) {
    if (!buft) return "";
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) return "";
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return "";
    const char * n = ggml_backend_reg_name(reg);
    return n ? n : "";
}

inline bool backend_is_metal(ggml_backend_t b) {
    return reg_name_is_metal(backend_reg_name(b));
}

inline bool backend_is_vulkan(ggml_backend_t b) {
    return reg_name_is_vulkan(backend_reg_name(b));
}

inline bool backend_is_opencl(ggml_backend_t b) {
    return reg_name_is_opencl(backend_reg_name(b));
}

inline bool backend_is_cuda(ggml_backend_t b) {
    return reg_name_is_cuda(backend_reg_name(b));
}

inline bool backend_is_webgpu(ggml_backend_t b) {
    return reg_name_is_webgpu(backend_reg_name(b));
}

inline bool backend_is_hexagon(ggml_backend_t b) {
    return reg_name_is_hexagon(backend_reg_name(b));
}

// Null-safe ASCII case-insensitive substring match: device name capitalisation
// varies across OpenCL CL_DEVICE_NAME and Vulkan deviceName.
inline bool str_contains_ci(const char * hay, const char * needle) {
    if (!hay || !needle) return false;
    for (const char * h = hay; *h; ++h) {
        const char * a = h;
        const char * b = needle;
        while (*a && *b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? char(*a + 32) : *a;
            const char cb = (*b >= 'A' && *b <= 'Z') ? char(*b + 32) : *b;
            if (ca != cb) break;
            ++a;
            ++b;
        }
        if (!*b) return true;
    }
    return false;
}

// Single matcher for ARM Mali/Immortalis (Valhall), shared by GPU allowlist and pad gate so they can't disagree.
// Valhall miscomputes small-output-dim mul_mat; the st_mul_mat output-pad works around it.
inline bool desc_or_name_is_arm_mali(const char * name, const char * desc) {
    return str_contains_ci(name, "mali")       || str_contains_ci(desc, "mali") ||
           str_contains_ci(name, "immortalis") || str_contains_ci(desc, "immortalis");
}

// Gates the st_mul_mat output-pad: true iff `b` is ggml-vulkan on an ARM Mali/Immortalis GPU.
// DL-safe, no compute: reads device name via core ggml accessors, so it links under GGML_BACKEND_DL=ON.
inline bool backend_is_arm_mali_vulkan(ggml_backend_t b) {
    if (!backend_is_vulkan(b)) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev) return false;
    return desc_or_name_is_arm_mali(ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
}

// True iff `b` is ggml-vulkan on an NVIDIA GPU.  NVIDIA's matmul accumulates
// the same way for either operand order, so the channel-major Supertonic step
// can keep the weight as src0 there; other Vulkan drivers (measured on RADV)
// reorder the reduction and need the activation-first form to stay on the F32
// reference.  DL-safe: device name only, no compute.
inline bool backend_is_nvidia_vulkan(ggml_backend_t b) {
    if (!backend_is_vulkan(b)) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev) return false;
    return str_contains_ci(ggml_backend_dev_name(dev), "nvidia") ||
           str_contains_ci(ggml_backend_dev_description(dev), "nvidia");
}

inline void backend_set_n_threads(ggml_backend_t b, int n_threads) {
    if (!b || n_threads <= 0) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev) return;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return;
    auto fn = (ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(b, n_threads);
}

} // namespace tts_cpp::detail

// === Header: backend_selection.h ===

// Registry-only GPU backend selection for tts-cpp.
//
// Replaces the three legacy `init_backend` / `s3gen_init_backend` /
// `init_supertonic_backend` `#ifdef GGML_USE_<X>` ladders that called
// `ggml_backend_{cuda,metal,vk,opencl}_init` directly. Under the
// dynamic-loader build mode embedded host applications ship with
// (`GGML_BACKEND_DL=ON`) those static entry points live in separate
// `.so` files that are dlopen()'d at runtime and are not linkable
// from libtts-cpp; the ggml-backend registry walk reaches the same
// backends in both `GGML_BACKEND_DL=ON` and `=OFF` modes, mirroring
// parakeet-cpp's design.
//
// Selection follows the same Adreno tier policy as parakeet-cpp's
// `init_gpu_backend` and the qvac llm-llamacpp `BackendSelection.cpp::
// chooseBackend`: Adreno 700+ devices take the OpenCL branch
// (validated, faster than Vulkan on Snapdragon 8 Gen 2/3/4 and on the
// Snapdragon X Elite parts that report as `Adreno X<n>`); every other
// GPU (Vulkan on all non-Adreno Android, Metal on Apple, CUDA on
// Linux/Windows desktop, Mali iGPU via Vulkan, ...) goes through the
// non-OpenCL preference. Adreno 6xx OpenCL is force-skipped (known
// broken kernels) unless the caller opts in via
// `TTS_CPP_ALLOW_ADRENO_6XX=1`.

#include "ggml-backend.h"

#include <cstdint>
#include <string>

struct gguf_context;

namespace tts_cpp::detail {

// Restricts which registered GPU devices the selection walk may consider.
// Each engine narrows this to the backends its graphs have been validated on,
// so a registry holding some other GPU falls back to CPU instead of running
// unverified kernels.
// When every enumerated GPU is off-requirement, the CPU fallback reports as
// "GPU present but unused by policy" (out_gpu_present_but_unused); when a
// requirement-matching device exists but fails to init, the fallback stays
// unflagged (a failure, not a policy). Filtering at the walk (rather than
// post-selection) matters on multi-backend hosts: with a post-selection
// gate, a Vulkan device sorting first would knock out an available Metal
// device instead of yielding to it.
// Bit flags, so an engine names the backends it validated by OR-ing them
// together rather than the enum growing one value per combination.
enum class GpuBackendRequirement : unsigned {
    Vulkan = 1u << 0,
    Metal  = 1u << 1,
    OpenCL = 1u << 2,
    CUDA   = 1u << 3,
    WebGPU = 1u << 4,
    Hexagon = 1u << 5,
    // Every registered GPU, including any backend with no flag of its own.
    Any    = ~0u,
};

constexpr GpuBackendRequirement operator|(GpuBackendRequirement a, GpuBackendRequirement b) {
    return static_cast<GpuBackendRequirement>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

bool gpu_backend_satisfies_requirement(const char * backend_name,
                                       GpuBackendRequirement requirement);

// First-Engine-wins override for the directory `ggml_backend_load_all*()`
// scans on the first `ensure_backends_loaded()` call. Call before
// constructing the first Engine; later calls log a one-shot warn and
// are ignored (the ggml-backend registry is a process-wide singleton).
void set_backends_directory(const std::string & dir);

// First-Engine-wins override for `$GGML_OPENCL_CACHE_DIR`. Honoured
// only on `__ANDROID__` builds; ignored elsewhere (desktop OpenCL
// platforms don't ship the program-binary-cache patch that reads this
// env var). Call before constructing the first Engine.
void set_opencl_cache_dir(const std::string & dir);

// Idempotent process-wide load of every registered ggml backend.
// Routed through a function-static guard so callers can invoke it
// from every init helper without paying the directory walk cost
// more than once.
void ensure_backends_loaded();

// Pick a GPU backend using the Adreno tier policy described above.
// Returns nullptr when no GPU was requested (`n_gpu_layers <= 0`),
// when no GPU device is registered, or when every candidate device
// refused `ggml_backend_dev_init`. `log_prefix` controls the
// per-call log line tag (e.g. "s3gen", "supertonic", "chatterbox")
// so the existing user-visible logs in the three init sites stay
// distinguishable; verbose=false suppresses everything except hard
// errors.
//
// `vulkan_device` selects which Vulkan adapter to prefer when more
// than one is visible in the registry (round 3 / 12):
//   - 0 (default): first Vulkan adapter in registry order.
//   - N > 0      : the Nth Vulkan adapter (0-indexed); throws on out
//                  of range so a CLI typo fails loud instead of
//                  silently falling through to CPU.
//   - -1         : auto-pick: argmax(free VRAM), with a UMA bias
//                  that excludes integrated-GPU adapters whenever at
//                  least one discrete adapter is also visible (avoids
//                  the iGPU's UMA-reported system RAM dwarfing the
//                  discrete's true VRAM and silently stealing the
//                  pick on hybrid desktops/laptops).
// No effect when zero / one Vulkan adapters are visible, or when the
// chosen backend is non-Vulkan (CUDA / Metal / OpenCL).
// `out_gpu_present_but_unused` (optional): set true only when CPU fallback is by
// policy (GPU present but off-allowlist, e.g. Mali / Adreno 6xx); NOT on init failure.
// `allow_arm_mali` (default false): opt-in to ARM Mali/Immortalis (Valhall) Vulkan.
// Enforced on every platform (a Linux board exposes the same Mali driver stack
// as an Android phone); a declined Mali is skipped before the Vulkan
// bookkeeping, so neither a `vulkan_device` pin nor the -1 auto-pick can reach
// it. Engines enable it only after validating their complete graph on Mali;
// any engine-specific driver workarounds remain the caller's responsibility.
ggml_backend_t init_gpu_backend(int n_gpu_layers,
                                bool verbose,
                                const char * log_prefix,
                                int vulkan_device = 0,
                                bool allow_arm_mali = false,
                                bool * out_gpu_present_but_unused = nullptr,
                                GpuBackendRequirement requirement = GpuBackendRequirement::Any);

bool backend_request_is_auto(const std::string & requested);
bool backend_request_matches(const std::string & requested,
                             const char * reg_name,
                             const char * device_name);
ggml_backend_t init_requested_backend(const std::string & requested,
                                      bool verbose,
                                      const char * log_prefix);

std::string dsp_library_path_with(const std::string & dir, const char * current);

ggml_backend_buffer_type_t weight_buffer_type(ggml_backend_t backend);

// ggml-cpu's CPU_REPACK buffer type (weights rearranged for the i8mm/dotprod
// and AVX2 matrix kernels) when `backend` is the CPU, else nullptr. Only a
// matrix product can read a tensor stored there.
ggml_backend_buffer_type_t cpu_repack_buffer_type(ggml_backend_t backend);

// Whether the CPU runs a matrix product whose weight has `weight`'s type and
// shape when that weight lives in `repack`.
bool cpu_repack_runs_matmul(ggml_backend_buffer_type_t repack, const ggml_tensor * weight);

// The weight types whose products HTP runs (I32 covers index tables).  An
// engine refuses a GGUF holding any other type on Hexagon rather than quietly
// running those products on the CPU.
bool hexagon_runs_weight_type(ggml_type type);

// Index of the first tensor in `g` whose type Hexagon cannot run, or -1.
int64_t first_tensor_hexagon_cannot_run(const gguf_context * g);

// True for devices that draw their buffers from host RAM: the CPU, integrated
// GPUs, Apple Metal, Hexagon and Android's OpenCL GPUs.
bool backend_shares_host_memory(ggml_backend_t backend);

void backend_memory(ggml_backend_t backend, size_t & free_bytes, size_t & total_bytes);

// Convenience wrapper that picks up the registered CPU device and
// returns its init handle. Mirrors parakeet-cpp's
// `init_cpu_backend()`. Never throws; returns nullptr when the
// ggml-cpu backend isn't available (no .so on disk and not
// statically linked).
ggml_backend_t init_cpu_backend();

// Returns the first registered BLAS accel backend (if any) or
// nullptr. Mirrors parakeet-cpp's `init_blas_backend()`. Today no
// tts-cpp call site uses this but it is exposed for parity with
// the parakeet helper API so callers that want to mirror parakeet's
// (cpu + blas accel + gpu) cascade can.
ggml_backend_t init_blas_backend();

// Adreno-generation parser. Returns:
//   - a 3-or-4-digit generation number ("Adreno (TM) 750" -> 750,
//     "Adreno 830" -> 830, "Adreno 660" -> 660)
//   - a synthetic 800 for the "Adreno X<n>" naming used by
//     Snapdragon X Elite parts (X1-85 / X1-45 etc.)
//   - -1 when no Adreno marker is present (Mali, desktop GPUs, ...)
//
// Exposed for the tier-policy implementation; safe to call on
// nullptr / empty strings.
int parse_adreno_version(const char * s);

bool is_adreno_6xx(const char * s);
bool is_adreno_700plus(const char * s);

// Vendor check (name OR description, ASCII case-insensitive): true for a
// Qualcomm Adreno GPU. Unlike parse_adreno_version it does not require a
// model number, so it also matches the bare OpenCL "QUALCOMM Adreno(TM)"
// string. Used to gate Android GPU selection to the only validated vendor.
bool is_qualcomm_adreno(const char * name, const char * desc);

// Vendor check (name OR description, ASCII case-insensitive): true for an ARM
// Mali / Immortalis (Valhall) GPU. Exposed so the Chatterbox S3Gen graph can
// route the CFM attention off the (Mali-miscomputing) f32 flash_attn_ext kernel.
bool is_arm_mali(const char * name, const char * desc);

} // namespace tts_cpp::detail

// === Header: sched_dispatch.h ===

// Shared dual-path graph dispatch: direct single-backend compute when the
// primary backend supports every op in a graph, ggml_backend_sched over
// [primary, CPU-last] when it does not — the scheduler then routes the
// unsupported ops to CPU per-node instead of the backend asserting inside
// graph_compute.  Shared by all three engines: T3 (main.cpp/t3_mtl.cpp),
// S3Gen (chatterbox_tts.cpp s3gen_sched_prepare/s3gen_sched_compute) and
// Supertonic (supertonic_gguf.cpp supertonic_sched_*).
//
// The compute entry points return the backend's ggml_status so callers can
// surface a graceful compute failure instead of silently consuming
// whatever half-written output the graph left behind.
//
// Threading: NOT thread-safe by design.  Synthesis on one model is
// serialized (single-threaded CLI/engine synthesis loops); lazy creation is
// guarded by a plain null check, matching that contract.

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <vector>

namespace tts_cpp::detail {

// Lazily-created [primary, CPU-last] scheduler bundle; one per model.
//
// Ordering contract: the sched holds references into its backends, so a
// sched_fallback MUST be freed (sched_fallback_free) or destroyed BEFORE
// ggml_backend_free(primary).  Every production teardown site calls
// sched_fallback_free explicitly in that order; the destructor is a safety
// net for paths that never freed the primary at all (tests, early exits).
// Non-copyable/non-movable: a copy would double-free, and nothing moves it.
struct sched_fallback {
    ggml_backend_t       cpu_backend = nullptr;  // owned; null when primary is CPU
    ggml_backend_sched_t sched       = nullptr;  // owned

    sched_fallback() = default;
    sched_fallback(const sched_fallback &)             = delete;
    sched_fallback & operator=(const sched_fallback &) = delete;
    sched_fallback(sched_fallback &&)                  = delete;
    sched_fallback & operator=(sched_fallback &&)      = delete;
    ~sched_fallback();
};

// True iff `backend` supports every node op in `gf`.  Read-only walk with
// early exit — safe to probe cached graphs.  Same node-only walk as the
// S3Gen HiFT and Supertonic dispatch gates (supports_op itself answers
// VIEW/NONE-class nodes).
bool graph_fully_supported(ggml_backend_t backend, const ggml_cgraph * gf);

// Test/debug escape hatch: force the sched path even when the walk passes.
// Reads TTS_CPP_FORCE_SCHED on every call (NOT cached in a static) so
// tests can toggle it per-phase within one process.
bool sched_force_enabled();

// Pre-sched abort guard: true if some node is BOTH bound to a pre-allocated
// buffer (node->buffer, or view_src->buffer — e.g. an op writing a
// persistent KV-cache slab) AND runnable by neither the primary backend nor
// the CPU device for that buffer type.  ggml_backend_sched rejects such a
// node ("pre-allocated tensor in a buffer that cannot run the operation")
// instead of falling back: ggml-speech pins before qvac-ext-ggml 6cc71f22
// GGML_ABORT, later pins fail the allocation.  Callers must fail gracefully
// rather than enter the scheduler.
bool graph_has_unsupported_preallocated_op(ggml_backend_t primary, const ggml_cgraph * gf);

// Lazy one-time creation, guarded by the null check (see threading note
// above): marks each non-null buffer in `weight_buffers` USAGE_WEIGHTS (so
// sched may copy a primary-resident weight to CPU for a CPU-routed op),
// creates cpu_backend (skipped when the primary is the CPU) and the sched
// over [primary, cpu-last] with parallel=false, op_offload=false.
// Returns false with a stderr log on failure; a failed attempt leaves the
// bundle empty, so a later call retries naturally.
bool sched_fallback_ensure(sched_fallback & fb, ggml_backend_t primary,
                           size_t graph_size,
                           const std::vector<ggml_backend_buffer_t> & weight_buffers);

// Reset-at-head + allocate: sched allocates at alloc time, so callers set
// input data AFTER this and read outputs after compute, before the next
// reset.  Returns false on allocation failure.
//
// GRAPH LIFETIME: `gf` must be FRESHLY BUILT for every call — sched graphs
// are single-use for allocation (ggml-backend.h: alloc rewires node->src[]
// into sched-owned copies that the next pass frees; tensor buffer/data
// bindings survive the reset).  Feeding a previously sched-allocated graph
// back in computes garbage deterministically or crashes.  T3, HiFT and
// every Supertonic dual-path site rebuild before each sched pass.
bool sched_fallback_alloc(sched_fallback & fb, ggml_cgraph * gf);

// Set the CPU-side thread count, run the graph through the scheduler and
// return its status (the scheduler propagates the failing split's status;
// it does not retry).
ggml_status sched_fallback_compute(sched_fallback & fb, ggml_backend_t primary,
                                   ggml_cgraph * gf, int n_threads);

bool direct_alloc_with_fresh_layout(ggml_gallocr_t allocr, ggml_cgraph * gf);

// Direct-path twin so call sites get a status check without duplicating the
// n_threads plumbing: registry-routed set_n_threads + graph_compute.
ggml_status direct_compute(ggml_backend_t backend, ggml_cgraph * gf, int n_threads);

// Free sched then cpu_backend (that order — the sched holds backend refs).
// MUST run before ggml_backend_free(primary).  Idempotent; a later
// ensure() can rebuild.
void sched_fallback_free(sched_fallback & fb);

} // namespace tts_cpp::detail

// === Header: conv_columns.h ===

// Graph forms for backends without a transposed convolution (ggml-hexagon has
// no CONV_TRANSPOSE_1D): one GEMM into columns, then ggml_col2im_1d scatters
// them back into the signal.

#include "ggml.h"

namespace tts_cpp::detail {

// Same result as ggml_conv_transpose_1d(kernel, x, stride, 0, 1) with
// `padding` samples cropped from both ends (PyTorch ConvTranspose1d).
// kernel ne=[K, OC, IC], x ne=[T, IC]; returns ne=[(T - 1) * stride + K - 2 * padding, OC].
ggml_tensor * conv_transpose_1d_columns(ggml_context * ctx, ggml_tensor * kernel, ggml_tensor * x,
                                        int stride, int padding);

} // namespace tts_cpp::detail

// === Header: attention_fallback.h ===

// Attention for backends that decline GGML_OP_FLASH_ATTN_EXT.  ggml-opencl
// declines it on Adreno by policy (its kernels miscompute some inputs there);
// a scheduler fallback would then run every attention on the CPU and copy the
// KV cache across on every decode step.

#include "ggml.h"
#include "ggml-backend.h"

namespace tts_cpp::detail {

// Same result and layout as ggml_flash_attn_ext(q, k, v, mask, scale, 0, 0),
// ne=[D, H, N, B], from contiguous score and value products and a masked
// softmax.  q ne=[D, N, H, B]; k and v ne=[D, L, H_kv, B] with H % H_kv == 0;
// mask is null or F16/F32 with ne=[L, >= N].
ggml_tensor * unfused_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                ggml_tensor * mask, float scale);

// ggml_flash_attn_ext when `backend` runs that node (or is null), otherwise
// unfused_attention over the same inputs.
ggml_tensor * attention_for_backend(ggml_context * ctx, ggml_backend_t backend, ggml_tensor * q,
                                    ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, float scale);

} // namespace tts_cpp::detail

// === Header: shape_result_cache.h ===

#include <cstddef>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace tts_cpp::detail {

// Shape-keyed results that keep only the most recently added `capacity`
// entries: a decoder kept loaded sees a new length on almost every reply.
// An evicted entry stays valid for callers still holding it. Not thread-safe.
template <typename Key>
class shape_result_cache {
public:
    using entry = std::shared_ptr<const std::vector<float>>;

    explicit shape_result_cache(size_t capacity) : capacity_(capacity) {}

    entry find(const Key & key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : it->second;
    }

    entry insert(const Key & key, std::vector<float> values) {
        if (entry existing = find(key)) {
            return existing;
        }
        entry added = std::make_shared<const std::vector<float>>(std::move(values));
        entries_.emplace(key, added);
        order_.push_back(key);
        if (order_.size() > capacity_) {
            entries_.erase(order_.front());
            order_.pop_front();
        }
        return added;
    }

    size_t size() const { return entries_.size(); }

    void clear() {
        entries_.clear();
        order_.clear();
    }

private:
    size_t capacity_;
    std::unordered_map<Key, entry> entries_;
    std::deque<Key> order_;
};

} // namespace tts_cpp::detail

// === Header: fit_util.h ===

// Pure helpers shared by the fit projectors (src/audio8/fit.cpp,
// src/chatterbox_fit.cpp) and the *-fit-params CLIs, kept header-only and
// dependency-free so the model-free CLI test can exercise them.
//
// Mirrors engines/parakeet/src/fit_util.h 1:1 (same QVAC speech-stack
// pattern); kept in a tts_cpp namespace so the two libraries can be vendored
// side-by-side without ODR collisions on the helpers.
//
// The saturating arithmetic exists for one reason: a preflight's verdict must
// only ever be wrong in the strict direction. Any overflow surfaces as a
// larger requirement (DOES-NOT-FIT), never wraps into a false FITS.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace tts_cpp {
namespace fitutil {

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    const uint64_t s = a + b;
    return s < a ? std::numeric_limits<uint64_t>::max() : s;
}

inline uint64_t sat_mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

// Negative inputs collapse to 0; too-large, infinite, and NaN inputs all
// saturate to max -- an unrepresentable requirement must read as "does not
// fit", never as "needs nothing".
inline uint64_t sat_u64_from_double(double d) {
    if (std::isnan(d)) return std::numeric_limits<uint64_t>::max();
    if (d <= 0.0) return 0;
    if (d >= (double) std::numeric_limits<uint64_t>::max()) {
        return std::numeric_limits<uint64_t>::max();
    }
    return (uint64_t) d;
}

// ── Strict CLI parsers ─────────────────────────────────────────────────────
// A preflight must fail loudly on garbage input, not coerce it (atoi/atof
// return 0 on junk, silently changing which device or workload is projected).

inline bool parse_f32_positive(const char * s, float & out) {
    if (!s) return false;
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v <= 0.0) return false;
    out = (float) v;
    return true;
}

// ERANGE checks throughout: strtol/strtoull CLAMP on overflow instead of
// failing, and on LLP64 platforms (Windows) `long` is 32-bit, so without the
// errno check strtol("3000000000") saturates to exactly LONG_MAX == INT_MAX
// and slips through a pure range comparison -- silently accepting garbage on
// one platform that every other platform rejects.

inline bool parse_u64(const char * s, uint64_t & out) {
    if (!s || *s == '-') return false;
    char * end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t) v;
    return true;
}

inline bool parse_i32(const char * s, int & out) {
    if (!s) return false;
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = (int) v;
    return true;
}

// Saturating MiB -> bytes: an absurd margin makes the verdict stricter,
// never overflows into a false FITS.
inline uint64_t margin_mib_to_bytes(uint64_t mib) {
    return sat_mul(mib, 1024ull * 1024ull);
}

// Length (2-4) of a well-formed UTF-8 sequence starting at s[i], or 0 when the
// lead/continuation bytes are invalid (overlongs, surrogates, > U+10FFFF, and
// truncated tails all return 0). Standard RFC 3629 lead/continuation table.
inline size_t utf8_seq_len(const std::string & s, size_t i) {
    const unsigned char b0 = (unsigned char) s[i];
    size_t n;            // continuation bytes expected
    unsigned char lo = 0x80, hi = 0xBF;  // bounds for the FIRST continuation
    if      (b0 >= 0xC2 && b0 <= 0xDF) { n = 1; }
    else if (b0 == 0xE0)               { n = 2; lo = 0xA0; }
    else if (b0 >= 0xE1 && b0 <= 0xEC) { n = 2; }
    else if (b0 == 0xED)               { n = 2; hi = 0x9F; }  // no surrogates
    else if (b0 >= 0xEE && b0 <= 0xEF) { n = 2; }
    else if (b0 == 0xF0)               { n = 3; lo = 0x90; }
    else if (b0 >= 0xF1 && b0 <= 0xF3) { n = 3; }
    else if (b0 == 0xF4)               { n = 3; hi = 0x8F; }  // <= U+10FFFF
    else return 0;  // 0x80-0xC1 (bare continuation / overlong lead), 0xF5+
    if (i + n >= s.size()) return 0;  // truncated tail
    for (size_t k = 1; k <= n; ++k) {
        const unsigned char b = (unsigned char) s[i + k];
        const unsigned char klo = (k == 1) ? lo : 0x80;
        const unsigned char khi = (k == 1) ? hi : 0xBF;
        if (b < klo || b > khi) return 0;
    }
    return n + 1;
}

// Escape a string for embedding in a JSON string literal. model_variant comes
// from GGUF metadata and device_name from the backend/driver, so neither is
// trusted to be JSON-clean; @qvac/model-fit JSON.parses this output. Valid
// UTF-8 passes through untouched; malformed sequences become U+FFFD so the
// emitted JSON is always valid UTF-8, never a strict-parser failure.
inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out += (char) c;
                    }
            }
            ++i;
            continue;
        }
        const size_t len = utf8_seq_len(s, i);
        if (len == 0) {
            out += "\xEF\xBF\xBD";  // U+FFFD replacement character
            ++i;                    // resync one byte at a time
        } else {
            out.append(s, i, len);
            i += len;
        }
    }
    return out;
}

}  // namespace fitutil
}  // namespace tts_cpp

// === Header: fit_price.h ===

// Size-only graph pricing that mirrors the engines' dual-path dispatch
// (src/sched_dispatch.h) by construction: a graph the primary backend fully
// supports is priced with the gallocr the direct path would reserve
// (ggml_gallocr_reserve_n_size); a graph it does not is priced through the
// same [primary, CPU-last] scheduler shape the fallback path allocates with
// (ggml_backend_sched_reserve_size). Both APIs are the size-only twins of the
// real allocators in the fabric ggml pin -- nothing is allocated on any
// device and nothing runs.
//
// Shared by the audio8 and chatterbox fit projectors.


#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>

namespace tts_cpp::detail {

struct fit_graph_price {
    uint64_t device_bytes = 0;  // the primary backend's portion
    uint64_t host_bytes   = 0;  // the CPU-fallback portion on sched-path graphs
    bool     used_sched   = false;
};

// Running aggregate over graphs that are each replayed from their own resident
// arena until the first of them prices scheduler-backed -- at which point the
// runtime drops every kept graph and all of them share arenas per call: the
// direct ones one growing allocator, the scheduler-backed ones the scheduler's.
// total() follows that fork: the sum of the arenas while all are replayed, the
// widest direct plus the widest scheduler-backed once any is not.
struct fit_price_aggregate {
    fit_graph_price direct_sum;
    fit_graph_price direct_peak;
    fit_graph_price sched_peak;
    bool any_sched = false;

    static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
        const uint64_t sum = a + b;
        return sum < a ? UINT64_MAX : sum;
    }

    void add(const fit_graph_price & one) {
        if (one.used_sched) {
            any_sched = true;
            sched_peak.device_bytes = std::max(sched_peak.device_bytes, one.device_bytes);
            sched_peak.host_bytes = std::max(sched_peak.host_bytes, one.host_bytes);
            return;
        }
        direct_sum.device_bytes = sat_add_u64(direct_sum.device_bytes, one.device_bytes);
        direct_sum.host_bytes = sat_add_u64(direct_sum.host_bytes, one.host_bytes);
        direct_peak.device_bytes = std::max(direct_peak.device_bytes, one.device_bytes);
        direct_peak.host_bytes = std::max(direct_peak.host_bytes, one.host_bytes);
    }

    bool all_replayed() const { return !any_sched; }

    fit_graph_price total() const {
        if (all_replayed()) return direct_sum;
        fit_graph_price mixed;
        mixed.device_bytes = sat_add_u64(direct_peak.device_bytes, sched_peak.device_bytes);
        mixed.host_bytes = sat_add_u64(direct_peak.host_bytes, sched_peak.host_bytes);
        mixed.used_sched = true;
        return mixed;
    }
};

// A metadata-only model marks its weights allocated (non-null data) without a
// backend buffer. The scheduler places leafs from that buffer and skips view
// ops when it assigns backends, so a reshape or transpose over such a weight
// reaches the size-only reserve unassigned and aborts it
// (GGML_ASSERT(buffer_id >= 0) in ggml-alloc). Detected through the operands
// of the graph's nodes: ggml exposes nodes, not leafs.
inline bool tensor_is_unbuffered_weight(const ggml_tensor * t) {
    return t && t->data && !t->buffer && !t->view_src;
}

inline bool graph_has_unbuffered_weights(ggml_cgraph * graph) {
    const int n_nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (tensor_is_unbuffered_weight(node->src[s])) return true;
        }
    }
    return false;
}

// Price one freshly built graph. The graph's weight/state leafs must already
// be marked externally allocated (non-null data) so only true compute scratch
// is counted. Returns false when no pricer could be constructed.
//
// The scheduler shape is used where the backend cannot run every op, except
// on a metadata-only model, which the scheduler cannot place; the direct
// pricer then sizes every op on the primary backend, an upper bound on the
// device figure with nothing charged to the host slot.
inline bool fit_price_graph(ggml_backend_t backend, ggml_cgraph * graph,
                            size_t sched_graph_size, fit_graph_price & out) {
    out = fit_graph_price{};
    const bool use_sched =
        (sched_force_enabled() || !graph_fully_supported(backend, graph)) &&
        !graph_has_unbuffered_weights(graph);
    if (!use_sched) {
        ggml_gallocr_t pricer =
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!pricer) return false;
        size_t size = 0;
        ggml_gallocr_reserve_n_size(pricer, graph, nullptr, nullptr, &size);
        ggml_gallocr_free(pricer);
        out.device_bytes = size;
        return true;
    }
    // Same shape as sched_fallback_ensure: [primary, CPU-last], CPU skipped
    // when the primary IS the CPU backend.
    ggml_backend_t cpu = backend_is_cpu(backend) ? nullptr : init_cpu_backend();
    ggml_backend_t backends[2];
    int n = 0;
    backends[n++] = backend;
    if (cpu) backends[n++] = cpu;
    ggml_backend_sched_t sched = ggml_backend_sched_new(
        backends, /*bufts=*/nullptr, n, sched_graph_size,
        /*parallel=*/false, /*op_offload=*/false);
    if (!sched) {
        if (cpu) ggml_backend_free(cpu);
        return false;
    }
    size_t sizes[2] = {0, 0};
    ggml_backend_sched_reserve_size(sched, graph, sizes);
    ggml_backend_sched_free(sched);
    if (cpu) ggml_backend_free(cpu);
    out.device_bytes = sizes[0];
    out.host_bytes   = cpu ? sizes[1] : 0;
    out.used_sched   = true;
    return true;
}

}  // namespace tts_cpp::detail

// === Header: voice_features.h ===

// Voice-cloning preprocessing primitives: WAV I/O, resampling, loudness
// normalisation, mel extraction.  Together with the VoiceEncoder / CAMPPlus
// / S3TokenizerV2 ports in voice_encoder.{h,cpp}, campplus.{h,cpp}, and
// s3tokenizer.{h,cpp}, these cover every tensor Chatterbox needs for voice
// cloning — no Python runtime dependency.
//
// Exposes:
//   wav_load            — dr_wav-based multi-format WAV reader → mono f32
//   resample_sinc       — Kaiser-windowed sinc resampler
//   measure_lufs        — ITU-R BS.1770-4 loudness metering
//   normalise_lufs      — in-place gain to a target LUFS
//   mel_extract_24k_80  — 80-ch log-mel @ 24 kHz (S3Gen prompt_feat)
//   mel_extract_16k_40  — 40-ch power mel @ 16 kHz (VoiceEncoder input)
//   fbank_kaldi_80      — Kaldi-style fbank @ 16 kHz (CAMPPlus input)

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// WAV I/O
// -----------------------------------------------------------------------------

// Load a WAV file into a mono float32 buffer in [-1, 1].  Stereo / multi-channel
// inputs are averaged down to mono.  Returns false on IO or format errors.
// out_sr is the file's sample rate (may require resampling before use).
bool wav_load(const std::string & path,
              std::vector<float> & out_samples,
              int & out_sr);

// -----------------------------------------------------------------------------
// Resampling (rational-ratio windowed-sinc, Kaiser window, beta = 8.6 ~= -90 dB)
// -----------------------------------------------------------------------------

// Resample `in` from `sr_in` to `sr_out` using Kaiser-windowed sinc
// interpolation.  Quality is comparable to librosa's `res_type='kaiser_fast'`
// (32 taps) — good enough for voice preprocessing, not optimised for real-time.
std::vector<float> resample_sinc(const std::vector<float> & in,
                                 int sr_in, int sr_out,
                                 int taps_half = 16);

// -----------------------------------------------------------------------------
// Output-frequency selection
// -----------------------------------------------------------------------------

// Supported explicit output sample-rate window, in Hz.  A value of 0 is also
// accepted everywhere and means "keep the engine's native rate".  The bounds
// mirror the @qvac/tts-ggml addon's JS-side validation so the contract is
// identical from the JS API down through the C++ engines and CLIs.
constexpr int kOutputSampleRateMin = 8000;
constexpr int kOutputSampleRateMax = 192000;

// Validate a requested output sample rate.  Accepts 0 (keep native) or any
// rate in [kOutputSampleRateMin, kOutputSampleRateMax]; throws
// std::runtime_error (prefixed with `who`) on anything else so callers fail
// fast at construction / arg-parse time rather than emitting a malformed wav.
void validate_output_sample_rate(int sr, const char * who = "tts-cpp");

// Resample final synthesized `pcm` from `native_sr` to `target_sr`.  Returns
// `pcm` unchanged (moved through) when `target_sr <= 0` or
// `target_sr == native_sr` — the "keep native rate" fast path — otherwise
// delegates to resample_sinc.  Centralises the output-frequency policy shared
// by the Chatterbox and Supertonic engines so both behave identically.
std::vector<float> resample_for_output(std::vector<float> pcm,
                                       int native_sr, int target_sr);

// Stateful streaming output-frequency converter.
//
// `resample_sinc` is stateless and whole-buffer: resampling each streaming
// chunk independently restarts the output grid at t=0 and truncates the sinc
// window at every chunk edge, so concatenating per-chunk resamples introduces a
// discontinuity at every seam (and the total length drifts) unless each chunk
// happens to be an exact multiple of the resample ratio's denominator — which
// the synthesis pipeline does not guarantee (e.g. the trim-faded first chunk,
// the finalized last chunk, or output rates such as 11025 Hz).
//
// OutputResampler removes those seams: feed native-rate chunks via `process()`
// and it returns only the output samples whose sinc window is fully covered by
// the native audio seen so far (the "stable" prefix); `finish()` flushes the
// final right-edge samples once no more input is coming.  Because a stable
// sample's window is identical whether computed on the prefix or on the full
// buffer, the concatenation of every `process()` result followed by `finish()`
// is bit-for-bit identical to resample_for_output(<all native samples>) — the
// streamed output equals the batch resample, with no per-chunk artifacts and no
// length drift.  When `target_sr` is 0 or equals `native_sr` the converter is a
// passthrough: `process()` returns its input unchanged and `finish()` is empty.
class OutputResampler {
public:
    OutputResampler(int native_sr, int target_sr);

    // Append `native_chunk` and return the newly-stable output samples.
    std::vector<float> process(const std::vector<float> & native_chunk);

    // Flush the remaining (right-edge) output samples.  Call once, after the
    // last process(); further process()/finish() calls return nothing new.
    std::vector<float> finish();

    bool passthrough() const { return passthrough_; }
    int  target_rate() const { return target_sr_; }   // resolved (== native when passthrough)

private:
    int                native_sr_;
    int                target_sr_;
    bool               passthrough_;
    int                taps_half_;   // mirrors resample_sinc's window half-width
    std::vector<float> native_;      // every native sample seen so far
    std::size_t        emitted_ = 0; // output samples already returned
};

// -----------------------------------------------------------------------------
// Loudness normalisation (ITU-R BS.1770-4 / EBU R 128)
// -----------------------------------------------------------------------------

// Measure the integrated loudness of a mono float32 signal in LUFS, using the
// K-weighting filter + 400 ms gated blocks described in ITU-R BS.1770-4.
// Matches `pyloudnorm.Meter(sr).integrated_loudness(wav)`.
//
// Returns -std::numeric_limits<double>::infinity() when the signal is too
// short or all blocks fall below the -70 LUFS absolute gate.
double measure_lufs(const std::vector<float> & wav, int sr);

// Normalise `wav` to `target_lufs` (default -27, which is what
// chatterbox.tts_turbo.ChatterboxTurboTTS.norm_loudness uses).  Modifies
// `wav` in-place.  No-op if the measured loudness is ±∞ or the gain is NaN.
void normalise_lufs(std::vector<float> & wav, int sr, double target_lufs = -27.0);

// -----------------------------------------------------------------------------
// Mel extraction
// -----------------------------------------------------------------------------

// Compute the 80-channel log-mel spectrogram at 24 kHz that S3Gen uses as
// `prompt_feat`, matching chatterbox.models.s3gen.utils.mel.mel_spectrogram:
//
//   n_fft=1920  hop=480  win=1920  fmin=0  fmax=8000  center=False
//   reflect-pad by (n_fft - hop) / 2 = 720 each side
//   magnitude (with 1e-9 floor), mel filterbank matmul, log(clip(x, 1e-5))
//
// `mel_filterbank` must be the (80 * 961 = 76880)-element filterbank that
// librosa.filters.mel produces for those parameters, flattened row-major (80
// rows of 961 columns).  It gets baked into the s3gen GGUF by
// convert-s3gen-to-gguf.py.
//
// Returns a row-major (T_mel, 80) tensor, where T_mel = (L_wav + 2*720 - 1920) / 480 + 1.
//
// `mag_eps` is added to the power spectrum before the magnitude sqrt.  The
// matcha / HiFiGAN mel this mirrors computes sqrt(|spec|^2 + 1e-9); the
// CosyVoice3 cloning front-end passes that epsilon to match its upstream
// prompt_feat bit-tight.  The default 0 keeps the established Chatterbox
// prompt_feat baseline unchanged.

// === Header: supertonic_chunker.h ===

// Multilingual streaming chunker for the Supertonic engine.
//
// Splits an input string into a list of substrings sized for per-chunk
// synthesis, preferring natural boundaries when available:
//
//   1. sentence-end punctuation  (. ? ! 。 ？ ！ ‼ ⁇ ⁈ ⁉ । ॥)
//   2. clause-end punctuation    (, ; : ， 、 ； ： ؛ ، and closing brackets)
//   3. whitespace                (handles CJK/Thai/Lao/Khmer where 1+2 are absent)
//   4. hard cut                  (last-resort cap at the upper tolerance bound)
//
// Token grain matches `supertonic_text_to_ids` (one ID per Unicode code
// point after normalization), so the input character count IS the token
// count that the engine will see.  No model tokenizer call is required
// for sizing.

#include <cstdint>
#include <string>
#include <vector>

namespace tts_cpp::supertonic::detail {

// Split `text` into chunks sized roughly `target_tokens` code points
// each, snapping to the best available boundary within ±`tolerance_pct`
// of the target.  When `first_chunk_tokens > 0`, the first chunk uses
// that smaller target instead (latency knob — first audio lands earlier
// while subsequent chunks stay large to keep throughput up).
//
// `min_chunk_tokens` is a hard floor on every chunk's size: the
// effective target is `max(target_tokens, min_chunk_tokens)` (and
// similarly for first-chunk).  The trailing chunk is merged into the
// previous one if it ends up below the floor.  Default 30 — empirically
// the model emits dropped/muddled phonemes when fed shorter stubs.
//
// Leading/trailing whitespace on each chunk is trimmed.  Adjacent chunks
// concatenated back together (modulo trimmed whitespace) reproduce the
// input.  Empty / whitespace-only chunks are not emitted.
std::vector<std::string> split_for_streaming(
    const std::string & text,
    int target_tokens,
    int first_chunk_tokens = 0,
    int tolerance_pct      = 20,
    int min_chunk_tokens   = 30);

// Sentence-end predicate over a Unicode code point.  Public so the
// engine's per-chunk "does this end on a natural sentence terminator?"
// helper can share the table with the chunker's boundary search —
// keeps additions (e.g. Ethiopic ።, Tibetan ། in the future) in one
// place.  See supertonic_chunker.cpp for the full set.
bool is_sentence_end_cp(uint32_t cp);

} // namespace tts_cpp::supertonic::detail

// === Header: supertonic_pace.h ===

// Supertonic speaking-rate resolution, split out from the engine so it carries
// no ggml dependency and can be pinned by a model-free test.

#include <string>

namespace tts_cpp::supertonic::detail {

// Multiplier the canonical pace step contributes, exactly 1.0f when no pace is
// set. Throws std::invalid_argument when both rate controls are set or the step
// is not one Supertonic supports; the engine calls this at construction so a
// bad request fails at load rather than at the first synthesized chunk.
float resolve_pace_factor(float speed, const std::string & pace);

// The rate to synthesize at. `speed` is the exact multiplier and wins when set;
// otherwise the checkpoint's own `default_speed` carries the pace factor, which
// makes "moderate" bit-identical to leaving both unset on any checkpoint.
float apply_pace_factor(float speed, float pace_factor, float default_speed);

}  // namespace tts_cpp::supertonic::detail

// === Header: supertonic_voice_json.h ===

// external voice injection.
//
// A Supertonic "voice" is just two small float tensors: `style_ttl`
// (timbre / identity, e.g. [1,50,256]) and `style_dp` (rhythm / pacing,
// e.g. [1,8,16]).  The 10 baked-in presets are these tensors stored in
// the GGUF; a "cloned" voice is simply a different pair.  The tensors are
// model-format-agnostic — a voice JSON produced from the ONNX models is
// the exact same numbers our GGML model consumes — so this loader gives a
// runtime path to synthesize with an externally supplied voice instead of
// only a baked-in name.
//
// Canonical JSON shape (matches scripts/convert-supertonic2-to-gguf.py,
// which writes voice["style_ttl"]["data"] / voice["style_dp"]["data"]
// straight into the GGUF tensors):
//
//   {
//     "style_ttl": { "data": [ ... ], "shape": [1, 50, 256] },
//     "style_dp":  { "data": [ ... ], "shape": [1,  8,  16] },
//     "metadata":  { "name": "marco", ... }
//   }
//
// `shape` is optional and only used to cross-check the flattened `data`
// length.  A bare `"style_ttl": [ ... ]` array form is also accepted.
// The flattened `data` order is row-major and identical to the host
// float layout the synthesis pipeline expects, so feeding a preset's JSON
// is bit-for-bit equivalent to selecting that preset by name.

#include <string>
#include <vector>

namespace tts_cpp::supertonic::detail {

struct external_voice {
    std::string        name;  // optional; from top-level "name" or metadata.name
    std::vector<float> ttl;   // flattened style_ttl, row-major
    std::vector<float> dp;    // flattened style_dp,  row-major
};

// Parse a Supertonic voice JSON from an in-memory string.  Returns false
// and (when `err` is non-null) sets a human-readable message on any
// malformed / missing field.  Does NOT validate element counts against a
// model — the Engine cross-checks `ttl`/`dp` sizes against the loaded
// model's baked voice tensors so a mis-shaped voice fails loudly at
// construction time.
bool parse_supertonic_voice_json(const std::string & json_text,
                                 external_voice & out,
                                 std::string * err);

// Same as parse_supertonic_voice_json but reads the JSON from a file.
bool load_supertonic_voice_json_file(const std::string & path,
                                     external_voice & out,
                                     std::string * err);

}  // namespace tts_cpp::supertonic::detail

// === Header: supertonic_internal.h ===

#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"


// The Core ML vocoder sidecar (supertonic_coreml_vocoder.h), opaque here so
// the model struct compiles on every platform; only TTS_CPP_USE_COREML
// builds ever hold a non-null one.

namespace tts_cpp::supertonic::detail {

// round 4 — multi-dtype K/V flash-attention dispatch.
//
// Generalises the round-1 `use_f16_attn` boolean (F16 vs F32
// only) into a four-valued enum so operators can opt into BF16
// K/V (Vulkan coopmat2 — better quality than F16 at identical
// bandwidth, no underflow on small attention scores) or Q8_0 K/V
// (Vulkan + half the K/V upload bandwidth) when their adapter
// advertises the corresponding capability.
//
// Sentinel `autoselect` is used only on `EngineOptions::kv_attn_type`
// (= -1) and as a "not yet resolved" marker; the resolver
// always returns a concrete dispatch dtype (f32/f16/bf16/q8_0).
//
// Underlying-type-pinned int so the value can be cast cleanly
// to/from `EngineOptions::kv_attn_type` (also int, default -1).
//
// Declared up here (above `supertonic_model`) so the model can
// carry a `kv_attn_dtype` field without a forward declaration.
enum class kv_attn_dtype : int {
    autoselect = -1,
    f32        = 0,
    f16        = 1,
    bf16       = 2,
    q8_0       = 3,
};

struct supertonic_hparams {
    std::string arch = "supertonic2";
    std::string ftype = "f32";
    int sample_rate = 44100;
    int base_chunk_size = 512;
    int ttl_chunk_compress_factor = 6;
    int latent_dim = 24;
    int latent_channels = 144;
    int default_steps = 5;
    float default_speed = 1.05f;
    // Vector-estimator text cross-attention head count.  The only internal
    // topology dim that differs across families (v1/v2: 4 heads, v3: 8 heads;
    // head_dim stays 64).  Read from GGUF `supertonic.vector_text_attn_heads`,
    // defaulting to 4 for bundles converted before the key existed.
    int vector_text_attn_heads = 4;
    // Per-block dwconv dilations of the text-encoder ConvNeXt stack.  v1/v2 use
    // dilation 1 everywhere; Supertonic 3 dilates it (e.g. {1,1,2,2,4,4}).  Read
    // from GGUF `supertonic.text_convnext_dilations`.  Empty => every block uses
    // dilation 1 (the v1/v2 behaviour, and the fallback for older bundles whose
    // converter predates the key).
    std::vector<int> text_convnext_dilations;
    // Classifier-free-guidance scales for the vector estimator.  v3 bakes a
    // batch-2 (conditional + unconditional) field whose velocity is
    // `cfg_cond_scale*v_cond - cfg_uncond_scale*v_uncond` (e.g. 4*cond-3*uncond).
    // v1/v2 (and pre-key bundles) default to (1, 0) = single conditional pass.
    float cfg_cond_scale = 1.0f;
    float cfg_uncond_scale = 0.0f;
    bool cfg_enabled() const { return cfg_uncond_scale != 0.0f; }
    std::string language_wrap_mode = "open_close";
    std::string default_voice = "F1";

    // Dilation for text-encoder ConvNeXt block `block`, defaulting to 1 when the
    // bundle does not pin a per-block schedule (v1/v2, or pre-key conversions).
    int text_convnext_dilation(size_t block) const {
        return block < text_convnext_dilations.size() ? text_convnext_dilations[block] : 1;
    }
};

struct supertonic_voice_style {
    std::string name;
    ggml_tensor * ttl = nullptr; // (256, 50, 1) in ggml axis order for JSON (1, 50, 256)
    ggml_tensor * dp  = nullptr; // (16, 8, 1) in ggml axis order for JSON (1, 8, 16)
};

// round 7 — voice ttl/dp host cache.
//
// `Engine::Impl::synthesize()` historically downloaded the per-
// voice style tensors (`ttl`, `dp`) on EVERY call:
//
//     std::vector<float> style_ttl = read_tensor_f32(vit->second.ttl);
//     std::vector<float> style_dp  = read_tensor_f32(vit->second.dp);
//
// On Vulkan / OpenCL backends each `read_tensor_f32` is a
// synchronous GPU→host download.  The voice tensors are part of
// the load-time GGUF state and never mutate after load, so
// caching them per-engine keyed by voice name eliminates two sync
// points per `synthesize()` call after the first per-voice.
//
// This helper is intentionally extracted from `Engine::Impl` so
// the lookup-or-load semantics are testable on CPU without
// instantiating a full Engine.  See
// `test-supertonic-voice-host-cache` for the contract.
//
// Reference-stability contract: the returned `entry` reference is
// stable across subsequent `get_or_load` calls for OTHER voices
// (`std::unordered_map`'s reference-stability guarantee — element
// references survive `insert` even when the table rehashes; only
// iterators are invalidated).  Callers may hold the reference
// across the next `get_or_load` on the same instance, BUT must
// NOT call `clear()` or `erase()` on the cache while holding the
// reference.  The Engine::Impl call site captures `e.ttl.data()`
// / `e.dp.data()` and forwards them to the synthesis pipeline,
// which expects them to stay valid for the duration of the
// call — `clear()` is currently only reachable on Engine
// destruction (post-synthesis).
//
// THREAD-SAFETY (PR #18 review): voice_host_cache is NOT
// internally synchronised.  Concurrent invocations of any
// non-const method (`get_or_load`, `clear`) from multiple
// threads on the SAME instance is UB (standard `unordered_map`
// rules: writes need exclusive access).  The Engine's
// documented threading model is single-threaded synthesis per
// Engine instance; concurrent synthesis requires one Engine per
// thread (each Engine carries its own voice_host_cache), which
// is also what the iOS load/unload race fix (36a2c56) enforces
// for the s3gen preload path.  If a future refactor lifts that
// constraint (e.g. a thread-pool dispatch over a single
// Engine), the call site MUST add an external mutex around
// `voice_host_cache::get_or_load` + the downstream `.data()`
// capture, OR switch this cache to a `std::shared_mutex`-
// guarded internal lock.  Marked deliberately as caller's
// responsibility today because the single-threaded model also
// keeps the cache hot-path zero-cost (no atomic / lock-acquire
// per call) — the cache exists to eliminate per-call GPU
// downloads, and giving back any of that saving to internal
// locking would be premature.
struct voice_host_cache {
    struct entry {
        std::vector<float> ttl;
        std::vector<float> dp;
    };

    // Returns a stable reference to the cached entry for
    // `voice_name`.  On cache miss, calls `read_tensor_f32` on
    // `ttl_tensor` and `dp_tensor`, stores the result, and
    // returns the new entry.  On cache hit, returns the existing
    // entry without touching the GGML tensors at all (the host
    // vectors are reused as-is — `ttl_tensor` / `dp_tensor` may
    // legally be null on a cache hit).
    //
    // Throws std::runtime_error if the entry is missing AND
    // either tensor pointer is null (loud-failure for an Impl
    // bug; never expected to fire on the production path because
    // Impl validates `voices.find()` before calling).
    const entry & get_or_load(const std::string & voice_name,
                              ggml_tensor * ttl_tensor,
                              ggml_tensor * dp_tensor);

    // Drops every cached entry.  Currently only reachable on
    // Engine destruction; included for forward-compat with hot-
    // swap scenarios where the underlying backend is replaced
    // while the engine handle is reused.
    void clear();

    // Diagnostic — number of entries currently cached.  Used by
    // the test to assert lookup-vs-load semantics (size doesn't
    // grow on a cache hit).
    size_t size() const;

private:
    std::unordered_map<std::string, entry> by_name_;
};

// round 10 — pointer-compare upload-skip tracker.
//
// Background: per-step uploads of `text_emb` to the front-block
// cache and to the 3 group-graph caches happen 5 times per synth
// (once per denoise step), but `text_emb` is a host
// `std::vector<float>` allocated ONCE in
// `Engine::Impl::synthesize()` (and once per bench run) — so the
// SAME pointer flows through 4 caches × 5 steps = 20 uploads /
// synth, of which 16 are redundant re-uploads of identical data.
//
// The F4 pattern (already in `vector_res_style_qkv_cache` for
// `style_v_in` / `kctx_in`) skips redundant uploads via pointer
// comparison: if the host vector pointer is the same as the last
// successful upload's pointer, skip.  This struct generalises
// that pattern.
//
// CROSS-SYNTH HAZARD: `text_emb` lives on the
// `Engine::Impl::synthesize()` stack (or the bench loop's stack)
// — destructed at end of call.  Modern heap allocators
// (jemalloc / tcmalloc / glibc) very often return the SAME
// address for an immediately-following same-size allocation
// (size-class reuse, locality optimisation), so synth N+1 may
// have `text_emb.data() == synth_N.text_emb.data()` despite
// holding completely different data.  A naive pointer-compare
// upload-skip would silently send stale text-encoder embeddings
// to the next synth.
//
// MITIGATION: caller MUST invoke `reset()` at every synth
// boundary (i.e., when `current_step == 0`).  The first step of
// every synth always uploads (cold-miss), populating the
// tracker; steps 1..N-1 hit the pointer-compare and skip.
// Across synths, the reset invalidates the cached pointer so
// the next synth's upload always fires regardless of pointer
// match.
//
// Reset is also required after a cache rebuild (the underlying
// GPU buffer is reallocated and any cached upload-skip state is
// stale).  In tree, cache rebuilds happen via `cache = {}`
// which zero-initialises the tracker fields and effectively
// resets it without an explicit `reset()` call.
struct upload_skip_tracker {
    const void * last_uploaded = nullptr;

    // True iff `current` differs from the last recorded pointer
    // (i.e., we MUST upload).  False iff we can skip.  After
    // the consumer's upload call returns, they MUST call
    // `mark_uploaded(current)` to update the cached pointer
    // (else the next call re-uploads).
    bool needs_upload(const void * current) const {
        return current != last_uploaded;
    }

    // Records a successful upload.  Call AFTER the upload
    // completes (so a failed upload doesn't pin the pointer —
    // the next call would correctly re-attempt).
    void mark_uploaded(const void * current) {
        last_uploaded = current;
    }

    // Drops the cached pointer.  Caller invokes at synth
    // boundary (current_step == 0) AND on cache rebuild (cache
    // = {} also achieves this via zero-init of last_uploaded).
    void reset() {
        last_uploaded = nullptr;
    }
};

// round 7 — Vulkan env-var passthrough.
//
// Applies a map of `GGML_VK_*` env-var overrides via
// `set_env_if_unset` so the `init_supertonic_backend()` path
// picks them up at backend construction time.  `set_env_if_unset`
// semantics: an operator-set env var (already present in the
// environment when this is called) WINS over the EngineOptions
// override.  Lets a debugging operator force-disable a setting
// from the shell without recompiling, while still letting an
// EngineOptions configuration set the same knob in production.
//
// Throws std::runtime_error on a key that doesn't start with
// `GGML_VK_` (loud-failure for operator-config typos like
// `GMML_VK_PREFER_HOST_MEMORY`).  ALL-OR-NOTHING: validation
// happens BEFORE any env var is touched, so a partial-success
// can't leave the env in a half-applied state.
//
// Pass an empty map for a no-op (the default
// `EngineOptions::vulkan_env_overrides` value).
//
// Must be called BEFORE `init_supertonic_backend()` runs; called
// from `Engine::Impl` ctor and from `supertonic-bench` main right
// before `load_supertonic_gguf()`.
void apply_vulkan_env_overrides(const std::map<std::string, std::string> & overrides);

struct supertonic_vocoder_convnext_weights {
    ggml_tensor * dw_w = nullptr;
    ggml_tensor * dw_b = nullptr;
    ggml_tensor * norm_g = nullptr;
    ggml_tensor * norm_b = nullptr;
    ggml_tensor * pw1_w = nullptr;
    ggml_tensor * pw1_b = nullptr;
    ggml_tensor * pw2_w = nullptr;
    ggml_tensor * pw2_b = nullptr;
    ggml_tensor * gamma = nullptr;
};

struct supertonic_vocoder_weights {
    ggml_tensor * normalizer_scale = nullptr;
    ggml_tensor * latent_mean = nullptr;
    ggml_tensor * latent_std = nullptr;
    ggml_tensor * embed_w = nullptr;
    ggml_tensor * embed_b = nullptr;
    std::array<supertonic_vocoder_convnext_weights, 10> convnext{};
    ggml_tensor * final_norm_g = nullptr;
    ggml_tensor * final_norm_b = nullptr;
    ggml_tensor * final_norm_running_mean = nullptr;
    ggml_tensor * final_norm_running_var = nullptr;
    ggml_tensor * head1_w = nullptr;
    ggml_tensor * head1_b = nullptr;
    ggml_tensor * head_prelu = nullptr;
    ggml_tensor * head2_w = nullptr;

    // Audit finding F2 — pre-baked vocoder BN scale + shift.
    //
    //   bn_scale_pre[c] = final_norm_g[c] / sqrt(final_norm_var[c] + 1e-5)
    //   bn_shift_pre[c] = final_norm_b[c] - final_norm_mean[c] * bn_scale_pre[c]
    //
    // Both are constants for the model lifetime; pre-computing once
    // at `load_supertonic_gguf()` time and uploading into a small
    // dedicated backend buffer avoids the per-synth pattern of:
    //
    //   - 4 × `ggml_backend_tensor_get` (final_norm_g/b/mean/var, 512 floats each)
    //   - host-side 512-element scale/shift compute
    //   - 2 × `ggml_backend_tensor_set` (bn_scale_in/bn_shift_in graph inputs)
    //
    // The vocoder graph cache references these tensors directly
    // (no `ggml_set_input` markers needed — they're weights, not
    // graph inputs).  See AUDIT_SUPERTONIC_OPENCL.md F2 + PLAN
    // Phase 2F.
    ggml_tensor * bn_scale_pre = nullptr;
    ggml_tensor * bn_shift_pre = nullptr;
};

struct supertonic_trace_tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct supertonic_model {
    supertonic_hparams hparams;
    supertonic_vocoder_weights vocoder;

    uint64_t generation_id = 0;
    int n_threads = 0;
    ggml_backend_t backend = nullptr;
    // Scheduler bundle [backend, CPU-last] (sched_dispatch.h) so ops the GPU
    // backend can't run (notably GGML_OP_CUSTOM CPU kernels in the vector
    // estimator / vocoder) auto-route to CPU instead of being silently
    // skipped on a single backend; degenerate [backend]-only sched when the
    // primary is itself CPU (cpu_backend stays null).  Created lazily by
    // supertonic_sched_alloc on the first sched-needing dispatch, not at
    // load.  mutable: the dispatch helpers take const supertonic_model &
    // (same precedent as chatterbox).  supertonic_model is never
    // moved/copied, so the non-movable sched_fallback is a plain member.
    mutable ::tts_cpp::detail::sched_fallback sched_fb;
    ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t buffer_w = nullptr;

    // True when the resolved compute backend is the GGML CPU backend; the
    // BLAS-backed `ggml_custom_4d` fast paths in the vocoder / vector
    // estimator depend on the backend's CPU-side scheduler invoking the
    // op callbacks and the tensor data pointers being host-addressable.
    // On any non-CPU backend (CUDA / Metal / Vulkan / OpenCL) the runtime
    // must take the pure-GGML fallback path instead — that's what the
    // supertonic_op_dispatch_scope below toggles inside the graph-build
    // helpers.  Set once in load_supertonic_gguf() right after
    // init_supertonic_backend() resolves the device and is stable for
    // the lifetime of the model.  See `OpenCL bring-up` section in
    // PROGRESS_SUPERTONIC.md for the rationale.
    bool backend_is_cpu = true;
    // True when GPU was requested but a present GPU device was unusable (e.g. an
    // Android GPU outside the allowlist) and we fell back to CPU; distinct from a GPU-less host.
    bool gpu_unsupported = false;
    // / Vulkan bring-up: True when the resolved backend is
    // ggml-vulkan (`ggml_backend_is_vk`).  Mirrors `backend_is_cpu` in
    // intent — informational + dispatch-key.  Set once in
    // load_supertonic_gguf() right after the backend is resolved.
    // Stable for the model lifetime.  Used by supertonic_bench /
    // engine.cpp for the human-readable backend description (so the
    // bench log shows "Vulkan (device 0: NVIDIA RTX 5090)" instead
    // of just "Vulkan") and by the dispatch helpers below to pick
    // between the OpenCL-conservative `leaky_relu_portable_ggml`
    // decomposition and the native `ggml_leaky_relu` op.  See the
    // PROGRESS_SUPERTONIC.md "Vulkan bring-up" section for the
    // rationale + supported-op matrix.
    bool backend_is_vk = false;
    // backend supports `GGML_OP_LEAKY_RELU` natively.
    // Resolved at load time via `ggml_backend_supports_op` against
    // a synthetic LEAKY_RELU node.  Three reasons we don't piggy-
    // back on `backend_is_cpu`:
    //   1. CPU obviously supports it (builtin); we want the same flag
    //      to ride the CPU path through the helper without a special
    //      case.
    //   2. Vulkan / Metal / CUDA support it natively (verified against
    //      ggml-vulkan.cpp:`pipeline_leaky_relu_f32`,
    //      ggml-metal:`kernel_leaky_relu_f32`,
    //      ggml-cuda:`leaky_relu`).
    //   3. Plain upstream ggml-opencl does NOT support it; chatterbox
    //      ships a patch that adds the kernel (see chatterbox
    //      PROGRESS.md "What was missing"), but that patch may or may
    //      not be applied at the consumer's vendored ggml.
    // The dynamic `ggml_backend_supports_op` query handles all four
    // cases without a hard-coded backend table.  When the query
    // returns `false`, `leaky_relu_portable_ggml` decomposes into
    // RELU + SCALE + ADD (universally supported, slightly more
    // dispatches).  When it returns `true`, the helper emits the
    // single fused builtin — fewer dispatches, lower scheduler
    // overhead on the GPU command-buffer side.  Default `true`
    // matches the historical CPU-only path.
    bool use_native_leaky_relu = true;
    // True when the resolved backend implements the Supertonic fused custom
    // ops (GGML_OP_CONV_1D_DW_DIRECT / NORM_CHANNEL / PAD_REPLICATE_1D /
    // BIAS_GELU / SCALE_RESIDUAL).  Those are implemented in ggml-cpu and
    // ggml-metal only — NOT ggml-vulkan / ggml-opencl.  Resolved at load time
    // via `ggml_backend_supports_op` against a synthetic depthwise_1d node
    // (the 5 ops ship as one overlay set, so one probe is representative).
    // The graph-build helpers (depthwise_same_ggml / layer_norm_ggml /
    // edge_clamp_pad_1d / bias_gelu_ggml / pw2_residual_ggml in both the text
    // encoder and vector estimator, plus vector_convnext_ggml_ct) gate the
    // fused fast path on this; when false they emit the pure-GGML decomposition
    // (im2col+mul_mat / ggml_norm / concat+repeat / add+gelu / matmul+scale+add)
    // which every backend executes.  Without this gate the fused ops are
    // silently skipped on Vulkan/OpenCL single-backend graphs → garbage output.
    // Default false = safe (pure-GGML) until the load-time probe runs.
    bool backend_supports_fused_supertonic_ops = false;
    // ARM Mali/Valhall Vulkan miscomputes a GEMM mul_mat whose output dim < ~48; set via
    // device-identity (not supports_op: driver claims support). st_mul_mat pads to 64; harmless elsewhere.
    bool mulmat_needs_pad = false;
    // Vulkan drivers other than NVIDIA reorder a weight-first GEMM's
    // reduction, which moves the channel-major step's waveform off the F32
    // reference.  When true the step multiplies activation-first and
    // transposes the result back into [C, T].
    bool ct_matmul_activation_first = false;
    // When true, the per-step vector-estimator attention graphs materialise
    // K/V into contiguous F16 before calling ggml_flash_attn_ext so OpenCL
    // (and other backends carrying the mixed-precision kernel) dispatch
    // the `flash_attn_f32_f16` path instead of the F32-only one — large
    // win on Adreno (see chatterbox PROGRESS.md OpenCL log).  Defaults to
    // false on CPU (the cblas attention path is already efficient there);
    // engine.cpp auto-enables it when the resolved backend is non-CPU,
    // matching chatterbox's --cfm-f16-kv-attn behaviour.  On Vulkan the
    // F16 K/V path goes through `kernel_flash_attn_*` shaders that
    // accept any HSK / HSV that's a multiple of 8 (see
    // ggml-vulkan.cpp `GGML_OP_FLASH_ATTN_EXT` supports_op gate);
    // Supertonic's head_dim=64 satisfies that constraint by
    // construction.
    bool use_f16_attn = false;

    // Phase 2A — load-time F16 materialization for the hot
    // matmul / pointwise-conv weights identified by
    // `should_materialise_f16_weight`.  Halves the GPU read
    // bandwidth into those ops on non-CPU backends.  Captured on
    // the model state at load time so the graph builders can fall
    // back through `repeat_like(model.vocoder.bn_scale_pre, …)`-
    // style casts when a tensor's storage type changed.  Auto-
    // enables on GPU backends, off on CPU (mirrors `use_f16_attn`).
    // Override via `EngineOptions::f16_weights` / `--f16-weights`.
    bool use_f16_weights = false;

    // The compute precision the model was loaded with — set by
    // `load_supertonic_gguf`.  Lets graph builders dispatch precision-
    // specific code paths (e.g. asymmetric q8_0 load on Metal).
    // Orthogonal to `use_f16_weights` above (that's a per-op runtime
    // selector for the OpenCL hot-weight materialisation; this is the
    // global storage-type selector).
    int precision_id = 0; // supertonic_precision::F32

    // round 6 — count of tensors that the curated allow-
    // list would have promoted to F16 but the user-supplied
    // `f16_weights_deny_list` excluded.  Surfaced in bench output
    // so operators can confirm their deny-list took effect.  Zero
    // for the default empty deny-list path (zero behaviour change).
    int f16_weights_excluded_count = 0;

    // round 4 — resolved K/V flash-attention dispatch
    // dtype.  Default `f32` (no surprise dispatch on a default-
    // constructed model).  `load_supertonic_gguf` resolves the
    // policy from `EngineOptions::kv_attn_type` + the round-2/3
    // backend probes via `resolve_kv_attn_type` and sets this.
    // The `supertonic_op_dispatch_scope` mirrors it onto the
    // thread-local accessor read by the vector-estimator
    // dispatch site.
    //
    // Forward-compat note: when `kv_attn_type != f32`, the
    // legacy `use_f16_attn` boolean above is ALSO updated to
    // `(kv_attn_type == f16)` so any code path still keying on
    // the boolean (text-encoder / duration / vocoder) sees the
    // historically-correct value.  The vector estimator (the
    // only consumer that gains from the multi-dtype dispatch)
    // reads `kv_attn_type` directly.
    kv_attn_dtype kv_attn_type = kv_attn_dtype::f32;

    std::map<std::string, ggml_tensor *> tensors;
    std::unordered_map<std::string, ggml_tensor *> source_tensors;
    std::unordered_map<std::string, supertonic_voice_style> voices;

    // Names of the tensors in `tensors` whose GGUF storage sits below
    // `kSupertonicCoremlVocoderMinWeightBits`.  The loader dequantizes almost
    // everything to F32 on the way in, so the runtime type no longer says what
    // tier a weight came off disk at; the Core ML sidecar gate needs that.
    std::unordered_set<std::string> low_bit_source_tensors;

    // Pre-transposed copies of matmul weights, materialized at load time
    // to eliminate the per-call `cont(transpose(w))` dispatch that
    // `dense_matmul_time_ggml` issues on every graph compute.  Keyed by
    // the ORIGINAL weight tensor pointer (i.e. the value in
    // `source_tensors[<MatMul_*>]`); the mapped value is the transposed
    // f32 copy with `ne = [IC, OC]` and lives in `ctx_w_extra` /
    // `buffer_w_extra`.  Lookup via `try_pretransposed_weight(model, w)`.
    ggml_context * ctx_w_extra = nullptr;
    ggml_backend_buffer_t buffer_w_extra = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> pretransposed_weights;

    std::vector<int32_t> unicode_indexer;
    std::vector<std::string> languages;
    std::string tts_json;

    // ----- OpenCL optimization caches (audit F1 / F9) -----
    //
    // F1: cached copy of the vector-estimator RoPE θ tensor (the
    // `vector_estimator:tts.ttl.vector_field.main_blocks.3.attn.theta`
    // entry).  All four group attention sites in the production GGML
    // path read from the same source tensor; caching once at load
    // saves 4 × N_STEPS GPU→host downloads per synth on a non-CPU
    // backend.  Empty if the GGUF doesn't carry the theta tensor.
    // Populated unconditionally at load time so call sites can use
    // it without a fallback.
    std::vector<float> vector_rope_theta;

    // F9: per-(current_step, total_steps) cache of
    // `time_embedding(model, …)` outputs.  The vector denoising
    // schedule fires at most `total_steps` distinct (current, total)
    // pairs per synth; cache hit rate is ≥(steps − 1) / steps once
    // warm.  `mutable` because the cache populates lazily on
    // const-method paths; thread-unsafe by design (matches the rest
    // of supertonic_model: one engine per thread).  Key is
    // `(current << 32) | total`.
    mutable std::unordered_map<uint64_t, std::array<float, 64>> time_emb_cache;

    // ----- Audit follow-up #2 caches (F13 / F16) -----
    //
    // F13: text-encoder LN weight host-side cache.  The text-encoder
    // GGML production path runs four relpos + LN + FFN + LN
    // iterations followed by a final speech-prompted LN; the LN
    // step on each iteration calls the scalar `layer_norm_channel`
    // which used to download γ + β from the backend on every call
    // (~18 GPU→host downloads / synth on a non-CPU backend).
    // Populated at `load_supertonic_gguf` time from
    // `text_encoder:...attn_encoder.norm_layers_{1,2}.{0..3}.norm.{weight,bias}`
    // plus the final `speech_prompted_text_encoder.norm.norm.*`.
    // Keyed by the source-tensor name so the call-site rewrite
    // becomes `auto & v = model.text_encoder_ln_weights[name]`.
    // Empty entries fall back to `read_f32(model, name)` so a GGUF
    // missing one of the rostered names degrades gracefully.
    std::unordered_map<std::string, std::vector<float>> text_encoder_ln_weights;

    // F16: speech-prompted attention `tanh_k` host-side cache.
    // Indexed by attention layer (0 or 1).  Source tensors:
    //   speech_tanh_k_cache[0] ←
    //     "text_encoder:/speech_prompted_text_encoder/attention1/tanh/Tanh_output_0"
    //   speech_tanh_k_cache[1] ←
    //     "text_encoder:/speech_prompted_text_encoder/attention2/tanh/Tanh_output_0"
    // Each ≈ 50 × 256 = 51.2 KiB; saves 2 sync points + ~100 KiB
    // of redundant traffic per synth.
    std::array<std::vector<float>, 2> speech_tanh_k_cache;

    // ----- Audit follow-up #3 cache (F17) -----
    //
    // F17: generic lazy host-side cache for any source weight that
    // a scalar-CPU continuation needs.  The duration stage's
    // post-graph scalar attention (relpos K/V embeddings, conv_o,
    // 4 LN pairs, 2 FFN's conv_{1,2} pairs, proj_out weight) — and
    // any future stage that uses `cached_read_f32` — populates
    // this on first touch.  Keyed by the source-tensor name; value
    // is the F32 byte payload sized to `ggml_nelements(src)`.
    //
    // Memory cost: bounded by the union of stages' scalar-
    // continuation weight footprints.  Empirically ~3-5 MB on a
    // Supertonic-2 GGUF, vs. the savings of ~30 GPU→host syncs per
    // duration synth (+ ~15 from the text-encoder LN cache (F13)
    // and the speech tanh_k cache (F16) already shipped).
    //
    // `mutable` because the cache populates lazily on const-method
    // paths; thread-unsafe by design (one engine per thread).
    mutable std::unordered_map<std::string, std::vector<float>> scalar_weight_cache;

    // Core ML vocoder sidecar (supertonic_coreml_vocoder.h), opaque so the
    // struct compiles on every platform; only TTS_CPP_USE_COREML builds ever
    // hold a non-null context.  `vocoder_on_coreml` is the load-status
    // report: on a metadata-only load it means "a sidecar exists next to the
    // GGUF", on a real load it means the sidecar initialised.
};

// `f16_weights`:
//   -1 → auto (on when the resolved backend is non-CPU, off on CPU).
//    0 → force off (every hot weight stays at its GGUF storage type).
//    1 → force on  (every hot weight matching
//        `should_materialise_f16_weight` is allocated as F16,
//        regardless of backend).
// See Phase 2A in `aiDocs/PLAN_SUPERTONIC_OPENCL.md` for the
// roster + auto-policy rationale.
//
// `precision` (separate concern): selects model weight storage at load time.
// Mirrors the public `tts_cpp::supertonic::Precision` values.
enum class supertonic_precision {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Auto = 3,
};

// `vulkan_device`:
//   ≥ 0 → adapter index passed to `ggml_backend_vk_init(idx)`.
//        Range-checked against `ggml_backend_vk_get_device_count()`;
//        an out-of-range index is a hard error (no silent CPU
//        fallback — that would mask CLI typos / wrong-machine
//        config).  Default 0 (the historical hard-coded value).
//   < 0 → reserved for future "auto-pick best device" behaviour;
//        treated as 0 today.
// Has no effect when the build wasn't compiled with `GGML_VULKAN`
// or when `n_gpu_layers <= 0`.
// round 6 — `f16_weights_deny_list`:
//   Extra deny-list (substring patterns) for the F16-weights
//   materialization predicate.  Layered ON TOP of the curated
//   allow-list in `should_materialise_f16_weight()`.  Empty
//   default → zero behaviour change for every existing call site.
//   See `EngineOptions::f16_weights_deny_list` for the full
//   contract + use cases.
bool load_supertonic_gguf(const std::string & path,
                          supertonic_model & model,
                          int n_gpu_layers = 0,
                          bool verbose = false,
                          int f16_weights = -1,
                          supertonic_precision precision = supertonic_precision::Auto,
                          int vulkan_device = 0,
                          const std::vector<std::string> & f16_weights_deny_list = {},
                          const std::string & backend = {});
void free_supertonic_model(supertonic_model & model);
void supertonic_set_n_threads(supertonic_model & model, int n_threads);

// Weight-staging decisions taken during load, exposed so the loader's
// packed-source handling can be regression-tested without a GGUF.
ggml_type target_supertonic_storage_type(const std::string & name,
                                         enum ggml_type src_type,
                                         supertonic_precision precision,
                                         bool backend_is_cpu,
                                         bool backend_is_vk);
bool needs_supertonic_tensor_conversion(enum ggml_type src_type,
                                        enum ggml_type dst_type);
bool should_expand_supertonic_tensor(enum ggml_type type);
bool should_stage_f32_expansion(enum ggml_type src_type, enum ggml_type dst_type);
bool is_supertonic_matmul_weight_name(const std::string & name);
void supertonic_graph_compute(const supertonic_model & model, ggml_cgraph * graph);

// ---- memory-fit preflight (include/tts-cpp/supertonic/fit.h) ---------------
// Sizes of everything one load_supertonic_gguf allocates, filled by
// load_supertonic_gguf_metadata_only.
struct supertonic_fit_load_measure {
    uint64_t weights_bytes        = 0;  // buffer_w (converted dst types + pre-baked F2/F6)
    uint64_t extra_bytes          = 0;  // buffer_w_extra (GPU pre-transposed matmul weights)
    // Persistent host caches a real load keeps (unicode indexer, RoPE theta,
    // layer-norm / tanh_k pre-downloads) plus the scalar-weight cache's
    // documented ~5 MiB steady state.
    uint64_t host_bytes           = 0;
    // Transient host peak of the load itself: gguf_init_from_file's full
    // tensor-data copy plus the largest single-tensor conversion scratch,
    // alive alongside buffer_w during upload. Often the process peak.
    uint64_t host_transient_bytes = 0;
};

// Metadata-only twin of load_supertonic_gguf: same backend policy, capability
// probes, per-tensor destination-type decisions, pre-baked tensor
// declarations, alias/pretranspose registration, and the same two buffers --
// sized via ggml_backend_alloc_ctx_tensors_from_buft_size instead of
// allocated, with no tensor data read from disk or converted.  All tensors
// come back marked externally allocated so the stage graph builders below can
// price their graphs over them.  Free with free_supertonic_model as usual.
bool load_supertonic_gguf_metadata_only(const std::string & path,
                                        supertonic_model & model,
                                        int n_gpu_layers,
                                        int f16_weights,
                                        supertonic_precision precision,
                                        int vulkan_device,
                                        const std::vector<std::string> & f16_weights_deny_list,
                                        supertonic_fit_load_measure & out,
                                        const std::string & backend = {});

// Size-only pricing of the per-stage thread_local graph-cache arenas at the
// given shapes -- the SAME one-graph builders the runtime dispatches off the
// CPU backend (text encoder / duration / CFM loop), reserved through ggml's
// size-only APIs; nothing is allocated and nothing runs.  Every one of these
// caches stays resident once its stage has run, so a projection SUMS them.
// GPU (non-CPU-kernel) dispatch paths only: the CPU multi-cache paths and the
// env-disabled one-graph fallbacks are not modelled -- each measure refuses
// them with a "not modelled" error (the fitter maps that to
// compute-path-not-supported; see fit.h).
bool supertonic_fit_measure_text_encoder(const supertonic_model & m, int L,
                                         uint64_t & bytes, std::string * error);
bool supertonic_fit_measure_duration(const supertonic_model & m, int L,
                                     uint64_t & bytes, std::string * error);
bool supertonic_fit_measure_vector(const supertonic_model & m, int L, int text_len,
                                   int total_steps, uint64_t & bytes, std::string * error);
// The vocoder dual-paths through the [backend, CPU-last] scheduler when the
// backend cannot run some op; its CPU portion lands in host_bytes.
bool supertonic_fit_measure_vocoder(const supertonic_model & m, int latent_len,
                                    uint64_t & device_bytes, uint64_t & host_bytes,
                                    std::string * error);

// Real-allocation parity probes (test support): the same builders at the same
// shapes, but reserved + allocated for real; the reported bytes anchor the
// size-only measures above byte for byte.  Only for tests on REAL models --
// these allocate the full arena set.  A probe reports 0 for a graph the
// direct path cannot allocate (scheduler-dispatched); the test skips those.
bool supertonic_fit_parity_probe_text_encoder(const supertonic_model & m, int L,
                                              uint64_t & bytes, std::string * error);
bool supertonic_fit_parity_probe_duration(const supertonic_model & m, int L,
                                          uint64_t & bytes, std::string * error);
bool supertonic_fit_parity_probe_vector(const supertonic_model & m, int L, int text_len,
                                        int total_steps, uint64_t & bytes,
                                        std::string * error);
bool supertonic_fit_parity_probe_vocoder(const supertonic_model & m, int latent_len,
                                         uint64_t & bytes, std::string * error);

// Per-TU thread-local cache release helpers — called from
// `free_supertonic_model` BEFORE `ggml_backend_free`, so the
// gallocators inside each per-stage thread_local graph cache
// hit their normal `ggml_gallocr_free` path against a live
// backend instead of the dead-backend skip in
// `supertonic_safe_gallocr_free` (the skip is correct — it
// avoids a crash in the backend dylib finaliser — but each
// skipped free leaks the gallocr's internal hash tables /
// per-leaf records / per-buffer-type allocators, on the order
// of several KB per cache).
//
// Multi-thread caveat: each helper only releases caches on
// the CALLING thread.  Other threads that have populated their
// own thread_local caches (multi-threaded synth hosts that
// share an Engine across threads) fall back to the lazy
// release-on-next-cache-miss path with the skip-and-leak
// semantics.  This matches the documented Engine threading
// contract (one Engine per thread; concurrent `synthesize()`
// on the same Engine is not safe) so the SDK pattern is
// fully covered.  See `register_supertonic_alive` for the
// per-engine generation_id machinery the dead-backend skip
// hangs off of.
void release_vector_estimator_thread_local_caches();
void release_text_encoder_thread_local_caches();
void release_vocoder_thread_local_caches();
void release_duration_thread_local_caches();

// True when the per-stage CPU fast paths exist AND the model runs on them.
// Those paths (conv1d_f32, dense_matmul_time, the tail update) are compiled
// only behind TTS_CPP_USE_ACCELERATE / TTS_CPP_USE_CBLAS, so on a build without
// a pointwise BLAS they do not exist and preferring them would select plain
// im2col + mul_mat over the fused and [C, T] graph paths every other backend
// takes.
// Defined once in supertonic_gguf.cpp: TTS_CPP_USE_ACCELERATE and
// TTS_CPP_USE_CBLAS are PRIVATE to the library's own targets, so an inline body
// here would differ between translation units and violate the ODR.
bool cpu_pointwise_accel_compiled();

inline bool model_prefers_cpu_kernels(const supertonic_model & model) {
    if (!cpu_pointwise_accel_compiled()) return false;
    // `ggml_backend_is_cpu` lives in the CPU backend shared library, which is
    // unlinkable under GGML_BACKEND_DL. Route through the registry-based shim.
    return model.backend == nullptr || ::tts_cpp::detail::backend_is_cpu(model.backend);
}

// The per-island CPU path runs many small graphs and stops scaling almost
// immediately, so it keeps the conservative cap it was given.
inline constexpr int kLegacyCpuThreadCap = 4;

// Pure-logic resolver for the default thread count. A positive `requested`
// always wins. Otherwise only the CPU backend on the fused one-graph path is
// allowed past the legacy cap: a GPU backend runs a handful of host-side ops
// and did not ask for more threads.
//
// The fused path leaves an eighth of the logical CPUs unsubscribed. Measured on
// two 16-core / 32-thread Zen boxes across two prompt lengths: full
// subscription costs 13 to 70 percent against this, and the regression survives
// an OpenMP barrier, so it is oversubscription rather than ggml's spin barrier.
inline int resolve_supertonic_thread_count(int requested, int hw, bool fused_cpu_path) {
    if (requested > 0) return requested;
    hw = std::max(1, hw);
    if (!fused_cpu_path) return std::min(hw, kLegacyCpuThreadCap);
    return std::max(1, hw - hw / 8);
}

// scheduler-based alloc + compute (Option A), used by stages
// migrated off the per-graph ggml_gallocr.  Pairing contract at each call
// site:
//   supertonic_sched_alloc(model, gf);            // reset + allocate via sched
//   ggml_backend_tensor_set(input_leaf, ...);     // inputs now have memory
//   supertonic_sched_compute(model, gf);          // run (routes customs -> CPU)
// GRAPH LIFETIME CONTRACT: a graph fed to supertonic_sched_alloc is
// SINGLE-USE — sched alloc rewires node->src[] into sched-owned copy
// tensors that the NEXT sched pass frees, and tensor buffer/data bindings
// survive sched_reset, so re-feeding the same graph computes garbage
// deterministically (or crashes on a multi-backend sched).  Every dual-path
// run_* site therefore REBUILDS its graph before each sched pass (the sched
// route leaves cache.allocr null, so the build early-return never reuses),
// and *_gpu cross-graph tensor handles must only ever come from a
// DIRECT-run producer (sched-owned slabs are reset/re-planned by the
// consumer's own sched pass).  See ggml-backend.h ("single-use in terms of
// allocation" / sched_reset docs) and
// docs/supertonic-sched-graph-reuse-investigation.md.
void supertonic_sched_alloc(const supertonic_model & model, ggml_cgraph * graph);
void supertonic_sched_compute(const supertonic_model & model, ggml_cgraph * graph);

// Graph size the [backend, CPU-last] scheduler bundle is created with
// (sched_fallback_ensure in supertonic_sched_alloc).  ONE definition shared
// with the memory-fit vocoder pricer (fit_price_graph in
// supertonic_fit_measure_vocoder): the sched hash size shifts the scheduler's
// own allocation, so the priced scheduler must be the runtime's.
constexpr size_t kSupertonicSchedGraphSize = 8192;

// Dispatch gate shared by every dual-path stage: supports_op walk over the
// graph + the TTS_CPP_FORCE_SCHED escape hatch (safe: every dual-path site
// rebuilds its graph before a sched pass — see the contract note above —
// so the forced path is bit-identical to direct;
// test-supertonic-sched-equivalence enforces that on CPU and Metal).
bool supertonic_use_sched(const supertonic_model & model, const ggml_cgraph * graph);

ggml_tensor * require_tensor(const supertonic_model & model, const std::string & name);
ggml_tensor * require_source_tensor(const supertonic_model & model, const std::string & source_name);
ggml_tensor * try_source_tensor(const supertonic_model & model, const std::string & source_name);

// Look up a pre-transposed copy of a matmul weight.  Returns nullptr if no
// pre-transposed copy was materialized for `w` at load time (e.g. CPU backend
// — pre-transposition is a Metal-perf-only optimization).  When non-null, the
// returned tensor has `ne = [IC, OC]` (the swapped layout of `w`), is f32 and
// contiguous in `model.buffer_w_extra`.  Callers should reshape it as the
// conv1d kernel `[K=1, IC, OC]` directly and skip the cont(transpose(w)).
ggml_tensor * try_pretransposed_weight(const supertonic_model & model, const ggml_tensor * w);

// `supported_languages`, when non-null and non-empty, is the authoritative set
// of accepted language codes (the model's `supertonic.languages` GGUF array).
// When null/empty the function falls back to the legacy built-in 5-language
// allowlist so direct callers/tests without a model keep working.
std::string supertonic_preprocess_text(const std::string & text,
                                       const std::string & language,
                                       const std::string & language_wrap_mode,
                                       bool is_continuation = false,
                                       const std::vector<std::string> * supported_languages = nullptr);
bool supertonic_text_to_ids(const supertonic_model & model,
                            const std::string & text,
                            const std::string & language,
                            std::vector<int32_t> & ids,
                            std::string * normalized_text = nullptr,
                            std::string * error = nullptr,
                            bool is_continuation = false);

bool supertonic_vocoder_forward_cpu(const supertonic_model & model,
                                    const float * latent,
                                    int latent_len,
                                    std::vector<float> & wav_out,
                                    std::string * error = nullptr);

// `backend_used` (optional) reports which path produced the waveform: the
// sidecar's compute-unit label (e.g. "coreml-all") or "ggml".
bool supertonic_vocoder_forward_ggml(const supertonic_model & model,
                                     const float * latent,
                                     int latent_len,
                                     std::vector<float> & wav_out,
                                     std::string * error = nullptr,
                                     std::string * backend_used = nullptr);

// Latent frames of causal left context a Core ML vocoder window must carry so
// every kept output frame matches the full-utterance ggml graph: the vocoder
// stack's receptive field (embed + dilated ConvNeXt depthwise chain + head
// convs), converted from post-unpack frames to latent frames (rounded up).

// Lowest weight storage width, in bits, that the Core ML vocoder sidecar may
// stand in for.  The sidecar always carries reference-precision weights, so
// below this floor it substitutes a different vocoder instead of accelerating
// the one the GGUF ships: measured against the ggml vocoder it is cosine
// 0.9994 on q8_0 but 0.9069 on q4_0.
constexpr int kSupertonicCoremlVocoderMinWeightBits = 8;

int supertonic_tensor_weight_bits(const ggml_tensor * t);

// The first vocoder weight named in `low_bit_source_tensors`, or nullptr when
// every one of them came off disk at or above the floor.
const ggml_tensor * supertonic_first_low_bit_vocoder_weight(
    const supertonic_vocoder_weights & v,
    const std::unordered_set<std::string> & low_bit_source_tensors);

bool supertonic_vocoder_trace_scalar(const supertonic_model & model,
                                     const float * latent,
                                     int latent_len,
                                     std::vector<supertonic_trace_tensor> & trace_out,
                                     std::string * error = nullptr);

bool supertonic_vocoder_trace_ggml(const supertonic_model & model,
                                   const float * latent,
                                   int latent_len,
                                   std::vector<supertonic_trace_tensor> & trace_out,
                                   std::string * error = nullptr);

bool supertonic_duration_forward_cpu(const supertonic_model & model,
                                     const int64_t * text_ids,
                                     int text_len,
                                     const float * style_dp,
                                     float & duration_out,
                                     std::string * error = nullptr);

bool supertonic_duration_forward_ggml(const supertonic_model & model,
                                      const int64_t * text_ids,
                                      int text_len,
                                      const float * style_dp,
                                      float & duration_out,
                                      std::string * error = nullptr);

bool supertonic_duration_trace_ggml(const supertonic_model & model,
                                    const int64_t * text_ids,
                                    int text_len,
                                    std::vector<supertonic_trace_tensor> & scalar_trace,
                                    std::vector<supertonic_trace_tensor> & ggml_trace,
                                    std::string * error = nullptr,
                                    bool include_scalar_trace = true,
                                    bool include_ggml_trace = true,
                                    std::vector<float> * sentence_proj_out = nullptr);

// Hybrid path: one convnext graph, then the attention encoder and projection on the host.
bool supertonic_duration_forward_hybrid_ggml(const supertonic_model & model,
                                             const int64_t * text_ids,
                                             int text_len,
                                             const float * style_dp,
                                             float & duration_out,
                                             std::string * error = nullptr,
                                             std::vector<float> * sentence_proj_out = nullptr);

// Whole sentence encoder in one graph compute (the default off the CPU backend).
bool supertonic_duration_forward_one_graph_ggml(const supertonic_model & model,
                                                const int64_t * text_ids,
                                                int text_len,
                                                const float * style_dp,
                                                float & duration_out,
                                                std::string * error = nullptr,
                                                std::vector<float> * sentence_proj_out = nullptr);

bool supertonic_text_encoder_forward_cpu(const supertonic_model & model,
                                         const int64_t * text_ids,
                                         int text_len,
                                         const float * style_ttl,
                                         std::vector<float> & text_emb_out,
                                         std::string * error = nullptr);

bool supertonic_text_encoder_forward_ggml(const supertonic_model & model,
                                          const int64_t * text_ids,
                                          int text_len,
                                          const float * style_ttl,
                                          std::vector<float> & text_emb_out,
                                          std::string * error = nullptr,
                                          std::string * backend_used = nullptr);

// Per-island path: one graph per stage with host residual adds and layer norms.
bool supertonic_text_encoder_forward_islands_ggml(const supertonic_model & model,
                                                  const int64_t * text_ids,
                                                  int text_len,
                                                  const float * style_ttl,
                                                  std::vector<float> & text_emb_out,
                                                  std::string * error = nullptr);

// Whole encoder in one graph compute (the default off the CPU backend).
bool supertonic_text_encoder_forward_one_graph_ggml(const supertonic_model & model,
                                                    const int64_t * text_ids,
                                                    int text_len,
                                                    const float * style_ttl,
                                                    std::vector<float> & text_emb_out,
                                                    std::string * error = nullptr);

inline std::vector<int32_t> text_ids_as_i32(const ggml_tensor * emb_table, const int64_t * text_ids, int L) {
    const int64_t vocab_size = emb_table->ne[1];
    std::vector<int32_t> ids((size_t) L);
    for (int t = 0; t < L; ++t) {
        if (text_ids[t] < 0 || text_ids[t] >= vocab_size) throw std::runtime_error("text id out of range");
        ids[(size_t) t] = (int32_t) text_ids[t];
    }
    return ids;
}

// [L, L] band holding `scale` inside the relative-position window and zero elsewhere.
std::vector<float> make_rel_band(int L, float scale);

// Relative-position self-attention of x [L, C] with H heads under weight prefix `p`;
// rel_band carries the softmax scale so the relative-key term matches the scalar reference.
ggml_tensor * relpos_attention_graph_ggml(ggml_context * ctx,
                                          const supertonic_model & m,
                                          const std::string & p,
                                          ggml_tensor * x,
                                          ggml_tensor * rel_band,
                                          int L,
                                          int C,
                                          int H);

// Weight names of one speech-prompted attention layer, resolved once per cache build.
struct speech_prompted_sources {
    std::string q_w, q_b, v_w, v_b, out_w, out_b, tanh_k;
};

// round 12 #6 — text-encoder speech-prompted-attention
// GPU bridge.
//
// Master's Metal-port branch (PR #15) shipped a fully-built
// `speech_prompted_merged_cache` graph in
// `supertonic_text_encoder.cpp` — one ggml graph that does QKV
// projection + head-split + flash-attn + out-proj end-to-end on
// the GPU.  The graph builder
// (`build_speech_prompted_merged_cache`) was present + reviewed
// at the implementation level but the run path was never wired
// in.  So the production text-encoder path stayed on the pre-
// Phase-A4 two-cache pattern with host-side Q/V download →
// pack → re-upload between the QKV cache and the flash-attn
// cache (5 sync points × 2 layers per synth).
//
// Round 12 adds `run_speech_prompted_merged_cache` and switches
// the dispatch in `speech_prompted_attention_ggml` to use it on
// non-CPU backends.  CPU stays on the legacy two-cache path
// because that path leans on the host BLAS fast path for the
// QKV matmuls and downstream scalar code keeps the host-side
// head-split as a free-ish memcpy.  Saves 10 sync points /
// synth on Vulkan / OpenCL / Metal.
//
// Struct + helpers exposed via the header so a CPU-only unit
// test can SFINAE-pin the field contract + free-default
// destructor without dragging the whole text-encoder TU into
// the test binary.
struct speech_prompted_merged_cache {
    const supertonic_model * model = nullptr;
    uint64_t generation_id = 0;
    int idx = -1;
    int L = 0;
    int Lctx = 0;
    std::string out_w_source;
    std::string out_b_source;
    std::vector<uint8_t> buf;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * x_in = nullptr;       // ne=[L, C], channel-major-flat memory
    ggml_tensor * style_in = nullptr;   // ne=[Lctx, C], same memory layout
    ggml_tensor * out = nullptr;        // ne=[L, C] result, channel-major-flat
};

void free_speech_prompted_merged_cache(speech_prompted_merged_cache & cache);

void build_speech_prompted_merged_cache(speech_prompted_merged_cache & cache,
                                        const supertonic_model & m,
                                        int idx,
                                        int L,
                                        int Lctx,
                                        const std::string & q_w_source,
                                        const std::string & v_w_source,
                                        const std::string & out_w_source,
                                        const std::string & out_b_source,
                                        const std::string & tanh_k_source,
                                        const std::string & q_b_source,
                                        const std::string & v_b_source);

// Round 12: run the merged graph once with the given host-side
// `x_lc` / `style_ttl` inputs.  Caller MUST have ensured the
// cache is built (`build_speech_prompted_merged_cache`) AND keyed
// against the current `(model, idx, L, Lctx)`.  This is the
// drop-in replacement for the legacy two-cache path inside
// `speech_prompted_attention_ggml` — same input / output
// conventions (`x_lc`, `out_lc` are time-major-flat `[t*C + c]`).
//
// `style_ttl` is also time-major-flat (`style_ttl[t*C + c]`),
// matching the layout `speech_prompted_attention_ggml`'s caller
// in `supertonic_text_encoder_forward_ggml` passes.
void run_speech_prompted_merged_cache(speech_prompted_merged_cache & cache,
                                       const supertonic_model & m,
                                       const std::vector<float> & x_lc,
                                       int L,
                                       const float * style_ttl,
                                       std::vector<float> & out_lc);

bool supertonic_text_encoder_trace_ggml(const supertonic_model & model,
                                        const int64_t * text_ids,
                                        int text_len,
                                        std::vector<supertonic_trace_tensor> & scalar_trace,
                                        std::vector<supertonic_trace_tensor> & ggml_trace,
                                        std::string * error = nullptr);

bool supertonic_vector_step_cpu(const supertonic_model & model,
                                const float * noisy_latent,
                                int latent_len,
                                const float * text_emb,
                                int text_len,
                                const float * style_ttl,
                                const float * latent_mask,
                                int current_step,
                                int total_steps,
                                std::vector<float> & next_latent_out,
                                std::string * error = nullptr);

bool supertonic_vector_step_ggml(const supertonic_model & model,
                                 const float * noisy_latent,
                                 int latent_len,
                                 const float * text_emb,
                                 int text_len,
                                 const float * style_ttl,
                                 const float * latent_mask,
                                 int current_step,
                                 int total_steps,
                                 std::vector<float> & next_latent_out,
                                 std::string * error = nullptr,
                                 std::string * backend_used = nullptr);

// Audit finding F9 — `time_embedding(model, current, total)` is a
// pure function over (current_step, total_steps) whose output (64
// floats) is reused once per group inside the vector estimator.
// `cached_time_embedding` populates `model.time_emb_cache` on first
// touch and returns a stored reference on every subsequent call
// with the same key.  Steady-state per-synth recomputation cost
// drops from `total_steps` invocations to zero after the first
// synth.  See PLAN_SUPERTONIC_OPENCL.md Phase 2F.
std::array<float, 64> cached_time_embedding(const supertonic_model & model,
                                            int current_step,
                                            int total_steps);

// Phase 2A — hot-weight predicate for F16 materialization.
//
// Returns `true` when `source_name` (the
// `<stage>:<onnx-or-pytorch-path>` source key in
// `model.source_tensors`) names one of the bandwidth-bound matmul /
// pointwise-conv weights identified by the audit, and the load-time
// hook should allocate it as `GGML_TYPE_F16` instead of `F32` when
// `model.use_f16_weights` is on.  Pure function over the string; no
// model state needed.  Documented in test_supertonic_f16_weights.cpp
// with explicit positive + negative + edge-case rosters.
//
// Conservative roster:
//   - vector_estimator attention W_query/W_key/W_value/W_out matmul
//     weights (only those whose source name matches `onnx::MatMul_NNNN`
//     where NNNN ∈ {3101..3110, 3116..3119, 3146..3155, 3161..3164,
//                   3191..3200, 3206..3209, 3236..3245, 3251..3254}).
//   - vector_estimator pwconv1/pwconv2 inside every convnext block,
//     including `last_convnext`.
//   - vocoder convnext pwconv1/pwconv2 + `head.layer1.net.weight`.
//   - text-encoder linear weights `text_encoder:onnx::MatMul_*` and
//     the per-layer FFN conv1/conv2 weights (`conv_1.weight`,
//     `conv_2.weight`).
//
// Cold-weights list (predicate must return `false`):
//   biases, per-channel γ/β, embedding tables, depthwise conv
//   kernels, RoPE θ, BN scale/shift, normalizer scalars,
//   pre-transposed `__T` companions, and anything else not on the
//   audit's hot list.  See test_supertonic_f16_weights.cpp.
bool should_materialise_f16_weight(const std::string & source_name);

// round 6 — 2-arg overload that layers a user-
// overridable substring deny-list on top of the curated allow-
// list above.  Returns `false` when ANY non-empty substring in
// `extra_deny_substrings` is found inside `source_name`; otherwise
// forwards to the 1-arg version.
//
// Contract:
//   - Empty deny-list (default for every existing call site)
//     behaves identically to the 1-arg version — zero behaviour
//     change for the default path.
//   - The deny-list is a DENY list, not an allow list: it can
//     only flip `true → false`, never `false → true`.  A pattern
//     that matches a cold weight is a no-op (cold + deny = cold).
//   - Empty strings inside the deny-list are SKIPPED, not treated
//     as universal matches (defensive against config typos that
//     would otherwise silently disable F16 weights entirely).
//   - Substring matching, not regex (matches the curated
//     predicate's audit-friendly style; no regex compile cost,
//     no invalid-pattern error surface).
//
// Use cases:
//   - Researcher A/B testing a specific tensor pattern without
//     recompiling.
//   - Operator force-keeping a tensor as F32 if they observe
//     drift on their hardware.
//   - Safety net for new tensor patterns added in future GGUFs
//     that the curated allow-list inadvertently scoops in.
//
// Plumbed through `EngineOptions::f16_weights_deny_list` →
// `load_supertonic_gguf(..., f16_weights_deny_list)` → the
// per-tensor allocation loop in `load_supertonic_gguf`.
bool should_materialise_f16_weight(const std::string & source_name,
                                   const std::vector<std::string> & extra_deny_substrings);

// Phase 2D — machine-readable per-island timing emitter.
//
// Three-function API:
//   - `supertonic_profile_csv_enabled()` — true when either the
//     env var `SUPERTONIC_PROFILE_CSV=PATH.csv` is set OR a
//     subsequent `_set_path(PATH)` has installed a path.
//   - `supertonic_profile_csv_record(stage, island, step, wall_ms)`
//     — appends one row to the CSV.  No-op when disabled.
//   - `supertonic_profile_csv_flush()` — flushes buffered writes
//     to disk.  Called from each per-stage profile hook after the
//     synth completes, plus at process exit via atexit.
//   - `supertonic_profile_csv_set_path(PATH | nullptr)` — test-only
//     hook to override the env var without touching `setenv`.
//     Passing `nullptr` closes the active file + disables the
//     emitter; passing a new path reopens (header is written
//     only when the file is empty, so re-open appends).
//
// Thread-safety: single-threaded by design.  Recording from
// multiple threads at once is undefined; callers serialise via the
// usual single-engine-per-thread convention.  See
// `test_supertonic_profile_csv.cpp` for the schema contract.
bool supertonic_profile_csv_enabled();
void supertonic_profile_csv_record(const char * stage, const char * island,
                                   int step, double wall_ms);
void supertonic_profile_csv_flush();
void supertonic_profile_csv_set_path(const char * path);

// Phase A1+A2 (Metal): run ALL `total_steps` CFM denoising steps inside
// ONE ggml_cgraph, dispatched with a single ggml_backend_graph_compute
// call.  On non-CPU backends this replaces the engine's per-step loop
// entirely (latent stays in GPU memory step-to-step, no host round-trip).
// On CPU it falls back to a per-step loop over `supertonic_vector_step_ggml`
// so the cblas fastpaths still apply.  Override the GPU path with
// SUPERTONIC_DISABLE_LOOP_GRAPH=1 to A/B against the per-step path.
bool supertonic_vector_loop_ggml(const supertonic_model & model,
                                  const float * initial_noisy_latent,
                                  int latent_len,
                                  const float * text_emb,
                                  int text_len,
                                  const float * style_ttl,
                                  const float * latent_mask,
                                  int total_steps,
                                  std::vector<float> & final_latent_out,
                                  std::string * error = nullptr,
                                  std::string * backend_used = nullptr);

bool supertonic_vector_trace_proj_ggml(const supertonic_model & model,
                                       const float * noisy_latent,
                                       const float * text_emb,
                                       int text_len,
                                       const float * style_ttl,
                                       const float * latent_mask,
                                       int latent_len,
                                       int current_step,
                                       int total_steps,
                                       std::vector<supertonic_trace_tensor> & scalar_trace,
                                       std::vector<supertonic_trace_tensor> & ggml_trace,
                                       std::string * error = nullptr,
                                       bool include_scalar_trace = true,
                                       bool include_ggml_trace = true,
                                       std::vector<float> * next_latent_tc_out = nullptr,
                                       // CFG (Supertonic 3): when both provided, the
                                       // production ggml path uses these channel-major
                                       // [50,256] style layouts instead of deriving the
                                       // conditional ones from `style_ttl` /
                                       // `/Expand_output_0`.  Lets the caller run an
                                       // unconditional pass with the learned null tokens.
                                       const std::vector<float> * style_v_raw_override = nullptr,
                                       const std::vector<float> * kctx_raw_override = nullptr);

// Process-wide alive registry: each loaded supertonic_model registers
// its generation_id with this set on success and unregisters at the
// start of free_supertonic_model.  The thread_local graph caches in
// supertonic_vocoder.cpp / supertonic_text_encoder.cpp /
// supertonic_vector_estimator.cpp / supertonic_duration.cpp own
// ggml_gallocr_t handles allocated against a specific model's
// ggml_backend_t; on a cache miss the existing teardown code calls
// ggml_gallocr_free(cache.allocr).  When the model that backed the
// cache has already been destroyed, that free path asserts inside
// the GPU-backend dylib finaliser.  The is_supertonic_alive() check
// at every free_*_cache() site lets the teardown SKIP the gallocr_free
// call for a generation that's no longer alive.
//
// IMPORTANT: the skip path leaks the gallocr's full internal state —
// not just the ~80-byte struct previously documented, but its
// node→buffer hash tables, per-leaf records, and per-buffer-type
// allocators (~83 KB per skipped gallocr at our graph sizes).
// Across the ~30 per-stage caches a single Supertonic synth
// populates, that's tens of MB leaked per Engine cycle.
//
// The primary fix for the SDK pattern (one Engine per thread,
// loaded + run + destroyed on the same thread) is the
// `release_*_thread_local_caches` machinery declared at the top of
// this header: free_supertonic_model invokes those BEFORE the
// backend is freed, so every cache on the destruction thread gets
// its normal ggml_gallocr_free path against a live backend.  The
// skip-and-leak fallback below remains for the harder multi-thread
// pattern (Engine on thread A populates caches, then thread B
// destroys it without first releasing thread A's caches — not safe
// per the Engine contract, but the skip keeps us from crashing).
//
// Thread-safe: backed by a single std::mutex.  Lookup is on the
// hot per-call path inside free_*_cache(), but the lock is held only
// for an unordered_set::find() so contention is minimal.
void register_supertonic_alive(uint64_t generation_id);
void unregister_supertonic_alive(uint64_t generation_id);
bool is_supertonic_alive(uint64_t generation_id);

// Helper consumed by every per-stage free_*_cache().  Skips the
// ggml_gallocr_free call when the allocr's backend has already been
// torn down (model.generation_id no longer in the alive registry).
inline void supertonic_safe_gallocr_free(ggml_gallocr_t & allocr, uint64_t generation_id) {
    if (allocr && is_supertonic_alive(generation_id)) {
        ggml_gallocr_free(allocr);
    }
    allocr = nullptr;
}

// ---------------------------------------------------------------------
// Portable LeakyReLU(x, α) = (1-α)·relu(x) + α·x.
//
// `ggml_leaky_relu` (GGML_OP_LEAKY_RELU) is a CPU builtin and is also
// present in the fabric ggml via the chatterbox
// `ggml-opencl-chatterbox-ops.patch`, but baseline upstream
// `ggml-opencl` and several other GPU backends still reject the op at
// graph-execute time.  Routing through this helper keeps every
// Supertonic graph executable on every backend:
//
//   - On CPU we keep the single fused builtin (cheaper, single op
//     callback per row instead of three).
//   - On GPU we decompose into `RELU + SCALE + ADD`, all universally
//     supported (see `ggml_opencl_supports_op()`).
//
// Defined inline in the header so every TU that includes this header
// gets the same lowering, and so the dispatch test can call it
// directly without depending on which TU happens to instantiate it.
// The thread-local `supertonic_use_cpu_custom_ops()` flag flips
// behaviour; the inline body is a thin wrapper, so neither branch
// retains hidden state.
//
// Bit-exact equivalence between the two lowerings is checked in
// `test/test_supertonic_portable_ops.cpp` on a CPU backend.
inline ggml_tensor * leaky_relu_portable_ggml(ggml_context * ctx, ggml_tensor * x, float alpha);

// ---------------------------------------------------------------------
// Op-dispatch policy for the GGML graph builders.
//
// The Supertonic vocoder + vector estimator carry several
// `ggml_custom_4d` fast paths whose op callbacks invoke CBLAS / direct
// pointer loads against the tensor `data` field.  Those paths are
// only valid on the GGML CPU backend (the only backend that exposes
// host-addressable tensor data inside an op callback and schedules
// custom ops at all — every other backend rejects GGML_OP_CUSTOM
// outright).  When the resolved compute backend is non-CPU
// (CUDA / Metal / Vulkan / OpenCL) those sites must take the
// pure-GGML fallback path so the graph stays GPU-executable.
//
// Threading the decision through every graph-build helper would
// touch dozens of file-static functions across three TUs.  Instead,
// each public forward entry point (e.g. supertonic_vocoder_forward_ggml,
// supertonic_vector_step_ggml) instantiates a
// `supertonic_op_dispatch_scope` on entry, which sets a thread_local
// flag mirroring `model.backend_is_cpu`.  Graph-build helpers query
// it via `supertonic_use_cpu_custom_ops()` at the cblas-vs-fallback
// branch.  RAII teardown guarantees the flag is cleared even on
// exception paths, so a CPU-only second engine in the same thread
// still sees the default `true` after a GPU engine's forward returns.
bool supertonic_use_cpu_custom_ops();
bool supertonic_use_f16_attn();
// Thread-local mirror of `supertonic_model::backend_supports_fused_supertonic_ops`,
// set by `supertonic_op_dispatch_scope` for the duration of each public
// `*_forward_ggml` / `*_trace_ggml` entry (same RAII pattern as
// `supertonic_use_cpu_custom_ops` / `supertonic_use_native_leaky_relu`).
// Graph-build helpers consult it to choose the fused custom op vs the
// pure-GGML decomposition.  Defaults to `false` (pure-GGML) when no scope
// is active, so a helper called outside a scope never emits a backend-
// unsupported fused op.
// Thread-local mirror of "this backend's fused channel layer-norm reproduces
// the stock NORM + MUL + ADD chain".  False on Vulkan, whose kernel shifts a
// knife-edge tail alignment in the q8 short case; the graph builders then
// emit the stock decomposition.  Defaults to false outside any scope.
bool supertonic_use_fused_layer_norm();
bool supertonic_use_fused_supertonic_ops();

// Thread-local mirror of `supertonic_model::mulmat_needs_pad`, set by the dispatch scope.
// Defaults to false outside any scope, so st_mul_mat emits a plain ggml_mul_mat.
bool supertonic_mulmat_needs_pad();
// Drop-in for ggml_mul_mat: when mulmat_needs_pad, zero-pad a GEMM output dim < 64 up to 64,
// then slice back the [M,N] block (exact). No-op on healthy backends, mat-vec, or non-F32 operands.
inline ggml_tensor * st_mul_mat(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    if (!supertonic_mulmat_needs_pad()) return ggml_mul_mat(ctx, a, b);
    const int64_t M = a->ne[1];
    const int64_t N = b->ne[1];
    // GEMM-path predicate (the only path that miscomputes).  Anything that would
    // dispatch as mat-vec is correct on the driver and must not be perturbed.
    // The N<=8 carve-out mirrors ggml-vulkan's mat-vec dispatch (mul_mat_vec_max_cols,
    // currently 8: mul_mat_vec when dst->ne[1]==1 || (dst->ne[1]<=8 && src1 batch==1)).
    // Revisit if that upstream threshold changes.
    const bool is_gemm = (N != 1) && !(N <= 8 && b->ne[2] * b->ne[3] == 1);
    if (!is_gemm) return ggml_mul_mat(ctx, a, b);
    const bool pad_a = (M < 64 && a->type == GGML_TYPE_F32);
    const bool pad_b = (N < 64 && b->type == GGML_TYPE_F32);
    if (!pad_a && !pad_b) return ggml_mul_mat(ctx, a, b);  // nothing paddable (e.g. non-F32 src)
    ggml_tensor * ap = a;
    ggml_tensor * bp = b;
    if (pad_a) {
        // Materialise strided/permuted views first so ggml_pad sees a simple
        // contiguous layout. Only on the pad path, so healthy backends pay nothing.
        if (!ggml_is_contiguous(ap)) ap = ggml_cont(ctx, ap);
        ap = ggml_pad(ctx, ap, 0, (int) (64 - M), 0, 0);
    }
    if (pad_b) {
        if (!ggml_is_contiguous(bp)) bp = ggml_cont(ctx, bp);
        bp = ggml_pad(ctx, bp, 0, (int) (64 - N), 0, 0);
    }
    ggml_tensor * r = ggml_mul_mat(ctx, ap, bp);             // [Mpad, Npad, ne2, ne3], contiguous F32
    ggml_tensor * v = ggml_view_4d(ctx, r, M, N, r->ne[2], r->ne[3],
                                   r->nb[1], r->nb[2], r->nb[3], 0);  // real top-left sub-block
    return ggml_cont(ctx, v);  // repack tight: downstream consumers require contiguity
}

// round 4 — thread-local accessor for the currently-
// active K/V dispatch dtype, mirroring `supertonic_use_f16_attn`'s
// pattern.  Returns `kv_attn_dtype::f32` when no
// `supertonic_op_dispatch_scope` is active (matches the model's
// default-constructed value, so a graph builder called outside a
// scope never accidentally takes the F16 / BF16 / Q8_0 path).
//
// The dispatch-scope ctor populates this from
// `model.kv_attn_type`; the dtor restores the previous value
// (RAII teardown, exception-safe).
kv_attn_dtype supertonic_kv_attn_type();

// round 4 — pure-logic resolver for the multi-dtype
// K/V dispatch policy.  Maps the EngineOptions int + the
// resolved-backend probes into the concrete `kv_attn_dtype` to
// dispatch.
//
// Behaviour matrix:
//
//   | requested | legacy_use_f16_attn | resolved                       |
//   |-----------|---------------------|--------------------------------|
//   | -1 (auto) | true                | f16 if supports_f16 else f32   |
//   | -1 (auto) | false               | f32                            |
//   |  0 (f32 force) | any            | f32                            |
//   |  1 (f16 force) | any            | f16 if supports_f16 else f32   |
//   |  2 (bf16 force)| any            | bf16 if supports_bf16 else f32 |
//   |  3 (q8_0 force)| any            | q8_0 if supports_q8_0 else f32 |
//   | < -1 or > 3    | any            | throws std::runtime_error      |
//
// Fall-through to `f32` (instead of throw) on probe-rejected
// explicit requests is intentional: probes are advisory, and an
// operator setting `--kv-attn-type bf16` once in their production
// config should work on both NVIDIA Ampere+ (BF16 effective) and
// Intel ARC (no coopmat2 → silent F32 fallback) without crashing.
// Loud-failure stays for actual config errors (out-of-range int).
//
// PR #18 reviewer (Omar) follow-up — the "silent" part of that
// fallback was hiding an operator surprise.  Optional
// `out_was_downgraded` pointer is set to `true` IFF the operator
// explicitly requested f16 / bf16 / q8_0 AND the corresponding
// backend probe returned false AND the resolver therefore
// returned `f32` instead.  The CLI-facing call sites (Engine
// ctor + supertonic-bench) consult this flag and emit a
// `fprintf(stderr, "warning: ...")` so the operator knows their
// `--kv-attn-type bf16` config silently degraded.  Auto (`-1`)
// + missing probe is NOT a downgrade (the operator didn't ask
// for a specific dtype, so the auto-policy is doing its job) —
// the flag stays false on that path.
//
// Pass `nullptr` (the default) to ignore the downgrade signal
// — the pure-logic unit tests use this so test runs don't spam
// stderr with warnings.
//
// Pure logic, no Vulkan symbols touched here — same split
// pattern as `resolve_vulkan_device_index` from round 3.
kv_attn_dtype resolve_kv_attn_type(int requested,
                                   bool legacy_use_f16_attn,
                                   bool backend_supports_f16,
                                   bool backend_supports_bf16,
                                   bool backend_supports_q8_0,
                                   bool * out_was_downgraded = nullptr);
// true when the resolved backend supports
// `GGML_OP_LEAKY_RELU` natively.  Mirrored from
// `supertonic_model::use_native_leaky_relu` by
// `supertonic_op_dispatch_scope` for the duration of each public
// `*_forward_ggml` / `*_trace_ggml` entry.  Consulted by
// `leaky_relu_portable_ggml` to skip the RELU+SCALE+ADD
// decomposition when the backend has the fused op available.
bool supertonic_use_native_leaky_relu();

// load-time backend-capability probes used by the
// engine + bench auto-policy for `use_f16_attn`.  Returns `true`
// when the resolved backend would accept a Supertonic-shaped
// `ggml_flash_attn_ext(Q=F32, K/V=F16)` graph node — the auto-
// enable policy gates on this so a backend that doesn't ship the
// mixed-precision kernel doesn't crash at first synth call.
// Manual override via `EngineOptions::f16_attn=1` still forces
// dispatch (useful for benchmarking with a debug-shim backend).
//
// follow-up — both probes are now memoised
// process-wide by `ggml_backend_t` handle, so the engine + bench
// + load_supertonic_gguf trio doesn't re-run the same probe two
// or three times per backend.  Defined out of line in
// supertonic_gguf.cpp.
bool supertonic_backend_supports_f16_kv_flash_attn(ggml_backend_t backend);

// follow-up — load-time backend-capability probe used by
// the engine + bench + `load_supertonic_gguf` auto-policy for
// `use_f16_weights`.  Symmetric to the F16-K/V flash-attn probe:
// returns `true` when the resolved backend would accept the hot
// `mul_mat(F16 weight, F32 activation) → F32` graph node Supertonic
// dispatches every step (vector-estimator W_query, vocoder head
// linear, text-encoder linears, etc.).  The auto-enable policy
// gates on this so a partial-port backend that ships F16 storage
// but rejects F16 mul_mat for the hot shape keeps the F32 path
// — slower but guaranteed not to crash at first synth call.
// Manual override via `EngineOptions::f16_weights=1` still forces
// materialisation.
bool supertonic_backend_supports_f16_mul_mat(ggml_backend_t backend);

// Companion probe for the other operand order: the conv-via-im2col
// lowerings put the weight in mul_mat's second operand, and a backend can
// accept an F16 weight as src0 while rejecting it as src1 (ggml-cuda and
// ggml-cpu both do). The auto policy requires both probes, so a backend
// that cannot run either orientation keeps F32 weights.
bool supertonic_backend_supports_f16_src1_mul_mat(ggml_backend_t backend);

// Pure-logic resolver for the F16-weight auto policy (EngineOptions::
// f16_weights < 0). Materialisation requires every hand to be safe: not the
// CPU (its custom-op fast paths read raw F32), not OpenCL (its supports_op
// reports the src1 orientation as fine and then asserts at compute, so no
// probe can clear it), not a padded-mulmat device (the st_mul_mat output pad
// only covers F32 operands), and a backend that accepts an F16 weight in
// both mul_mat orientations.
inline bool supertonic_f16_weights_auto_policy(bool backend_is_cpu,
                                               bool backend_is_opencl,
                                               bool mulmat_needs_pad,
                                               bool f16_mul_mat,
                                               bool f16_src1_mul_mat) {
    return !backend_is_cpu && !backend_is_opencl && !mulmat_needs_pad &&
           f16_mul_mat && f16_src1_mul_mat;
}

// follow-up — load-time backend-capability probe for
// the Q8_0 K/V `FLASH_ATTN_EXT` variant.  Forward-compat: returns
// `true` when the backend would accept a Supertonic-shaped
// `ggml_flash_attn_ext(Q=F32, K/V=Q8_0)` graph node.  Vulkan's
// `supports_op` advertises Q8_0 K/V in both scalar and coopmat2
// paths (`ggml-vulkan.cpp:GGML_OP_FLASH_ATTN_EXT`), which would
// halve the per-step K/V upload bandwidth on memory-bandwidth-
// bound mobile GPUs in exchange for a small (~0.5 %) drift on the
// attention output.  This PR adds the probe + caches the result;
// the live dispatch site is not yet wired through Q8_0 because the
// drift hasn't been measured against the F16 K/V parity harness on
// a real Vulkan adapter.  See PROGRESS_SUPERTONIC.md "Deferred
// work" for the follow-up.
bool supertonic_backend_supports_q8_0_kv_flash_attn(ggml_backend_t backend);

// round 3 — load-time backend-capability probe for the
// BF16 K/V `FLASH_ATTN_EXT` variant.  Forward-compat: returns
// `true` when the backend would accept a Supertonic-shaped
// `ggml_flash_attn_ext(Q=F32, K/V=BF16)` graph node.  Vulkan
// advertises BF16 K/V in the coopmat2 path only
// (`ggml-vulkan.cpp:GGML_OP_FLASH_ATTN_EXT`); BF16 has the same
// 2-byte per-element footprint as F16 (so identical upload
// bandwidth) but the wider 8-bit exponent range avoids the
// occasional small-score underflow that drives F16's tolerance
// widening on the parity harness.  Live dispatch site isn't yet
// wired (a follow-up gates `--kv-attn-type bf16` on this probe);
// caching it here primes the cache for that work.
bool supertonic_backend_supports_bf16_kv_flash_attn(ggml_backend_t backend);

// round 3 — backend capability probe for Vulkan's
// `ggml_backend_vk_host_buffer_type()`.  Returns `true` iff the
// backend is Vulkan AND the host-pinned buffer type is non-null.
// Forward-compat — primes the capability cache for a follow-up
// per-engine input-scratchpad refactor that skips ggml-vulkan's
// internal staging-buffer hop on per-step uploads (text-emb,
// time-step encoding, style embedding) by allocating those
// tensors in the host-pinned buffer type instead of the default
// device-local buffer.
bool supertonic_backend_supports_pinned_host_buffer(ggml_backend_t backend);

// round 12 #5 — pinned-host-buffer input allocator.
//
// Round 3 shipped the capability probe; round 12 lands the actual
// per-engine input-scratchpad refactor.  Callers create a small
// `ggml_context` (with `no_alloc=true`) containing ONLY the hot
// per-step input tensors (front-block `x_in` / `mask_in` /
// `t_emb_in`, group-cache `x_in` / `temb_in`, etc.) and pass it
// here.  On Vulkan (where `ggml_backend_vk_host_buffer_type()`
// returns non-null) the helper allocates a buffer from the
// host-pinned buft and binds every tensor in `input_ctx` to it
// — `ggml_backend_tensor_set` then writes from the host's heap
// directly into BAR-mapped GPU memory without an intermediate
// staging-buffer copy.
//
// Return contract:
//   - `nullptr` if `model.backend == nullptr`, `input_ctx == nullptr`,
//     or the backend doesn't expose `ggml_backend_vk_host_buffer_type()`.
//     Caller falls back to letting `ggml_gallocr_alloc_graph`
//     handle the input tensors via the default buffer type —
//     correct, just one staging-buffer hop per upload.
//   - Otherwise the returned `ggml_backend_buffer_t` is OWNED by
//     the caller.  Free at cache destruction with
//     `ggml_backend_buffer_free(buf)`.
//
// On Vulkan adapters that expose a host-coherent BAR-mapped pool
// (every modern discrete + every UMA iGPU), this skips one
// memcpy per `ggml_backend_tensor_set` on the bound tensors.
// Per synth at the 4 attention-feeding caches × 3 small per-step
// inputs × 5 denoise steps ≈ 60 staging-hops saved.  Each hop
// is ~5–15 us on the dev rig; aggregate ~0.3–1 ms / synth.
//
// CPU-only test (`test_supertonic_pinned_host_buffer.cpp`) pins
// the symbol + the conservative `nullptr` return contract on
// CPU backend + null-input safety in error paths.  End-to-end
// behaviour validated by Vulkan synth + bench on real hardware.
ggml_backend_buffer_t try_alloc_inputs_in_pinned_host_buffer(
    const supertonic_model & model,
    ggml_context * input_ctx);

// round 13 #1 — input-scratchpad allocator that
// consolidates the round-12 boilerplate.
//
// Round 12 #5 inlined the "try pinned-host first, fall back to
// default backend buffer, throw if both fail" idiom at 4 cache
// sites.  Round 13 extends the pattern to 5+ additional cache
// sites (vector_loop_one_graph, vocoder, style residual + QKV,
// merged speech-prompted, ...) — a 5x boilerplate copy is
// error-prone (the failure-cleanup ordering is subtle:
// `ggml_free(input_ctx)` BEFORE nulling the input-tensor
// pointers leaves dangling pointers in the cache struct that a
// subsequent free path will dereference).
//
// Contract:
//   - Tries `try_alloc_inputs_in_pinned_host_buffer(model, ctx)`
//     first.  Returns its buffer on success.
//   - On failure (CPU / non-Vulkan / probe miss), falls back to
//     `ggml_backend_alloc_ctx_tensors(ctx, model.backend)`.
//     Returns that buffer on success.
//   - On BOTH failing (system resource exhaustion, dead backend,
//     etc.), throws `std::runtime_error` with a message that
//     includes `cache_name` so operators can attribute the
//     failure to a specific cache.
//   - Defensive throws on `model.backend == nullptr`,
//     `input_ctx == nullptr`, `cache_name == nullptr` — these
//     are caller-bug guards in error-handler paths.
//
// Caller owns the returned buffer.  Standard teardown order
// remains: gallocr → main ctx → input_buf → input_ctx (reversed
// would dangle pointers in the cache struct).
//
// CPU-only test (`test_supertonic_input_scratchpad.cpp`) pins
// the symbol + CPU-fallback contract + null-argument throws.
// End-to-end Vulkan validation lives in the cache-build paths
// that consume the helper (round 13 #1 wiring at
// `vector_loop_one_graph_cache`, `vocoder_graph_cache`, etc.).
ggml_backend_buffer_t alloc_input_scratchpad_or_throw(
    const supertonic_model & model,
    ggml_context * input_ctx,
    const char * cache_name);

// round 3 — multi-device Vulkan auto-pick policy.
//
// `init_supertonic_backend` calls `ggml_backend_vk_get_device_count()`
// + `ggml_backend_vk_get_device_memory()` per device to build the
// `free_vram_per_device` list, then dispatches into this pure-
// logic helper to pick the device index.  Splitting the policy
// from the Vulkan-only plumbing means the policy is testable on
// CPU with synthetic inputs (see test_supertonic_vulkan_device_select.cpp).
//
// Behaviour matrix:
//
//   | requested | dev_count | result                                  |
//   |-----------|-----------|-----------------------------------------|
//   | -1        | 0         | throws (no device to pick)              |
//   | N>=0      | 0         | throws (no device to pick)              |
//   | -1        | 1         | 0  (only choice)                        |
//   | -1        | N>1       | argmax(free_vram); ties → lower index   |
//   | N>=0      | dev_count | N if N<dev_count, else throws           |
//   | N<-1      | any       | throws (negative != -1 reserved)        |
//
// Throws `std::runtime_error` on invalid input; the caller surfaces
// the message verbatim (same pattern as the existing
// `--vulkan-device N out of range` error in `init_supertonic_backend`).
//
// Tie-breaking on equal free VRAM picks the lower index so
// identical-spec multi-GPU machines (lab racks of A100s, e.g.)
// produce stable per-run device assignment instead of depending
// on driver enumeration order.  Operators who need a different
// policy can `--vulkan-device N` explicitly.
//
// round 12 — `is_uma_per_device` (optional 3rd arg)
// biases the auto-pick against UMA / iGPU devices when a
// discrete device is also present.  Background: on hybrid
// machines (NVIDIA RTX 5090 discrete + AMD RADV iGPU, or
// similar), `ggml_backend_vk_get_device_memory()` reports the
// iGPU's free pool as system RAM (often 120+ GB) because UMA
// shares the host RAM with the CPU.  The round-3 argmax then
// picks the iGPU, silently dropping ~40× realtime on synth
// throughput vs. the discrete card.
//
// New policy (when `is_uma_per_device.size() == free_vram_per_device.size()`):
//
//   1. If at least one device has `is_uma_per_device[i] == false`,
//      run argmax(free_vram) over the DISCRETE subset only.
//   2. Otherwise (all UMA) fall back to argmax over all devices.
//   3. Explicit `requested >= 0` passthrough is UMA-agnostic
//      (operator-pinned index always wins).
//
// `is_uma_per_device` is OPTIONAL — empty list (default) means
// "no UMA flags available, use round-3 policy".  Mismatched-
// length non-empty lists throw (caller bug guard).
//
// Caller wiring lives in `init_supertonic_backend`: query
// `ggml_backend_vk_get_device_type()` per device, set the bool
// to `true` for `IntegratedGpu` / `Cpu` / `Other` types.  Pure
// logic, no Vulkan symbols touched here — same split pattern
// as the round-3 free-VRAM list.
int resolve_vulkan_device_index(int requested,
                                const std::vector<size_t> & free_vram_per_device,
                                const std::vector<bool> & is_uma_per_device = {});

// follow-up — test seams for the capability cache.
// `supertonic_clear_capability_cache` drops every cached entry so
// the regression test in `test_supertonic_capability_cache.cpp`
// can verify the cache short-circuits on a hit (the cold-cache
// call bumps `supertonic_capability_probe_call_count`; subsequent
// cached calls don't until the cache is cleared).
//
// Not part of the supported public API — exported only for the
// in-process test harness.  Keeping the declaration in this
// internal header (which production callers don't include) is
// the cheapest way to avoid the symbol leaking into the public
// surface while still letting the unit test reach it.
void supertonic_clear_capability_cache();
uint64_t supertonic_capability_probe_call_count();

struct supertonic_op_dispatch_scope {
    bool prev_use_cpu_custom_ops;
    bool prev_use_f16_attn;
    bool prev_use_native_leaky_relu;
    bool prev_use_fused_supertonic_ops;
    // saved `mulmat_needs_pad` flag for RAII teardown.
    bool prev_mulmat_needs_pad;
    // saved fused-layer-norm flag for RAII teardown.
    bool prev_use_fused_layer_norm;
    // round 4 — saved K/V dispatch dtype for RAII
    // teardown.  Restored on scope destruction so a follow-on
    // engine on the same thread sees the default value, not the
    // previous engine's dispatch dtype (matters for nested
    // synthesis flows where two engines share a worker thread).
    kv_attn_dtype prev_kv_attn_type;
    explicit supertonic_op_dispatch_scope(const supertonic_model & model);
    ~supertonic_op_dispatch_scope();
    supertonic_op_dispatch_scope(const supertonic_op_dispatch_scope &)             = delete;
    supertonic_op_dispatch_scope & operator=(const supertonic_op_dispatch_scope &) = delete;
};

// ---------------------------------------------------------------------
// Audit finding F20 (partial / Phase 2H) — RoPE rotation in-graph
// with host-precomputed cos/sin tables.
//
// Replaces the per-attention-site `apply_rope(theta, q, L, H, D)`
// host loop with a GPU-native rotation that reuses cos/sin tables
// uploaded once per (L, θ).  Eliminates the CPU rotation step
// (~50 µs × 40 sites/synth ≈ 2 ms) and is the prerequisite for a
// follow-up that wires Q/K directly from the QKV graph into the
// attention graph (cuts the host round-trip on Q and K outright).
//
// Formula it matches (exactly mirrors the scalar `apply_rope` in
// `supertonic_vector_estimator.cpp`):
//
//     angle = (t / L) * theta[d]            ← `t/L`, not absolute t
//     cs = cos(angle), sn = sin(angle)
//     for d in [0, half):
//         x[t, h, d]      := x[t, h, d]*cs       - x[t, h, half+d]*sn
//         x[t, h, half+d] := x[t, h, half+d]*cs  + x[t, h, d]*sn
//
// Tensor contract:
//   - `x`         : F32, ne=[head_dim, n_heads, L].  Memory layout
//                   matches the scalar reference's
//                   `data[t*H*D + h*D + d]`.
//   - `cos_table` : F32, ne=[half, L]. cos_table[t*half + d] = cos((t/L)*θ[d]).
//   - `sin_table` : F32, ne=[half, L]. Analogous.
//   - returns     : F32, ne=[head_dim, n_heads, L].  Rotated x.
//
// Op-set used:
//   `ggml_view_3d`, `ggml_reshape_3d`, `ggml_repeat`, `ggml_mul`,
//   `ggml_sub`, `ggml_add`, `ggml_concat`.
// All universally supported (incl. baseline upstream OpenCL —
// see `ggml_opencl_supports_op()`), so the helper doesn't require
// the chatterbox-patched `ggml_sin` / `ggml_cos` / `ggml_rope`.
//
// Parity-tested in `test_supertonic_rope_in_graph.cpp` against
// the scalar `apply_rope` for the two hot vector-estimator shapes
// + a zero-θ identity check.  Tolerance `1e-4` absolute.
inline ggml_tensor * apply_rope_in_graph(ggml_context * ctx,
                                         ggml_tensor * x,
                                         ggml_tensor * cos_table,
                                         ggml_tensor * sin_table) {
    // Shape contracts (asserted at caller via test harness; here
    // we only deref the fields).
    const int64_t head_dim = x->ne[0];
    const int64_t n_heads  = x->ne[1];
    const int64_t L        = x->ne[2];
    const int64_t half     = head_dim / 2;

    // Split x along axis 0 into lower and upper halves.  Both
    // halves share x's strides (`nb[0..2]`); the upper half just
    // adds a half-byte offset.  Memory underneath is unchanged;
    // these are views, not copies.
    ggml_tensor * x_lower = ggml_view_3d(
        ctx, x, half, n_heads, L,
        /*nb1=*/x->nb[1], /*nb2=*/x->nb[2],
        /*offset=*/0);
    ggml_tensor * x_upper = ggml_view_3d(
        ctx, x, half, n_heads, L,
        /*nb1=*/x->nb[1], /*nb2=*/x->nb[2],
        /*offset=*/(size_t) half * x->nb[0]);

    // Broadcast cos/sin over n_heads: cos has ne=[half, L]; we
    // need [half, n_heads, L] to align with x_lower/x_upper.
    // `ggml_reshape_3d(c, half, 1, L)` gives ne=[half, 1, L] (a
    // shape-changing zero-cost view of the same memory); then
    // `ggml_repeat(c_3d, x_lower)` broadcasts axis 1 from 1 to
    // n_heads.  ggml_can_repeat accepts the (..., 1, ...) → (...,
    // N, ...) broadcast pattern unconditionally.
    ggml_tensor * cos_3d = ggml_reshape_3d(ctx, cos_table, half, 1, L);
    ggml_tensor * sin_3d = ggml_reshape_3d(ctx, sin_table, half, 1, L);
    ggml_tensor * cos_b  = ggml_repeat(ctx, cos_3d, x_lower);
    ggml_tensor * sin_b  = ggml_repeat(ctx, sin_3d, x_lower);

    // Rotation: standard 2×2 cos/-sin / sin/cos block applied
    // pointwise.  ggml_concat dim=0 stitches the lower + upper
    // halves back into a [head_dim, n_heads, L] tensor with the
    // same memory layout x came in with.
    ggml_tensor * new_lower = ggml_sub(ctx,
        ggml_mul(ctx, x_lower, cos_b),
        ggml_mul(ctx, x_upper, sin_b));
    ggml_tensor * new_upper = ggml_add(ctx,
        ggml_mul(ctx, x_upper, cos_b),
        ggml_mul(ctx, x_lower, sin_b));
    return ggml_concat(ctx, new_lower, new_upper, /*dim=*/0);
}

// Host-side helper: precompute the (cos, sin) tables consumed by
// `apply_rope_in_graph` for a given (L, θ) pair.  Output layout
// matches the GGML tensor's natural row-major upload: element
// (t, d) at `out[t*half + d]`.  Callers cache by L on
// `supertonic_model::rope_cos_sin_cache` and upload once per cold
// miss.  Pure function over (theta, L, half); no model state.
inline void make_rope_cos_sin_tables(const float * theta,
                                     int L,
                                     int half,
                                     std::vector<float> & cos_out,
                                     std::vector<float> & sin_out) {
    cos_out.resize((size_t) L * half);
    sin_out.resize((size_t) L * half);
    for (int t = 0; t < L; ++t) {
        const float t_frac = (float) t / (float) L;
        for (int d = 0; d < half; ++d) {
            const float angle = t_frac * theta[d];
            cos_out[(size_t) t * half + d] = std::cos(angle);
            sin_out[(size_t) t * half + d] = std::sin(angle);
        }
    }
}

// ---------------------------------------------------------------------
// Audit finding F23 (F20 integration / Phase 2H follow-through) —
// packed-QK RoPE adapter for the Q/K-producing graphs.
//
// `apply_rope_in_graph` operates on a tensor with `ne=[head_dim,
// n_heads, L]` — the natural layout the scalar `apply_rope`
// reference indexes into (`data[t*H*D + h*D + d]`).  Every actual
// call site in the vector estimator produces Q/K via
// `dense_matmul_time_ggml`, whose output is a 2D tensor with
// `ne=[L, HD]` — axis 0 = L (time, fastest along natural strides
// `nb=[elem, L*elem]`) and axis 1 = HD = n_heads * head_dim
// (packed channels h*D+d, slowest).  In flat memory the element
// (t, c) sits at byte offset `(t + c*L)*elem` — i.e. **channel-
// major-flat** (`data[t + c*L]`), which is the bit-exact transpose
// of the time-major-flat layout the scalar `apply_rope` reference
// indexes through (`data[t*H*D + h*D + d]`).
//
// same-shape matmul on every backend: confirmed by
// inspection of the CPU custom-op fast path (`ggml_custom_4d(F32,
// x->ne[0] /* = L */, w->ne[0] /* = OC */, …)` → `[L, OC]`) and
// the `conv1d_f32(K=1)` fallback (`ggml_reshape_3d(result,
// im2col->ne[1] /* = L */, kernel->ne[2] /* = OC */, …)` → also
// `[L, OC]`).  Both code paths produce the same ne contract — so
// this helper's adapter has to bridge the **matmul-output**
// channel-major-flat layout onto `apply_rope_in_graph`'s natural-
// strides `[D, H, L]` contract.
//
// History note: the original (PR #16 follow-up #5) version of
// this helper assumed `q->ne[0] = HD` and `q->ne[1] = L` — i.e.,
// the transpose of what the matmul actually produces.  That
// older contract crashed at the defensive assertion below on
// every real synth (the moment a GGUF carrying `vector_rope_theta`
// enabled the in-graph rotation path).  The CPU unit test that
// landed alongside `apply_rope_to_packed_qk` hand-built Q under
// the `[HD, L]` assumption, so the failure mode was invisible to
// CI.  GPU backends (Metal / CUDA / Vulkan / OpenCL) silently
// dispatched a transposed view through the rotation, masking the
// shape problem until a CPU `--n-gpu-layers 0` synth hit the
// assert. `test_supertonic_rope_packed_qk.cpp`
// now reproduces the **production** matmul layout and pins both
// the input and output shape contracts.
//
// Pipeline (production layout):
//   - Step 1: `ggml_cont(ggml_transpose(q))` — view-swap axes
//     0/1 (zero-cost stride flip) then materialise to natural
//     strides.  Result has ne=[HD, L] with **time-major-flat**
//     memory layout (`data[c + t*HD]`).  This is the SAME layout
//     `q_tc_in` (`ggml_new_tensor_2d(A, L)` in
//     `vector_text_attention_cache`) expects for the
//     `ggml_backend_tensor_copy` device→device blit at the GPU-
//     bridge dispatch site.
//   - Step 2: Re-view the packed tensor as `[head_dim, n_heads,
//     L]` via the zero-cost stride trick `nb[0]=elem,
//     nb[1]=D*elem, nb[2]=HD*elem` — element (d, h, l) lands at
//     offset `d + h*D + l*HD` (elem units), identical to the
//     post-transpose layout's element (col=h*D+d, row=l) at
//     `col + row*HD`.
//   - Step 3: Materialise a contiguous `[D, H, L]` copy so the
//     downstream `ggml_concat` inside `apply_rope_in_graph` sees
//     monotonically-increasing strides.
//   - Step 4: `apply_rope_in_graph(ctx, x_dhl, cos, sin)`.
//   - Step 5: Reshape the rotated `[D, H, L]` result back to
//     `[HD, L]` — same memory, different ne labels.  Bytes are
//     in time-major-flat layout `data[c + t*HD]`, byte-for-byte
//     identical to scalar `apply_rope`'s output and to what
//     `q_tc_in` expects.
//
// Call-site impact for the bytes-out contract:
//   - GPU bridge (`run_text_attention_cache_gpu`): unchanged.
//     `ggml_backend_tensor_copy(q_rope, q_tc_in)` already passes
//     `ggml_nbytes(src) == ggml_nbytes(dst)` (same nelements)
//     and now also matches the destination's memory layout
//     bit-for-bit.
//   - Legacy host bridge: `tensor_to_time_channel(q_rope)` was
//     designed for the (incorrectly-shaped) old contract and
//     would now read the transpose-of-the-transpose if called
//     unchanged.  Use `tensor_raw_f32(q_rope)` instead — the
//     bytes are already time-major-flat (matches scalar
//     `apply_rope`'s output buffer contract), and uploading
//     them via `ggml_backend_tensor_set` to `q_tc_in` lands the
//     same bytes the GPU-bridge `ggml_backend_tensor_copy`
//     would.  The four production call sites in
//     `supertonic_vector_estimator.cpp` are updated in lock-step
//     with this helper.
//   - Trace mode: the `PUSH_GGML_TRACE` entries push a
//     `std::vector<float>` shaped as `{L, HD}` (i.e., flat
//     `out[t*HD + c]` — scalar `apply_rope`'s native indexing).
//     `tensor_raw_f32(q_rope)` returns exactly that layout, so
//     trace parity vs. the scalar harness is preserved without
//     any further re-pack.
//
// Cost vs. the pre-fix (broken) helper:
//   - Adds one `ggml_cont` per site (the head-of-pipeline
//     transpose).  On CPU it is a single memcpy of `L * HD * 4`
//     bytes; on GPU backends (Vulkan one ~256-thread shader
//     dispatch, Metal / OpenCL equivalents) it is one shader
//     dispatch per cache build.  The cache is built ONCE and
//     reused across all 5 denoise steps, so the cost is fully
//     amortised.
//   - Eliminates 40 CPU rotations / synth (~50 µs each ≈ 2 ms
//     wall-time on the default 5-step × 4-RoPE-site schedule).
//   - Net (Vulkan branch only): the original rounds-8/9 GPU-
//     bridge wins are preserved AND now actually run end-to-end
//     without crashing.
//
// Universally-supported ops only: `ggml_transpose`, `ggml_cont`,
// `ggml_view_3d`, `ggml_reshape_2d` + everything
// `apply_rope_in_graph` uses.  Green on baseline upstream OpenCL.
//
// Parity-tested in `test_supertonic_rope_packed_qk.cpp` against
// the scalar `apply_rope` on the two hot vector-estimator shapes
// (`q_len=20 × H=4 × D=64`, `kv_len=32 × H=4 × D=64`), a
// degenerate `L=1` trip-wire, and an explicit output-shape
// contract check that pins `ne[0]=HD, ne[1]=L`.  Tolerance
// `1e-4` absolute.
inline ggml_tensor * apply_rope_to_packed_qk(ggml_context * ctx,
                                              ggml_tensor * q,
                                              ggml_tensor * cos_table,
                                              ggml_tensor * sin_table,
                                              int n_heads,
                                              int head_dim) {
    // Step 1 — transpose `ne=[L, HD]` (matmul-output contract,
    // channel-major-flat memory) into `ne=[HD, L]` with natural
    // time-major-flat memory.  `ggml_transpose` is a view-only
    // axis swap (nb[0] ↔ nb[1]); `ggml_cont` materialises the
    // natural strides `nb=[elem, HD*elem]`.  This is the SAME
    // memory layout the downstream `q_tc_in` consumes — the
    // helper's output then plumbs unchanged into both the GPU-
    // bridge `ggml_backend_tensor_copy` and the legacy host-
    // bridge `tensor_raw_f32` paths.
    ggml_tensor * q_packed = ggml_cont(ctx, ggml_transpose(ctx, q));

    const int64_t L  = q_packed->ne[1];
    const int64_t HD = q_packed->ne[0];
    (void) HD; // assertion-only; compiler may drop in NDEBUG.
    GGML_ASSERT(HD == (int64_t) n_heads * head_dim);

    // Step 2 — re-view the `[HD, L]` packed tensor as `[D, H, L]`
    // via the zero-cost stride trick.  q_packed has natural
    // strides nb=[elem, HD*elem]; the view nb=[elem, D*elem,
    // HD*elem] gives element (d, h, l) at offset `d + h*D + l*HD`
    // (elem units) — bit-identical to (col=h*D+d, row=l) at
    // `col + row*HD` in the original packed layout.
    ggml_tensor * q_dhl_view = ggml_view_3d(ctx, q_packed,
        head_dim, n_heads, L,
        /*nb1=*/(size_t) head_dim * sizeof(float),
        /*nb2=*/(size_t) n_heads * head_dim * sizeof(float),
        /*offset=*/0);
    // Step 3 — materialise a contiguous [D, H, L] copy so the
    // downstream `ggml_concat` / `ggml_repeat` ops in
    // `apply_rope_in_graph` see natural strides
    // (`nb=[elem, D*elem, D*H*elem]`).  The view above is legal
    // but non-natural (`nb[1]<nb[2]` with a `D*elem`/`H*D*elem`
    // ratio that some backends' op implementations refuse).
    ggml_tensor * q_dhl = ggml_cont(ctx, q_dhl_view);
    ggml_tensor * q_rot = apply_rope_in_graph(ctx, q_dhl, cos_table, sin_table);
    // Step 4 — reshape back to the packed `[HD, L]` shape; same
    // memory, different ne labels.  Bytes are in time-major-flat
    // layout `data[c + t*HD]`.
    return ggml_reshape_2d(ctx, q_rot, (int64_t) n_heads * head_dim, L);
}

// ---------------------------------------------------------------------
// Audit finding F7 / Phase 2J — fused ConvNeXt block builder for
// the Supertonic vocoder.
//
// `convnext_block_ggml` (in supertonic_vocoder.cpp) used to compose
// the per-block residual chain as:
//
//   x [T0, C] ── depthwise_conv1d_causal_ggml ──▶ dw [T0, C]
//             ──▶ layer_norm_channel_ggml ──▶ ln [T0, C]
//                  (permute → cont [C,T0] → norm → mul → add →
//                   permute → cont [T0,C])     ← 2 conts each call
//             ──▶ conv1d_causal_ggml (pw1, K=1)
//                  (pad-noop → im2col [C,T0] → mul_mat → reshape)
//             ──▶ gelu
//             ──▶ conv1d_causal_ggml (pw2, K=1) (im2col again)
//             ──▶ mul γ  ──▶ add residual
//
// That chain costs per-block:
//   - 2 `ggml_cont` copies (LN front + LN back).
//   - 2 `ggml_im2col` copies (pw1 + pw2; K=1 reduces im2col to a
//     pure layout-shuffle copy).
// = 4 [T0=420, C=512] copies / block ≈ 3.36 MiB / block.
// × 10 ConvNeXt blocks = ~33.6 MiB redundant memory traffic
// per vocoder pass on a discrete GPU.
//
// The fused builder cuts this in half by:
//   1. Keeping the LN result in `[C, T0]` (channel-major) memory —
//      no back-permute / back-cont after `ggml_norm + mul + add`.
//   2. Lowering pw1 / pw2 to direct `ggml_mul_mat(w_2d, x_perm)`
//      against that `[C, T0]` LN output.  No `im2col` needed for
//      `K=1` — the same mathematical operation as the existing
//      `conv1d_causal_ggml` path with identical summation order.
//   3. Re-permuting once at the very end so the block output is
//      `[T0, C]` for the next block (and the existing trace /
//      readback plumbing keeps working unchanged).
//
// Net per block:
//   - Conts: 2 → 2 (LN front + final back-permute).  Same count.
//   - im2col copies: 2 → 0.  **Saves 2 [T0, C] copies per block.**
//   = 1.68 MiB / block × 10 blocks = ~16.8 MiB redundant traffic
//   eliminated per vocoder pass.  Matches the audit's F7 cost
//   estimate (the redundant 2× permute+cont copy traffic the
//   audit measured was the pair the LN front/back conts cause —
//   the im2col copies were missed by the audit but show the same
//   pattern, so the same fix removes both).
//
// Shape contract (mirrors the in-tree
// `supertonic_vocoder_convnext_weights`):
//   - `residual`    : F32, ne=[T0, C].  Block input + residual
//                     summed at the end.
//   - `dw_out`      : F32, ne=[T0, C].  Output of the upstream
//                     depthwise conv (kept outside this helper so
//                     the depthwise op stays in supertonic_vocoder.cpp).
//   - `ln_g`, `ln_b`: F32, ne=[C].  Layer-norm gamma + beta.
//   - `pw1_w`       : F32, ne=[K=1, IC=C, OC=hidden].
//   - `pw1_b`       : F32, ne=[hidden].  Nullable.
//   - `pw2_w`       : F32, ne=[K=1, IC=hidden, OC=C].
//   - `pw2_b`       : F32, ne=[C].  Nullable.
//   - `block_gamma` : F32, ne=[C].  Per-channel scaling.
//   - returns       : F32, ne=[T0, C].  Block output.
//
// Op-set used: `ggml_permute`, `ggml_cont`, `ggml_norm`,
// `ggml_reshape_2d`, `ggml_repeat`, `ggml_mul`, `ggml_add`,
// `ggml_mul_mat`, `ggml_gelu_erf`.  All universally supported
// (incl. baseline upstream OpenCL — no new ops introduced beyond
// the existing convnext block's surface).
//
// Parity-tested in `test_supertonic_convnext_block_fused.cpp`
// against a scalar reference of the per-block math on three
// shapes (tiny K=3/dilation=1, K=7/dilation=2, scale-up
// K=7/dilation=4).  Tolerance 1e-4 absolute on tiny shapes,
// 5e-4 on the scale-up (mul_mat sum-order parity).
inline ggml_tensor * convnext_block_fused_ggml(
        ggml_context * ctx,
        ggml_tensor *  residual,
        ggml_tensor *  dw_out,
        ggml_tensor *  ln_g,
        ggml_tensor *  ln_b,
        ggml_tensor *  pw1_w,
        ggml_tensor *  pw1_b,
        ggml_tensor *  pw2_w,
        ggml_tensor *  pw2_b,
        ggml_tensor *  block_gamma,
        float          eps = 1e-6f) {
    const int64_t C      = dw_out->ne[1];
    const int64_t hidden = pw1_w->ne[2];

    // Layer-norm — permute → cont → norm → γ·x + β.  Result stays
    // in `[C, T0]` (channel-major) so the next two pointwise convs
    // can consume it directly as a mul_mat right-hand side without
    // any im2col / re-permute overhead.
    ggml_tensor * y = ggml_cont(ctx, ggml_permute(ctx, dw_out, 1, 0, 2, 3));
    y = ggml_norm(ctx, y, eps);
    {
        // `repeat_like(v[C], y[C, T0]) → reshape(v, C, 1) + repeat`.
        // Reproduced inline so the helper stays header-only and
        // doesn't reach into the vocoder's anonymous-namespace
        // `repeat_like` wrapper.
        ggml_tensor * ln_g_2d = ggml_reshape_2d(ctx, ln_g, C, 1);
        ggml_tensor * ln_b_2d = ggml_reshape_2d(ctx, ln_b, C, 1);
        y = ggml_mul(ctx, y, ggml_repeat(ctx, ln_g_2d, y));
        y = ggml_add(ctx, y, ggml_repeat(ctx, ln_b_2d, y));
    }

    // pw1 — K=1 pointwise conv via `ggml_mul_mat`.
    //
    // pw1_w has ne=[1, IC=C, OC=hidden]; reshape to [IC, OC].
    // mul_mat(A=[K=IC, n=OC], B=[K=IC, m=T0]) → ne=[OC=hidden, T0]
    // with C[oc, t] = Σ_ic w_2d[ic, oc] * y[ic, t] — identical
    // arithmetic to the existing `conv1d_causal_ggml` path's
    // `mul_mat(im2col_reshape, w_reshape)` for `K=1`.
    ggml_tensor * pw1_w_2d = ggml_reshape_2d(
        ctx, pw1_w, pw1_w->ne[0] * pw1_w->ne[1], pw1_w->ne[2]);
    ggml_tensor * pw1_out = st_mul_mat(ctx, pw1_w_2d, y);
    if (pw1_b) {
        ggml_tensor * pw1_b_2d = ggml_reshape_2d(ctx, pw1_b, hidden, 1);
        pw1_out = ggml_add(ctx, pw1_out, ggml_repeat(ctx, pw1_b_2d, pw1_out));
    }

    // GELU is element-wise; the `[hidden, T0]` layout flows through
    // verbatim.
    ggml_tensor * gelu_out = ggml_gelu_erf(ctx, pw1_out);

    // pw2 — symmetric to pw1.  Output is `[C, T0]`.
    ggml_tensor * pw2_w_2d = ggml_reshape_2d(
        ctx, pw2_w, pw2_w->ne[0] * pw2_w->ne[1], pw2_w->ne[2]);
    ggml_tensor * pw2_out = st_mul_mat(ctx, pw2_w_2d, gelu_out);
    if (pw2_b) {
        ggml_tensor * pw2_b_2d = ggml_reshape_2d(ctx, pw2_b, C, 1);
        pw2_out = ggml_add(ctx, pw2_out, ggml_repeat(ctx, pw2_b_2d, pw2_out));
    }

    // Block-level γ scaling applied per-channel (broadcast over T0)
    // BEFORE the back-permute — gamma is a per-channel constant so
    // the multiplication commutes with the layout flip and we save
    // one ggml_repeat over [T0, C] vs. doing it after.
    {
        ggml_tensor * g_2d = ggml_reshape_2d(ctx, block_gamma, C, 1);
        pw2_out = ggml_mul(ctx, pw2_out, ggml_repeat(ctx, g_2d, pw2_out));
    }

    // Back to `[T0, C]` for the residual add and the next block.
    // This is the second (and last) ggml_cont in the helper — the
    // back-half of the F7 cost / savings pair.
    ggml_tensor * pw2_back = ggml_cont(
        ctx, ggml_permute(ctx, pw2_out, 1, 0, 2, 3));
    return ggml_add(ctx, residual, pw2_back);
}

// ---------------------------------------------------------------------
// Audit finding F12 / Phase 2L — in-graph time/channel transpose
// to kill the per-call `pack_time_channel_for_ggml` CPU loops.
//
// Background
// ----------
// The vector / text / duration estimator graph caches today hold
// their primary activation input as `ne=[L, C]` (axis 0 = L = time
// in GGML semantic).  GGML stores that as channel-major memory
// (`buf[c*L + t]`), but every caller hands the data in CPU-native
// time-major form (`x[t*C + c]`).  Callers paper over the
// mismatch by running `pack_time_channel_for_ggml(x_tc, L, C)` on
// the host — an `O(L * C)` loop with strided stores — and then
// uploading the packed buffer.  Audit F12: this is dozens of
// small CPU transposes per synth that also serialise the GPU
// dispatch.
//
// The fix (audit's recommended Option 2): keep the cache's upload
// tensor in `ne=[C, L]` (axis 0 = C = channels), so the caller
// can `ggml_backend_tensor_set` the CPU-native buffer byte-for-
// byte without any host pack, and have the graph itself emit
// `ggml_cont(ctx, ggml_transpose(ctx, x_tc_in))` to recover the
// `[L, C]` view downstream ops already consume.
//
// Why bit-exact
// -------------
// `ggml_transpose` is a strides-only view (zero arithmetic);
// `ggml_cont` is a memory rearrangement that materialises the
// natural-stride layout of `ne=[L, C]` — element (l, c) lands at
// byte `(l + c*L) * sizeof(float)`.  The host pack
// `pack_time_channel_for_ggml` writes `out[c*L + t] = x[t*C + c]`,
// i.e. the SAME byte at offset `(c*L + t) * sizeof(float)` carries
// the SAME float value.  See
// `test/test_supertonic_in_graph_transpose.cpp` for the bit-exact
// parity assertion.
//
// Shape contract:
//   - `x_tc_in` : F32, ne=[C, L].  Uploaded raw from CPU-native
//                 `x[t*C + c]` buffer (no pack).
//   - returns   : F32, ne=[L, C], naturally strided
//                 (`nb=[4, L*4]`).
//
// Op-set used: `ggml_transpose` + `ggml_cont`.  Both universally
// supported (incl. baseline upstream OpenCL).  No new ops.
inline ggml_tensor * transpose_time_channel_ggml(ggml_context * ctx,
                                                 ggml_tensor *  x_tc_in) {
    // `ggml_transpose` swaps axes 0 and 1 by reordering strides
    // (zero cost — same memory, new view).  `ggml_cont` then
    // materialises the natural-stride [L, C] layout that
    // downstream graph builders treat as the canonical
    // time-major input.  Byte-for-byte identical to
    // `pack_time_channel_for_ggml` writes.
    return ggml_cont(ctx, ggml_transpose(ctx, x_tc_in));
}

// Inline definition of the forward-declared portable leaky-relu helper
// above.  Must come after `supertonic_use_cpu_custom_ops()` and
// `supertonic_use_native_leaky_relu()` are declared so the dispatcher
// resolves at every call site.
//
// Two-stage dispatch:
//  1. CPU custom-op fast path — keeps the fused `ggml_leaky_relu`
//     builtin (one op + one `to_t` worker pass) on the CPU backend.
//  2. Backend-aware fast path — if the resolved GPU backend reports
//     it implements `GGML_OP_LEAKY_RELU` natively (Vulkan / Metal /
//     CUDA, plus chatterbox-patched OpenCL), emit the same single
//     fused builtin.  This collapses to one shader dispatch per
//     vocoder leaky-relu site instead of three (relu + scale + add)
//     and keeps the GPU command buffer ~33 % shorter on the vocoder
//     post-conv chain.
//  3. Otherwise, decompose into `(1-α)·relu(x) + α·x` — three
//     universally-supported ops.  The historical OpenCL bring-up
//     path (no chatterbox patch) lands here; correctness is bit-
//     identical to a fused builtin for the F32 path Supertonic uses.
//
// The `use_native_leaky_relu` query is set at backend init time by
// `ggml_backend_supports_op` against a synthetic LEAKY_RELU node, so
// the helper gets the right answer for every backend without a
// per-backend table.  See `supertonic_internal.h::supertonic_model::
// use_native_leaky_relu` for the rationale.
inline ggml_tensor * leaky_relu_portable_ggml(ggml_context * ctx, ggml_tensor * x, float alpha) {
    if (supertonic_use_cpu_custom_ops() || supertonic_use_native_leaky_relu()) {
        return ggml_leaky_relu(ctx, x, alpha, /*inplace=*/false);
    }
    // Conservative GPU fallback (op not advertised by the backend):
    // (1 - α)·relu(x) + α·x.  Three universally-supported ops.
    ggml_tensor * pos    = ggml_scale(ctx, ggml_relu(ctx, x), 1.0f - alpha);
    ggml_tensor * scaled = ggml_scale(ctx, x, alpha);
    return ggml_add(ctx, pos, scaled);
}

} // namespace tts_cpp::supertonic::detail

// === Header: text_preprocess.h ===

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tts_cpp::chatterbox::text_preprocess {

std::vector<uint32_t> decode_utf8(const std::string & text);
std::string           encode_codepoint(uint32_t cp);

std::string decompose_korean_to_jamo(const std::string & text);
std::string convert_katakana_to_hiragana(const std::string & text);

// Split `text` into TTS-friendly segments of at most `max_chars` bytes:
// sentence-split on . ? !, soft-break over-long sentences at , : ;, then
// greedily merge short fragments.  Byte-oriented (max_chars counts bytes,
// not codepoints).  Returns {text} unchanged when text is empty or
// max_chars <= 0.  Bounds T3 sequence length (prosody) and per-chunk
// streaming cost; shared by the CLI and the Engine.
std::vector<std::string> split_text_for_tts(const std::string & text, int max_chars);

// Append `src` PCM onto `dst`, crossfading the trailing/leading `fade_ms`
// via a raised-cosine ramp to remove clicks at segment seams.  Falls back to
// a plain append when `dst` is empty or `fade_ms <= 0`.
void append_pcm_crossfade(std::vector<float> & dst, const std::vector<float> & src,
                          int sr, int fade_ms);

class CangjieTable {
public:
    CangjieTable() = default;
    void load(const std::filesystem::path & tsv_path);
    bool empty() const { return m_table.empty(); }
    size_t size()  const { return m_table.size(); }
    std::string convert(const std::string & text) const;

private:
    struct Entry { std::string code; std::string suffix; };
    std::unordered_map<uint32_t, Entry> m_table;

    void read_tsv_entries(std::istream & f,
                          std::unordered_map<std::string, std::vector<uint32_t>> & code_to_cps);
    void assign_disambiguation_suffixes(
            const std::unordered_map<std::string, std::vector<uint32_t>> & code_to_cps);
    static void emit_cangjie_tokens(const Entry & entry, std::string & out);
};

#ifdef TTS_CPP_HAS_MECAB
class MeCabTagger {
public:
    MeCabTagger();
    ~MeCabTagger();
    MeCabTagger(const MeCabTagger &)            = delete;
    MeCabTagger & operator=(const MeCabTagger &) = delete;
    MeCabTagger(MeCabTagger &&) noexcept;
    MeCabTagger & operator=(MeCabTagger &&) noexcept;

    void load(const std::filesystem::path & dic_dir);
    bool loaded() const;
    std::string convert(const std::string & text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
#endif

} // namespace tts_cpp::chatterbox::text_preprocess
#ifndef DR_WAV_IMPLEMENTATION
#define DR_WAV_IMPLEMENTATION
#endif

// === Header: npy.h ===
// Minimal NumPy .npy reader (v1.0 little-endian float32/int32 only - enough for our tests).

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct npy_array {
    std::vector<int64_t> shape;
    std::string          dtype;   // e.g. "<f4", "<i4"
    std::vector<uint8_t> data;    // raw bytes

    size_t n_elements() const {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        return n;
    }
};

inline void npy_read_exact(std::istream & stream, char * data, size_t size,
                           const char * field, const std::string & path) {
    if (size != 0 && !stream.read(data, size)) {
        throw std::runtime_error(std::string("npy_load: truncated ") + field + " in " + path);
    }
}

inline npy_array npy_load(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy_load: cannot open " + path);

    char magic[6];
    npy_read_exact(f, magic, sizeof(magic), "magic", path);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("npy_load: bad magic in " + path);

    uint8_t v_major, v_minor;
    npy_read_exact(f, (char*)&v_major, sizeof(v_major), "version", path);
    npy_read_exact(f, (char*)&v_minor, sizeof(v_minor), "version", path);

    uint32_t header_len;
    if (v_major == 1) {
        uint16_t h;
        npy_read_exact(f, (char*)&h, sizeof(h), "header length", path);
        header_len = h;
    } else {
        npy_read_exact(f, (char*)&header_len, sizeof(header_len), "header length", path);
    }

    std::string header(header_len, 0);
    npy_read_exact(f, header.data(), header.size(), "header", path);

    npy_array a;

    auto find_value = [&](const std::string & key) -> std::string {
        auto p = header.find("'" + key + "'");
        if (p == std::string::npos) throw std::runtime_error("npy_load: missing key " + key);
        p = header.find(":", p) + 1;
        while (p < header.size() && std::isspace((unsigned char)header[p])) ++p;
        if (header[p] == '\'') {
            ++p;
            auto e = header.find('\'', p);
            return header.substr(p, e - p);
        }
        if (header[p] == '(') {
            ++p;
            auto e = header.find(')', p);
            return header.substr(p, e - p);
        }
        auto e = header.find_first_of(",}", p);
        return header.substr(p, e - p);
    };

    a.dtype = find_value("descr");

    // Check fortran_order — we don't support it; warn loudly if present.
    auto fortran_pos = header.find("fortran_order");
    if (fortran_pos != std::string::npos) {
        auto colon = header.find(":", fortran_pos);
        if (colon != std::string::npos) {
            auto start = colon + 1;
            while (start < header.size() && std::isspace((unsigned char)header[start])) ++start;
            if (header.substr(start, 4) == "True") {
                throw std::runtime_error("npy_load: fortran_order=True not supported for " + path
                    + " — re-save with np.ascontiguousarray(...)");
            }
        }
    }

    std::string shape_str = find_value("shape");
    std::vector<int64_t> shape;
    size_t i = 0;
    while (i < shape_str.size()) {
        while (i < shape_str.size() && !std::isdigit((unsigned char)shape_str[i])) ++i;
        if (i >= shape_str.size()) break;
        size_t j = i;
        while (j < shape_str.size() && std::isdigit((unsigned char)shape_str[j])) ++j;
        shape.push_back(std::stoll(shape_str.substr(i, j - i)));
        i = j;
    }
    a.shape = shape;

    size_t n_elem = a.n_elements();
    size_t elem_size = 4; // default float32/int32
    if (a.dtype == "<f4" || a.dtype == "<i4" || a.dtype == "<u4") elem_size = 4;
    else if (a.dtype == "<f8" || a.dtype == "<i8") elem_size = 8;
    else if (a.dtype == "|b1") elem_size = 1;
    else if (a.dtype == "<f2" || a.dtype == "<i2" || a.dtype == "<u2") elem_size = 2;
    else if (a.dtype == "|i1" || a.dtype == "|u1") elem_size = 1;

    a.data.resize(n_elem * elem_size);
    npy_read_exact(f, (char*)a.data.data(), a.data.size(), "payload", path);
    return a;
}

inline const float * npy_as_f32(const npy_array & a) {
    if (a.dtype != "<f4") throw std::runtime_error("npy_as_f32: dtype " + a.dtype);
    return reinterpret_cast<const float*>(a.data.data());
}

inline const int32_t * npy_as_i32(const npy_array & a) {
    if (a.dtype != "<i4") throw std::runtime_error("npy_as_i32: dtype " + a.dtype);
    return reinterpret_cast<const int32_t*>(a.data.data());
}


