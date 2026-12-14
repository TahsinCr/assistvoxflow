// Supertonic 3 GGUF Loader & Backend Setup (AssistVoxFlow)

#include "models/supertonic/supertonic_internal.hpp"
#include "backend/device_policy.hpp"
#include "core/mapped_file.hpp"

// === Source: backend_selection.cpp ===

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tts_cpp::detail {
namespace {

// Backends-dir / OpenCL-cache-dir override + warning state. The
// setters are intended to be called by the first Engine
// construction; both are consumed once and then frozen for the rest
// of the process lifetime (the ggml-backend registry and
// $GGML_OPENCL_CACHE_DIR are both process-singleton state).
//
// `g_backends_loaded` is the canonical "registry already populated"
// flag, set inside `ensure_backends_loaded()` *before* the load-all
// call returns AND under the mutex so concurrent `set_*` calls
// either land their write (and have it picked up by the in-flight
// load) or atomically observe the flag and warn. We track it
// separately from `g_recorded_backends_dir` because the first
// Engine may have legitimately constructed with an empty
// `backends_dir` (default ggml search path), in which case
// `g_recorded_backends_dir` stays empty and is no longer a reliable
// "have we loaded?" sentinel -- a subsequent setter would otherwise
// silently write to `g_backends_dir`, never get re-scanned, and
// surface zero diagnostic to the caller.
//
// Mirrors parakeet-cpp/src/parakeet_ctc.cpp 1:1 (same Engine ctor /
// process-singleton-registry interaction). Kept in a tts-cpp-local
// anon namespace so the two libraries can be vendored side-by-side
// without ODR collisions on the static state.
std::mutex     g_backends_dir_mutex;
std::string    g_backends_dir;
std::string    g_recorded_backends_dir;
std::string    g_recorded_opencl_cache_dir;
std::atomic<bool> g_backends_loaded{false};
std::atomic<bool> g_backends_dir_warned{false};
std::atomic<bool> g_opencl_cache_dir_warned{false};
constexpr const char * VULKAN_BACKEND_NAME = "Vulkan";
constexpr const char * CPU_BACKEND_NAME = "CPU";
constexpr const char * BACKEND_REQUEST_AUTO = "auto";
constexpr const char * BACKEND_REQUEST_CPU = "cpu";
constexpr const char * BACKEND_REQUEST_OPENCL = "opencl";
constexpr const char * BACKEND_REQUEST_WEBGPU = "webgpu";
constexpr const char * BACKEND_REQUEST_HEXAGON = "hexagon";
constexpr const char * HEXAGON_PRIMARY_DEVICE = "HTP0";
constexpr const char * DSP_LIBRARY_PATH_ENV = "DSP_LIBRARY_PATH";
constexpr char DSP_LIBRARY_PATH_SEPARATOR = ';';
constexpr const char * CPU_REPACK_BUFFER_TYPE = "CPU_REPACK";
constexpr size_t REPACK_PROBE_TENSORS = 3;

const char * dev_reg_name(ggml_backend_dev_t dev) {
    if (!dev) return "";
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg ? ggml_backend_reg_name(reg) : "";
}

// Names a single registry that selection must use, from
// TTS_CPP_GPU_BACKEND ("cuda", "vulkan", "metal", "opencl", "webgpu", "hexagon"); empty when
// unset. Selection otherwise picks on its own preference order, so a
// per-backend test arm cannot ask for the backend it is meant to cover on a
// host where several are compiled in. Not a production knob: an engine names
// the backends it accepts through GpuBackendRequirement.
std::string forced_gpu_backend() {
    const char * v = std::getenv("TTS_CPP_GPU_BACKEND");
    if (!v || !*v) return "";
    std::string out = v;
    for (char & c : out) {
        c = (char) std::tolower((unsigned char) c);
    }
    return out;
}

bool reg_name_is_forced(const char * reg_name, const std::string & forced) {
    if (forced.empty())     return true;
    if (forced == "cuda")   return reg_name_is_cuda(reg_name);
    if (forced == "vulkan") return reg_name_is_vulkan(reg_name);
    if (forced == "metal")  return reg_name_is_metal(reg_name);
    if (forced == "opencl") return reg_name_is_opencl(reg_name);
    if (forced == "webgpu") return reg_name_is_webgpu(reg_name);
    if (forced == "hexagon") return reg_name_is_hexagon(reg_name);
    // Unreachable: validate_forced_gpu_backend rejects anything else, so a
    // misspelt name cannot quietly match nothing and leave a GPU arm passing
    // on the CPU.
    return false;
}

void validate_forced_gpu_backend(const std::string & forced) {
    if (forced.empty() || forced == "cuda" || forced == "vulkan" ||
        forced == "metal" || forced == "opencl" || forced == "webgpu" || forced == "hexagon") {
        return;
    }
    throw std::runtime_error(
        "TTS_CPP_GPU_BACKEND='" + forced +
        "' is not one of cuda, vulkan, metal, opencl, webgpu, hexagon");
}

// Vulkan multi-adapter pick. Pure logic on the two
// per-device vectors so the policy stays unit-testable (a richer
// copy lives in `tts_cpp::supertonic::detail::resolve_vulkan_device_index`
// with its own DocTest harness; this in-process copy is kept lean so
// the shared GPU-init helper doesn't introduce a back-edge into the
// supertonic translation unit).
//
//   requested == -1 → auto-pick: argmax(free_vram), but if any
//                     discrete adapter exists, restrict the argmax
//                     to the discrete subset (excludes UMA iGPUs
//                     reporting system RAM as free VRAM).
//   requested ==  0 → first adapter in registry order.
//   requested >   0 → that adapter index (0-based against the
//                     Vulkan-only subset).
//   requested <  -1 → reserved; throws.
// Out-of-range positive index throws too. Vectors must be the same
// length; mismatched non-empty UMA list throws.
int pick_vulkan_device_index(int requested,
                             const std::vector<size_t> & free_vram_per_device,
                             const std::vector<bool> &   is_uma_per_device) {
    const int dev_count = (int) free_vram_per_device.size();
    if (dev_count <= 0) {
        throw std::runtime_error(
            "tts-cpp: cannot resolve --vulkan-device against an empty "
            "device list (no Vulkan adapter visible)");
    }
    if (!is_uma_per_device.empty() &&
        is_uma_per_device.size() != free_vram_per_device.size()) {
        throw std::runtime_error("tts-cpp: is_uma_per_device length mismatch");
    }
    if (requested < -1) {
        throw std::runtime_error(
            "tts-cpp: --vulkan-device " + std::to_string(requested) +
            " is reserved (only -1 means auto-pick)");
    }
    if (requested == -1) {
        bool any_discrete = false;
        if (!is_uma_per_device.empty()) {
            for (bool u : is_uma_per_device) {
                if (!u) { any_discrete = true; break; }
            }
        }
        int    best_idx  = 0;
        size_t best_vram = 0;
        bool   first     = true;
        for (int i = 0; i < dev_count; ++i) {
            if (any_discrete && is_uma_per_device[(size_t) i]) continue;
            if (first || free_vram_per_device[(size_t) i] > best_vram) {
                best_idx  = i;
                best_vram = free_vram_per_device[(size_t) i];
                first     = false;
            }
        }
        return best_idx;
    }
    if (requested >= dev_count) {
        throw std::runtime_error(
            "tts-cpp: --vulkan-device " + std::to_string(requested) +
            " out of range (visible Vulkan adapters: " +
            std::to_string(dev_count) + ")");
    }
    return requested;
}

bool path_list_contains(const std::string & list, const std::string & entry) {
    size_t start = 0;
    while (start <= list.size()) {
        size_t end = list.find(DSP_LIBRARY_PATH_SEPARATOR, start);
        if (end == std::string::npos) end = list.size();
        if (list.compare(start, end - start, entry) == 0) return true;
        start = end + 1;
    }
    return false;
}

void prepare_dsp_library_path(const std::string & dir) {
#if defined(__ANDROID__)
    if (dir.empty()) return;
    const std::string value = dsp_library_path_with(dir, std::getenv(DSP_LIBRARY_PATH_ENV));
    ::setenv(DSP_LIBRARY_PATH_ENV, value.c_str(), /*overwrite=*/1);
#else
    (void) dir;
#endif
}

ggml_backend_dev_t find_requested_device(const std::string & requested) {
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev && backend_request_matches(requested, dev_reg_name(dev), ggml_backend_dev_name(dev))) {
            return dev;
        }
    }
    return nullptr;
}

ggml_backend_buffer_type_t * extra_buffer_types(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto get_extra = reg ? (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
                               reg, "ggml_backend_dev_get_extra_bufts")
                         : nullptr;
    return get_extra ? get_extra(dev) : nullptr;
}

ggml_backend_buffer_type_t find_buffer_type(ggml_backend_buffer_type_t * types, const char * name) {
    for (; types && *types; ++types) {
        if (std::strcmp(ggml_backend_buft_name(*types), name) == 0) return *types;
    }
    return nullptr;
}

} // namespace

std::string dsp_library_path_with(const std::string & dir, const char * current) {
    if (!current || !*current) return dir;
    const std::string existing = current;
    if (path_list_contains(existing, dir)) return existing;
    return dir + DSP_LIBRARY_PATH_SEPARATOR + existing;
}

bool backend_request_is_auto(const std::string & requested) {
    return requested.empty() || requested == BACKEND_REQUEST_AUTO;
}

bool backend_request_matches(const std::string & requested,
                             const char * reg_name,
                             const char * device_name) {
    if (backend_request_is_auto(requested)) return false;
    if (requested == BACKEND_REQUEST_CPU) {
        return reg_name && std::strcmp(reg_name, CPU_BACKEND_NAME) == 0;
    }
    if (requested == BACKEND_REQUEST_OPENCL) return reg_name_is_opencl(reg_name);
    if (requested == BACKEND_REQUEST_WEBGPU) return reg_name_is_webgpu(reg_name);
    if (requested == BACKEND_REQUEST_HEXAGON) {
        return reg_name_is_hexagon(reg_name) && device_name &&
               std::strcmp(device_name, HEXAGON_PRIMARY_DEVICE) == 0;
    }
    return device_name && requested == device_name;
}

ggml_backend_buffer_type_t weight_buffer_type(ggml_backend_t backend) {
    ggml_backend_buffer_type_t fallback = ggml_backend_get_default_buffer_type(backend);
    if (!backend_is_hexagon(backend)) return fallback;
    ggml_backend_buffer_type_t * extra = extra_buffer_types(backend);
    return extra && extra[0] ? extra[0] : fallback;
}

ggml_backend_buffer_type_t cpu_repack_buffer_type(ggml_backend_t backend) {
    return backend_is_cpu(backend) ? find_buffer_type(extra_buffer_types(backend), CPU_REPACK_BUFFER_TYPE) : nullptr;
}

bool cpu_repack_runs_matmul(ggml_backend_buffer_type_t repack, const ggml_tensor * weight) {
    if (!repack || !ggml_is_quantized(weight->type) || ggml_n_dims(weight) != 2) return false;
    ggml_context * ctx = ggml_init({REPACK_PROBE_TENSORS * ggml_tensor_overhead(), nullptr, true});
    if (!ctx) return false;
    ggml_tensor * probe = ggml_new_tensor_2d(ctx, weight->type, weight->ne[0], weight->ne[1]);
    ggml_tensor * product = ggml_mul_mat(ctx, probe, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, weight->ne[0]));
    ggml_backend_buffer_t candidate = ggml_backend_buft_alloc_buffer(repack, 0);
    probe->buffer = candidate;
    const bool runs = candidate && ggml_backend_dev_supports_op(ggml_backend_buft_get_device(repack), product);
    if (candidate) ggml_backend_buffer_free(candidate);
    ggml_free(ctx);
    return runs;
}

bool hexagon_runs_weight_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_Q4_0 || type == GGML_TYPE_I32;
}

int64_t first_tensor_hexagon_cannot_run(const gguf_context * g) {
    for (int64_t i = 0, n = gguf_get_n_tensors(g); i < n; ++i) {
        if (!hexagon_runs_weight_type(gguf_get_tensor_type(g, i))) return i;
    }
    return -1;
}

bool backend_shares_host_memory(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    if (!dev) return false;
#if defined(__ANDROID__)
    if (backend_is_opencl(backend)) return true;
#endif
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU ||
           backend_is_metal(backend) || backend_is_hexagon(backend);
}

void backend_memory(ggml_backend_t backend, size_t & free_bytes, size_t & total_bytes) {
    free_bytes  = 0;
    total_bytes = 0;
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    if (!dev) return;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
    if (total_bytes > 0 || !backend_shares_host_memory(backend)) return;
    ggml_backend_dev_t host = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (host) ggml_backend_dev_memory(host, &free_bytes, &total_bytes);
}

ggml_backend_t init_requested_backend(const std::string & requested,
                                      bool verbose,
                                      const char * log_prefix) {
    if (!log_prefix) log_prefix = "tts-cpp";
    if (requested.size() == 3 &&
        std::tolower(static_cast<unsigned char>(requested[0])) == 'c' &&
        std::tolower(static_cast<unsigned char>(requested[1])) == 'p' &&
        std::tolower(static_cast<unsigned char>(requested[2])) == 'u') {
        assistvoxflow::backend::ensure_ggml_loaded();
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (cpu) {
            if (verbose) {
                fprintf(stderr, "%s: using requested backend cpu (direct)\n", log_prefix);
            }
            return cpu;
        }
    }
    ensure_backends_loaded();
    ggml_backend_dev_t dev = find_requested_device(requested);
    if (!dev) {
        fprintf(stderr, "%s: no ggml device matches backend '%s'\n", log_prefix, requested.c_str());
        return nullptr;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        fprintf(stderr, "%s: backend '%s' (%s) failed to initialise\n", log_prefix, requested.c_str(),
                ggml_backend_dev_name(dev));
        return nullptr;
    }
    if (verbose) {
        fprintf(stderr, "%s: using requested backend %s (%s)\n", log_prefix, ggml_backend_dev_name(dev),
                ggml_backend_dev_description(dev));
    }
    return backend;
}

bool gpu_backend_satisfies_requirement(const char * backend_name,
                                       GpuBackendRequirement requirement) {
    const unsigned wanted = static_cast<unsigned>(requirement);
    if (wanted == static_cast<unsigned>(GpuBackendRequirement::Any)) return true;
    if (!backend_name) return false;

    const auto allows = [wanted](GpuBackendRequirement flag) {
        return (wanted & static_cast<unsigned>(flag)) != 0;
    };
    return (allows(GpuBackendRequirement::Vulkan) && reg_name_is_vulkan(backend_name)) ||
           (allows(GpuBackendRequirement::Metal)  && reg_name_is_metal(backend_name))  ||
           (allows(GpuBackendRequirement::OpenCL) && reg_name_is_opencl(backend_name)) ||
           (allows(GpuBackendRequirement::CUDA)   && reg_name_is_cuda(backend_name))   ||
           (allows(GpuBackendRequirement::WebGPU) && reg_name_is_webgpu(backend_name)) ||
           (allows(GpuBackendRequirement::Hexagon) && reg_name_is_hexagon(backend_name));
}

void set_backends_directory(const std::string & dir) {
    std::lock_guard<std::mutex> lock(g_backends_dir_mutex);
    if (g_backends_loaded.load(std::memory_order_acquire)) {
        // Registry already populated for this process. We can't
        // re-scan a different directory mid-flight (ggml's registry
        // is a process-wide singleton), so log the conflict at most
        // once and otherwise stay silent on subsequent identical
        // sets (the common case when a host instantiates several
        // Engines back-to-back from the same backends folder, or
        // when the second value happens to match the recorded one).
        if (dir != g_recorded_backends_dir &&
            !g_backends_dir_warned.exchange(true)) {
            if (g_recorded_backends_dir.empty()) {
                // First Engine constructed without an explicit
                // backends_dir, so ggml's compile-time default
                // search path was used. The current caller wanted
                // a specific dir but missed the window.
                fprintf(stderr,
                    "tts-cpp: set_backends_directory('%s') ignored -- the "
                    "ggml-backend registry was already populated against "
                    "ggml's default search path (no explicit backends_dir on "
                    "the first Engine). Call set_backends_directory() (or "
                    "construct an Engine with backends_dir set) before the "
                    "first Engine to influence which directory is scanned.\n",
                    dir.c_str());
            } else {
                fprintf(stderr,
                    "tts-cpp: set_backends_directory('%s') ignored -- backends "
                    "already loaded from '%s' earlier in this process.\n",
                    dir.c_str(), g_recorded_backends_dir.c_str());
            }
        }
        return;
    }
    g_backends_dir = dir;
}

void set_opencl_cache_dir(const std::string & dir) {
#if defined(__ANDROID__)
    // Same "first Engine wins" contract as set_backends_directory:
    // ggml-opencl reads $GGML_OPENCL_CACHE_DIR once per process at
    // backend init (before the first kernel build), so a setenv
    // after init is effectively a no-op on the cache binding. Gate
    // on the shared g_backends_loaded flag because the OpenCL
    // backend is registered at the same `ggml_backend_load_all*`
    // call that flips the flag -- conservative because it might
    // still take effect when the host hasn't yet instantiated a
    // GPU device, but matches what the engine-ctor documentation
    // promises and avoids the same silent-failure mode as
    // set_backends_directory's previous gate.
    std::lock_guard<std::mutex> lock(g_backends_dir_mutex);
    if (g_backends_loaded.load(std::memory_order_acquire)) {
        if (!dir.empty() && dir != g_recorded_opencl_cache_dir &&
            !g_opencl_cache_dir_warned.exchange(true)) {
            if (g_recorded_opencl_cache_dir.empty()) {
                fprintf(stderr,
                    "tts-cpp: set_opencl_cache_dir('%s') ignored -- backends "
                    "were already loaded with no explicit OpenCL cache dir "
                    "earlier in this process ($GGML_OPENCL_CACHE_DIR either "
                    "unset or set by another consumer). Call "
                    "set_opencl_cache_dir() before the first Engine to take "
                    "effect.\n",
                    dir.c_str());
            } else {
                fprintf(stderr,
                    "tts-cpp: set_opencl_cache_dir('%s') ignored -- "
                    "$GGML_OPENCL_CACHE_DIR already pinned to '%s' earlier in "
                    "this process.\n",
                    dir.c_str(), g_recorded_opencl_cache_dir.c_str());
            }
        }
        return;
    }
    if (dir.empty()) return;
    // ggml-opencl's program-binary-cache patch reads this once per
    // process at backend init (before the first kernel build). Set
    // it before constructing the first Engine; later calls don't
    // re-bind the cache but cost nothing.
    ::setenv("GGML_OPENCL_CACHE_DIR", dir.c_str(), /*overwrite=*/1);
    g_recorded_opencl_cache_dir = dir;
#else
    (void) dir;
#endif
}

// Trigger one-time discovery + load of every available ggml backend.
// Idempotent: repeated calls inside the same process are no-ops once
// the registry is populated. Routed through a static guard so we
// don't pay the directory-walk cost on every model load.
//
// Why this instead of the per-backend ggml_backend_<x>_init() entry
// points the cascade used to call directly: with GGML_BACKEND_DL=ON
// (the dynamic-loader mode embedded host applications typically
// ship with) the CUDA / Metal / Vulkan / OpenCL / BLAS / ggml-cpu
// backends live in separate shared libraries that are dlopened at
// runtime; their concrete init symbols are not linkable from
// libtts-cpp, and the only supported entry point is the registry.
// With GGML_BACKEND_DL=OFF the backends are statically linked into
// libggml, registered at constructor time, and
// ggml_backend_load_all() is a cheap no-op. Both modes therefore
// reach the same registry walk below, matching the convention used
// by llama.cpp / parakeet-cpp / other ggml-based libraries.
//
// The optional backends dir comes from `set_backends_directory()`
// (typically wired from `EngineOptions::backends_dir`). When set and
// non-empty, the loader walks that single directory instead of the
// compile-time defaults so embedded host apps can ship the
// `lib<prefix>ggml-{vulkan,opencl,cpu-*}.so` files in their own
// per-module folder rather than relying on `LD_LIBRARY_PATH` /
// `dlopen()` heuristics.
void ensure_backends_loaded() {
    static const bool loaded = []() {
        std::string dir;
        {
            std::lock_guard<std::mutex> lock(g_backends_dir_mutex);
            dir = g_backends_dir;
            g_recorded_backends_dir = g_backends_dir;
            // Flip the loaded sentinel under the mutex (and *before*
            // we release it for the load-all call below) so any
            // concurrent setter that's about to acquire the mutex
            // sees the registry as already-claimed and falls into
            // its warn-once branch. Without this, a setter racing
            // a first Engine construction would land its value
            // *after* we already captured `dir` into the local --
            // the registry would scan against the wrong directory
            // (or the default), and the second Engine would have
            // no idea its override was lost.
            g_backends_loaded.store(true, std::memory_order_release);
        }
        if (!dir.empty()) {
            prepare_dsp_library_path(dir);
            ggml_backend_load_all_from_path(dir.c_str());
        } else {
            ggml_backend_load_all();
        }
        return true;
    }();
    (void) loaded;
}

// Parse the Adreno generation number from a device name /
// description string. Returns:
//   - a 3-or-4-digit generation number ("Adreno (TM) 750" -> 750,
//     "Adreno 830" -> 830, "Adreno 660" -> 660)
//   - a synthetic 800 for the "Adreno X<n>" naming used by
//     Snapdragon X Elite parts (X1-85 / X1-45 etc.). These are
//     7xx/8xx-tier silicon with kernels that ggml-opencl supports
//     and outperform Vulkan on. Mapped to 800 here so they take
//     the OpenCL branch in the tier policy.
//   - -1 when no Adreno marker is present (Mali, desktop GPUs, ...)
//
// Used to drive the OpenCL vs Vulkan tier policy below: Adreno
// 7xx/8xx/X<n> ship OpenCL kernels that outperform Vulkan on those
// parts, while Adreno 6xx ggml-opencl is known broken (incorrect
// results). Mirrors parakeet-cpp's `parse_adreno_version` and the
// equivalent helper in llm-llamacpp's
// BackendSelection.cpp::parseAdrenoVersion so the three stacks
// reach the same decision on the same hardware.
int parse_adreno_version(const char * s) {
    if (!s) return -1;
    std::string lowered(s);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // After an "adreno" marker (skipping "(tm)", spaces, punctuation), the model
    // is a 3-4 digit generation ("740"/"830") or the Snapdragon-X "x<n>" token
    // ("x1-85" -> 800-tier). Scan every marker and keep the highest; requiring
    // 3-4 digits skips the "opencl 3.0" noise in a combined OpenCL description
    // like "QUALCOMM Adreno(TM) (OpenCL 3.0 Adreno(TM) 740)" -> 740, not 3.
    static const std::regex re(R"(dreno\D*?(\d{3,4}|x\d))", std::regex::optimize);
    int best = -1;
    for (std::sregex_iterator it(lowered.begin(), lowered.end(), re), end; it != end; ++it) {
        const std::string tok = (*it)[1].str();
        const int v = (tok[0] == 'x') ? 800 : std::stoi(tok);
        if (v > best) best = v;
    }
    return best;
}

bool is_adreno_6xx(const char * s) {
    const int v = parse_adreno_version(s);
    return v >= 600 && v < 700;
}

bool is_adreno_700plus(const char * s) {
    const int v = parse_adreno_version(s);
    return v >= 700;
}

// True if the device name/description identifies a Qualcomm Adreno GPU.
// Unlike parse_adreno_version (which needs a 3-digit model number and so
// returns -1 for the bare OpenCL "QUALCOMM Adreno(TM)" string), this is a
// vendor check used to gate Android GPU selection. ASCII case-insensitive
// because the strings vary in capitalisation: ggml-opencl reports
// CL_DEVICE_NAME ("QUALCOMM Adreno(TM)") and ggml-vulkan reports the Vulkan
// deviceName ("Adreno (TM) 740").
bool is_qualcomm_adreno(const char * name, const char * desc) {
    return str_contains_ci(name, "adreno")   || str_contains_ci(desc, "adreno") ||
           str_contains_ci(name, "qualcomm") || str_contains_ci(desc, "qualcomm");
}

// Samsung Xclipse (AMD RDNA2) detector. Validated Android GPU vendor: the graphs
// compute correctly on its Vulkan driver (ggml-opencl is not loaded for non-Adreno).
bool is_samsung_xclipse(const char * name, const char * desc) {
    return str_contains_ci(name, "xclipse") || str_contains_ci(desc, "xclipse");
}

// ARM Mali / Immortalis (Valhall) detector. Shares the backend_util.h matcher with
// the st_mul_mat pad gate so the allowlist and that gate use ONE predicate.
bool is_arm_mali(const char * name, const char * desc) {
    return desc_or_name_is_arm_mali(name, desc);
}

// Pick a GPU backend using the same tier policy as parakeet-cpp's
// `init_gpu_backend` / llm-llamacpp's BackendSelection: ggml-opencl
// is only used when an Adreno 700+ device is present (where its
// kernels are validated and faster than Vulkan); every other GPU
// (Vulkan, Metal, CUDA, Intel iGPU, ...) goes through the non-OpenCL
// preference. Adreno 6xx OpenCL is known broken (incorrect outputs)
// and is force-skipped unless the caller opts in via
// `TTS_CPP_ALLOW_ADRENO_6XX=1`.
//
// On Android the device walk is additionally gated to Qualcomm Adreno
// only: other Android GPU vendors are not validated and at least one
// (ARM Mali / Tensor) aborts the host process from inside graph
// compute, so they are skipped and the engine falls back to CPU.
// Desktop GPU vendors are unaffected.
//
// Routed exclusively through the ggml-backend registry
// (`ggml_backend_load_all` + `ggml_backend_dev_*`). No direct calls
// to `ggml_backend_vulkan_init` / `ggml_backend_opencl_init` /
// `ggml_backend_metal_init` are made anywhere in tts-cpp -- under
// the GGML_BACKEND_DL=ON build mode embedded host applications ship
// with, those entry points live in separate shared libraries that
// are dlopen()'d at runtime and are not linkable from libtts-cpp.
// The registry walk reaches the same backends in both modes.
ggml_backend_t init_gpu_backend(int n_gpu_layers,
                                bool verbose,
                                const char * log_prefix,
                                int vulkan_device,
                                bool allow_arm_mali,
                                bool * out_gpu_present_but_unused,
                                GpuBackendRequirement requirement) {
    if (out_gpu_present_but_unused) *out_gpu_present_but_unused = false;
    if (n_gpu_layers <= 0) return nullptr;
    if (!log_prefix) log_prefix = "tts-cpp";

    ensure_backends_loaded();

    struct Cand {
        ggml_backend_dev_t dev;
        const char *       name;
        const char *       desc;
        const char *       reg_name;
    };
    std::vector<Cand> opencl_adreno_700plus;
    std::vector<Cand> cuda_gpu;     // CUDA, preferred over Vulkan on the same NVIDIA card
    std::vector<Cand> other_gpu;    // Vulkan / Metal / Mali / Intel / ...
    std::vector<Cand> opencl_other; // Non-Adreno OpenCL (e.g. desktop)
    std::vector<Cand> hexagon;      // Engine-opt-in DSP; GPU preference is unchanged.
    int max_adreno_version = -1;

    // track every visible Vulkan adapter so we can apply
    // the round-12 device-selection policy (vulkan_device index +
    // free-VRAM auto-pick with UMA bias) before draining the bucket.
    std::vector<Cand>   vulkan_devs;
    std::vector<size_t> vulkan_free_vram;
    std::vector<bool>   vulkan_is_uma;

    // Set when a GPU was present but declined BY POLICY (non-allowlisted Android vendor,
    // or Adreno 6xx) so the caller accepts CPU fallback; NOT set when a validated GPU's init failed.
    bool gpu_present_but_unvalidated = false;
    bool requirement_skipped_gpu = false;

    const std::string forced_backend = forced_gpu_backend();
    validate_forced_gpu_backend(forced_backend);

    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        const char * reg_name = dev_reg_name(dev);
        // Any historically means any GPU. An accelerator must be explicitly
        // named by the engine, so adding HTP does not change other engines.
        const bool is_hexagon = reg_name_is_hexagon(reg_name);
        const bool allows_hexagon = requirement != GpuBackendRequirement::Any &&
            gpu_backend_satisfies_requirement(reg_name, requirement) && is_hexagon;
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU &&
            !(type == GGML_BACKEND_DEVICE_TYPE_ACCEL && is_hexagon && allows_hexagon)) {
            continue;
        }
        const char * name     = ggml_backend_dev_name(dev);
        const char * desc     = ggml_backend_dev_description(dev);
        const bool   is_opencl = reg_name && std::strcmp(reg_name, "OpenCL") == 0;
        const bool   is_vulkan =
            reg_name && std::strcmp(reg_name, VULKAN_BACKEND_NAME) == 0;
        if (!reg_name_is_forced(reg_name, forced_backend)) {
            if (verbose) {
                fprintf(stderr,
                    "%s: TTS_CPP_GPU_BACKEND=%s set; skipping %s device '%s'\n",
                    log_prefix, forced_backend.c_str(),
                    reg_name && *reg_name ? reg_name : "?", name ? name : "?");
            }
            continue;
        }
        if (!gpu_backend_satisfies_requirement(reg_name, requirement)) {
            // Recorded, not flagged: this only becomes a policy CPU fallback
            // if no requirement-matching device exists at all. Flagging here
            // would misreport a later init FAILURE of a matching device (e.g.
            // Vulkan skipped, then OpenCL fails to init) as intentional.
            requirement_skipped_gpu = true;
            continue;
        }

        if (is_hexagon) {
            if (allows_hexagon && name && std::strcmp(name, HEXAGON_PRIMARY_DEVICE) == 0) {
                hexagon.push_back({dev, name, desc, reg_name});
            }
            continue; // DSP selection does not use the Android GPU-vendor policy.
        }

        // ARM Mali / Immortalis is engine opt-in on EVERY platform, not just
        // Android: the miscompute and uncatchable-ggml_abort() risks that make
        // it opt-in are properties of the driver stack, not of the OS (a
        // Linux SBC exposes the same Mali through Vulkan). Checked before the
        // Vulkan bookkeeping so a declined Mali can neither win selection nor
        // be reached through a vulkan_device pin or the -1 auto-pick.
        if (is_arm_mali(name, desc) && !allow_arm_mali) {
            gpu_present_but_unvalidated = true;
            if (verbose) {
                fprintf(stderr,
                    "%s: GPU '%s' (%s) is ARM Mali/Immortalis, which this engine "
                    "has not opted into; skipping (falling through to CPU)\n",
                    log_prefix, name ? name : "?", desc ? desc : "?");
            }
            continue;
        }

        if (is_vulkan) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            vulkan_devs.push_back({dev, name, desc, reg_name});
            vulkan_free_vram.push_back(free);
            vulkan_is_uma.push_back(type == GGML_BACKEND_DEVICE_TYPE_IGPU);
            if (verbose && vulkan_device == -1) {
                fprintf(stderr,
                        "%s: vulkan device %d: %s — free %.0f MB / total %.0f MB%s\n",
                        log_prefix,
                        (int) (vulkan_devs.size() - 1),
                        desc && *desc ? desc : (name && *name ? name : "unknown"),
                        (double) free  / (1024.0 * 1024.0),
                        (double) total / (1024.0 * 1024.0),
                        type == GGML_BACKEND_DEVICE_TYPE_IGPU
                            ? " [UMA — biased against on hybrid machines]" : "");
            }
        }

#if defined(__ANDROID__)
        // Android allowlist: Adreno + Xclipse always; Mali only when the engine opts in.
        // Others fall through to CPU: unvalidated drivers can miscompute or ggml_abort() (uncatchable).
        if (!is_qualcomm_adreno(name, desc) && !is_samsung_xclipse(name, desc) &&
            !(is_arm_mali(name, desc) && allow_arm_mali)) {
            gpu_present_but_unvalidated = true;
            if (verbose) {
                fprintf(stderr,
                    "%s: Android GPU '%s' (%s) is not a validated vendor for this "
                    "engine (Qualcomm Adreno / Samsung Xclipse; ARM Mali is "
                    "engine opt-in only); skipping (falling through to CPU)\n",
                    log_prefix,
                    name ? name : "?",
                    desc ? desc : "?");
            }
            continue;
        }
#endif

        const int adreno_v = std::max(parse_adreno_version(name),
                                      parse_adreno_version(desc));
        if (adreno_v > max_adreno_version) max_adreno_version = adreno_v;

        if (is_opencl) {
            if (adreno_v >= 700) {
                opencl_adreno_700plus.push_back({dev, name, desc, reg_name});
            } else if (adreno_v >= 600 && adreno_v < 700) {
                const char * reported = name ? name : (desc ? desc : "unknown");
                const char * override_env = std::getenv("TTS_CPP_ALLOW_ADRENO_6XX");
                if (!override_env || override_env[0] != '1') {
                    gpu_present_but_unvalidated = true;
                    if (verbose) {
                        fprintf(stderr,
                            "%s: OpenCL device '%s' is Adreno 6xx; "
                            "skipping (7xx/8xx/X1E supported, set "
                            "TTS_CPP_ALLOW_ADRENO_6XX=1 to override)\n",
                            log_prefix, reported);
                    }
                    continue;
                }
                if (verbose) {
                    fprintf(stderr,
                        "%s: TTS_CPP_ALLOW_ADRENO_6XX=1 set; "
                        "keeping OpenCL backend on '%s' anyway\n",
                        log_prefix, reported);
                }
                opencl_other.push_back({dev, name, desc, reg_name});
            } else {
                opencl_other.push_back({dev, name, desc, reg_name});
            }
        } else if (reg_name_is_cuda(reg_name)) {
            cuda_gpu.push_back({dev, name, desc, reg_name});
        } else {
            other_gpu.push_back({dev, name, desc, reg_name});
        }
    }

    // Tier policy (already discrete-first + CUDA-over-Vulkan; kept in sync
    // with parakeet / audiogen / whisper-gpu-picker):
    //   1. Adreno 700+: prefer OpenCL (validated, faster than Vulkan
    //      on Snapdragon 8 Gen 2/3/4 etc.).
    //   2. CUDA: the vendor-native path on NVIDIA, and measurably faster
    //      than that card's Vulkan adapter, so it outranks Vulkan when a
    //      build carries both.
    //   3. Anything else with a non-OpenCL GPU: prefer that
    //      (Adreno Vulkan on Android — non-Adreno is filtered out
    //      above; Metal on Apple; Vulkan on Linux/Windows desktop).
    //      Discrete-over-integrated is enforced via the vulkan_device == -1
    //      UMA bias in pick_vulkan_device_index above.
    //   4. Last resort: any other OpenCL device (e.g. desktop OpenCL,
    //      or Adreno OpenCL whose version string lacked a model number).
    auto try_init = [&](const std::vector<Cand> & bucket) -> ggml_backend_t {
        for (const Cand & c : bucket) {
            ggml_backend_t b = ggml_backend_dev_init(c.dev, nullptr);
            if (!b) continue;
            if (verbose) {
                fprintf(stderr,
                    "%s: using %s backend (%s)\n",
                    log_prefix,
                    c.reg_name && *c.reg_name ? c.reg_name : "GPU",
                    c.name ? c.name : (c.desc ? c.desc : "unknown"));
            }
            return b;
        }
        return nullptr;
    };

    // when a `vulkan_device` override or auto-pick is
    // requested AND at least one Vulkan adapter is visible, resolve
    // the chosen Vulkan adapter and move it to the front of
    // `other_gpu` so `try_init` picks it first.
    //
    //   `vulkan_device == 0` (default): tier policy unchanged.
    //   `vulkan_device == -1`         : auto-pick across Vulkan
    //                                   adapters; tier policy
    //                                   unchanged (user asked for
    //                                   "best Vulkan device", not
    //                                   "must be Vulkan over OpenCL").
    //   `vulkan_device  >  0`         : explicit override.  User
    //                                   asked for Vulkan device N
    //                                   specifically, so honour it
    //                                   by trying `other_gpu`
    //                                   BEFORE `opencl_adreno_700plus`
    //                                   below — otherwise on a
    //                                   Snapdragon device that
    //                                   exposes both backends, the
    //                                   OpenCL-Adreno tier would
    //                                   silently shadow the override.
    //
    // PR #31 review comment 3355973146: guard on `!vulkan_devs.empty()`
    // so a `vulkan_device != 0` config doesn't abort `init_gpu_backend`
    // on a no-Vulkan machine (Metal-only Mac, CUDA-only Linux,
    // Adreno-OpenCL-only Snapdragon) — without the guard,
    // `pick_vulkan_device_index` would throw on the empty device list
    // and prevent the tier policy from falling through to the
    // available non-Vulkan backend.
    bool vulkan_override_wins_tier_policy = false;
    if (vulkan_device != 0 && !vulkan_devs.empty()) {
        const int chosen = pick_vulkan_device_index(vulkan_device,
                                                    vulkan_free_vram,
                                                    vulkan_is_uma);
        const ggml_backend_dev_t chosen_dev = vulkan_devs[(size_t) chosen].dev;
        auto it = std::find_if(other_gpu.begin(), other_gpu.end(),
                                [&](const Cand & c) { return c.dev == chosen_dev; });
        if (it != other_gpu.end()) {
            Cand c = *it;
            other_gpu.erase(it);
            other_gpu.insert(other_gpu.begin(), c);
        }
        // Explicit non-auto override (`vulkan_device > 0`) means the
        // operator deliberately selected Vulkan; surface that to the
        // tier dispatch below so the OpenCL-Adreno preference doesn't
        // silently win on Snapdragon-class devices.
        if (vulkan_device > 0) vulkan_override_wins_tier_policy = true;
        if (verbose) {
            const Cand & c = vulkan_devs[(size_t) chosen];
            const char * label = c.desc && *c.desc ? c.desc :
                                 (c.name && *c.name ? c.name : "unknown");
            if (vulkan_device == -1) {
                bool any_discrete = false;
                for (bool u : vulkan_is_uma) {
                    if (!u) { any_discrete = true; break; }
                }
                fprintf(stderr,
                    "%s: auto-picked Vulkan device %d (%s) — most free VRAM of %d adapter(s)%s\n",
                    log_prefix, chosen, label,
                    (int) vulkan_devs.size(),
                    any_discrete ? " (round-12 UMA bias)" : "");
            } else {
                fprintf(stderr,
                    "%s: using Vulkan device %d (%s) per --vulkan-device override\n",
                    log_prefix, chosen, label);
            }
        }
    } else if (vulkan_device != 0 && vulkan_devs.empty() && verbose) {
        // Override requested but no Vulkan adapter present — log and
        // fall through to the tier policy so the available GPU
        // (CUDA / Metal / Adreno-OpenCL) still gets used.
        fprintf(stderr,
            "%s: vulkan_device=%d requested but no Vulkan adapter visible; "
            "falling through to the tier policy\n",
            log_prefix, vulkan_device);
    }

    // Tier dispatch.  When the operator pinned a specific Vulkan
    // adapter via `vulkan_device > 0`, that explicit choice outranks
    // the OpenCL-Adreno tier preference (review comment 3355995666):
    // the user wants Vulkan, give them Vulkan.  Otherwise the tier
    // policy is unchanged.
    if (vulkan_override_wins_tier_policy) {
        if (ggml_backend_t b = try_init(other_gpu)) return b;
    }
    if (!opencl_adreno_700plus.empty()) {
        if (ggml_backend_t b = try_init(opencl_adreno_700plus)) return b;
    }
    if (ggml_backend_t b = try_init(cuda_gpu)) return b;
    if (!vulkan_override_wins_tier_policy) {
        if (ggml_backend_t b = try_init(other_gpu)) return b;
    }
    if (ggml_backend_t b = try_init(opencl_other)) return b;
    if (ggml_backend_t b = try_init(hexagon)) return b;

    if (verbose) {
        if (max_adreno_version >= 600 && max_adreno_version < 700) {
            fprintf(stderr,
                "%s: only Adreno 6xx OpenCL detected (broken); "
                "falling back to CPU\n",
                log_prefix);
        } else {
            fprintf(stderr,
                "%s: no GPU backend available, falling back to CPU\n",
                log_prefix);
        }
    }
    // Requirement-skipped devices count as a policy decline only when no
    // requirement-matching candidate was enumerated; reaching this point with
    // non-empty buckets means a matching device was tried and failed to init,
    // which must not be reported as intentional.
    if (requirement_skipped_gpu && opencl_adreno_700plus.empty() &&
        cuda_gpu.empty() && other_gpu.empty() && opencl_other.empty() && hexagon.empty()) {
        gpu_present_but_unvalidated = true;
    }
    // A named override that reached no usable device would otherwise hand back
    // the CPU, and a comparison run against it would report the wrong backend's
    // numbers as that backend's.
    if (!forced_backend.empty()) {
        throw std::runtime_error(
            "TTS_CPP_GPU_BACKEND='" + forced_backend +
            "' selected no usable device");
    }
    // Report a GPU declined by policy so the caller accepts CPU fallback as correct
    // (not a regression); not set when a validated GPU was tried and failed to init.
    if (out_gpu_present_but_unused) *out_gpu_present_but_unused = gpu_present_but_unvalidated;
    return nullptr;
}

ggml_backend_t init_cpu_backend() {
    assistvoxflow::backend::ensure_ggml_loaded();
    ensure_backends_loaded();
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

ggml_backend_t init_blas_backend() {
    ensure_backends_loaded();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_ACCEL) continue;
        const char * reg_name = dev_reg_name(dev);
        if (!reg_name || std::strcmp(reg_name, "BLAS") != 0) continue;
        return ggml_backend_dev_init(dev, nullptr);
    }
    return nullptr;
}

} // namespace tts_cpp::detail

// === Source: sched_dispatch.cpp ===


#include <cstdio>
#include <cstdlib>

namespace tts_cpp::detail {

sched_fallback::~sched_fallback() {
    sched_fallback_free(*this);
}

bool graph_fully_supported(ggml_backend_t backend, const ggml_cgraph * gf) {
    if (!backend || !gf) return false;
    const int n_nodes = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        if (!ggml_backend_supports_op(backend, node)) {
            return false;
        }
    }
    return true;
}

bool sched_force_enabled() {
    const char * e = getenv("TTS_CPP_FORCE_SCHED");
    return e && e[0] && e[0] != '0';
}

// MIRRORS SCHEDULER INTERNALS — re-verify on EVERY fabric ggml sync.
//
// This re-derives, outside the scheduler, the exact condition under which
// ggml_backend_sched_backend_id_from_cur() rejects a node with
//   "pre-allocated tensor (%s) in a buffer (%s) cannot run the operation (%s)"
// (ggml src/ggml-backend.cpp, backend-assignment pass; see
// ggml_backend_sched_backend_from_buffer just above it: a backend qualifies
// for a pre-allocated node only when it supports BOTH the buffer type and
// the op).  Our sched set is exactly [primary, CPU-last], so checking those
// two candidates is complete FOR THE CURRENT PREDICATE.  qvac-ext-ggml
// 6cc71f22 (in ggml-speech 2026-10-02) turned the rejection from a
// GGML_ABORT into a failed sched allocation; older ggml-speech pins still
// abort, so if a ggml sync changes that assignment logic and this guard
// silently stops matching, those pins abort again.  Both sides of the mirror
// are pinned in CI by test-t3-sched-dispatch (guard branches) and its
// -abort-repro twin.
bool graph_has_unsupported_preallocated_op(ggml_backend_t primary, const ggml_cgraph * gf) {
    if (!primary || !gf) return false;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const int n_nodes = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        ggml_backend_buffer_t buffer = node->view_src ? node->view_src->buffer : node->buffer;
        if (!buffer) continue;
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buffer);
        if (ggml_backend_supports_buft(primary, buft) &&
            ggml_backend_supports_op(primary, node)) {
            continue;
        }
        if (cpu_dev &&
            ggml_backend_dev_supports_buft(cpu_dev, buft) &&
            ggml_backend_dev_supports_op(cpu_dev, node)) {
            continue;
        }
        fprintf(stderr, "sched_dispatch: op %s (%s) writes pre-allocated buffer %s "
                        "but no backend can run it there (primary buft=%d op=%d; cpu buft=%d op=%d)\n",
                ggml_op_name(node->op), node->name, ggml_backend_buffer_name(buffer),
                (int)ggml_backend_supports_buft(primary, buft),
                (int)ggml_backend_supports_op(primary, node),
                (int)(cpu_dev && ggml_backend_dev_supports_buft(cpu_dev, buft)),
                (int)(cpu_dev && ggml_backend_dev_supports_op(cpu_dev, node)));
        return true;
    }
    return false;
}

bool sched_fallback_ensure(sched_fallback & fb, ggml_backend_t primary,
                           size_t graph_size,
                           const std::vector<ggml_backend_buffer_t> & weight_buffers) {
    if (!primary) return false;
    if (fb.sched) return true;
    // Mark weights USAGE_WEIGHTS so sched copies a primary-resident weight
    // to CPU when a CPU-routed op consumes it.
    for (ggml_backend_buffer_t buf : weight_buffers) {
        if (buf) ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_backend_t sched_backends[2] = { primary, nullptr };
    int n_sched_backends = 1;
    if (!backend_is_cpu(primary)) {
        fb.cpu_backend = init_cpu_backend();
        if (!fb.cpu_backend) {
            fprintf(stderr, "sched_dispatch: init CPU backend for scheduler failed\n");
            return false;
        }
        sched_backends[1] = fb.cpu_backend;
        n_sched_backends = 2;
    }
    fb.sched = ggml_backend_sched_new(sched_backends, /*bufts=*/nullptr,
                                      n_sched_backends, graph_size,
                                      /*parallel=*/false, /*op_offload=*/false);
    if (!fb.sched) {
        fprintf(stderr, "sched_dispatch: ggml_backend_sched_new failed\n");
        if (fb.cpu_backend) { ggml_backend_free(fb.cpu_backend); fb.cpu_backend = nullptr; }
        return false;
    }
    return true;
}

bool sched_fallback_alloc(sched_fallback & fb, ggml_cgraph * gf) {
    if (!fb.sched || !gf) return false;
    ggml_backend_sched_reset(fb.sched);
    return ggml_backend_sched_alloc_graph(fb.sched, gf);
}

ggml_status sched_fallback_compute(sched_fallback & fb, ggml_backend_t primary,
                                   ggml_cgraph * gf, int n_threads) {
    if (!fb.sched || !gf) return GGML_STATUS_FAILED;
    // CPU work inside the sched runs on cpu_backend (GPU primary) or the
    // primary itself (CPU-only model).  Set its thread count per call.
    backend_set_n_threads(fb.cpu_backend ? fb.cpu_backend : primary, n_threads);
    return ggml_backend_sched_graph_compute(fb.sched, gf);
}

bool direct_alloc_with_fresh_layout(ggml_gallocr_t allocr, ggml_cgraph * gf) {
    return allocr && gf && ggml_gallocr_reserve(allocr, gf) && ggml_gallocr_alloc_graph(allocr, gf);
}

ggml_status direct_compute(ggml_backend_t backend, ggml_cgraph * gf, int n_threads) {
    if (!backend || !gf) return GGML_STATUS_FAILED;
    backend_set_n_threads(backend, n_threads);
    return ggml_backend_graph_compute(backend, gf);
}

void sched_fallback_free(sched_fallback & fb) {
    if (fb.sched)       { ggml_backend_sched_free(fb.sched); fb.sched = nullptr; }
    if (fb.cpu_backend) { ggml_backend_free(fb.cpu_backend); fb.cpu_backend = nullptr; }
}

} // namespace tts_cpp::detail

// === Source: conv_columns.cpp ===

namespace tts_cpp::detail {

ggml_tensor * conv_transpose_1d_columns(ggml_context * ctx, ggml_tensor * kernel, ggml_tensor * x,
                                        int stride, int padding) {
    const int64_t taps            = kernel->ne[0];
    const int64_t out_channels    = kernel->ne[1];
    const int64_t in_channels     = kernel->ne[2];
    ggml_tensor * kernel_rows     = ggml_reshape_2d(ctx, kernel, taps * out_channels, in_channels);
    ggml_tensor * kernel_by_input = ggml_cont(ctx, ggml_transpose(ctx, kernel_rows));
    ggml_tensor * signal          = ggml_reshape_2d(ctx, x, x->ne[0], in_channels);
    ggml_tensor * signal_by_input = ggml_cont(ctx, ggml_transpose(ctx, signal));
    ggml_tensor * columns         = ggml_mul_mat(ctx, kernel_by_input, signal_by_input);
    return ggml_col2im_1d(ctx, columns, stride, (int) out_channels, padding);
}

} // namespace tts_cpp::detail

// === Source: attention_fallback.cpp ===

namespace tts_cpp::detail {

namespace {

ggml_tensor * contiguous(ggml_context * ctx, ggml_tensor * t) {
    return ggml_is_contiguous(t) ? t : ggml_cont(ctx, t);
}

} // namespace

ggml_tensor * unfused_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                ggml_tensor * mask, float scale) {
    ggml_tensor * queries         = contiguous(ctx, q);
    ggml_tensor * keys            = contiguous(ctx, k);
    ggml_tensor * values_by_key   = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
    ggml_tensor * scores          = ggml_mul_mat(ctx, keys, queries);
    ggml_tensor * weights         = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
    ggml_tensor * heads_by_query  = ggml_mul_mat(ctx, values_by_key, weights);
    return ggml_cont(ctx, ggml_permute(ctx, heads_by_query, 0, 2, 1, 3));
}

ggml_tensor * attention_for_backend(ggml_context * ctx, ggml_backend_t backend, ggml_tensor * q,
                                    ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, float scale) {
    ggml_tensor * fused = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    if (backend == nullptr || ggml_backend_supports_op(backend, fused)) return fused;
    return unfused_attention(ctx, q, k, v, mask, scale);
}

} // namespace tts_cpp::detail

// === Source: supertonic_gguf.cpp ===

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <thread>

#if defined(TTS_CPP_USE_CBLAS) && defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
// Optional: TTS_CPP_USE_CBLAS can resolve to OpenBLAS, MKL, BLIS, etc.
// OpenBLAS may have already read its environment when libtts-cpp was loaded.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif

namespace tts_cpp::supertonic::detail {
namespace {

int64_t require_key(const gguf_context * ctx, const char * key) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) throw std::runtime_error(std::string("missing GGUF key: ") + key);
    return id;
}

uint32_t get_u32(const gguf_context * ctx, const char * key) {
    return gguf_get_val_u32(ctx, require_key(ctx, key));
}

uint32_t get_u32(const gguf_context * ctx, const char * key, uint32_t fallback) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    return gguf_get_val_u32(ctx, id);
}

float get_f32(const gguf_context * ctx, const char * key) {
    return gguf_get_val_f32(ctx, require_key(ctx, key));
}

bool get_bool_u32(const gguf_context * ctx, const char * key, bool fallback = false) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    return gguf_get_val_u32(ctx, id) != 0;
}

std::string get_string(const gguf_context * ctx, const char * key, const std::string & fallback = {}) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    return gguf_get_val_str(ctx, id);
}

// Reads a GGUF array of any integer width into ints.  Returns empty when the
// key is absent or not an integer array, so callers can fall back cleanly.
std::vector<int> get_int_array(const gguf_context * ctx, const char * key) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return {};
    const size_t n = gguf_get_arr_n(ctx, id);
    const enum gguf_type t = gguf_get_arr_type(ctx, id);
    const void * data = gguf_get_arr_data(ctx, id);
    std::vector<int> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        switch (t) {
            case GGUF_TYPE_INT8:   out.push_back((int) ((const int8_t *) data)[i]); break;
            case GGUF_TYPE_UINT8:  out.push_back((int) ((const uint8_t *) data)[i]); break;
            case GGUF_TYPE_INT16:  out.push_back((int) ((const int16_t *) data)[i]); break;
            case GGUF_TYPE_UINT16: out.push_back((int) ((const uint16_t *) data)[i]); break;
            case GGUF_TYPE_INT32:  out.push_back((int) ((const int32_t *) data)[i]); break;
            case GGUF_TYPE_UINT32: out.push_back((int) ((const uint32_t *) data)[i]); break;
            case GGUF_TYPE_INT64:  out.push_back((int) ((const int64_t *) data)[i]); break;
            case GGUF_TYPE_UINT64: out.push_back((int) ((const uint64_t *) data)[i]); break;
            default: return {};
        }
    }
    return out;
}

std::vector<std::string> get_string_array(const gguf_context * ctx, const char * key) {
    int64_t id = require_key(ctx, key);
    size_t n = gguf_get_arr_n(ctx, id);
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(gguf_get_arr_str(ctx, id, i));
    }
    return out;
}

ggml_tensor * get_tensor_or_null(const supertonic_model & model, const std::string & name) {
    auto it = model.tensors.find(name);
    return it == model.tensors.end() ? nullptr : it->second;
}

// Compute the storage type for a model tensor given the source type and
// requested policy. Auto narrows quantized matmul weights to F16 on Vulkan
// and leaves everything else at F32; packed Q8_0 storage stays explicit-only
// because its matmul output diverges too far from the F32 waveform.
} // namespace

// Predicate: is `tensor_name` a true matmul weight that lands in a
// `ggml_mul_mat(weight, activation)` call (weight as src0) where Metal
// can dispatch `kernel_mul_mm_q8_0_f32` directly?
//
// Today this is only the vector_estimator's per-step matmul weights —
// those go through `dense_matmul_time_wt_pretransposed_ggml` (the
// B2-partial helper) which uses the pretransposed weight as src0 and
// dispatches the optimised q8_0 mat-mat kernel.
//
// Other GGUF q8_0 sources (text_encoder, duration, speech-prompted
// attention) still flow through `dense_matmul_time_ggml_s16`, which does
// `ggml_cont(ggml_transpose(w))` at compute time — and Metal has no
// CONT kernel for q8_0, so we'd crash.  Phase A3 follow-up: extend
// the pretranspose-aware helper to those sites and broaden this
// predicate.
bool is_supertonic_matmul_weight_name(const std::string & name) {
    return name.find("vector_estimator:onnx::MatMul_") != std::string::npos;
}

ggml_type target_supertonic_storage_type(const std::string & name,
                                         enum ggml_type src_type,
                                         supertonic_precision precision,
                                         bool backend_is_cpu,
                                         bool backend_is_vk) {
    const bool is_quantized_weight =
        src_type == GGML_TYPE_Q8_0 ||
        src_type == GGML_TYPE_Q4_0 ||
        src_type == GGML_TYPE_F16;
    if (!is_quantized_weight) return src_type;

    switch (precision) {
        case supertonic_precision::F32:
            return GGML_TYPE_F32;
        case supertonic_precision::F16:
            return !backend_is_cpu && is_supertonic_matmul_weight_name(name)
                ? GGML_TYPE_F16 : GGML_TYPE_F32;
        case supertonic_precision::Q8_0:
            return !backend_is_cpu &&
                   src_type == GGML_TYPE_Q8_0 &&
                   is_supertonic_matmul_weight_name(name)
                ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        case supertonic_precision::Auto:
            return !backend_is_cpu && backend_is_vk &&
                   (src_type == GGML_TYPE_Q8_0 || src_type == GGML_TYPE_F16) &&
                   is_supertonic_matmul_weight_name(name)
                ? GGML_TYPE_F16 : GGML_TYPE_F32;
    }
    return GGML_TYPE_F32;
}

bool needs_supertonic_tensor_conversion(enum ggml_type src_type,
                                        enum ggml_type dst_type) {
    return src_type != dst_type;
}

bool should_expand_supertonic_tensor(enum ggml_type type) {
    // Q4_0 is included so a Q4_0 GGUF loaded with `use_f16_weights` (or any
    // path that expands a quantized source to f32) dequantizes via the
    // `to_float` trait instead of falling through to the raw-memcpy branch
    // that reinterprets packed Q4_0 blocks as floats.
    return type == GGML_TYPE_F16 ||
           type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_Q4_0;
}

// Whether the loader stages a dequantized f32 copy for upload. Only an f32
// destination wants one: a packed source kept at its own type is uploaded
// verbatim, and staging four bytes per element into a block-quantized tensor
// overruns it.
bool should_stage_f32_expansion(enum ggml_type src_type, enum ggml_type dst_type) {
    return dst_type == GGML_TYPE_F32 && should_expand_supertonic_tensor(src_type);
}

namespace {

std::vector<float> expand_supertonic_tensor_to_f32(const ggml_tensor * src, const void * data) {
    const int64_t n = ggml_nelements(src);
    std::vector<float> out((size_t) n);
    // Use the public ggml_get_type_traits() API instead of the
    // internal ggml-quants.h helpers.  ggml-quants.h lives under
    // ggml/src/ and isn't shipped by the qvac-fabric vcpkg port,
    // so direct includes break system-ggml builds (the integrated
    // tts-cpp port path).  The type-traits to_float function pointer
    // is the public dequantization entry-point and covers F16, Q8_0
    // and every other ggml type uniformly.
    const ggml_type_traits * tr = ggml_get_type_traits(src->type);
    if (!tr || !tr->to_float) {
        throw std::runtime_error(std::string("unsupported Supertonic tensor expansion type ") +
                                 ggml_type_name(src->type));
    }
    tr->to_float(data, out.data(), n);
    return out;
}

// Convert a GGUF tensor's data into `out_buf`, which the caller has sized
// to `ggml_row_size(dst_type, n_elems) * (n_rows ...)` — i.e. ggml_nbytes
// for the destination tensor shape.  Supports any pair the ggml type
// traits cover: F32 ↔ F16 ↔ Q8_0.  Always converts via f32 as the pivot
// because that's the only API surface ggml exports publicly.
void convert_supertonic_tensor_data(const ggml_tensor * src,
                                    const void * src_data,
                                    enum ggml_type dst_type,
                                    std::vector<uint8_t> & out_buf) {
    const int64_t n = ggml_nelements(src);

    if (src->type == dst_type) {
        // No conversion needed — caller should ideally have skipped this path
        // and uploaded the raw GGUF bytes, but handle it for completeness.
        const size_t bytes = ggml_nbytes(src);
        out_buf.resize(bytes);
        std::memcpy(out_buf.data(), src_data, bytes);
        return;
    }

    // Pivot through f32 using the public ggml_get_type_traits() API.
    // `ggml_get_type_traits_cpu()->from_float` is also public for the
    // reverse direction (f32 → quantized).
    std::vector<float> f32_pivot((size_t) n);
    const ggml_type_traits * src_tr = ggml_get_type_traits(src->type);
    if (!src_tr || !src_tr->to_float) {
        throw std::runtime_error(std::string("Supertonic load: missing to_float for ") +
                                 ggml_type_name(src->type));
    }
    src_tr->to_float(src_data, f32_pivot.data(), n);

    if (dst_type == GGML_TYPE_F32) {
        out_buf.resize(f32_pivot.size() * sizeof(float));
        std::memcpy(out_buf.data(), f32_pivot.data(), out_buf.size());
        return;
    }

    const size_t dst_bytes = ggml_row_size(dst_type, n);
    out_buf.resize(dst_bytes);

    // from_float lives in the CPU backend shlib, unlinkable under GGML_BACKEND_DL.
    // Quantize via ggml-base ggml_quantize_chunk (one row of `n` elements) instead.
    ggml_quantize_chunk(dst_type, f32_pivot.data(), out_buf.data(),
                        /*start=*/0, /*nrows=*/1, /*n_per_row=*/n, /*imatrix=*/nullptr);
}

ggml_backend_t init_requested_supertonic_backend(const std::string & requested, bool verbose) {
    if (ggml_backend_t b = ::tts_cpp::detail::init_requested_backend(requested, verbose, "supertonic")) {
        return b;
    }
    throw std::runtime_error("supertonic: requested backend '" + requested + "' is not available");
}

ggml_backend_t init_supertonic_backend(int n_gpu_layers, bool verbose, int vulkan_device = 0,
                                       bool * out_gpu_unsupported = nullptr,
                                       const std::string & requested_backend = {}) {
    if (out_gpu_unsupported) *out_gpu_unsupported = false;
    if (!::tts_cpp::detail::backend_request_is_auto(requested_backend)) {
        return init_requested_supertonic_backend(requested_backend, verbose);
    }
    // GPU cascade is centralised in backend_selection.cpp's
    // `init_gpu_backend` (Adreno 700+ -> OpenCL, every other GPU ->
    // Vulkan/Metal/CUDA/Mali, with Adreno 6xx OpenCL force-skipped).
    // `vulkan_device` (round-3 / round-12) is forwarded so the shared
    // helper applies the supertonic-side Vulkan device-selection
    // policy when multiple Vulkan adapters are visible: -1 → auto
    // (free-VRAM argmax with UMA bias), 0 → first Vulkan device
    // (registry order), N > 0 → that index in the registry's
    // Vulkan-device subset.  No-op when only one Vulkan device is
    // visible or when the chosen backend is non-Vulkan.
    bool gpu_present_but_unused = false;
    if (ggml_backend_t b = ::tts_cpp::detail::init_gpu_backend(
            n_gpu_layers, verbose, "supertonic", vulkan_device,
            /*allow_arm_mali=*/true, &gpu_present_but_unused)) {
        return b;
    }
    if (out_gpu_unsupported) *out_gpu_unsupported = gpu_present_but_unused;
    if (ggml_backend_t b = ::tts_cpp::detail::init_cpu_backend()) {
        if (verbose) fprintf(stderr, "supertonic: using CPU backend\n");
        return b;
    }
    throw std::runtime_error("init_supertonic_backend: no CPU device registered");
}

// backend capability probe for `GGML_OP_LEAKY_RELU`.
//
// Builds a throwaway 1-element F32 tensor + a LEAKY_RELU node (no
// alloc, no compute) inside a tiny `ggml_init` scratch context, then
// asks the backend whether it would accept the op.  The synthetic
// node is the same shape Supertonic actually emits (axis-0 contig F32),
// so a `true` answer guarantees the real graphs in the vocoder will
// dispatch the fused builtin.
//
// Why dynamic instead of a hard-coded backend table?  The set of
// backends shipping `LEAKY_RELU` shifts with chatterbox-ggml patch
// state (OpenCL gets it via a vendored patch but plain upstream
// doesn't).  The dynamic probe keeps the right answer when the patch
// is added or removed without touching this TU.
//
// Costs nothing on the hot path — runs once per `load_supertonic_gguf`
// call.
bool backend_supports_native_leaky_relu(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        ggml_tensor * x  = ggml_new_tensor_1d(probe_ctx, GGML_TYPE_F32, 16);
        ggml_tensor * op = ggml_leaky_relu(probe_ctx, x, 0.1f, /*inplace=*/false);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// Backend capability probe for the Supertonic fused custom ops
// (GGML_OP_CONV_1D_DW_DIRECT and friends).  Builds a throwaway depthwise_1d node with the
// minimal valid shape (a=[L,C] F32, w=[K=3,1,C,1] F32, b=[C] F32) inside a
// no-alloc scratch context and asks the backend whether it would accept it.
// ggml-cpu and ggml-metal implement the supertonic ops; ggml-vulkan and
// ggml-opencl do not, so they return false here and the graph-build helpers
// take the pure-GGML decomposition instead of emitting an op the backend
// would silently skip.  The 5 fused ops ship as one overlay set (port-version
// 13), so probing depthwise_1d is representative of all of them.  Runs once
// per load via the capability cache; zero hot-path cost.
bool backend_supports_fused_supertonic_ops(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        ggml_tensor * a  = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_F32, 8, 4);       // [L=8, C=4]
        ggml_tensor * w  = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_F32, 3, 1, 4, 1); // [K=3,1,C=4,1]
        ggml_tensor * b  = ggml_new_tensor_1d(probe_ctx, GGML_TYPE_F32, 4);          // [C=4]
        ggml_tensor * op = ggml_conv_1d_dw_direct(probe_ctx, a, w, b, /*dilation=*/1);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// runtime check: backend is `ggml-vulkan`.
//
// Forwarder to the shared `tts_cpp::detail::backend_is_vulkan`
// helper in backend_util.h (same pattern as `backend_is_metal`
// / `backend_is_cpu`).  The supertonic anon-namespace name is
// kept short for local readability; the inline helper resolves
// the reg-name through the registry API
// (`ggml_backend_get_device` + `ggml_backend_dev_backend_reg`
// + `ggml_backend_reg_name`) so it links under both
// `GGML_BACKEND_DL=ON` and `=OFF` modes.
bool backend_is_vulkan(ggml_backend_t backend) {
    return ::tts_cpp::detail::backend_is_vulkan(backend);
}

// internal-named alias for the public probe symbol.
// The anon-namespace function name keeps the local TU references
// short; the public-symbol forwarder below resolves the
// `supertonic_backend_supports_f16_kv_flash_attn` declaration in
// `supertonic_internal.h`.
//
// backend capability probe for F16-K/V `FLASH_ATTN_EXT`.
//
// The OpenCL bring-up's auto-enable policy (`!backend_is_cpu`) blindly
// turns on F16 K/V dispatch on any non-CPU backend.  That works for
// OpenCL (the chatterbox patch unconditionally accepts the op) and
// for Vulkan when the head dim is a multiple of 8 (Supertonic's
// head_dim=64 satisfies that), but a future backend / driver / shape
// combo could reject the op at graph time — and a graph-build failure
// at the first synth call is much harder to triage than a load-time
// auto-disable + a clear log line.
//
// The probe builds a synthetic `ggml_flash_attn_ext` node with the
// shape Supertonic actually emits — Q=[head_dim, q_len, n_heads] F32,
// K/V=[head_dim, kv_len, n_heads] F16, no mask — matching the live
// call site in `build_text_attention_cache` (supertonic_vector_estimator.cpp).
// q_len is set to a multiple of n_heads (= 16) so the live `q_len=70`
// (not divisible by 4) doesn't tickle a probe-only `ggml_can_mul_mat`
// rejection; the GPU dispatch supports both the divisible and non-
// divisible cases at runtime, so probe-shape divisibility is purely
// a probe-API concern.
//
// On a `false` answer the auto-policy refuses to enable F16 attention
// (the F32 path stays correct, just slower).  Manual override via
// `--f16-attn 1` still forces the F16 path for benchmarking; this
// probe only gates the *auto* policy.
//
// Cost: one ggml_init + ~6 tensor allocations + one supports_op call
// at load time.  Zero hot-path cost — and the result is now memoised
// per `ggml_backend_t` handle by `cached_backend_supports_*` below so
// the engine + bench + load_supertonic_gguf trio doesn't re-run the
// probe three times for the same backend.
bool backend_supports_f16_kv_flash_attn_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        constexpr int head_dim = 64;
        constexpr int n_heads  = 4;
        // q_len chosen as `n_heads * 4` so `ggml_can_mul_mat(k, q)`'s
        // probe-only `q.ne[2] % k.ne[2] == 0` constraint is satisfied
        // (n_heads % n_heads = 0 is the live-call invariant; here we
        // use a Q with ne[2] = n_heads, ne[1] = q_len, so the same
        // shape contract holds).
        constexpr int q_len    = 16;
        constexpr int kv_len   = 16;
        // Live shape from `build_text_attention_cache`:
        //   q_in: [head_dim, q_len, n_heads]  (F32)
        //   k_in: [head_dim, kv_len, n_heads] (F16 after `ggml_cpy`)
        //   v_in: [head_dim, kv_len, n_heads] (F16 after `ggml_cpy`)
        ggml_tensor * q  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, head_dim, q_len, n_heads);
        ggml_tensor * k  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F16, head_dim, kv_len, n_heads);
        ggml_tensor * v  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F16, head_dim, kv_len, n_heads);
        ggml_tensor * op = ggml_flash_attn_ext(probe_ctx, q, k, v, nullptr,
                                               1.0f / (float) head_dim, 0.0f, 0.0f);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// follow-up — backend capability probe for the Q8_0
// K/V `FLASH_ATTN_EXT` variant.
//
// Vulkan's `GGML_OP_FLASH_ATTN_EXT` `supports_op` advertises Q8_0
// (and Q4_0) K/V types in the scalar and coopmat2 paths
// (`ggml-vulkan.cpp:15257`).  Switching K/V from F16 to Q8_0
// halves the upload bandwidth into the per-step attention cache
// (50 KB → 25 KB per K and V on Supertonic's hot shape),
// equivalently ~1 MB / synth on the default 5-step × 4-site
// schedule, in exchange for a small (~0.5 %) relative-error drift
// vs F16 K/V on the attention output.  Worth the trade on memory-
// bandwidth-bound mobile GPUs (Adreno, Mali) once measured on a
// real device.
//
// This PR adds the probe + caches the result, but does NOT yet
// wire `model.use_q8_kv_attn` into the live dispatch site — Q8_0
// K/V drift hasn't been measured against the existing F16 K/V
// parity harness on a real Vulkan adapter.  The probe primes the
// capability cache so a follow-up patch can flip the dispatch
// behind a `--kv-attn-type q8_0` opt-in without re-running the
// `supports_op` query.  Tracked in PROGRESS_SUPERTONIC.md
// "Deferred work".
bool backend_supports_q8_0_kv_flash_attn_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        // Same shape as the F16-K/V probe; only K/V dtype differs.
        // Q8_0 is a 32-element-per-block quantisation, so kv_len
        // must be a multiple of 32 to satisfy the live
        // `ggml_can_repeat` / row-stride invariants the GPU
        // dispatch requires.  The live call site has kv_len = 50;
        // we pick 32 here as the smallest multiple-of-Q8_0-block
        // that exercises the same `supports_op` switch.
        constexpr int head_dim = 64;
        constexpr int n_heads  = 4;
        constexpr int q_len    = 16;
        constexpr int kv_len   = 32;
        ggml_tensor * q  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32,  head_dim, q_len,  n_heads);
        ggml_tensor * k  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_Q8_0, head_dim, kv_len, n_heads);
        ggml_tensor * v  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_Q8_0, head_dim, kv_len, n_heads);
        ggml_tensor * op = ggml_flash_attn_ext(probe_ctx, q, k, v, nullptr,
                                               1.0f / (float) head_dim, 0.0f, 0.0f);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// round 3 — backend capability probe for Vulkan's
// `ggml_backend_vk_host_buffer_type()`.
//
// Vulkan exposes a host-visible, device-coherent buffer type
// that lets the CPU fill an input tensor without going through
// ggml-vulkan's internal staging buffer.  Wiring the actual
// upload path through that buffer is a per-engine refactor
// (input scratchpad allocator separate from the model gallocr);
// this round only adds the probe so the capability cache is
// primed for that follow-up.  The bench output surfaces the
// flag so operators can confirm the host-buffer-type path is
// available on their adapter before flipping the (future)
// `--vulkan-pinned-uploads` opt-in.
//
// Probe is trivial: succeeds iff the backend is Vulkan AND the
// device's `host_buffer_type` slot is non-null.  Routed through
// the registry API (`ggml_backend_get_device` +
// `ggml_backend_dev_host_buffer_type`) so it works under
// `GGML_BACKEND_DL=ON`; on backends that don't expose a host
// buffer type (CPU, Metal, OpenCL, …) the device-level slot
// returns null and we report unsupported.
bool backend_supports_pinned_host_buffer_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    if (!::tts_cpp::detail::backend_is_vulkan(backend)) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    return dev && ggml_backend_dev_host_buffer_type(dev) != nullptr;
}

// round 3 — backend capability probe for the BF16 K/V
// `FLASH_ATTN_EXT` variant.
//
// Vulkan's `GGML_OP_FLASH_ATTN_EXT` `supports_op` advertises
// BF16 K/V via the coopmat2-only path
// (`ggml-vulkan.cpp:GGML_OP_FLASH_ATTN_EXT` case branch around
// line 15257).  BF16 has the same per-element size as F16 (2
// bytes), so the upload bandwidth is identical, but BF16's
// wider exponent range (8 bits vs. F16's 5) avoids the
// occasional underflow on small attention scores that drives
// F16's ~0.2 % tolerance widening on the parity harness.
// On hardware with `cooperative_matrix2` (NVIDIA Ampere+, AMD
// RDNA3+) BF16 K/V is also faster than F16 K/V because the
// coopmat2 BF16 multiply-accumulate ops are dispatched at
// hardware-tensor-core throughput.
//
// Like the Q8_0 K/V probe, this round adds the probe + caches
// the result as a forward-compat capability; the live dispatch
// site isn't yet wired (a follow-up will gate `--kv-attn-type
// bf16` on the probe so the dispatch flips when the cache says
// the hardware accepts the op).
//
// Probe shape mirrors the F16-K/V probe with the K/V dtype set
// to `GGML_TYPE_BF16` — same `kv_len = 16` (BF16 row stride is
// `head_dim * 2` bytes, identical to F16).
bool backend_supports_bf16_kv_flash_attn_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        constexpr int head_dim = 64;
        constexpr int n_heads  = 4;
        constexpr int q_len    = 16;
        constexpr int kv_len   = 16;
        ggml_tensor * q  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32,  head_dim, q_len,  n_heads);
        ggml_tensor * k  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_BF16, head_dim, kv_len, n_heads);
        ggml_tensor * v  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_BF16, head_dim, kv_len, n_heads);
        ggml_tensor * op = ggml_flash_attn_ext(probe_ctx, q, k, v, nullptr,
                                               1.0f / (float) head_dim, 0.0f, 0.0f);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// follow-up — backend capability probe for the hot
// F16-weight `mul_mat` shape Supertonic dispatches every step.
//
// Mirror of `backend_supports_f16_kv_flash_attn_uncached`: the
// `use_f16_weights` auto-policy used to flip on `!backend_is_cpu`
// blindly, with no check that the resolved backend would accept the
// resulting `mul_mat(F16 weight, F32 activation) → F32` graph node
// for the shapes the audit identified as hot.  Every shipping GPU
// backend (CUDA / Metal / Vulkan / OpenCL) does support this combo,
// but a future debug-shim / partial-port backend that wires up
// `mul_mat` for F32-only would crash at first synth call when
// `f16_weights` was auto-enabled — exactly the failure mode the
// F16-K/V probe was added to prevent.
//
// Probe shape mirrors the vector-estimator attention W_query
// matmul (`[head_dim*n_heads = 256, in_dim = 256]` weight, F16
// storage; `[256, q_len = 16]` activation, F32; output F32),
// which is the most common F16-weight matmul site in the
// production graph (32 such matmuls per synth, 5-step schedule).
//
// Cost: one ggml_init + 3 tensor allocations + one supports_op
// call at load time.  Zero hot-path cost — memoised per
// `ggml_backend_t` by `cached_backend_supports_*` below.
bool backend_supports_f16_mul_mat_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        // Live shape from the vector-estimator attention W_query /
        // W_key / W_value matmul site.
        constexpr int head_dim = 64;
        constexpr int n_heads  = 4;
        constexpr int width    = head_dim * n_heads;  // 256
        constexpr int q_len    = 16;
        ggml_tensor * w  = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_F16, width, width);
        ggml_tensor * x  = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_F32, width, q_len);
        ggml_tensor * op = ggml_mul_mat(probe_ctx, w, x);
        ok = (op != nullptr) && ggml_backend_supports_op(backend, op);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

bool backend_supports_f16_src1_mul_mat_uncached(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params probe_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * probe_ctx = ggml_init(probe_params);
    if (!probe_ctx) return false;
    bool ok = false;
    try {
        constexpr int pointwise_width           = 512;
        constexpr int pointwise_frame_count     = 96;
        constexpr int pointwise_output_channels = 2048;
        ggml_tensor * activation = ggml_new_tensor_2d(
            probe_ctx, GGML_TYPE_F32, pointwise_width, pointwise_frame_count);
        ggml_tensor * f16_weight = ggml_new_tensor_2d(
            probe_ctx, GGML_TYPE_F16, pointwise_width, pointwise_output_channels);
        ggml_tensor * weight_as_second_operand =
            ggml_mul_mat(probe_ctx, activation, f16_weight);
        ok = (weight_as_second_operand != nullptr) &&
             ggml_backend_supports_op(backend, weight_as_second_operand);
    } catch (...) {
        ok = false;
    }
    ggml_free(probe_ctx);
    return ok;
}

// follow-up — process-wide capability-probe cache.
//
// Three sites probe the same `ggml_backend_t` for the same op
// support boolean: `load_supertonic_gguf` (LEAKY_RELU at backend
// resolution time), `Engine::Engine` and `supertonic_bench`'s
// `main` (F16-K/V flash-attn at auto-policy time).  Engine + bench
// life-cycles also call `load_supertonic_gguf` themselves, so the
// uncached probe set fires on average 2–3 times per backend per
// process.  On a CPU backend each probe costs ~1 µs (ggml_init +
// supports_op walks a small switch).  On Vulkan, `supports_op`
// inspects the device's pipeline state and may force coopmat
// shader specialisation lookup — measured ~50–200 µs on Adreno /
// llvmpipe / RADV in microbenchmarks.  Negligible per-probe but
// visible in cold-start traces, and the cache eliminates 100 % of
// the redundancy.
//
// Cache shape: `unordered_map<ggml_backend_dev_t, probe_results>`.
// Key is the backend's DEVICE, not the backend instance: every probe
// resolves through the device (`ggml_backend_supports_op` forwards to
// the device's supports_op), so capabilities are a per-device property,
// and devices are backend-registry singletons that live for the
// process. Keying by the transient `ggml_backend_t` handle was a real
// bug, not a space tradeoff: entries were never invalidated, so when a
// freed backend's heap address was recycled by a LATER backend of a
// DIFFERENT type, the stale entry replayed the old backend's
// capabilities — e.g. a CPU backend's fused_supertonic_ops=true onto a
// CUDA backend, which then aborted in ggml-cuda on the unimplemented
// GGML_OP_CONV_1D_DW_DIRECT (intermittent by allocator luck; hit
// on the qvac tts-ggml linux-x64 CUDA integration lane).  Test seam:
// `supertonic_clear_capability_cache` drops every entry — used by the
// unit test to verify the cache is hit on the second call.
//
// Thread-safety: guarded by a single std::mutex.  Hot path is
// load-time only, never the per-synth path, so contention is
// negligible.
struct backend_capabilities {
    bool native_leaky_relu;
    bool f16_kv_flash_attn;
    bool f16_mul_mat;
    // F16 weight accepted as mul_mat src1 (the conv-via-im2col orientation);
    // independent of f16_mul_mat, which probes the weight as src0.
    bool f16_src1_mul_mat;
    // follow-up — Q8_0 K/V flash-attn support. Probed
    // here as a forward-compat capability; the dispatch isn't yet
    // wired (see `backend_supports_q8_0_kv_flash_attn_uncached`'s
    // docstring + PROGRESS_SUPERTONIC.md "Deferred work").
    bool q8_0_kv_flash_attn;
    // round 3 — BF16 K/V flash-attn support. Probed
    // here as a forward-compat capability; the dispatch isn't yet
    // wired (see `backend_supports_bf16_kv_flash_attn_uncached`'s
    // docstring + PROGRESS_SUPERTONIC.md "Deferred work").  BF16
    // K/V is the wider-exponent alternative to F16 K/V — mostly
    // useful on Vulkan with cooperative_matrix2 support.
    bool bf16_kv_flash_attn;
    // round 3 — pinned-host-buffer-type availability.
    // True iff the backend is Vulkan AND
    // `ggml_backend_vk_host_buffer_type()` returns non-null.
    // Forward-compat — primes the cache for a future per-engine
    // input-scratchpad refactor that uses the host-pinned buffer
    // to skip ggml-vulkan's internal staging-buffer hop on the
    // per-step uploads.
    bool pinned_host_buffer;
    // True iff the backend implements the fused Supertonic ops (GGML_OP_CONV_1D_DW_DIRECT etc.)
    // (ggml-cpu / ggml-metal yes; ggml-vulkan / ggml-opencl no).  Gates the
    // fused-op fast paths vs the pure-GGML decomposition in the graph builders.
    bool fused_supertonic_ops;
};

inline std::mutex & capability_cache_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<ggml_backend_dev_t, backend_capabilities> & capability_cache() {
    static std::unordered_map<ggml_backend_dev_t, backend_capabilities> c;
    return c;
}
// Probe-call counter for the regression test in
// test_supertonic_capability_cache.cpp: each cached_backend_supports_*
// helper bumps the counter only when it actually invokes the
// uncached probe (i.e. on a cold cache).  The test asserts that
// the counter advances by exactly one across N consecutive
// cached_backend_supports_native_leaky_relu(b) calls on the same
// backend.
std::atomic<uint64_t> & capability_probe_call_counter() {
    static std::atomic<uint64_t> n{0};
    return n;
}

// Returns a `const &` to the cached entry.  The reference outlives
// the `lock_guard` because:
//   - `std::unordered_map` element references are NOT invalidated by
//     `insert` / `emplace` even when the table rehashes; only
//     iterators are.  (Standard guarantee, [unord.req.except].)
//   - `find` / `emplace` are the only mutators on this cache from
//     production code.  Production never `erase`s an entry and never
//     calls `clear()` — the cache lives for the duration of the
//     process.
//
// PR #18 reviewer (Omar) follow-up — UaF risk from test-only
// `clear()`:
// `supertonic_clear_capability_cache()` is a test seam exported for
// `test-supertonic-capability-cache` to drop every cached entry and
// re-exercise the cold-cache probe path.  If a test ever called
// `cached_backend_capabilities(b)` (capturing the returned `const
// &`) on thread A, then called `supertonic_clear_capability_cache()`
// on thread B WHILE thread A was still dereferencing the reference,
// the underlying element would be destroyed and thread A would
// observe a use-after-free.
//
// Today this is a no-op risk: every test runs single-threaded, the
// `clear` call is a single statement at the top of one test
// (`test_capability_cache_drop_then_repopulate`), and no production
// path reaches `clear`.  But the contract isn't enforced by the
// type system, so spelling it out here:
//   1. Production callers may hold the returned reference across
//      arbitrary subsequent `cached_backend_capabilities` calls for
//      DIFFERENT backends (insert-doesn't-invalidate-references).
//   2. Production callers MUST NOT keep the reference alive across
//      ANY `supertonic_clear_capability_cache` call (test code's
//      responsibility).
//   3. Multi-threaded callers must ensure no thread is dereferencing
//      a returned reference while another thread calls `clear`
//      (caller-side synchronisation; the lock here protects the
//      map structure during insert/find, NOT element lifetime).
//   4. If a future refactor adds a production-reachable `erase` or
//      `clear` path, this function should either return-by-value or
//      switch to `std::shared_ptr<const backend_capabilities>`
//      ownership.
const backend_capabilities & cached_backend_capabilities(ggml_backend_t backend) {
    // Device, not instance, is the cache identity (see the cache-shape
    // comment above). A null device never happens for a registry-created
    // backend; mapping it to the nullptr key keeps the function total.
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    std::lock_guard<std::mutex> lk(capability_cache_mu());
    auto & c = capability_cache();
    auto it = c.find(dev);
    if (it != c.end()) return it->second;
    capability_probe_call_counter().fetch_add(1, std::memory_order_relaxed);
    backend_capabilities caps;
    caps.native_leaky_relu   = backend_supports_native_leaky_relu(backend);
    caps.f16_kv_flash_attn   = backend_supports_f16_kv_flash_attn_uncached(backend);
    caps.f16_mul_mat         = backend_supports_f16_mul_mat_uncached(backend);
    caps.f16_src1_mul_mat    = backend_supports_f16_src1_mul_mat_uncached(backend);
    caps.q8_0_kv_flash_attn  = backend_supports_q8_0_kv_flash_attn_uncached(backend);
    caps.bf16_kv_flash_attn  = backend_supports_bf16_kv_flash_attn_uncached(backend);
    caps.pinned_host_buffer  = backend_supports_pinned_host_buffer_uncached(backend);
    caps.fused_supertonic_ops = backend_supports_fused_supertonic_ops(backend);
    return c.emplace(dev, caps).first->second;
}

// Backwards-compatible name kept for the in-tree callers that already
// reference it; routes through the cache.
bool backend_supports_f16_kv_flash_attn(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).f16_kv_flash_attn;
}

void set_env_if_unset(const char * name, const char * value) {
    if (std::getenv(name) != nullptr) return;
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// round 7 — pure-logic key-validator for the
// `apply_vulkan_env_overrides` ALL-OR-NOTHING contract.  Returns
// `true` (with `out_bad_key` populated) on the first key that
// doesn't start with `GGML_VK_`, `false` on success.  Split out
// so the public helper validates the entire map BEFORE touching
// any env var.
//
// Out-param + bool return (instead of returning `std::string`
// with empty-as-success) because an empty-string KEY is itself
// invalid input — a pure-string return would conflate "no bad
// key found" with "the bad key was the empty string".
bool find_invalid_vulkan_env_key(const std::map<std::string, std::string> & overrides,
                                 std::string & out_bad_key) {
    static const std::string prefix = "GGML_VK_";
    for (const auto & kv : overrides) {
        const std::string & key = kv.first;
        if (key.size() <= prefix.size() ||
            key.compare(0, prefix.size(), prefix) != 0) {
            out_bad_key = key;
            return true;
        }
    }
    return false;
}

void configure_supertonic_blas_threads_once() {
#if defined(TTS_CPP_USE_ACCELERATE)
    static const bool configured = [] {
        // The Supertonic CPU graphs already parallelize across GGML tasks.
        // A second worker pool for each small matmul hurts scaling.
        set_env_if_unset("VECLIB_MAXIMUM_THREADS", "1");
        return true;
    }();
    (void) configured;
#elif defined(TTS_CPP_USE_CBLAS)
    static const bool configured = [] {
        const bool openblas_threads_explicit = std::getenv("OPENBLAS_NUM_THREADS") != nullptr;
        set_env_if_unset("OPENBLAS_NUM_THREADS", "1");
        set_env_if_unset("MKL_NUM_THREADS", "1");
        set_env_if_unset("BLIS_NUM_THREADS", "1");
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
        // Setting the environment alone is too late after OpenBLAS has been
        // loaded: it retains its original worker count. Apply the same
        // default to the live runtime, preserving an explicit user setting.
        if (!openblas_threads_explicit && openblas_set_num_threads) {
            openblas_set_num_threads(1);
        }
#endif
        return true;
    }();
    (void) configured;
#endif
}

void print_supertonic_setup_hint() {
    fprintf(stderr,
            "Supertonic GGUFs are generated locally and intentionally ignored by git.\n"
            "Create the multilingual Supertonic 2 GGUF with:\n"
            "  bash scripts/setup-supertonic2.sh\n"
            "or create the English-only Supertonic GGUF with:\n"
            "  bash scripts/setup-supertonic2.sh --arch supertonic\n");
}

uint64_t next_supertonic_generation_id() {
    static std::atomic<uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
}

// Process-wide alive-set keyed on generation_id.  See
// supertonic_internal.h for the rationale; contract is local to the
// register_supertonic_alive / unregister_supertonic_alive /
// is_supertonic_alive triple defined further down at the
// detail-namespace scope (so the symbols match the header
// declarations and aren't accidentally hidden in this TU's anon
// namespace).
inline std::mutex & supertonic_alive_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_set<uint64_t> & supertonic_alive_ids() {
    static std::unordered_set<uint64_t> s;
    return s;
}

} // namespace

bool cpu_pointwise_accel_compiled() {
#if defined(TTS_CPP_USE_ACCELERATE) || defined(TTS_CPP_USE_CBLAS)
    return true;
#else
    return false;
#endif
}

void register_supertonic_alive(uint64_t generation_id) {
    std::lock_guard<std::mutex> lk(supertonic_alive_mu());
    supertonic_alive_ids().insert(generation_id);
}

void unregister_supertonic_alive(uint64_t generation_id) {
    std::lock_guard<std::mutex> lk(supertonic_alive_mu());
    supertonic_alive_ids().erase(generation_id);
}

bool is_supertonic_alive(uint64_t generation_id) {
    if (generation_id == 0) return false;
    std::lock_guard<std::mutex> lk(supertonic_alive_mu());
    return supertonic_alive_ids().find(generation_id) != supertonic_alive_ids().end();
}

namespace {

struct SupertonicTlSlot {
    std::recursive_mutex mtx;
    std::vector<SupertonicCacheRegistration *> caches;
    uint64_t last_generation = 0;
};

using CacheWorkers = std::vector<std::weak_ptr<SupertonicTlSlot>>;

struct SupertonicCacheRegistry {
    std::mutex mutex;
    std::unordered_map<uint64_t, CacheWorkers> workers;
};

SupertonicCacheRegistry & tl_registry() {
    static auto * registry = new SupertonicCacheRegistry();
    return *registry;
}

const std::shared_ptr<SupertonicTlSlot> & current_tl_slot() {
    thread_local const auto slot = std::make_shared<SupertonicTlSlot>();
    return slot;
}

void record_cache_worker(const std::shared_ptr<SupertonicTlSlot> & slot, uint64_t generation) {
    if (slot->last_generation == generation) return;
    auto & registry = tl_registry();
    const std::lock_guard<std::mutex> lock(registry.mutex);
    auto & workers = registry.workers[generation];
    workers.erase(std::remove_if(workers.begin(), workers.end(),
                                 [](const auto & worker) { return worker.expired(); }),
                  workers.end());
    const bool registered = std::any_of(workers.begin(), workers.end(),
        [&](const auto & worker) { return !worker.owner_before(slot) && !slot.owner_before(worker); });
    if (!registered) workers.push_back(slot);
    slot->last_generation = generation;
}

} // namespace

SupertonicCacheRegistration::SupertonicCacheRegistration(std::function<void(uint64_t)> release)
    : release_(std::move(release)), slot_(current_tl_slot().get()) {
    auto & slot = *static_cast<SupertonicTlSlot *>(slot_);
    std::lock_guard<std::recursive_mutex> lock(slot.mtx);
    slot.caches.push_back(this);
}

SupertonicCacheRegistration::~SupertonicCacheRegistration() {
    auto & slot = *static_cast<SupertonicTlSlot *>(slot_);
    std::lock_guard<std::recursive_mutex> lock(slot.mtx);
    auto & caches = slot.caches;
    caches.erase(std::remove(caches.begin(), caches.end(), this), caches.end());
    release_(0);
}

void release_supertonic_thread_local_caches(uint64_t generation) {
    CacheWorkers workers;
    {
        auto & registry = tl_registry();
        const std::lock_guard<std::mutex> lock(registry.mutex);
        const auto entry = registry.workers.find(generation);
        if (entry == registry.workers.end()) return;
        workers = std::move(entry->second);
        registry.workers.erase(entry);
    }
    for (const auto & worker : workers) {
        const auto slot = worker.lock();
        if (!slot) continue;
        const std::lock_guard<std::recursive_mutex> lock(slot->mtx);
        for (const auto * cache : slot->caches) cache->release_(generation);
    }
}

SupertonicSynthSlotLock::SupertonicSynthSlotLock(uint64_t generation) {
    const auto & slot = current_tl_slot();
    record_cache_worker(slot, generation);
    slot->mtx.lock();
    slot_ = slot.get();
}

SupertonicSynthSlotLock::~SupertonicSynthSlotLock() {
    if (slot_) {
        static_cast<SupertonicTlSlot *>(slot_)->mtx.unlock();
        slot_ = nullptr;
    }
}

// public forwarder for the F16-K/V flash-attn probe.
// Lets engine.cpp / supertonic_bench.cpp gate the auto-policy on
// the resolved backend's actual capability instead of the
// historical "any non-CPU backend" heuristic — saves a graph-build
// crash on backends that ship `flash_attn_ext` but reject the
// F16 K/V variant for the Supertonic shape.  See the inline probe
// `backend_supports_f16_kv_flash_attn_uncached` in this TU for
// the rationale.  Routes through `cached_backend_capabilities`
// (process-wide cache keyed by `ggml_backend_t`) so engine + bench
// + load trio doesn't re-run the probe three times for the same
// backend.
bool supertonic_backend_supports_f16_kv_flash_attn(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).f16_kv_flash_attn;
}

// follow-up — public forwarder for the F16-weight
// `mul_mat` probe.  Symmetric to the F16-K/V probe above; gates
// the `use_f16_weights` auto-policy in engine.cpp + bench so a
// backend that ships F16 storage but rejects F16 mul_mat for the
// hot vector-estimator attention shape doesn't crash at first
// synth call.  Cached.
bool supertonic_backend_supports_f16_mul_mat(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).f16_mul_mat;
}

bool supertonic_backend_supports_f16_src1_mul_mat(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).f16_src1_mul_mat;
}

// follow-up — public forwarder for the Q8_0 K/V
// flash-attn probe.  Forward-compat — primes the capability
// cache for a future `--kv-attn-type q8_0` opt-in (cuts K/V
// upload bandwidth ~2× on memory-bandwidth-bound mobile GPUs)
// without forcing the live dispatch through Q8_0 today.  See
// `backend_supports_q8_0_kv_flash_attn_uncached` for the
// rationale + the deferred-work entry in PROGRESS_SUPERTONIC.md.
bool supertonic_backend_supports_q8_0_kv_flash_attn(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).q8_0_kv_flash_attn;
}

// round 3 — public forwarder for the BF16 K/V flash-
// attn probe.  Forward-compat — primes the capability cache for
// a future `--kv-attn-type bf16` opt-in (BF16's wider exponent
// range avoids the F16 underflow on small attention scores
// without paying a 2× bandwidth cost).  Mostly useful on Vulkan
// devices that advertise `cooperative_matrix2` (NVIDIA Ampere+,
// AMD RDNA3+).  See `backend_supports_bf16_kv_flash_attn_uncached`
// for the rationale + the deferred-work entry in
// PROGRESS_SUPERTONIC.md.
bool supertonic_backend_supports_bf16_kv_flash_attn(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).bf16_kv_flash_attn;
}

// round 3 — public forwarder for the pinned-host-
// buffer-type probe.  Symmetric to the BF16 / Q8_0 K/V
// forwarders above; primes the capability cache with whether
// `ggml_backend_vk_host_buffer_type()` is callable on this
// backend so a future per-engine input-scratchpad refactor can
// gate the host-pinned upload path on the cached answer
// (avoids re-querying the Vulkan backend per synth step).
bool supertonic_backend_supports_pinned_host_buffer(ggml_backend_t backend) {
    return cached_backend_capabilities(backend).pinned_host_buffer;
}

// round 12 #5 — pinned-host-buffer input allocator.
//
// Implementation strategy:
//
//   1. Defensive null-check (callers in error-handler paths can
//      hand us a half-constructed model with `.backend == nullptr`
//      or a stale ctx pointer).  Either case → `nullptr`.
//
//   2. Probe-gated dispatch.  We reuse the round-3 capability
//      probe `supertonic_backend_supports_pinned_host_buffer`
//      so the wired cache builds can also call the probe
//      independently (e.g. to decide whether to even create the
//      input_ctx).  The cache itself is process-wide so the
//      lookup is constant-time after the first cold miss.
//
//   3. `ggml_backend_alloc_ctx_tensors_from_buft(ctx, host_buft)`
//      walks every tensor in `input_ctx`, allocates one
//      contiguous buffer from `host_buft` big enough to hold
//      all of them, and binds each tensor to its slot in that
//      buffer.  Returns the buffer (owned by caller) or
//      `nullptr` on alloc failure (e.g. BAR memory exhausted —
//      rare; caller falls back to gallocr's default-buft path
//      which uses device memory + staging).
//
// On the dev rig (RTX 5090 + 128 GB host RAM), the host buffer
// for a typical (L=20, text_len=24) synth is ~80 KB total —
// trivial vs the multi-GB device buffers gallocr would have
// otherwise produced, but the saving is on the per-step uploads
// where each `ggml_backend_tensor_set` skips one staging-buffer
// memcpy on the way to BAR memory.
ggml_backend_buffer_t try_alloc_inputs_in_pinned_host_buffer(
    const supertonic_model & model,
    ggml_context * input_ctx) {
    if (model.backend == nullptr || input_ctx == nullptr) {
        return nullptr;
    }
    // Probe — bypasses any Vulkan-symbol dependency on backends
    // that don't ship one (CPU, Metal, OpenCL, accel, BLAS...).
    if (!supertonic_backend_supports_pinned_host_buffer(model.backend)) {
        return nullptr;
    }
    // Resolve the host-pinned buffer type through the registry API
    // (`ggml_backend_dev_host_buffer_type`) so the call links under
    // `GGML_BACKEND_DL=ON`.  Same value the legacy
    // `ggml_backend_vk_host_buffer_type()` returns, sourced from the
    // device-level slot instead of the per-backend static entry.
    ggml_backend_dev_t dev = ggml_backend_get_device(model.backend);
    ggml_backend_buffer_type_t host_buft =
        dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (host_buft == nullptr) {
        // Probe said yes but the device slot now returns null —
        // defensive race against a backend that lost the capability
        // between probe and call.  Fall back to nullptr; caller uses
        // gallocr's default path.
        return nullptr;
    }
    // Allocates one buffer big enough to hold every tensor in
    // `input_ctx` AND binds each tensor to its slot.  Caller owns
    // the returned buffer.  Returns nullptr on BAR exhaustion
    // (extremely rare) — caller falls through.
    return ggml_backend_alloc_ctx_tensors_from_buft(input_ctx, host_buft);
}

// round 13 #1 — input-scratchpad allocator that
// consolidates the round-12 boilerplate.  See the docstring on
// the declaration in supertonic_internal.h for the contract.
//
// Implementation:
//   1. Defensive null-checks first.  These cover error-handler
//      paths where the caller hands us a half-constructed state.
//   2. Try pinned-host via `try_alloc_inputs_in_pinned_host_buffer`.
//      Returns on success.
//   3. Fall back to `ggml_backend_alloc_ctx_tensors`.  This
//      allocates from the backend's default buffer type, which
//      on Vulkan is device-local memory (with the usual staging
//      hop per `ggml_backend_tensor_set`); on CPU it's host
//      memory directly.  Same correctness as pre-round-12.
//   4. On BOTH failing, throw with a message including the
//      cache name so operators can correlate the failure with a
//      specific cache rebuild site.
ggml_backend_buffer_t alloc_input_scratchpad_or_throw(
    const supertonic_model & model,
    ggml_context * input_ctx,
    const char * cache_name) {
    if (cache_name == nullptr) {
        throw std::runtime_error(
            "supertonic: alloc_input_scratchpad_or_throw: cache_name is null "
            "(caller-bug: pass a string literal naming the cache)");
    }
    if (model.backend == nullptr) {
        throw std::runtime_error(
            std::string("supertonic: ") + cache_name +
            ": cannot allocate input scratchpad without a backend "
            "(model.backend is null)");
    }
    if (input_ctx == nullptr) {
        throw std::runtime_error(
            std::string("supertonic: ") + cache_name +
            ": cannot allocate input scratchpad with a null ggml_context");
    }
    // First try pinned-host (Vulkan-only).  Round 12 #5 already
    // returns nullptr cleanly on CPU / Metal / OpenCL / etc.
    ggml_backend_buffer_t buf =
        try_alloc_inputs_in_pinned_host_buffer(model, input_ctx);
    if (buf) return buf;
    // Fall back to default backend buffer.  Same correctness as
    // pre-round-12; just one staging hop per upload on Vulkan.
    buf = ggml_backend_alloc_ctx_tensors(input_ctx, model.backend);
    if (buf) return buf;
    // Both failed — this is a system-level resource issue (BAR
    // exhaustion AND device-memory exhaustion).  Loud failure so
    // the operator's logs surface the cache that ran out of room.
    throw std::runtime_error(
        std::string("supertonic: ") + cache_name +
        ": failed to allocate input scratchpad "
        "(both pinned-host and default-backend paths returned null)");
}

// round 3 — multi-device Vulkan auto-pick policy.
//
// Pure logic — no Vulkan symbols touched here.  The Vulkan-only
// wrapper (`init_supertonic_backend`'s `#ifdef GGML_USE_VULKAN`
// branch) calls `ggml_backend_vk_get_device_memory()` per device
// to build the `free_vram_per_device` list, then dispatches into
// this helper.  Splitting the policy from the plumbing means the
// behaviour matrix is testable on CPU with synthetic inputs (see
// test_supertonic_vulkan_device_select.cpp).
//
// See the docstring on the declaration in supertonic_internal.h
// for the behaviour matrix.
int resolve_vulkan_device_index(int requested,
                                const std::vector<size_t> & free_vram_per_device,
                                const std::vector<bool> & is_uma_per_device) {
    const int dev_count = (int) free_vram_per_device.size();
    if (dev_count <= 0) {
        throw std::runtime_error(
            "supertonic: cannot resolve --vulkan-device against an empty "
            "device list (no Vulkan adapter visible)");
    }
    // Round-12 caller-bug guard.  When `is_uma_per_device` is
    // non-empty its length MUST match `free_vram_per_device`;
    // otherwise we'd be reading off the end of one of the
    // vectors below.  Empty (the default) is fine — falls through
    // to the round-3 policy.
    if (!is_uma_per_device.empty() &&
        is_uma_per_device.size() != free_vram_per_device.size()) {
        throw std::runtime_error(
            "supertonic: is_uma_per_device.size()=" +
            std::to_string(is_uma_per_device.size()) +
            " must equal free_vram_per_device.size()=" +
            std::to_string(free_vram_per_device.size()) +
            " when non-empty");
    }
    // Reserved-future negative value — fail loud instead of
    // silently treating as 0 (would mask a CLI typo).
    if (requested < -1) {
        throw std::runtime_error(
            "supertonic: --vulkan-device " + std::to_string(requested) +
            " is reserved (only -1 means auto-pick)");
    }
    // Auto-pick.
    if (requested == -1) {
        // Round-12: when UMA flags are available AND at least
        // one discrete device exists, restrict the argmax to
        // the discrete subset.  Discrete-only argmax preserves
        // round-3's tie-break (lower index) within the subset.
        //
        // `is_uma_per_device.empty()` is the round-3 path —
        // unchanged behaviour for every caller that hasn't yet
        // wired the UMA flag list.
        //
        // ASSUMPTION (PR #18 review): `is_uma_per_device[i]` is
        // populated from `ggml_backend_dev_get_props().type`
        // mapped through `GGML_BACKEND_DEVICE_TYPE_IGPU / _CPU /
        // _ACCEL` → UMA, otherwise → discrete.  This is correct
        // on every test-matrix entry we have (RTX 5090 + AMD
        // RADV iGPU, single-discrete-only, single-UMA-only,
        // all-UMA, multi-discrete).  Edge case that can silently
        // mis-classify: a discrete adapter whose driver
        // mis-reports its type as `_IGPU` (some Thunderbolt eGPU
        // configurations; some ARM SoC dGPU paths).  On such a
        // rig:
        //   - the discrete is flagged UMA → excluded from the
        //     discrete-subset argmax;
        //   - if every other visible adapter is also flagged UMA,
        //     `any_discrete == false` and we fall through to the
        //     round-3 all-device argmax → discrete still picked
        //     by `free_vram` (correct outcome by coincidence).
        //   - if the rig also has a TRUE UMA iGPU with more
        //     reported "free VRAM" (system RAM), the round-12
        //     bias prefers the iGPU over the mis-classified
        //     discrete → silent regression vs. round 3.  Operator
        //     escape hatch: `--vulkan-device N` is UMA-agnostic
        //     (passes through unchanged below) so an explicit
        //     index always wins.  `--vulkan-perf-logger` exposes
        //     the chosen device in the bench JSON for
        //     post-mortem diagnosis.
        //   - Future hardening: add a "free-VRAM ceiling" filter
        //     (e.g. UMA reports system-RAM-scale numbers; a
        //     discrete reporting > 256 GB is implausible and can
        //     be heuristically re-classified).  Out-of-scope for
        //; tracked in
        //     `aiDocs/PLAN_VULKAN_NEXT_ROUNDS.md`.
        if (!is_uma_per_device.empty()) {
            bool any_discrete = false;
            for (bool u : is_uma_per_device) {
                if (!u) { any_discrete = true; break; }
            }
            if (any_discrete) {
                // argmax over the discrete subset; ties → lower
                // index.  Manual loop instead of max_element +
                // predicate because we need the ORIGINAL index
                // (not the subset's local index).
                int best_idx = -1;
                size_t best_free = 0;
                for (int i = 0; i < dev_count; ++i) {
                    if (is_uma_per_device[(size_t) i]) continue;
                    if (best_idx == -1 || free_vram_per_device[(size_t) i] > best_free) {
                        best_idx  = i;
                        best_free = free_vram_per_device[(size_t) i];
                    }
                }
                return best_idx;  // can't be -1; any_discrete == true
            }
            // Fall through: all-UMA → round-3 argmax over all.
        }
        // Round-3 path: argmax(free VRAM); ties → lower index.
        // std::max_element returns the first iterator that
        // compares equal under `<` so the tie-breaking rule is
        // implicit in the std::less<> default.
        const auto it = std::max_element(free_vram_per_device.begin(),
                                         free_vram_per_device.end());
        return (int) std::distance(free_vram_per_device.begin(), it);
    }
    // Explicit index — range-check.  UMA-agnostic (operator-
    // pinned index always wins, regardless of device type).
    if (requested >= dev_count) {
        throw std::runtime_error(
            "supertonic: --vulkan-device " + std::to_string(requested) +
            " out of range (visible adapters: " +
            std::to_string(dev_count) + ")");
    }
    return requested;
}

// Test seam — drops every cached entry so the regression test in
// `test_supertonic_capability_cache.cpp` can verify the cache is
// hit on the second call (the cold-cache call bumps the probe
// counter; subsequent calls don't until the cache is cleared).
// Not part of the supported public API; the symbol is exported
// only for the in-process test harness and not declared in the
// `supertonic_internal.h` header for external consumers.
void supertonic_clear_capability_cache() {
    std::lock_guard<std::mutex> lk(capability_cache_mu());
    capability_cache().clear();
}

// Test seam — exposes the cold-cache probe call counter so the
// regression test can assert the cache short-circuits the
// uncached path on a hit.  Returns the counter's *current* value,
// which the caller compares before / after `cached_backend_*`
// calls to verify zero increments on a hot cache.
uint64_t supertonic_capability_probe_call_count() {
    return capability_probe_call_counter().load(std::memory_order_relaxed);
}

// round 7 — Vulkan env-var passthrough.
//
// ALL-OR-NOTHING: validate every key starts with `GGML_VK_`
// BEFORE touching the environment.  An operator-config typo like
// `GMML_VK_PREFER_HOST_MEMORY` throws cleanly without leaving the
// env in a half-applied state where the good entries took effect
// but the bad one didn't.  Empty map is a no-op (regression-
// guarded by `test_empty_map_is_noop`).
//
// `set_env_if_unset` semantics: an operator-set env var (already
// present in the environment when this is called) WINS over the
// EngineOptions override.  Lets a debugging operator force-disable
// a setting from the shell without recompiling, while still
// letting the production EngineOptions configuration set the same
// knob in the absence of a shell override.
void apply_vulkan_env_overrides(const std::map<std::string, std::string> & overrides) {
    if (overrides.empty()) return;
    std::string bad;
    if (find_invalid_vulkan_env_key(overrides, bad)) {
        throw std::runtime_error(
            "supertonic: invalid Vulkan env-var override key '" + bad +
            "' — keys must start with 'GGML_VK_' (operator-config typo guard)");
    }
    for (const auto & kv : overrides) {
        set_env_if_unset(kv.first.c_str(), kv.second.c_str());
    }
}

// round 7 — voice ttl/dp host cache.
//
// Implementation matches the contract documented on the struct
// declaration in supertonic_internal.h.  Inlines the
// `read_tensor_f32` body (defined in supertonic_engine.cpp, not
// linkable from here) — three lines, zero abstraction cost.
const voice_host_cache::entry &
voice_host_cache::get_or_load(const std::string & voice_name,
                              ggml_tensor * ttl_tensor,
                              ggml_tensor * dp_tensor) {
    auto it = by_name_.find(voice_name);
    if (it != by_name_.end()) {
        // Cache HIT: return the existing entry without touching
        // the GGML tensors.  Caller may legally pass nullptr for
        // ttl/dp on a hit (see test_second_load_hits_cache).
        return it->second;
    }
    if (!ttl_tensor || !dp_tensor) {
        throw std::runtime_error(
            "voice_host_cache: cache miss for voice '" + voice_name +
            "' but ttl/dp tensor is null (Engine::Impl bug — voices.find() should "
            "have validated the voice before this call)");
    }
    entry e;
    e.ttl.resize((size_t) ggml_nelements(ttl_tensor));
    ggml_backend_tensor_get(ttl_tensor, e.ttl.data(), 0, ggml_nbytes(ttl_tensor));
    e.dp.resize((size_t) ggml_nelements(dp_tensor));
    ggml_backend_tensor_get(dp_tensor, e.dp.data(), 0, ggml_nbytes(dp_tensor));
    auto inserted = by_name_.emplace(voice_name, std::move(e));
    return inserted.first->second;
}

void voice_host_cache::clear() {
    by_name_.clear();
}

size_t voice_host_cache::size() const {
    return by_name_.size();
}

// Phase 2A — hot-weight predicate.
//
// Returns true for source names that should be materialised as
// F16 on a non-CPU backend when `model.use_f16_weights` is set.
// See the docstring on `should_materialise_f16_weight` in
// supertonic_internal.h for the full roster + test references.
//
// Implementation rules:
//   - String matching uses explicit suffix / contains checks; no
//     regex (the predicate runs once per GGUF tensor at load time,
//     not on the hot path, but we still want it cheap + audit-
//     friendly).
//   - Pre-transposed `__T` companions are excluded (the original
//     gets materialised; the companion lives separately).
//   - Bias / norm-weight / γ tensors are excluded by suffix.
//   - Embedding tables and small fixed-shape per-channel vectors
//     are excluded by name fragment.
bool should_materialise_f16_weight(const std::string & source_name) {
    if (source_name.empty()) return false;

    auto ends_with = [&](const std::string & suffix) {
        return source_name.size() >= suffix.size() &&
               std::equal(suffix.rbegin(), suffix.rend(), source_name.rbegin());
    };
    auto contains = [&](const std::string & frag) {
        return source_name.find(frag) != std::string::npos;
    };

    // Bias / scale / shift / γ — always cold.  Catches both
    // `*.bias` and bias-like `linear.bias` substrings the audit
    // explicitly negative-tested against.
    if (ends_with(".bias"))                  return false;
    if (contains(".linear.bias"))            return false;
    if (contains(".norm.norm.weight"))       return false;
    if (contains(".norm.norm.bias"))         return false;
    if (ends_with(".gamma"))                 return false;
    if (contains(".char_embedder.weight"))   return false;
    if (contains(".emb_rel_k"))              return false;
    if (contains(".emb_rel_v"))              return false;
    if (contains("normalizer.scale"))        return false;
    if (contains("PRelu_"))                  return false;
    if (contains(".dwconv."))                return false;
    if (contains(".attn.theta"))             return false;
    // Pre-transposed companions (F6) are stored separately; the
    // original goes through this predicate normally.  The `__T`
    // suffix tags them.
    if (ends_with("__T"))                    return false;
    // Negative trap (test_supertonic_f16_weights.cpp covers this):
    // a bias-like suffix could otherwise sneak through if it has
    // a digit suffix that happens to match `_NNNN` below.
    if (contains("MatMul_") && ends_with("_bias")) return false;

    // Positive list:
    //
    //  - vector_estimator attention matmuls: `onnx::MatMul_NNNN`
    //    where NNNN is the per-group / per-attention-site ID.
    //    Cover-all by the `onnx::MatMul_` substring inside the
    //    `vector_estimator:` namespace.
    //  - vector_estimator convnext pwconv1/2: anything ending in
    //    `.pwconv1.weight` or `.pwconv2.weight`.
    //  - vocoder convnext pwconv1/2 + head linear: same suffix
    //    convention.
    //  - text-encoder linears: `text_encoder:onnx::MatMul_` and
    //    the FFN `conv_1.weight` / `conv_2.weight`.
    const bool ve  = source_name.rfind("vector_estimator:", 0) == 0;
    const bool voc = source_name.rfind("vocoder:", 0) == 0;
    const bool tex = source_name.rfind("text_encoder:", 0) == 0;
    if (!ve && !voc && !tex) return false;

    if (contains("onnx::MatMul_")) {
        // Reject `onnx::MatMul_` followed by an empty / non-digit
        // tail (audit test edge case: `"vector_estimator:onnx::MatMul_"`).
        const size_t pos = source_name.find("onnx::MatMul_");
        if (pos != std::string::npos) {
            const std::string tail = source_name.substr(pos + 13);
            if (tail.empty()) return false;
            // First char of tail must be a digit; otherwise it's
            // a name like `MatMul_bias_3101` which is a manufactured
            // negative.  See predicate-negatives test.
            if (!(tail[0] >= '0' && tail[0] <= '9')) return false;
        }
        return true;
    }
    if (ends_with(".pwconv1.weight")) return true;
    if (ends_with(".pwconv2.weight")) return true;
    if (ends_with(".head.layer1.net.weight")) return true;
    if (ends_with(".head.layer2.weight"))     return true;
    if (contains(".conv_1.weight")) return true;
    if (contains(".conv_2.weight")) return true;

    return false;
}

// round 6 — 2-arg overload.
//
// Two-stage decision:
//
//   1. If any non-empty entry in `extra_deny_substrings` is a
//      substring of `source_name`, return `false` immediately.
//      Operator-supplied deny patterns short-circuit the curated
//      allow-list (they're meant to FORCE F32 even for tensors
//      the curated path would have promoted).
//
//   2. Otherwise, forward to the 1-arg version (curated allow-
//      list).
//
// Empty deny-list → behaviour identical to the 1-arg version
// (zero behaviour change for every existing call site that
// passes the default empty list).
//
// Empty strings inside the deny-list are SKIPPED on purpose:
// substring `""` would otherwise match every name and silently
// disable F16 weights for the entire model, which is almost
// certainly an operator typo (e.g. trailing comma in a config
// file producing an empty entry).  Surfacing the typo via a
// loud warning would be nicer, but `should_materialise_f16_weight`
// is a pure predicate with no logging hook; the defensive skip
// keeps the predicate honest while a higher-layer config
// validator can warn separately if desired.
bool should_materialise_f16_weight(const std::string & source_name,
                                   const std::vector<std::string> & extra_deny_substrings) {
    if (source_name.empty()) return false;
    for (const std::string & pattern : extra_deny_substrings) {
        if (pattern.empty()) continue;  // defensive skip
        if (source_name.find(pattern) != std::string::npos) {
            return false;
        }
    }
    return should_materialise_f16_weight(source_name);
}

// Thread-local dispatch flags consulted by the GGML graph builders to
// pick between the CBLAS-backed `ggml_custom_4d` fast paths (CPU only)
// and the portable pure-GGML fallbacks (any backend).  See the
// supertonic_op_dispatch_scope comment in supertonic_internal.h.
//
// `g_supertonic_use_native_leaky_relu` carries the
// resolved-backend's `LEAKY_RELU` capability into the
// `leaky_relu_portable_ggml` helper.  Defaults to `true` so the
// historical CPU-only path keeps using the fused builtin even when no
// scope is active (matches `g_supertonic_use_cpu_custom_ops`'s default
// rationale).
namespace {
thread_local bool g_supertonic_use_cpu_custom_ops    = true;
thread_local bool g_supertonic_use_f16_attn          = false;
thread_local bool g_supertonic_use_native_leaky_relu = true;
// Defaults to false (pure-GGML) so a helper called outside any dispatch scope
// never emits a backend-unsupported fused supertonic op.
thread_local bool g_supertonic_use_fused_supertonic_ops = false;
// Small-output-dim mul_mat-miscompute flag. Defaults to false so a builder outside
// any dispatch scope emits a plain ggml_mul_mat; only the broken backend flips it on.
thread_local bool g_supertonic_mulmat_needs_pad = false;
// Fused channel layer-norm parity flag; false outside any dispatch scope so a
// stray builder emits the stock chain.
thread_local bool g_supertonic_use_fused_layer_norm = false;
// round 4 — current K/V flash-attn dispatch dtype.
// Defaults to f32 so a graph builder called outside any
// `supertonic_op_dispatch_scope` doesn't accidentally take the
// F16/BF16/Q8_0 path (matches the model's default value).
thread_local kv_attn_dtype g_supertonic_kv_attn_type  = kv_attn_dtype::f32;
}

bool supertonic_use_cpu_custom_ops() {
    return g_supertonic_use_cpu_custom_ops;
}

bool supertonic_use_f16_attn() {
    return g_supertonic_use_f16_attn;
}

bool supertonic_use_native_leaky_relu() {
    return g_supertonic_use_native_leaky_relu;
}

bool supertonic_use_fused_supertonic_ops() {
    return g_supertonic_use_fused_supertonic_ops;
}

bool supertonic_mulmat_needs_pad() {
    return g_supertonic_mulmat_needs_pad;
}

bool supertonic_use_fused_layer_norm() {
    return g_supertonic_use_fused_layer_norm;
}
kv_attn_dtype supertonic_kv_attn_type() {
    return g_supertonic_kv_attn_type;
}

supertonic_op_dispatch_scope::supertonic_op_dispatch_scope(const supertonic_model & model)
    : prev_use_cpu_custom_ops(g_supertonic_use_cpu_custom_ops),
      prev_use_f16_attn(g_supertonic_use_f16_attn),
      prev_use_native_leaky_relu(g_supertonic_use_native_leaky_relu),
      prev_use_fused_supertonic_ops(g_supertonic_use_fused_supertonic_ops),
      prev_mulmat_needs_pad(g_supertonic_mulmat_needs_pad),
      prev_use_fused_layer_norm(g_supertonic_use_fused_layer_norm),
      prev_kv_attn_type(g_supertonic_kv_attn_type) {
    // The CPU custom-op fast paths (CBLAS sgemm, fused depthwise/layernorm,
    // tail update) read their weight args as raw F32, so they cannot consume
    // block-quantized (Q4_0/Q8_0) weights — doing so reinterprets the packed
    // blocks as floats (SIGBUS / garbage).  `SUPERTONIC_DISABLE_CPU_CUSTOM_OPS`
    // forces the pure-GGML decomposition instead, whose mul_mat/get_rows
    // dequantize in-op.  Lets a CPU-only box validate quantized GGUFs (which
    // otherwise only run on GPU/Metal backends).
    static const bool disable_cpu_custom_ops =
        std::getenv("SUPERTONIC_DISABLE_CPU_CUSTOM_OPS") != nullptr;
    g_supertonic_use_cpu_custom_ops       = model.backend_is_cpu &&
                                            cpu_pointwise_accel_compiled() &&
                                            !disable_cpu_custom_ops;
    g_supertonic_use_f16_attn             = model.use_f16_attn;
    g_supertonic_use_native_leaky_relu    = model.use_native_leaky_relu;
    g_supertonic_use_fused_supertonic_ops = model.backend_supports_fused_supertonic_ops;
    g_supertonic_mulmat_needs_pad         = model.mulmat_needs_pad;
    g_supertonic_use_fused_layer_norm     = model.backend_supports_fused_supertonic_ops &&
                                            !model.backend_is_vk;
    g_supertonic_kv_attn_type             = model.kv_attn_type;
}

supertonic_op_dispatch_scope::~supertonic_op_dispatch_scope() {
    g_supertonic_use_cpu_custom_ops       = prev_use_cpu_custom_ops;
    g_supertonic_use_f16_attn             = prev_use_f16_attn;
    g_supertonic_use_native_leaky_relu    = prev_use_native_leaky_relu;
    g_supertonic_use_fused_supertonic_ops = prev_use_fused_supertonic_ops;
    g_supertonic_mulmat_needs_pad         = prev_mulmat_needs_pad;
    g_supertonic_use_fused_layer_norm     = prev_use_fused_layer_norm;
    g_supertonic_kv_attn_type             = prev_kv_attn_type;
}

// round 4 — pure-logic resolver for the multi-dtype
// K/V dispatch policy.  Implementation matches the behaviour
// matrix documented on the declaration in supertonic_internal.h.
//
// Out-of-range inputs throw to surface CLI typos loudly; probe-
// rejected explicit requests fall back to f32 silently (same
// "advisory probes" pattern as the round-1 use_f16_attn auto-
// policy fallback).
kv_attn_dtype resolve_kv_attn_type(int requested,
                                   bool legacy_use_f16_attn,
                                   bool backend_supports_f16,
                                   bool backend_supports_bf16,
                                   bool backend_supports_q8_0,
                                   bool * out_was_downgraded) {
    if (out_was_downgraded) *out_was_downgraded = false;
    if (requested < -1 || requested > 3) {
        throw std::runtime_error(
            "supertonic: --kv-attn-type " + std::to_string(requested) +
            " out of range (valid: -1=auto, 0=f32, 1=f16, 2=bf16, 3=q8_0)");
    }
    switch (requested) {
        case -1:  // auto
            // No downgrade flag — operator didn't ask for a
            // specific dtype, so falling back to f32 is the
            // auto-policy doing its job, not a surprise.
            if (legacy_use_f16_attn && backend_supports_f16) return kv_attn_dtype::f16;
            return kv_attn_dtype::f32;
        case 0:   // f32 forced
            return kv_attn_dtype::f32;
        case 1:   // f16 forced (probe-gated fallback)
            if (backend_supports_f16) return kv_attn_dtype::f16;
            if (out_was_downgraded) *out_was_downgraded = true;
            return kv_attn_dtype::f32;
        case 2:   // bf16 forced (probe-gated fallback)
            if (backend_supports_bf16) return kv_attn_dtype::bf16;
            if (out_was_downgraded) *out_was_downgraded = true;
            return kv_attn_dtype::f32;
        case 3:   // q8_0 forced (probe-gated fallback)
            if (backend_supports_q8_0) return kv_attn_dtype::q8_0;
            if (out_was_downgraded) *out_was_downgraded = true;
            return kv_attn_dtype::f32;
        default:
            // Unreachable — the range check above covers every
            // valid request.  Defensive throw in case the switch
            // is extended without updating the range check.
            throw std::runtime_error("supertonic: resolve_kv_attn_type unreachable");
    }
}

// ---------------------------------------------------------------------
// Phase 2D — `SUPERTONIC_PROFILE_CSV` machine-readable timing emitter.
//
// Implementation lives here (in `supertonic_gguf.cpp`) rather than a
// dedicated TU because:
//   - the supertonic library already pulls this file in unconditionally
//     (load_supertonic_gguf is the public entry point).
//   - the file-local state (FILE *, mutex, env-probe latch) doesn't
//     need to be shared across TUs.
//
// Storage model:
//   - One `FILE *` opened at "first record after path set" time.
//   - A mutex guards record / flush / set_path so the emitter is
//     safe to call from any thread (the rest of the engine is
//     single-threaded per model, but tests may spawn helpers).
//   - The env var `SUPERTONIC_PROFILE_CSV` is probed lazily on the
//     first `record` / `enabled` call after process start; tests
//     override via `set_path(PATH)` which bypasses the env probe.
//
// Schema (matches the contract in
// `test_supertonic_profile_csv.cpp`):
//
//   stage,island,step,wall_ms,unix_us
//
// The header row is written once, lazily, the first time we open
// a new file that's empty.  Re-opening the same path appends, so
// long-running bench harnesses can record many synths without
// stomping their header / data.
namespace {

struct profile_csv_state {
    std::mutex   mu;
    std::FILE *  fp = nullptr;
    std::string  path;
    bool         env_checked = false;
};

profile_csv_state & profile_csv() {
    static profile_csv_state s;
    return s;
}

void profile_csv_close_locked(profile_csv_state & s) {
    if (s.fp) {
        std::fclose(s.fp);
        s.fp = nullptr;
    }
    s.path.clear();
}

void profile_csv_open_locked(profile_csv_state & s, const std::string & path) {
    // Append mode so multiple sessions can share one CSV.
    // We only write the header when the file is empty (fresh).
    bool need_header = false;
    {
        std::FILE * probe = std::fopen(path.c_str(), "rb");
        if (probe) {
            std::fseek(probe, 0, SEEK_END);
            const long sz = std::ftell(probe);
            need_header = (sz == 0);
            std::fclose(probe);
        } else {
            need_header = true;
        }
    }
    s.fp = std::fopen(path.c_str(), "ab");
    if (!s.fp) return; // open failure → emitter stays disabled
    s.path = path;
    if (need_header) {
        std::fprintf(s.fp, "stage,island,step,wall_ms,unix_us\n");
        std::fflush(s.fp);
    }
}

void profile_csv_atexit_flush() {
    // Best-effort flush + close on normal process exit; if the
    // bench harness segfaults we lose buffered rows but that's
    // the same trade-off any FILE *-based logger makes.
    profile_csv_state & s = profile_csv();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.fp) {
        std::fflush(s.fp);
        std::fclose(s.fp);
        s.fp = nullptr;
    }
}

void profile_csv_probe_env_locked(profile_csv_state & s) {
    if (s.env_checked) return;
    s.env_checked = true;
    const char * env = std::getenv("SUPERTONIC_PROFILE_CSV");
    if (env && *env) {
        profile_csv_open_locked(s, env);
        // Register an atexit hook the first time we open via the
        // env var.  Tests that flip the path via `_set_path` get
        // the flush via their explicit teardown call instead;
        // they don't need an atexit because the unit harness
        // explicitly cleans up.
        std::atexit(profile_csv_atexit_flush);
    }
}

} // namespace

bool supertonic_profile_csv_enabled() {
    profile_csv_state & s = profile_csv();
    std::lock_guard<std::mutex> lk(s.mu);
    profile_csv_probe_env_locked(s);
    return s.fp != nullptr;
}

void supertonic_profile_csv_record(const char * stage, const char * island,
                                   int step, double wall_ms) {
    profile_csv_state & s = profile_csv();
    std::lock_guard<std::mutex> lk(s.mu);
    profile_csv_probe_env_locked(s);
    if (!s.fp) return;
    // Wall clock in microseconds-since-epoch so the CSV is sortable
    // across separate bench harness invocations.  `steady_clock`
    // would be cheaper but isn't comparable across processes; the
    // CSV is post-analysed not perf-critical.
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const long long unix_us =
        std::chrono::duration_cast<std::chrono::microseconds>(now).count();
    std::fprintf(s.fp, "%s,%s,%d,%.3f,%lld\n",
                 stage ? stage : "",
                 island ? island : "",
                 step,
                 wall_ms,
                 unix_us);
}

void supertonic_profile_csv_flush() {
    profile_csv_state & s = profile_csv();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.fp) std::fflush(s.fp);
}

void supertonic_profile_csv_set_path(const char * path) {
    profile_csv_state & s = profile_csv();
    std::lock_guard<std::mutex> lk(s.mu);
    profile_csv_close_locked(s);
    // Latch the env probe even when the caller passes nullptr so
    // that a subsequent enabled()/record() call doesn't accidentally
    // re-pick-up the env var after the test asked us to disable.
    s.env_checked = true;
    if (path && *path) {
        profile_csv_open_locked(s, path);
    }
}

ggml_tensor * require_tensor(const supertonic_model & model, const std::string & name) {
    ggml_tensor * t = get_tensor_or_null(model, name);
    if (!t) throw std::runtime_error("missing tensor: " + name);
    return t;
}

ggml_tensor * require_source_tensor(const supertonic_model & model, const std::string & source_name) {
    auto it = model.source_tensors.find(source_name);
    if (it == model.source_tensors.end() || !it->second) {
        throw std::runtime_error("missing source tensor: " + source_name);
    }
    return it->second;
}

ggml_tensor * try_source_tensor(const supertonic_model & model, const std::string & source_name) {
    auto it = model.source_tensors.find(source_name);
    if (it == model.source_tensors.end()) return nullptr;
    return it->second;
}

ggml_tensor * try_pretransposed_weight(const supertonic_model & model, const ggml_tensor * w) {
    if (!w) return nullptr;
    auto it = model.pretransposed_weights.find(w);
    if (it == model.pretransposed_weights.end()) return nullptr;
    return it->second;
}

void supertonic_set_n_threads(supertonic_model & model, int n_threads) {
    configure_supertonic_blas_threads_once();
    const bool fused_cpu_path = model.backend_is_cpu && !model_prefers_cpu_kernels(model);
    model.n_threads = std::max(1, resolve_supertonic_thread_count(
        n_threads, (int) std::thread::hardware_concurrency(), fused_cpu_path));
}

// Throw boundary for both compute paths: Supertonic is exception-based, the
// sched_dispatch helper reports ggml_status.
static void supertonic_check_compute_status(ggml_status status, const char * caller) {
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(caller) + ": graph compute failed (ggml_status="
                                 + std::to_string((int) status) + ")");
    }
}

void supertonic_graph_compute(const supertonic_model & model, ggml_cgraph * graph) {
    // direct_compute's backend_set_n_threads is registry-routed (no-op on
    // non-CPU backends) and skips n_threads <= 0 itself (backend_util.h).
    static const bool count_dispatches = std::getenv("SUPERTONIC_COUNT_DISPATCHES") != nullptr;
    static const bool dump_op_histogram = std::getenv("SUPERTONIC_DUMP_OP_HISTOGRAM") != nullptr;
    if (dump_op_histogram) {
        static thread_local int hist_call = 0;
        ++hist_call;
        const int n = ggml_graph_n_nodes(graph);
        std::map<std::string, int> hist;
        for (int i = 0; i < n; ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            hist[ggml_op_name(t->op)] += 1;
        }
        fprintf(stderr, "=== supertonic_graph_compute #%d op histogram (n_nodes=%d) ===\n", hist_call, n);
        std::vector<std::pair<int, std::string>> sorted;
        for (auto & kv : hist) sorted.emplace_back(kv.second, kv.first);
        std::sort(sorted.rbegin(), sorted.rend());
        for (auto & p : sorted) {
            fprintf(stderr, "  %4d  %s\n", p.first, p.second.c_str());
        }
    }
    if (count_dispatches) {
        static thread_local int n_calls = 0;
        static thread_local double total_us = 0.0;
        ++n_calls;
        const auto t0 = std::chrono::steady_clock::now();
        const ggml_status status =
            ::tts_cpp::detail::direct_compute(model.backend, graph, model.n_threads);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        total_us += us;
        fprintf(stderr, "supertonic_graph_compute #%d nodes=%d  wall=%.1fus  cumul=%.2fms\n",
                n_calls, ggml_graph_n_nodes(graph), us, total_us / 1000.0);
        supertonic_check_compute_status(status, "supertonic_graph_compute");
        return;
    }
    supertonic_check_compute_status(
        ::tts_cpp::detail::direct_compute(model.backend, graph, model.n_threads),
        "supertonic_graph_compute");
}

void supertonic_sched_alloc(const supertonic_model & model, ggml_cgraph * graph) {
    namespace det = ::tts_cpp::detail;
    if (det::graph_has_unsupported_preallocated_op(model.backend, graph)) {
        throw std::runtime_error("supertonic_sched_alloc: op writing a pre-allocated buffer "
                                 "is unsupported by every backend; scheduler fallback impossible");
    }
    // Lazy creation on first sched-needing dispatch (walk sites and the
    // vocoder trace path all come through here).  buffer_w is already marked
    // USAGE_WEIGHTS at load; buffer_w_extra is deliberately NOT passed — it is
    // unmarked today and the sched path is proven bit-identical with it
    // unmarked, so marking it would be a separate, tested change.
    if (!det::sched_fallback_ensure(model.sched_fb, model.backend,
                                    kSupertonicSchedGraphSize,
                                    {model.buffer_w})) {
        throw std::runtime_error("supertonic_sched_alloc: scheduler creation failed");
    }
    if (!det::sched_fallback_alloc(model.sched_fb, graph)) {
        throw std::runtime_error("supertonic_sched_alloc: ggml_backend_sched_alloc_graph failed");
    }
}

void supertonic_sched_compute(const supertonic_model & model, ggml_cgraph * graph) {
    supertonic_check_compute_status(
        ::tts_cpp::detail::sched_fallback_compute(model.sched_fb, model.backend,
                                                  graph, model.n_threads),
        "supertonic_sched_compute");
}

// Honors TTS_CPP_FORCE_SCHED like the T3 / S3Gen gates: every dual-path
// Supertonic site rebuilds its graph before any sched pass (the sched route
// leaves cache.allocr null, so the build early-return never reuses a
// sched-mutated graph — sched graphs are single-use for allocation, see the
// contract note above supertonic_sched_alloc's declaration), and *_gpu
// cross-graph handles are withheld from sched-run producers.  The
// front-block and style-residual islands never consult this gate and stay
// direct even when the flag is set.
bool supertonic_use_sched(const supertonic_model & model, const ggml_cgraph * graph) {
    return ::tts_cpp::detail::sched_force_enabled() ||
           !::tts_cpp::detail::graph_fully_supported(model.backend, graph);
}

static bool coreml_vocoder_sidecar_enabled() {
#ifdef TTS_CPP_USE_COREML
    return std::getenv("SUPERTONIC_COREML_DISABLE") == nullptr;
#else
    return false;
#endif
}

static bool coreml_vocoder_low_bit_allowed() {
    return std::getenv("SUPERTONIC_COREML_ALLOW_LOW_BIT") != nullptr;
}

static void collect_convnext_tensors(const supertonic_vocoder_convnext_weights & c,
                                     std::vector<const ggml_tensor *> & out) {
    for (const ggml_tensor * t : { c.dw_w, c.dw_b, c.norm_g, c.norm_b, c.pw1_w,
                                   c.pw1_b, c.pw2_w, c.pw2_b, c.gamma }) {
        out.push_back(t);
    }
}

static std::vector<const ggml_tensor *> vocoder_weight_tensors(
        const supertonic_vocoder_weights & v) {
    std::vector<const ggml_tensor *> out = {
        v.normalizer_scale, v.latent_mean, v.latent_std, v.embed_w, v.embed_b,
        v.final_norm_g, v.final_norm_b, v.final_norm_running_mean,
        v.final_norm_running_var, v.head1_w, v.head1_b, v.head_prelu, v.head2_w,
    };
    for (const supertonic_vocoder_convnext_weights & c : v.convnext) {
        collect_convnext_tensors(c, out);
    }
    return out;
}

int supertonic_tensor_weight_bits(const ggml_tensor * t) {
    const int64_t block = ggml_blck_size(t->type);
    if (block <= 0) return 0;
    return (int) (8 * (int64_t) ggml_type_size(t->type) / block);
}

const ggml_tensor * supertonic_first_low_bit_vocoder_weight(
        const supertonic_vocoder_weights & v,
        const std::unordered_set<std::string> & low_bit_source_tensors) {
    for (const ggml_tensor * t : vocoder_weight_tensors(v)) {
        if (t && low_bit_source_tensors.count(ggml_get_name(t)) != 0) return t;
    }
    return nullptr;
}

static void bind_vocoder_weights(supertonic_model & model) {
    auto & v = model.vocoder;
    v.normalizer_scale = require_source_tensor(model, "vocoder:tts.ttl.normalizer.scale");
    v.latent_mean = require_source_tensor(model, "vocoder:tts.ae.latent_mean");
    v.latent_std = require_source_tensor(model, "vocoder:tts.ae.latent_std");
    v.embed_w = require_source_tensor(model, "vocoder:node:/decoder/embed/net/Conv#1");
    v.embed_b = require_source_tensor(model, "vocoder:node:/decoder/embed/net/Conv#2");
    for (int i = 0; i < 10; ++i) {
        const std::string p = "vocoder:tts.ae.decoder.convnext." + std::to_string(i);
        auto & c = v.convnext[(size_t) i];
        c.dw_w = require_source_tensor(model, p + ".dwconv.net.weight");
        c.dw_b = require_source_tensor(model, p + ".dwconv.net.bias");
        c.norm_g = require_source_tensor(model, p + ".norm.norm.weight");
        c.norm_b = require_source_tensor(model, p + ".norm.norm.bias");
        c.pw1_w = require_source_tensor(model, p + ".pwconv1.weight");
        c.pw1_b = require_source_tensor(model, p + ".pwconv1.bias");
        c.pw2_w = require_source_tensor(model, p + ".pwconv2.weight");
        c.pw2_b = require_source_tensor(model, p + ".pwconv2.bias");
        c.gamma = require_source_tensor(model, p + ".gamma");
    }
    v.final_norm_g = require_source_tensor(model, "vocoder:tts.ae.decoder.final_norm.norm.weight");
    v.final_norm_b = require_source_tensor(model, "vocoder:tts.ae.decoder.final_norm.norm.bias");
    v.final_norm_running_mean = require_source_tensor(model, "vocoder:tts.ae.decoder.final_norm.norm.running_mean");
    v.final_norm_running_var = require_source_tensor(model, "vocoder:tts.ae.decoder.final_norm.norm.running_var");
    v.head1_w = require_source_tensor(model, "vocoder:tts.ae.decoder.head.layer1.net.weight");
    v.head1_b = require_source_tensor(model, "vocoder:tts.ae.decoder.head.layer1.net.bias");
    v.head_prelu = require_source_tensor(model, "vocoder:node:/decoder/head/act/PRelu#1");
    v.head2_w = require_source_tensor(model, "vocoder:tts.ae.decoder.head.layer2.weight");
}

// Mark every unallocated tensor in `ctx` externally allocated (dummy non-null
// data, the same trick ggml's own measure paths use) so graph pricing via
// ggml_gallocr / ggml_backend_sched excludes it from the measured compute
// buffers.  The context must never have tensor data read or written after.
static void supertonic_mark_externally_allocated(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t;
         t = ggml_get_next_tensor(ctx, t)) {
        if (!t->data && !t->view_src) {
            t->data = reinterpret_cast<void *>(static_cast<uintptr_t>(1));
        }
    }
}

// Shared body of load_supertonic_gguf and load_supertonic_gguf_metadata_only.
// When `measure` is non-null the load is metadata-only: the GGUF opens
// no_alloc, the per-tensor type decisions and every declaration still run
// (they determine the buffer sizes), but no tensor data is read, converted,
// or uploaded, and both weight buffers are sized instead of allocated.
static bool load_supertonic_gguf_impl(const std::string & path,
                                      supertonic_model & model,
                                      int n_gpu_layers,
                                      bool verbose,
                                      int f16_weights,
                                      supertonic_precision precision,
                                      int vulkan_device,
                                      const std::vector<std::string> & f16_weights_deny_list,
                                      supertonic_fit_load_measure * measure,
                                      const std::string & backend) {
    // BLAS runtimes can read their worker count while a backend library is
    // loaded. Configure the default before init_supertonic_backend, not only
    // later when Engine/bench calls supertonic_set_n_threads.
    configure_supertonic_blas_threads_once();
    model.generation_id = next_supertonic_generation_id();
    model.precision_id = static_cast<int>(precision);
    // The load path supports F32 / F16 / Q8_0 destination types.
    // - F32: fully wired.
    // - Q8_0: storage on Metal only for `:onnx::MatMul_*` weights (the
    //   optimised `kernel_mul_mm_q8_0_f32` dispatches via the swapped-
    //   args `dense_matmul_time_wt_pretransposed_ggml` helper).  Other
    //   tensors expand to f32.  On CPU everything expands to f32 so
    //   cblas/AMX keeps the lead.
    // - F16: same asymmetric scheme as Q8_0 — `:onnx::MatMul_*` weights
    //   stay f16 on Metal (dispatches `kernel_mul_mm_f16_f32`), other
    //   GGUF-f16 tensors (relpos embeddings, per-channel scales used in
    //   plain `ggml_mul`) expand to f32 so they don't trip `ggml_metal_op_bin`'s
    //   f32-only assertion.  Pretranspose pass covers f16 alongside f32/q8_0.
    ggml_context * tmp_ctx = nullptr;
    // Always open with no_alloc=true and stream tensor payloads directly from
    // the GGUF file in bounded scratch buffers, eliminating the ~300-600 MB
    // duplicate full-model host RAM allocation.
    gguf_init_params gp = { /*.no_alloc=*/ true, /*.ctx=*/ &tmp_ctx };
    gguf_context * gguf_ctx = gguf_init_from_file(path.c_str(), gp);
    if (!gguf_ctx) {
        fprintf(stderr, "load_supertonic_gguf: failed to open '%s'\n", path.c_str());
        print_supertonic_setup_hint();
        return false;
    }

    try {
        std::string arch = get_string(gguf_ctx, "supertonic.arch");
        if (arch != "supertonic3" && arch != "supertonic2" && arch != "supertonic") {
            throw std::runtime_error("unexpected supertonic.arch: " + arch);
        }

        model.hparams.arch = arch;
        model.hparams.ftype = get_string(gguf_ctx, "supertonic.ftype", "f32");
        model.hparams.sample_rate = (int) get_u32(gguf_ctx, "supertonic.sample_rate");
        model.hparams.base_chunk_size = (int) get_u32(gguf_ctx, "supertonic.base_chunk_size");
        model.hparams.ttl_chunk_compress_factor =
            (int) get_u32(gguf_ctx, "supertonic.ttl_chunk_compress_factor");
        model.hparams.latent_dim = (int) get_u32(gguf_ctx, "supertonic.latent_dim");
        model.hparams.latent_channels = (int) get_u32(gguf_ctx, "supertonic.latent_channels");
        model.hparams.default_steps = (int) get_u32(gguf_ctx, "supertonic.default_steps");
        model.hparams.default_speed = get_f32(gguf_ctx, "supertonic.default_speed");
        // v3 doubles the vector-estimator text cross-attention heads (4 -> 8),
        // keeping head_dim=64.  Older bundles omit the key, so default to 4.
        model.hparams.vector_text_attn_heads =
            (int) get_u32(gguf_ctx, "supertonic.vector_text_attn_heads", 4);
        // Per-block text-encoder ConvNeXt dilations (v3 dilates this stack).
        // Absent on v1/v2 (and pre-key) bundles -> empty -> dilation 1 per block.
        model.hparams.text_convnext_dilations =
            get_int_array(gguf_ctx, "supertonic.text_convnext_dilations");
        // Classifier-free-guidance scales (v3).  Default (1, 0) = no guidance.
        {
            int64_t kc = gguf_find_key(gguf_ctx, "supertonic.cfg_cond_scale");
            int64_t ku = gguf_find_key(gguf_ctx, "supertonic.cfg_uncond_scale");
            if (kc >= 0) model.hparams.cfg_cond_scale = gguf_get_val_f32(gguf_ctx, kc);
            if (ku >= 0) model.hparams.cfg_uncond_scale = gguf_get_val_f32(gguf_ctx, ku);
        }
        model.hparams.language_wrap_mode = get_string(gguf_ctx, "supertonic.language_wrap_mode");
        if (model.hparams.language_wrap_mode.empty()) {
            bool language_wrap = get_bool_u32(gguf_ctx, "supertonic.language_wrap", arch != "supertonic");
            model.hparams.language_wrap_mode = language_wrap ? (arch == "supertonic" ? "prefix" : "open_close") : "none";
        }
        model.hparams.default_voice = get_string(gguf_ctx, "supertonic.default_voice", "F1");
        model.languages = get_string_array(gguf_ctx, "supertonic.languages");
        model.tts_json = get_string(gguf_ctx, "supertonic.tts_json");

        model.backend = init_supertonic_backend(n_gpu_layers, verbose, vulkan_device, &model.gpu_unsupported,
                                                backend);
        // The graph builders below dispatch between CBLAS-backed
        // `ggml_custom_4d` fast paths (CPU only) and pure-GGML fallbacks
        // (any backend) based on this flag.  Stable for the model's
        // lifetime; see the supertonic_op_dispatch_scope comment in
        // supertonic_internal.h for the threading contract.
        model.backend_is_cpu = ::tts_cpp::detail::backend_is_cpu(model.backend);
        // Vulkan-specific dispatch capture.
        //
        // `backend_is_vk` is informational (the bench / engine show it
        // in the human-readable backend description), but it also
        // documents WHICH non-CPU backend the model resolved to —
        // useful when triaging "why is leaky_relu slow on this run?"
        // against the audit's expected fast-path matrix.
        model.backend_is_vk = backend_is_vulkan(model.backend);
        // Probe the backend's `LEAKY_RELU` capability so the
        // `leaky_relu_portable_ggml` helper can route to the fused
        // builtin on backends that have it (Vulkan / Metal / CUDA /
        // CPU; OpenCL only with chatterbox patch) and to the
        // RELU+SCALE+ADD decomposition otherwise.  Probe runs once
        // per backend (memoised by `cached_backend_capabilities`)
        // — zero hot-path cost.
        model.use_native_leaky_relu = cached_backend_capabilities(model.backend).native_leaky_relu;
        model.backend_supports_fused_supertonic_ops =
            cached_backend_capabilities(model.backend).fused_supertonic_ops;
        // ARM Mali Valhall Vulkan miscomputes/hangs on small-output-dim mul_mat, so
        // st_mul_mat pads those dims to 64 here. Device-identity gate (DL-safe, no
        // compute) since an at-load compute probe hung the driver. False elsewhere.
        model.mulmat_needs_pad = ::tts_cpp::detail::backend_is_arm_mali_vulkan(model.backend);
        model.ct_matmul_activation_first =
            model.backend_is_vk && !::tts_cpp::detail::backend_is_nvidia_vulkan(model.backend);
        if (verbose) {
            fprintf(stderr, "supertonic: backend_is_cpu=%s backend_is_vk=%s use_native_leaky_relu=%s fused_supertonic_ops=%s mulmat_needs_pad=%s\n",
                    model.backend_is_cpu ? "true" : "false",
                    model.backend_is_vk ? "true" : "false",
                    model.use_native_leaky_relu ? "true" : "false",
                    model.backend_supports_fused_supertonic_ops ? "true" : "false",
                    model.mulmat_needs_pad ? "true" : "false");
        }

        // Phase 2A — auto/force policy for F16 weight materialization.
        // Auto-enable on non-CPU backends; never auto-enable on CPU
        // (the CBLAS custom-op fast paths require F32 storage).
        //
        // follow-up — the auto policy is now backend-
        // capability-gated.  Symmetric to the F16-K/V flash-attn
        // probe: a backend that ships F16 storage but rejects the
        // hot `mul_mat(F16, F32)` shape Supertonic dispatches every
        // step would crash at first synth call when this flipped on
        // blindly.  The probe (`backend_supports_f16_mul_mat_uncached`
        // → `cached_backend_capabilities`) tries the live shape
        // (W=[256, 256] F16, X=[256, 16] F32) at backend resolution
        // time; on a `false` answer the auto policy refuses to
        // materialise F16 weights — slower but correct.  Manual
        // override via `--f16-weights 1` still forces dispatch
        // (useful for debug-shim backends and forward-compat tests).
        if (f16_weights < 0) {
            model.use_f16_weights = supertonic_f16_weights_auto_policy(
                model.backend_is_cpu,
                ::tts_cpp::detail::backend_is_opencl(model.backend),
                model.mulmat_needs_pad,
                cached_backend_capabilities(model.backend).f16_mul_mat,
                cached_backend_capabilities(model.backend).f16_src1_mul_mat);
            // On CPU with quantized GGUF bundles (f16 / q8_0), also keep
            // pointwise ConvNeXt pwconv1/pwconv2 weights (K=1, src0-oriented
            // mul_mat on CPU) in F16 to save ~154 MiB RAM with zero quality
            // drift and zero src1-F16 assertion risk.
            if (!model.use_f16_weights &&
                model.backend_is_cpu &&
                model.hparams.ftype != "f32" &&
                cached_backend_capabilities(model.backend).f16_mul_mat) {
                model.use_f16_weights = true;
            }
        } else {
            model.use_f16_weights = (f16_weights != 0);
        }
        if (verbose) {
            fprintf(stderr, "supertonic: use_f16_weights=%s\n",
                    model.use_f16_weights ? "true" : "false");
            // Round 6 — log the user-supplied deny-list (if any) so
            // operators can confirm their config got plumbed through.
            // Empty list (the default) is silent — same baseline as
            // the round-3 log output.
            if (model.use_f16_weights && !f16_weights_deny_list.empty()) {
                fprintf(stderr,
                        "supertonic: f16_weights_deny_list (%zu pattern%s):\n",
                        f16_weights_deny_list.size(),
                        f16_weights_deny_list.size() == 1 ? "" : "s");
                for (const auto & p : f16_weights_deny_list) {
                    fprintf(stderr, "  - \"%s\"%s\n", p.c_str(),
                            p.empty() ? " (empty — skipped at predicate time)" : "");
                }
            }
        }

        // Phase 2A pre-step: build a (tensor_name → source_name)
        // lookup BEFORE the alloc loop so we can apply the hot-
        // weight predicate at allocation time (and pick F16 vs F32
        // storage accordingly).  Same metadata arrays as the
        // post-alloc source_tensors map further below; reading them
        // twice is cheap.
        std::unordered_map<std::string, std::string> tensor_to_source_for_alloc;
        if (model.use_f16_weights) {
            int64_t id_tn = gguf_find_key(gguf_ctx, "supertonic.tensor_names");
            int64_t id_sn = gguf_find_key(gguf_ctx, "supertonic.source_names");
            if (id_tn >= 0 && id_sn >= 0) {
                const size_t n_tn = gguf_get_arr_n(gguf_ctx, id_tn);
                const size_t n_sn = gguf_get_arr_n(gguf_ctx, id_sn);
                if (n_tn == n_sn) {
                    for (size_t i = 0; i < n_tn; ++i) {
                        tensor_to_source_for_alloc[gguf_get_arr_str(gguf_ctx, id_tn, i)] =
                            gguf_get_arr_str(gguf_ctx, id_sn, i);
                    }
                }
            }
        }

        const int64_t num_tensors = gguf_get_n_tensors(gguf_ctx);
        // Reserve a small surplus of tensor-overhead slots for the
        // audit-driven pre-baked tensors that load_supertonic_gguf
        // appends to `model.ctx_w` below: F2 vocoder bn_scale_pre +
        // bn_shift_pre, plus F6's pre-transposed companions for the
        // five hot t_proj weights.  A surplus of 16 covers the
        // current roster + headroom for follow-up audit phases.
        constexpr int64_t kPrebakedTensorSurplus = 16;
        ggml_init_params params = {
            /*.mem_size=*/ ggml_tensor_overhead() * (size_t)(num_tensors + kPrebakedTensorSurplus),
            /*.mem_buffer=*/ nullptr,
            /*.no_alloc=*/ true,
        };
        model.ctx_w = ggml_init(params);
        if (!model.ctx_w) throw std::runtime_error("ggml_init failed");

        // All destination tensors must be declared before allocating the
        // backend weight buffer. Keep only the F16 policy decisions here;
        // convert and upload one source tensor at a time after allocation.
        // Retaining every expanded/converted payload until then needlessly
        // adds their sum to peak host RSS (especially for Q8_0 GGUFs).
        std::unordered_set<std::string> f16_materialised_names;
        uint64_t largest_upload_staging_bytes = 0;

        // Ensure the source-alias map is populated even when the
        // Phase 2A `use_f16_weights` path didn't already build it —
        // the precision-driven decision below also needs it to
        // recognise `:onnx::MatMul_` sources for Metal asymmetric load.
        if (tensor_to_source_for_alloc.empty()) {
            int64_t id_tn = gguf_find_key(gguf_ctx, "supertonic.tensor_names");
            int64_t id_sn = gguf_find_key(gguf_ctx, "supertonic.source_names");
            if (id_tn >= 0 && id_sn >= 0) {
                const size_t n_tn = gguf_get_arr_n(gguf_ctx, id_tn);
                const size_t n_sn = gguf_get_arr_n(gguf_ctx, id_sn);
                if (n_tn == n_sn) {
                    for (size_t i = 0; i < n_tn; ++i) {
                        tensor_to_source_for_alloc[gguf_get_arr_str(gguf_ctx, id_tn, i)] =
                            gguf_get_arr_str(gguf_ctx, id_sn, i);
                    }
                }
            }
        }

        // Pointwise (1x1) conv re-expansion roster.  The requantizer stores
        // these ConvNeXt pwconv weights squeezed from 3-D ggml ne=[1,IC,OC]
        // down to 2-D [IC,OC] so ggml can block-quantize along ne0=IC (a K=1
        // leading axis is un-quantizable — the 32-element block needs
        // ne0 % 32 == 0).  We re-expand them to the original [1,IC,OC] here
        // so every conv/matmul call site sees the same shape it would for an
        // F32/F16 GGUF (where these stay natively 3-D).  Absent on
        // f32/f16/v1/v2 GGUFs -> empty set -> no-op.
        std::unordered_set<std::string> pwconv_squeezed;
        {
            int64_t id_pw = gguf_find_key(gguf_ctx, "supertonic.pwconv_squeezed");
            if (id_pw >= 0 && gguf_get_kv_type(gguf_ctx, id_pw) == GGUF_TYPE_ARRAY) {
                const size_t n_pw = gguf_get_arr_n(gguf_ctx, id_pw);
                for (size_t i = 0; i < n_pw; ++i) {
                    pwconv_squeezed.insert(gguf_get_arr_str(gguf_ctx, id_pw, i));
                }
            }
        }

        // Decide each tensor's resident storage:
        //  1. Resolve the explicit/Auto precision policy from source type,
        //     source name, and the concrete backend classification.
        //  2. Explicit precision modes may additionally materialize the
        //     historical curated F16 hot-weight roster.
        //  3. Auto is authoritative: Vulkan retains source Q8_0/F16 only for
        //     vector-estimator matmuls; every other case materializes F32.
        const bool resolved_backend_is_cpu = ::tts_cpp::detail::backend_is_cpu(model.backend);
        const bool resolved_backend_is_vk = backend_is_vulkan(model.backend);
        for (int64_t i = 0; i < num_tensors; ++i) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            ggml_tensor * src = ggml_get_tensor(tmp_ctx, name);
            if (!src) throw std::runtime_error(std::string("missing tmp tensor: ") + name);

            // Phase 2A predicate check.  Only fires when
            // `use_f16_weights` was on and the source resolved to
            // a hot-roster name AND its current GGML type is
            // either F32 or one of the expand-to-F32 types
            // (otherwise the source already carries narrower
            // precision than F16 and we don't widen).
            //
            // round 6 — the 2-arg overload layers the
            // user-supplied `f16_weights_deny_list` substring
            // patterns on top of the curated allow-list.  Empty
            // deny-list (the default) → identical behaviour to
            // the round-1/2/3 path.  When the deny-list flips a
            // would-be-hot tensor back to F32 we bump
            // `model.f16_weights_excluded_count` so bench output
            // can confirm the user's deny-list took effect.
            //
            // Master's Phase 2A keys the decision off the source
            // name resolved from `tensor_to_source_for_alloc`
            // (falling back to the dst `name` when absent); round
            // 6 narrows that to require the map lookup to succeed
            // so the deny-list operates on a known-stable source
            // identifier.  Net: a tensor that previously went F16
            // via the dst-name fallback now stays at its native
            // precision-path type — the curated allow-list isn't
            // expected to hit on dst names so this is a no-op in
            // practice.
            // Resolve a stable "decision name" up-front.  Used both
            // by the round-6 deny-list check below and by master's
            // precision-driven `target_supertonic_storage_type`
            // dispatch.  Falls back to the dst tensor `name` when
            // the source-map lookup misses (matches master's Phase
            // 2A behaviour pre-rebase).
            auto src_it = tensor_to_source_for_alloc.find(name);
            const std::string decision_name =
                (src_it != tensor_to_source_for_alloc.end())
                    ? src_it->second
                    : std::string(name);

            if (supertonic_tensor_weight_bits(src) < kSupertonicCoremlVocoderMinWeightBits) {
                model.low_bit_source_tensors.insert(name);
            }

            const ggml_type precision_dst_type = target_supertonic_storage_type(
                decision_name, src->type, precision,
                resolved_backend_is_cpu, resolved_backend_is_vk);

            // Vulkan Auto also keeps the validated curated F16 hot roster,
            // except where the precision policy deliberately retains a
            // packed Q8_0 matmul weight.
            const bool allow_f16_roster =
                precision != supertonic_precision::Auto ||
                resolved_backend_is_vk ||
                resolved_backend_is_cpu;
            bool f16_materialise = false;

            if (allow_f16_roster &&
                precision_dst_type != GGML_TYPE_Q8_0 &&
                model.use_f16_weights &&
                src_it != tensor_to_source_for_alloc.end() &&
                (src->type == GGML_TYPE_F32 ||
                 should_expand_supertonic_tensor(src->type))) {
                const bool cpu_safe_pw = !resolved_backend_is_cpu ||
                    ((decision_name.rfind("vector_estimator:", 0) == 0 ||
                      decision_name.rfind("vocoder:", 0) == 0) &&
                     (decision_name.size() >= 15 &&
                      (decision_name.compare(decision_name.size() - 15, 15, ".pwconv1.weight") == 0 ||
                       decision_name.compare(decision_name.size() - 15, 15, ".pwconv2.weight") == 0)));
                const bool curated_hot = cpu_safe_pw && should_materialise_f16_weight(decision_name);
                const bool denied      = curated_hot &&
                    !should_materialise_f16_weight(decision_name, f16_weights_deny_list);
                if (denied) {
                    ++model.f16_weights_excluded_count;
                } else if (curated_hot) {
                    f16_materialise = true;
                }
            }

            const ggml_type dst_type =
                f16_materialise ? GGML_TYPE_F16 : precision_dst_type;

            ggml_tensor * dst;
            if (pwconv_squeezed.count(name)) {
                // Requantizer squeezed this pointwise conv 3-D [1,IC,OC] ->
                // 2-D [IC,OC] so it could be block-quantized.  Re-expand to
                // [1, IC, OC] (= [1, src->ne[0], src->ne[1]]); the dequantized
                // upload below is byte-identical to the original 3-D tensor.
                // dst_type is F32 unless this pointwise weight was narrowed
                // to F16 for the weight-first matmul.
                const int64_t ne3[3] = { 1, src->ne[0], src->ne[1] };
                dst = ggml_new_tensor(model.ctx_w, dst_type, 3, ne3);
            } else {
                dst = (dst_type == src->type)
                    ? ggml_dup_tensor(model.ctx_w, src)
                    : ggml_new_tensor(model.ctx_w, dst_type, ggml_n_dims(src), src->ne);
            }
            ggml_set_name(dst, name);
            model.tensors[name] = dst;

            if (measure) {
                // The GGUF reader retains the full source payload until all
                // uploads finish. Conversion staging is now bounded by the
                // largest single tensor, not the sum of converted tensors.
                measure->host_transient_bytes += (uint64_t) ggml_nbytes(src);
                if (dst_type != src->type) {
                    largest_upload_staging_bytes = std::max(
                        largest_upload_staging_bytes,
                        (uint64_t) ggml_nelements(src) * 4 + (uint64_t) ggml_nbytes(dst));
                }
            } else if (f16_materialise) {
                f16_materialised_names.insert(name);
            }
        }
        if (measure) {
            measure->host_transient_bytes += largest_upload_staging_bytes;
        }

        // Audit finding F2 — declare the pre-baked vocoder BN
        // tensors BEFORE `ggml_backend_alloc_ctx_tensors` so they
        // get a slot in the same backend buffer as the rest of the
        // model weights.  Data is uploaded after the source-tensor
        // upload loop further down; see the F2 hook after
        // `bind_vocoder_weights`.
        model.vocoder.bn_scale_pre = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, 512);
        ggml_set_name(model.vocoder.bn_scale_pre, "vocoder/bn_scale_pre");
        model.vocoder.bn_shift_pre = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, 512);
        ggml_set_name(model.vocoder.bn_shift_pre, "vocoder/bn_shift_pre");

        // Audit finding F6 — declare the pre-transposed companion
        // tensors for the four t_proj matmul weights.  Each one has
        // shape [512, 64] in the GGUF (matches the Supertonic-2
        // architecture's time-embedding projection); the transposed
        // form is [64, 512], i.e. axes 0/1 swapped.  Data uploaded
        // after `bind_vocoder_weights` in the F6 post-bind hook.
        // The roster matches AUDIT_SUPERTONIC_OPENCL.md F6 + the
        // test in test_supertonic_load_caches.cpp.
        //
        // Phase 2A interaction: the F6 hook only supports F32
        // sources (the host-side transpose loop assumes 4-byte
        // strides).  When F16 weights are on, the same matmul
        // weights have already been materialised as F16, so we
        // skip F6's allocation + upload entirely; call sites in
        // `supertonic_vector_estimator.cpp` fall back to the
        // legacy in-graph `ggml_cont(ggml_transpose(W))` path.
        ggml_tensor * pretrans_t_proj[4] = {nullptr, nullptr, nullptr, nullptr};
        static const char * const kF6PretransNames[4] = {
            "vector_estimator:onnx::MatMul_3095__T",
            "vector_estimator:onnx::MatMul_3140__T",
            "vector_estimator:onnx::MatMul_3185__T",
            "vector_estimator:onnx::MatMul_3230__T",
        };
        const bool f6_active = !model.use_f16_weights;
        if (f6_active) {
            for (int i = 0; i < 4; ++i) {
                pretrans_t_proj[i] = ggml_new_tensor_2d(model.ctx_w, GGML_TYPE_F32, 64, 512);
                ggml_set_name(pretrans_t_proj[i], kF6PretransNames[i]);
            }
        }

        if (measure) {
            measure->weights_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
                model.ctx_w, ::tts_cpp::detail::weight_buffer_type(model.backend));
            supertonic_mark_externally_allocated(model.ctx_w);
        } else {
        model.buffer_w = ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_w,
                                                                  ::tts_cpp::detail::weight_buffer_type(model.backend));
        if (!model.buffer_w) throw std::runtime_error("ggml_backend_alloc_ctx_tensors failed");
        }

        // Mark the weight buffer as WEIGHTS so the scheduler treats these
        // tensors as immovable and inserts GPU->CPU copies when a CPU-only op
        // (the GGML_OP_CUSTOM kernels in the vector estimator / vocoder)
        // consumes them. Without this they default to USAGE_ANY: sched's
        // weight-aware split/copy path (ggml-backend.cpp) does not fire, some
        // weights stay on the GPU buffer, and the CPU custom op dereferences a
        // device offset -> SIGSEGV. Standard llama.cpp/whisper.cpp pattern.
        if (!measure)
        ggml_backend_buffer_set_usage(model.buffer_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        if (!measure) {
            const size_t data_base = gguf_get_data_offset(gguf_ctx);
            assistvoxflow::core::MappedFile gguf_map;
            const bool use_mmap = gguf_map.open(path.c_str());

            struct UploadJob {
                ggml_tensor * cur;
                ggml_tensor * src;
                size_t foff;
                size_t nbytes_src;
                bool need_f16_mat;
                bool need_conv;
            };

            if (use_mmap) {
                gguf_map.advise_sequential();
                std::vector<UploadJob> jobs;
                bool all_cpu_direct = model.backend_is_cpu;
                for (ggml_tensor * cur = ggml_get_first_tensor(model.ctx_w);
                     cur;
                     cur = ggml_get_next_tensor(model.ctx_w, cur)) {
                    const char * tname = ggml_get_name(cur);
                    ggml_tensor * src = ggml_get_tensor(tmp_ctx, tname);
                    if (!src) continue;
                    const int64_t tidx = gguf_find_tensor(gguf_ctx, tname);
                    if (tidx < 0) {
                        throw std::runtime_error(std::string("GGUF tensor index missing for ") + tname);
                    }
                    const size_t nbytes_src = gguf_get_tensor_size(gguf_ctx, tidx);
                    const size_t foff = data_base + gguf_get_tensor_offset(gguf_ctx, tidx);
                    if (foff + nbytes_src > gguf_map.size()) {
                        throw std::runtime_error(std::string("GGUF mmap out of bounds for ") + tname);
                    }
                    const bool need_f16_mat = f16_materialised_names.count(tname) != 0;
                    const bool need_conv = !need_f16_mat && needs_supertonic_tensor_conversion(src->type, cur->type);
                    if (nbytes_src > 0 && cur->data == nullptr) {
                        all_cpu_direct = false;
                    }
                    jobs.push_back({cur, src, foff, nbytes_src, need_f16_mat, need_conv});
                }

                void * vk_base = nullptr;
                size_t vk_buf_bytes = 0;
                bool can_bulk_vk = !all_cpu_direct && model.backend_is_vk && model.buffer_w != nullptr;
                if (can_bulk_vk) {
                    vk_base = ggml_backend_buffer_get_base(model.buffer_w);
                    vk_buf_bytes = ggml_backend_buffer_get_size(model.buffer_w);
                    if (vk_buf_bytes == 0) {
                        can_bulk_vk = false;
                    } else {
                        for (const auto & j : jobs) {
                            const size_t dst_b = ggml_nbytes(j.cur);
                            if (dst_b == 0) continue;
                            if (j.cur->buffer != model.buffer_w) {
                                can_bulk_vk = false;
                                break;
                            }
                            const uintptr_t p_cur = reinterpret_cast<uintptr_t>(j.cur->data);
                            const uintptr_t p_base = reinterpret_cast<uintptr_t>(vk_base);
                            if (p_cur < p_base || (p_cur - p_base) + dst_b > vk_buf_bytes) {
                                can_bulk_vk = false;
                                break;
                            }
                        }
                    }
                }

                std::vector<uint8_t> vk_stage;
                if (can_bulk_vk) {
                    vk_stage.assign(vk_buf_bytes, 0);
                }

                auto upload_one = [&](const UploadJob & j,
                                      std::vector<float> & src_f32,
                                      std::vector<uint16_t> & f16_buf,
                                      std::vector<uint8_t> & converted,
                                      bool direct_memcpy) {
                    const uint8_t * src_ptr = gguf_map.data() + j.foff;
                    uint8_t * stage_dst = nullptr;
                    if (can_bulk_vk && ggml_nbytes(j.cur) > 0) {
                        const size_t off = static_cast<size_t>(
                            reinterpret_cast<uintptr_t>(j.cur->data) - reinterpret_cast<uintptr_t>(vk_base));
                        stage_dst = vk_stage.data() + off;
                    }
                    if (j.need_f16_mat) {
                        if (should_expand_supertonic_tensor(j.src->type)) {
                            src_f32 = expand_supertonic_tensor_to_f32(j.src, src_ptr);
                        } else {
                            const int64_t n = ggml_nelements(j.src);
                            src_f32.resize((size_t) n);
                            std::memcpy(src_f32.data(), src_ptr, (size_t) n * sizeof(float));
                        }
                        const size_t dst_bytes = src_f32.size() * sizeof(uint16_t);
                        if (stage_dst != nullptr) {
                            ggml_fp32_to_fp16_row(src_f32.data(),
                                                   reinterpret_cast<ggml_fp16_t *>(stage_dst),
                                                   (int64_t) src_f32.size());
                        } else if (direct_memcpy && j.cur->data != nullptr) {
                            ggml_fp32_to_fp16_row(src_f32.data(),
                                                   reinterpret_cast<ggml_fp16_t *>(j.cur->data),
                                                   (int64_t) src_f32.size());
                        } else {
                            f16_buf.resize(src_f32.size());
                            ggml_fp32_to_fp16_row(src_f32.data(),
                                                   reinterpret_cast<ggml_fp16_t *>(f16_buf.data()),
                                                   (int64_t) src_f32.size());
                            ggml_backend_tensor_set(j.cur, f16_buf.data(), 0, dst_bytes);
                        }
                    } else if (j.need_conv) {
                        convert_supertonic_tensor_data(j.src, src_ptr, j.cur->type, converted);
                        if (stage_dst != nullptr && !converted.empty()) {
                            std::memcpy(stage_dst, converted.data(), converted.size());
                        } else if (direct_memcpy && j.cur->data != nullptr && !converted.empty()) {
                            std::memcpy(j.cur->data, converted.data(), converted.size());
                        } else if (!converted.empty()) {
                            ggml_backend_tensor_set(j.cur, converted.data(), 0, converted.size());
                        }
                    } else if (j.nbytes_src > 0) {
                        if (stage_dst != nullptr) {
                            std::memcpy(stage_dst, src_ptr, j.nbytes_src);
                        } else if (direct_memcpy && j.cur->data != nullptr) {
                            std::memcpy(j.cur->data, src_ptr, j.nbytes_src);
                        } else {
                            ggml_backend_tensor_set(j.cur, src_ptr, 0, j.nbytes_src);
                        }
                    }
                };

                const size_t n_threads = (all_cpu_direct || can_bulk_vk)
                    ? std::min<size_t>(4, std::max<size_t>(1, std::thread::hardware_concurrency() / 2))
                    : 1;
                if (n_threads > 1 && jobs.size() > 8) {
                    std::atomic<size_t> next_idx{0};
                    std::mutex err_mu;
                    std::exception_ptr first_err;
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads);
                    for (size_t t = 0; t < n_threads; ++t) {
                        workers.emplace_back([&]() {
                            try {
                                std::vector<float> src_f32;
                                std::vector<uint16_t> f16_buf;
                                std::vector<uint8_t> converted;
                                for (;;) {
                                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= jobs.size()) break;
                                    upload_one(jobs[idx], src_f32, f16_buf, converted, all_cpu_direct);
                                }
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                if (!first_err) first_err = std::current_exception();
                            }
                        });
                    }
                    for (auto & w : workers) w.join();
                    if (first_err) std::rethrow_exception(first_err);
                } else {
                    std::vector<float> src_f32;
                    std::vector<uint16_t> f16_buf;
                    std::vector<uint8_t> converted;
                    for (const auto & j : jobs) {
                        upload_one(j, src_f32, f16_buf, converted, all_cpu_direct);
                    }
                }
                if (can_bulk_vk && !vk_stage.empty()) {
                    ggml_tensor bulk_span{};
                    bulk_span.type = GGML_TYPE_I8;
                    bulk_span.ne[0] = static_cast<int64_t>(vk_buf_bytes);
                    bulk_span.ne[1] = 1;
                    bulk_span.ne[2] = 1;
                    bulk_span.ne[3] = 1;
                    bulk_span.nb[0] = 1;
                    bulk_span.nb[1] = vk_buf_bytes;
                    bulk_span.nb[2] = vk_buf_bytes;
                    bulk_span.nb[3] = vk_buf_bytes;
                    bulk_span.buffer = model.buffer_w;
                    bulk_span.data = vk_base;
                    ggml_backend_tensor_set(&bulk_span, vk_stage.data(), 0, vk_buf_bytes);
                    std::vector<uint8_t>().swap(vk_stage);
                }
                gguf_map.close();
            } else {
                std::ifstream gguf_fin(std::filesystem::path(path), std::ios::binary);
                if (!gguf_fin) {
                    throw std::runtime_error("failed to reopen GGUF file for streaming upload: " + path);
                }
                static constexpr size_t kUploadChunkBytes = 8ULL * 1024ULL * 1024ULL;
                std::vector<uint8_t> scratch_read;
                std::vector<float> src_f32;
                std::vector<uint16_t> f16_buf;
                std::vector<uint8_t> converted;

                for (ggml_tensor * cur = ggml_get_first_tensor(model.ctx_w);
                     cur;
                     cur = ggml_get_next_tensor(model.ctx_w, cur)) {
                    const char * tname = ggml_get_name(cur);
                    ggml_tensor * src = ggml_get_tensor(tmp_ctx, tname);
                    if (!src) {
                        continue;
                    }
                    const int64_t tidx = gguf_find_tensor(gguf_ctx, tname);
                    if (tidx < 0) {
                        throw std::runtime_error(std::string("GGUF tensor index missing for ") + tname);
                    }
                    const size_t nbytes_src = gguf_get_tensor_size(gguf_ctx, tidx);
                    const size_t foff = data_base + gguf_get_tensor_offset(gguf_ctx, tidx);
                    gguf_fin.seekg(static_cast<std::streamoff>(foff), std::ios::beg);
                    if (!gguf_fin) {
                        throw std::runtime_error(std::string("GGUF seek failed for ") + tname);
                    }

                    const bool need_f16_mat = f16_materialised_names.count(tname) != 0;
                    const bool need_conv = !need_f16_mat && needs_supertonic_tensor_conversion(src->type, cur->type);

                    if (!need_f16_mat && !need_conv && nbytes_src > kUploadChunkBytes) {
                        scratch_read.resize(kUploadChunkBytes);
                        size_t done = 0;
                        while (done < nbytes_src) {
                            const size_t take = std::min(kUploadChunkBytes, nbytes_src - done);
                            gguf_fin.read(reinterpret_cast<char *>(scratch_read.data()), static_cast<std::streamsize>(take));
                            if (!gguf_fin) {
                                throw std::runtime_error(std::string("GGUF read failed for ") + tname);
                            }
                            ggml_backend_tensor_set(cur, scratch_read.data(), done, take);
                            done += take;
                        }
                        continue;
                    }

                    scratch_read.resize(nbytes_src);
                    if (nbytes_src > 0) {
                        gguf_fin.read(reinterpret_cast<char *>(scratch_read.data()), static_cast<std::streamsize>(nbytes_src));
                        if (!gguf_fin) {
                            throw std::runtime_error(std::string("GGUF read failed for ") + tname);
                        }
                    }

                    if (need_f16_mat) {
                        if (should_expand_supertonic_tensor(src->type)) {
                            src_f32 = expand_supertonic_tensor_to_f32(src, scratch_read.data());
                        } else {
                            const int64_t n = ggml_nelements(src);
                            src_f32.resize((size_t) n);
                            std::memcpy(src_f32.data(), scratch_read.data(), (size_t) n * sizeof(float));
                        }
                        f16_buf.resize(src_f32.size());
                        ggml_fp32_to_fp16_row(src_f32.data(),
                                              reinterpret_cast<ggml_fp16_t *>(f16_buf.data()),
                                              (int64_t) src_f32.size());
                        ggml_backend_tensor_set(cur, f16_buf.data(), 0, f16_buf.size() * sizeof(uint16_t));
                    } else if (need_conv) {
                        convert_supertonic_tensor_data(src, scratch_read.data(), cur->type, converted);
                        ggml_backend_tensor_set(cur, converted.data(), 0, converted.size());
                    } else if (nbytes_src > 0) {
                        ggml_backend_tensor_set(cur, scratch_read.data(), 0, nbytes_src);
                    }
                }
            }
        }

        // Release temporary GGUF metadata context immediately after streaming upload.
        if (tmp_ctx) { ggml_free(tmp_ctx); tmp_ctx = nullptr; }

        {
            ggml_tensor * unicode = require_tensor(model, "supertonic/unicode_indexer");
            model.unicode_indexer.resize((size_t) ggml_nelements(unicode));
            if (!measure) {
                ggml_backend_tensor_get(unicode, model.unicode_indexer.data(), 0, ggml_nbytes(unicode));
            } else {
                measure->host_bytes += (uint64_t) ggml_nelements(unicode) * sizeof(int32_t);
            }
        }

        // Populate the model's source_tensors lookup from the
        // GGUF's `supertonic.tensor_names` / `supertonic.source_names`
        // pair (the `tensor_to_source_for_alloc` map above only carries
        // the same data for the pre-alloc decision; we re-read here so
        // we don't have to widen its scope).
        {
            std::vector<std::string> tensor_names = get_string_array(gguf_ctx, "supertonic.tensor_names");
            std::vector<std::string> source_names = get_string_array(gguf_ctx, "supertonic.source_names");
            if (tensor_names.size() != source_names.size()) {
                throw std::runtime_error("supertonic.tensor_names / source_names length mismatch");
            }
            for (size_t i = 0; i < tensor_names.size(); ++i) {
                ggml_tensor * t = require_tensor(model, tensor_names[i]);
                model.source_tensors[source_names[i]] = t;
            }
        }

        // register cross-family stable aliases *before* any
        // load-time pass that binds weights by their canonical names
        // (`bind_vocoder_weights` below binds the vocoder embed/head conv
        // weights this way, and the speech-prompted text-encoder reads its
        // projections by canonical name at synth time).  The converter
        // emits `supertonic.source_aliases[i]` (a canonical,
        // version-independent key such as
        // `vector_estimator:tts.ttl.vector_field.main_blocks.3.attn.W_query.linear.weight`
        // or `vocoder:node:/decoder/embed/net/Conv#1`) alongside
        // `supertonic.source_alias_targets[i]` (the primary
        // `<stage>:<onnx-name>` key the tensor already lives under, e.g.
        // `vector_estimator:onnx::MatMul_3101`).  Registering both keys
        // against the same tensor lets the runtime bind weights by their
        // stable names regardless of how the ONNX exporter numbered them
        // (Supertonic 2 vs 3).  The pretranspose pass below dedupes by
        // tensor pointer, so the extra `onnx::MatMul_` bridge keys never
        // cause a weight to be pre-transposed (or re-allocated) twice.
        {
            int64_t id_a = gguf_find_key(gguf_ctx, "supertonic.source_aliases");
            int64_t id_t = gguf_find_key(gguf_ctx, "supertonic.source_alias_targets");
            if (id_a >= 0 && id_t >= 0) {
                std::vector<std::string> aliases = get_string_array(gguf_ctx, "supertonic.source_aliases");
                std::vector<std::string> targets = get_string_array(gguf_ctx, "supertonic.source_alias_targets");
                if (aliases.size() != targets.size()) {
                    throw std::runtime_error("supertonic.source_aliases / source_alias_targets length mismatch");
                }
                for (size_t i = 0; i < aliases.size(); ++i) {
                    auto it = model.source_tensors.find(targets[i]);
                    if (it == model.source_tensors.end() || !it->second) continue;
                    // Don't clobber a real primary entry with an alias.
                    if (model.source_tensors.find(aliases[i]) == model.source_tensors.end()) {
                        model.source_tensors[aliases[i]] = it->second;
                    }
                }
            }
        }

        for (const std::string & voice_name : get_string_array(gguf_ctx, "supertonic.voice_names")) {
            supertonic_voice_style voice;
            voice.name = voice_name;
            voice.ttl = require_tensor(model, "supertonic/voices/" + voice_name + "/ttl");
            voice.dp  = require_tensor(model, "supertonic/voices/" + voice_name + "/dp");
            model.voices[voice_name] = voice;
        }

        bind_vocoder_weights(model);

        // Audit finding F1 — cache the vector-estimator RoPE θ
        // tensor on the host once at load time.  All four group
        // attention sites in `supertonic_vector_step_ggml`'s
        // production GGML path read from the same source tensor;
        // caching here avoids 4 × N_STEPS GPU→host downloads per
        // synth on a non-CPU backend.  Tensor is small (64 floats
        // typical), so the host-side copy cost is negligible
        // compared with the sync-point savings.  See
        // AUDIT_SUPERTONIC_OPENCL.md F1 + PLAN Phase 2F.
        //
        // The source tensor is mandatory for any production
        // Supertonic GGUF (all four group attention sites depend
        // on it); fail-fast at load time so the call-site
        // assumption "model.vector_rope_theta.data() is non-null"
        // can stay assertion-free.  Matches the previous behaviour
        // where the same tensor was looked up via
        // `read_f32_s16(model, "...theta")` on the hot path and would
        // throw `runtime_error("missing source tensor: ...")`.
        {
            ggml_tensor * theta_src = require_source_tensor(model,
                "vector_estimator:tts.ttl.vector_field.main_blocks.3.attn.theta");
            model.vector_rope_theta.resize((size_t) ggml_nelements(theta_src));
            if (!measure) {
                ggml_backend_tensor_get(theta_src,
                                        model.vector_rope_theta.data(),
                                        0, ggml_nbytes(theta_src));
            } else {
                measure->host_bytes += (uint64_t) ggml_nbytes(theta_src);
            }
        }

        // Audit finding F2 — compute the vocoder BN scale / shift
        // pre-bake.  Downloads the four final_norm.* tensors that
        // were just uploaded a few lines above (so this is a single
        // round-trip at load time, not per-synth), folds them into
        // the BN-fused form, and uploads to bn_scale_pre /
        // bn_shift_pre which the vocoder graph cache references
        // directly as weights.  Every subsequent synth call skips
        // the 4 reads + CPU compute + 2 uploads that the old path
        // did.  See AUDIT_SUPERTONIC_OPENCL.md F2.
        if (!measure) {
            auto download = [](ggml_tensor * t, std::vector<float> & out) {
                out.resize((size_t) ggml_nelements(t));
                ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
            };
            std::vector<float> gamma, beta, mean, var;
            download(model.vocoder.final_norm_g, gamma);
            download(model.vocoder.final_norm_b, beta);
            download(model.vocoder.final_norm_running_mean, mean);
            download(model.vocoder.final_norm_running_var,  var);
            if (gamma.size() != 512 || beta.size() != 512 ||
                mean.size() != 512  || var.size()  != 512) {
                throw std::runtime_error(
                    "vocoder final_norm.* size mismatch (expected 512 each)");
            }
            std::vector<float> bn_scale_pre(512), bn_shift_pre(512);
            for (int c = 0; c < 512; ++c) {
                bn_scale_pre[c] = gamma[c] / std::sqrt(var[c] + 1e-5f);
                bn_shift_pre[c] = beta[c] - mean[c] * bn_scale_pre[c];
            }
            ggml_backend_tensor_set(model.vocoder.bn_scale_pre,
                                    bn_scale_pre.data(), 0, 512 * sizeof(float));
            ggml_backend_tensor_set(model.vocoder.bn_shift_pre,
                                    bn_shift_pre.data(), 0, 512 * sizeof(float));
        }

        // Audit finding F6 — populate the pre-transposed t_proj
        // companions from the source tensors.  Gated on
        // `f6_active`; see the declaration block above for the
        // Phase 2A interaction note.
        if (f6_active) {
            static const char * const kF6Sources[4] = {
                "vector_estimator:onnx::MatMul_3095",
                "vector_estimator:onnx::MatMul_3140",
                "vector_estimator:onnx::MatMul_3185",
                "vector_estimator:onnx::MatMul_3230",
            };
            for (int i = 0; i < 4; ++i) {
                if (!pretrans_t_proj[i]) continue;
                auto it = model.source_tensors.find(kF6Sources[i]);
                if (it == model.source_tensors.end() || !it->second) continue;
                ggml_tensor * orig = it->second;
                // Defensive: only pre-transpose the F32 [512, 64]
                // shape the audit roster targets.  Any other layout
                // means the GGUF doesn't fit the assumed
                // architecture (or has already been quantized below
                // F32, in which case the call-site rewrite would
                // need a different lowering anyway).
                if (orig->type != GGML_TYPE_F32 ||
                    orig->ne[0] != 512 || orig->ne[1] != 64 ||
                    orig->ne[2] != 1   || orig->ne[3] != 1) {
                    continue;
                }
                if (measure) {
                    // Size-only: the tensor was declared (and priced) with
                    // buffer_w above; register the lookup key so the graph
                    // builders take the same pre-transposed path a real
                    // load enables, and skip the data fill.
                    model.source_tensors[std::string(kF6Sources[i]) + "__T"] = pretrans_t_proj[i];
                    continue;
                }
                std::vector<float> src((size_t) ggml_nelements(orig));
                ggml_backend_tensor_get(orig, src.data(), 0, ggml_nbytes(orig));
                std::vector<float> dst((size_t) 64 * 512);
                // Transpose: dst[i, j] = src[j, i] where source ne=
                // [512, 64].  Memory: src[j * 512 + i],
                // dst[i * 64 + j].
                for (int j = 0; j < 64; ++j) {
                    for (int ii = 0; ii < 512; ++ii) {
                        dst[(size_t) ii * 64 + j] = src[(size_t) j * 512 + ii];
                    }
                }
                ggml_backend_tensor_set(pretrans_t_proj[i], dst.data(), 0, dst.size() * sizeof(float));
                model.source_tensors[std::string(kF6Sources[i]) + "__T"] = pretrans_t_proj[i];
            }
        }

        // Audit follow-up #2 — F13 + F16.
        //
        // F13: pre-download the text-encoder layer-norm weights
        // that the GPU production path's scalar `layer_norm_channel_s16`
        // continuation consumes on every synth.  Roster covers the
        // four `attn_encoder.norm_layers_{1,2}.{0..3}` pairs plus
        // the trailing `speech_prompted_text_encoder.norm.norm.*`
        // pair — 18 entries total — saving ~18 GPU→host syncs per
        // synth on a non-CPU backend.  See
        // `AUDIT_SUPERTONIC_OPENCL.md` § F13 (audit follow-up #2).
        {
            auto cache_if_present = [&](const std::string & name) {
                auto it = model.source_tensors.find(name);
                if (it == model.source_tensors.end() || !it->second) return;
                std::vector<float> & dst = model.text_encoder_ln_weights[name];
                dst.resize((size_t) ggml_nelements(it->second));
                if (!measure) {
                    ggml_backend_tensor_get(it->second, dst.data(), 0, ggml_nbytes(it->second));
                } else {
                    measure->host_bytes += (uint64_t) ggml_nbytes(it->second);
                }
            };
            static const char * const kLnStems[] = {
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_1.0",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_1.1",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_1.2",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_1.3",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_2.0",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_2.1",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_2.2",
                "text_encoder:tts.ttl.text_encoder.attn_encoder.norm_layers_2.3",
                "text_encoder:tts.ttl.speech_prompted_text_encoder.norm",
            };
            for (const char * stem : kLnStems) {
                cache_if_present(std::string(stem) + ".norm.weight");
                cache_if_present(std::string(stem) + ".norm.bias");
            }
        }

        // F16: pre-download the two `tanh_k` tensors consumed by
        // the speech-prompted attention's CPU-side packing loop.
        // Each is ~50 × 256 floats; the per-synth pattern of "open
        // a fresh ggml graph + read tanh_k + pack q/k/v + run
        // flash attention + tear graph down" still requires the
        // host-side tanh_k bytes for the pack loop, but those
        // bytes don't need a fresh download on every synth.
        {
            static const char * const kTanhKSources[2] = {
                "text_encoder:/speech_prompted_text_encoder/attention1/tanh/Tanh_output_0",
                "text_encoder:/speech_prompted_text_encoder/attention2/tanh/Tanh_output_0",
            };
            for (int i = 0; i < 2; ++i) {
                auto it = model.source_tensors.find(kTanhKSources[i]);
                if (it == model.source_tensors.end() || !it->second) continue;
                model.speech_tanh_k_cache[i].resize((size_t) ggml_nelements(it->second));
                if (!measure) {
                    ggml_backend_tensor_get(it->second,
                                            model.speech_tanh_k_cache[i].data(),
                                            0, ggml_nbytes(it->second));
                } else {
                    measure->host_bytes += (uint64_t) ggml_nbytes(it->second);
                }
            }
        }

        // Materialize pre-transposed copies of matmul weights to drop the
        // runtime `cont(transpose(w))` dispatch that `dense_matmul_time_ggml_s16`
        // emits on every graph compute (~32 sites × 5 CFM steps per synth).
        // CPU's `cblas_sgemm` already handles the transpose via its `Trans`
        // flag, so this is a Metal-perf-only optimization — skip the extra
        // memory + load-time cost on CPU.  Override via
        // `SUPERTONIC_DISABLE_WEIGHT_PRETRANSPOSE=1` to debug the unpacked
        // path.
        //
        // Coexists with the F6 pre-transposed t_proj pass above: that one
        // handles 4 specific `[512, 64]` `t_proj` weights and registers
        // them under the `__T` suffix; this one handles every other
        // `:onnx::MatMul_` weight under the `:T` suffix.  No collisions.
        static const bool disable_pretranspose =
            std::getenv("SUPERTONIC_DISABLE_WEIGHT_PRETRANSPOSE") != nullptr;
        if (!disable_pretranspose && model.backend &&
            !::tts_cpp::detail::backend_is_cpu(model.backend)) {
            std::vector<std::pair<std::string, ggml_tensor *>> to_pretranspose;
            // Dedupe by tensor pointer: cross-family bridge aliases register
            // a second `:onnx::MatMul_` key (the v2 logical id) against the
            // same physical tensor as its v3 primary, so a plain name scan
            // would otherwise pre-transpose — and re-allocate — the weight
            // twice.  The runtime looks pretransposed copies up by pointer
            // (`pretransposed_weights`), so one entry per tensor suffices.
            std::unordered_set<const ggml_tensor *> seen_pre;
            for (const auto & [src_name, t] : model.source_tensors) {
                if (!t) continue;
                if (src_name.find(":onnx::MatMul_") == std::string::npos) continue;
                if (!seen_pre.insert(t).second) continue;
                if (ggml_n_dims(t) != 2) continue;
                // Pretranspose f32 weights (default precision) AND q8_0 / f16
                // weights (asymmetric load modes).  For q8_0 / f16 we
                // dequant→transpose→requantize through f32; the round-trip
                // introduces tiny rounding within the type's existing noise
                // tolerance.  This is what unlocks A3 step 2
                // (kernel_mul_mm_q8_0_f32 / kernel_mul_mm_f16_f32 dispatches
                // when both (a) the pretransposed weight is available as
                // src0 and (b) the new dense_matmul_time_wt_pretransposed_ggml
                // swaps the mul_mat args so the weight is src0).
                if (t->type != GGML_TYPE_F32 &&
                    t->type != GGML_TYPE_F16  &&
                    t->type != GGML_TYPE_Q8_0) continue;
                to_pretranspose.push_back({src_name, t});
            }
            if (!to_pretranspose.empty()) {
                ggml_init_params extra_params = {
                    /*.mem_size=*/ ggml_tensor_overhead() * to_pretranspose.size(),
                    /*.mem_buffer=*/ nullptr,
                    /*.no_alloc=*/ true,
                };
                model.ctx_w_extra = ggml_init(extra_params);
                if (!model.ctx_w_extra) {
                    throw std::runtime_error("ggml_init ctx_w_extra failed");
                }
                std::vector<std::pair<ggml_tensor *, ggml_tensor *>> orig_to_pre;
                orig_to_pre.reserve(to_pretranspose.size());
                for (const auto & [src_name, t] : to_pretranspose) {
                    // Pre tensor has same type as orig (f32 stays f32,
                    // q8_0 stays q8_0); only the shape swaps.
                    ggml_tensor * tt = ggml_new_tensor_2d(model.ctx_w_extra,
                        t->type, t->ne[1], t->ne[0]);
                    const std::string tt_name = std::string(ggml_get_name(t)) + ":T";
                    ggml_set_name(tt, tt_name.c_str());
                    model.source_tensors[src_name + ":T"] = tt;
                    orig_to_pre.push_back({t, tt});
                }
                if (measure) {
                    measure->extra_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
                        model.ctx_w_extra, ::tts_cpp::detail::weight_buffer_type(model.backend));
                    supertonic_mark_externally_allocated(model.ctx_w_extra);
                    // Register the pointer map so the graph builders take the
                    // same pretransposed dispatch a real load enables; the
                    // per-weight transpose staging is skipped (data-free).
                    for (const auto & [orig, pre] : orig_to_pre) {
                        model.pretransposed_weights[orig] = pre;
                    }
                } else {
                model.buffer_w_extra = ggml_backend_alloc_ctx_tensors_from_buft(
                    model.ctx_w_extra, ::tts_cpp::detail::weight_buffer_type(model.backend));
                if (!model.buffer_w_extra) {
                    throw std::runtime_error(
                        "ggml_backend_alloc_ctx_tensors ctx_w_extra failed");
                }
                // Upload the transposed data.  For f32 weights this is a
                // straight host-side reorder.  For q8_0 weights we dequant
                // to f32, transpose in f32, then requantize via from_float
                // into the pretransposed q8_0 tensor.  Both directions go
                // through the public ggml type-traits APIs.
                for (const auto & [orig, pre] : orig_to_pre) {
                    const int OC = (int) orig->ne[0];
                    const int IC = (int) orig->ne[1];
                    const size_t n = (size_t) OC * IC;

                    // Step 1: download `orig` data, dequantize to f32 if needed.
                    std::vector<float> host_orig_f32(n);
                    if (orig->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_get(orig, host_orig_f32.data(), 0,
                                                n * sizeof(float));
                    } else {
                        std::vector<uint8_t> raw(ggml_nbytes(orig));
                        ggml_backend_tensor_get(orig, raw.data(), 0, raw.size());
                        const ggml_type_traits * tr = ggml_get_type_traits(orig->type);
                        if (!tr || !tr->to_float) {
                            throw std::runtime_error(
                                std::string("pretranspose: missing to_float for ") +
                                ggml_type_name(orig->type));
                        }
                        tr->to_float(raw.data(), host_orig_f32.data(), (int64_t) n);
                    }

                    // Step 2: transpose in f32.
                    std::vector<float> host_pre_f32(n);
                    for (int oc = 0; oc < OC; ++oc) {
                        for (int ic = 0; ic < IC; ++ic) {
                            host_pre_f32[(size_t) ic + (size_t) oc * IC] =
                                host_orig_f32[(size_t) oc + (size_t) ic * OC];
                        }
                    }

                    // Step 3: upload (requantizing if needed).
                    if (pre->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_set(pre, host_pre_f32.data(), 0,
                                                n * sizeof(float));
                    } else {
                        const size_t dst_bytes = ggml_row_size(pre->type, n);
                        std::vector<uint8_t> raw(dst_bytes);
                        // from_float lives in the DL CPU backend; quantize via
                        // the ggml-base ggml_quantize_chunk() API instead.
                        ggml_quantize_chunk(pre->type, host_pre_f32.data(),
                                            raw.data(), /*start=*/0, /*nrows=*/1,
                                            /*n_per_row=*/(int64_t) n, /*imatrix=*/nullptr);
                        ggml_backend_tensor_set(pre, raw.data(), 0, raw.size());
                    }
                    model.pretransposed_weights[orig] = pre;
                }
                }  // !measure
            }
        }

        if (measure) {
            // Persistent host baseline a real load keeps beyond the tensor
            // caches counted above: the GGUF's tts.json payload and the
            // lazily-filled duration scalar-weight cache (documented ~3-5 MiB
            // steady state; charged at the top of that range -- the strict
            // direction).
            measure->host_bytes += (uint64_t) model.tts_json.size();
            measure->host_bytes += 5ull * 1024 * 1024;
        }

        // The scheduler (model.sched_fb) is created lazily by
        // supertonic_sched_alloc via sched_fallback_ensure on the first
        // sched-needing dispatch; CPU-only / fully-supported-GPU models that
        // never route through it never build one.
    } catch (const std::exception & e) {
        fprintf(stderr, "load_supertonic_gguf: %s\n", e.what());
        gguf_free(gguf_ctx);
        if (tmp_ctx) ggml_free(tmp_ctx);
        free_supertonic_model(model);
        return false;
    }

    gguf_free(gguf_ctx);
    if (tmp_ctx) { ggml_free(tmp_ctx); tmp_ctx = nullptr; }
    // Mark this model alive only after all the load steps succeeded.
    // The per-stage thread_local graph caches consult is_supertonic_alive()
    // before calling ggml_gallocr_free() to skip the free path against a
    // backend that's already been torn down.
    register_supertonic_alive(model.generation_id);
    return true;
}

bool load_supertonic_gguf(const std::string & path,
                          supertonic_model & model,
                          int n_gpu_layers,
                          bool verbose,
                          int f16_weights,
                          supertonic_precision precision,
                          int vulkan_device,
                          const std::vector<std::string> & f16_weights_deny_list,
                          const std::string & backend) {
    return load_supertonic_gguf_impl(path, model, n_gpu_layers, verbose, f16_weights,
                                     precision, vulkan_device, f16_weights_deny_list,
                                     /*measure=*/nullptr, backend);
}

bool load_supertonic_gguf_metadata_only(const std::string & path,
                                        supertonic_model & model,
                                        int n_gpu_layers,
                                        int f16_weights,
                                        supertonic_precision precision,
                                        int vulkan_device,
                                        const std::vector<std::string> & f16_weights_deny_list,
                                        supertonic_fit_load_measure & out,
                                        const std::string & backend) {
    out = supertonic_fit_load_measure{};
    return load_supertonic_gguf_impl(path, model, n_gpu_layers, /*verbose=*/false,
                                     f16_weights, precision, vulkan_device,
                                     f16_weights_deny_list, &out, backend);
}

void free_supertonic_model(supertonic_model & model) {
    // Free this model's graph buffers on every worker while the backend is alive.
    if (model.backend && model.generation_id != 0) {
        release_supertonic_thread_local_caches(model.generation_id);
    }
    if (model.generation_id != 0) {
        unregister_supertonic_alive(model.generation_id);
    }
    // Free the scheduler bundle before the backends / buffers
    // it references (ordering contract in sched_dispatch.h); the sched holds
    // non-owning pointers to model.backend, so tearing that down first would
    // leave the sched with dangling references during its destructor.
    ::tts_cpp::detail::sched_fallback_free(model.sched_fb);
    if (model.buffer_w_extra) {
        ggml_backend_buffer_free(model.buffer_w_extra);
        model.buffer_w_extra = nullptr;
    }
    if (model.buffer_w) {
        ggml_backend_buffer_free(model.buffer_w);
        model.buffer_w = nullptr;
    }
    if (model.backend) {
        ggml_backend_free(model.backend);
        model.backend = nullptr;
    }
    if (model.ctx_w_extra) {
        ggml_free(model.ctx_w_extra);
        model.ctx_w_extra = nullptr;
    }
    if (model.ctx_w) {
        ggml_free(model.ctx_w);
        model.ctx_w = nullptr;
    }
    model.pretransposed_weights.clear();
    model.tensors.clear();
    model.source_tensors.clear();
    model.low_bit_source_tensors.clear();
    model.vocoder = {};
    model.voices.clear();
    model.unicode_indexer.clear();
    model.languages.clear();
    model.tts_json.clear();
    // Reset the OpenCL optimization caches (audit F1 / F9 + F13 /
    // F16) added to supertonic_model.  The vector-estimator RoPE θ
    // cache is a bare std::vector so its clear() is sufficient; the
    // time embedding cache map is mutable so we clear it explicitly
    // here even though dtor would handle it on the next load reuse.
    model.vector_rope_theta.clear();
    model.time_emb_cache.clear();
    model.text_encoder_ln_weights.clear();
    for (auto & v : model.speech_tanh_k_cache) v.clear();
    model.scalar_weight_cache.clear();
    model.generation_id = 0;
}

} // namespace tts_cpp::supertonic::detail

