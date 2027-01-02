#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "core/model_manager.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>

struct avf_cancel_token {
    std::atomic<bool> cancelled{false};
};

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__APPLE__)
#  include <sys/sysctl.h>
#elif defined(__linux__)
#  include <sys/sysinfo.h>
#endif

namespace {

std::string to_lower_ascii(const char * s) {
    if (!s) return "";
    std::string out(s);
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

uint32_t detect_system_ram_mb() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint32_t>(st.ullTotalPhys / (1024ULL * 1024ULL));
    }
#elif defined(__APPLE__)
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && mem_bytes > 0) {
        return static_cast<uint32_t>(mem_bytes / (1024ULL * 1024ULL));
    }
#elif defined(__linux__)
    struct sysinfo info{};
    if (sysinfo(&info) == 0) {
        const uint64_t bytes = static_cast<uint64_t>(info.totalram) * static_cast<uint64_t>(info.mem_unit);
        if (bytes > 0) return static_cast<uint32_t>(bytes / (1024ULL * 1024ULL));
    }
#endif
    return 4096u;
}

void fill_spec(avf_model_spec_t & spec,
               avf_model_kind_t kind,
               const char * name,
               const char * quant,
               const char * filename) {
    spec.struct_size = sizeof(avf_model_spec_t);
    spec.kind = kind;
    std::snprintf(spec.name, sizeof(spec.name), "%s", name);
    std::snprintf(spec.quant, sizeof(spec.quant), "%s", quant);
    std::snprintf(spec.filename, sizeof(spec.filename), "%s", filename);
}

} // namespace

extern "C" {

const char * avf_version(void) {
    return AVF_VERSION_STRING;
}

uint32_t avf_abi_version(void) {
    return AVF_ABI_VERSION;
}

const char * avf_status_string(avf_status_t status) {
    switch (status) {
        case AVF_OK:                      return "ok";
        case AVF_ERR_INVALID_ARG:         return "invalid_argument";
        case AVF_ERR_NOT_FOUND:           return "not_found";
        case AVF_ERR_LOAD_FAILED:         return "load_failed";
        case AVF_ERR_UNSUPPORTED_BACKEND: return "unsupported_backend";
        case AVF_ERR_NO_GPU:              return "no_gpu";
        case AVF_ERR_RUNTIME:             return "runtime_error";
        case AVF_ERR_CANCELLED:           return "cancelled";
        case AVF_ERR_DISABLED_FEATURE:    return "disabled_feature";
        case AVF_ERR_OOM:                 return "out_of_memory";
        case AVF_ERR_NETWORK:             return "network_error";
        case AVF_ERR_CHECKSUM:            return "checksum_mismatch";
        case AVF_ERR_DEVICE_DISCONNECTED: return "device_disconnected";
    }
    return "unknown";
}

const char * avf_last_error(void) {
    return assistvoxflow::core::get_last_error();
}

avf_status_t avf_get_capabilities(avf_capabilities_t * out_caps) try {
    if (!out_caps || out_caps->struct_size < sizeof(avf_capabilities_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_capabilities_t pointer or struct_size");
    }
    assistvoxflow::core::clear_last_error();

    out_caps->abi_version = AVF_ABI_VERSION;
#ifdef AVF_HAS_STT
    out_caps->stt_enabled = true;
#else
    out_caps->stt_enabled = false;
#endif
#ifdef AVF_HAS_TTS
    out_caps->tts_enabled = true;
#else
    out_caps->tts_enabled = false;
#endif
#ifdef AVF_HAS_VAD
    out_caps->vad_enabled = true;
#else
    out_caps->vad_enabled = false;
#endif
#ifdef AVF_HAS_GTCRN
    out_caps->gtcrn_enabled = true;
#else
    out_caps->gtcrn_enabled = false;
#endif
#ifdef AVF_HAS_AEC3
    out_caps->aec3_enabled = true;
#else
    out_caps->aec3_enabled = false;
#endif
#ifdef AVF_HAS_AGC2
    out_caps->agc2_enabled = true;
#else
    out_caps->agc2_enabled = false;
#endif
#ifdef AVF_HAS_AUDIO_IO
    out_caps->audio_io_enabled = true;
#else
    out_caps->audio_io_enabled = false;
#endif
#ifdef AVF_HAS_VULKAN
    out_caps->vulkan_enabled = true;
#else
    out_caps->vulkan_enabled = false;
#endif
#ifdef AVF_HAS_CUDA
    out_caps->cuda_enabled = true;
#else
    out_caps->cuda_enabled = false;
#endif
#ifdef AVF_HAS_METAL
    out_caps->metal_enabled = true;
#else
    out_caps->metal_enabled = false;
#endif
    out_caps->device_count = static_cast<uint32_t>(assistvoxflow::backend::device_count());
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_get_hardware_profile(avf_hardware_profile_t * out_profile) try {
    if (!out_profile || out_profile->struct_size < sizeof(avf_hardware_profile_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_hardware_profile_t pointer or struct_size");
    }
    assistvoxflow::core::clear_last_error();
    const auto devs = assistvoxflow::backend::enumerate_devices();

    avf_device_type_t best_type = AVF_DEVICE_CPU;
    uint32_t best_vram_mb = 0;
    for (const auto & d : devs) {
        const uint32_t vram_mb = static_cast<uint32_t>(d.total_memory_bytes / (1024ULL * 1024ULL));
        if ((d.type == AVF_DEVICE_NPU || d.type == AVF_DEVICE_GPU) &&
            (best_type != AVF_DEVICE_NPU && best_type != AVF_DEVICE_GPU)) {
            best_type = d.type;
            best_vram_mb = vram_mb;
        } else if (d.type == AVF_DEVICE_IGPU && best_type == AVF_DEVICE_CPU) {
            best_type = d.type;
            best_vram_mb = vram_mb;
        } else if (d.type == best_type && vram_mb > best_vram_mb) {
            best_vram_mb = vram_mb;
        }
    }

    const unsigned hc = std::thread::hardware_concurrency();
    out_profile->best_device = best_type;
    out_profile->vram_mb = best_vram_mb;
    out_profile->ram_mb = detect_system_ram_mb();
    out_profile->cpu_cores = hc > 0 ? hc : 4u;
#ifdef AVF_HAS_VULKAN
    out_profile->vulkan_available = true;
#else
    out_profile->vulkan_available = false;
#endif
#ifdef AVF_HAS_CUDA
    out_profile->cuda_available = true;
#else
    out_profile->cuda_available = false;
#endif
#ifdef AVF_HAS_METAL
    out_profile->metal_available = true;
#else
    out_profile->metal_available = false;
#endif
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_recommend_model(avf_model_kind_t kind,
                                 const char * preferred_model,
                                 const char * preferred_quant,
                                 avf_model_spec_t * out_spec) try {
    if (!out_spec || out_spec->struct_size < sizeof(avf_model_spec_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_model_spec_t pointer or struct_size");
    }

    const std::string req_model = to_lower_ascii(preferred_model);
    const std::string req_quant = to_lower_ascii(preferred_quant);
    const bool auto_model = req_model.empty() || req_model == "auto";
    const bool auto_quant = req_quant.empty() || req_quant == "auto";

    // Only probe GPU/Vulkan hardware when auto-selection actually depends on it.
    auto probe_hw = [&](avf_hardware_profile_t & hw) -> avf_status_t {
        hw = avf_hardware_profile_t{};
        hw.struct_size = sizeof(hw);
        return avf_get_hardware_profile(&hw);
    };

    std::string model = req_model;
    std::string quant = auto_quant ? "" : req_quant;
    std::string filename;

    if (kind == AVF_MODEL_STT) {
        if (auto_model) {
            avf_hardware_profile_t hw{};
            const avf_status_t st = probe_hw(hw);
            if (st != AVF_OK) return st;

            const bool discrete = hw.best_device == AVF_DEVICE_GPU || hw.best_device == AVF_DEVICE_NPU;
            if (discrete && (hw.vram_mb == 0 || hw.vram_mb >= 4096)) {
                model = "large-v3-turbo";
            } else if (hw.ram_mb >= 4096) {
                model = discrete || hw.best_device == AVF_DEVICE_IGPU ? "small" : "base";
            } else {
                model = "tiny";
            }
        }

        if (model == "balbal-v2" || model == "balbal-v2-manas" || model == "whisper-small-tr") {
            if (auto_quant) quant = "q8_0";
            if (quant == "q8_0" || quant == "f16" || quant == "f32") {
                if (model == "whisper-small-tr") {
                    filename = "ggml-" + model + (quant == "f32" ? "" : "-" + quant) + ".bin";
                } else {
                    filename = model + "-" + quant + ".gguf";
                }
            }
        } else {
            const char * q5 = nullptr;
            if (model == "tiny" || model == "tiny.en" || model == "base" ||
                model == "base.en" || model == "small" || model == "small.en") {
                q5 = "q5_1";
            } else if (model == "medium" || model == "medium.en" ||
                       model == "large-v3" || model == "large-v3-turbo") {
                q5 = "q5_0";
            }
            if (!q5) return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Unknown STT model: " + model);

            if (auto_quant) quant = model == "tiny" ? "f16" : q5;
            if (quant == "f16") {
                filename = "ggml-" + model + ".bin";
            } else if (quant == q5 || (quant == "q8_0" && model != "large-v3")) {
                filename = "ggml-" + model + "-" + quant + ".bin";
            }
        }
    } else if (kind == AVF_MODEL_TTS) {
        if (auto_model) model = "supertonic-3";
        if (model != "supertonic-3") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Unknown TTS model: " + model);
        }
        if (auto_quant) {
            avf_hardware_profile_t hw{};
            const avf_status_t st = probe_hw(hw);
            if (st != AVF_OK) return st;
            const bool prefer_f16 = (hw.best_device == AVF_DEVICE_GPU || hw.best_device == AVF_DEVICE_NPU) &&
                                    (hw.vram_mb == 0 || hw.vram_mb >= 2048);
            quant = prefer_f16 ? "f16" : "q8_0";
        }
        if (quant == "q8_0" || quant == "f16" || quant == "f32") {
            filename = model + "-" + quant + ".gguf";
        }
    } else if (kind == AVF_MODEL_VAD) {
        if (auto_model) model = "silero-v6.2.0";
        if (model != "silero-v6.2.0") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Unknown VAD model: " + model);
        }
        if (auto_quant) quant = "f32";
        if (quant == "f32") filename = "ggml-silero-v6.2.0.bin";
    } else if (kind == AVF_MODEL_DENOISER) {
        if (auto_model) model = "gtcrn-streaming";
        if (model != "gtcrn-streaming" && model != "gtcrn-dns3" && model != "gtcrn-vctk") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Unknown denoiser model: " + model);
        }
        if (auto_quant) quant = "f32";
        if (quant == "f32") filename = "gtcrn_" + model.substr(6) + ".safetensors";
    } else {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Unknown avf_model_kind_t");
    }

    if (filename.empty()) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Unsupported quant for " + model + ": " + quant);
    }
    assistvoxflow::core::clear_last_error();
    fill_spec(*out_spec, kind, model.c_str(), quant.c_str(), filename.c_str());
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_list_devices(avf_device_info_t * out_devices,
                              size_t max_devices,
                              size_t * out_count) try {
    if (!out_count) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "out_count must not be NULL");
    }
    assistvoxflow::core::clear_last_error();
    *out_count = assistvoxflow::backend::device_count();
    if (out_devices) {
        assistvoxflow::backend::fill_devices(out_devices, std::min(*out_count, max_devices), true);
    }
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_audio_buffer_free(avf_audio_buffer_t * buf) {
    if (!buf) return;
    std::free(buf->samples);
    std::memset(buf, 0, sizeof(*buf));
}

void avf_stt_result_free(avf_stt_result_t * res) {
    if (!res) return;
    std::free(res->text);
    if (res->segments) {
        for (size_t i = 0; i < res->n_segments; ++i) {
            std::free(res->segments[i].text);
        }
        std::free(res->segments);
    }
    std::memset(res, 0, sizeof(*res));
}

static avf_status_t map_avf_mm_error(assistvoxflow::core::ModelManagerError err) {
    switch (err) {
        case assistvoxflow::core::ModelManagerError::Ok: return AVF_OK;
        case assistvoxflow::core::ModelManagerError::InvalidArg: return AVF_ERR_INVALID_ARG;
        case assistvoxflow::core::ModelManagerError::Io: return AVF_ERR_RUNTIME;
        case assistvoxflow::core::ModelManagerError::Json: return AVF_ERR_RUNTIME;
        case assistvoxflow::core::ModelManagerError::NotFound: return AVF_ERR_NOT_FOUND;
        case assistvoxflow::core::ModelManagerError::Network: return AVF_ERR_NETWORK;
        case assistvoxflow::core::ModelManagerError::Checksum: return AVF_ERR_CHECKSUM;
        case assistvoxflow::core::ModelManagerError::Cancelled: return AVF_ERR_CANCELLED;
        case assistvoxflow::core::ModelManagerError::Unsupported: return AVF_ERR_DISABLED_FEATURE;
    }
    return AVF_ERR_RUNTIME;
}

static const char * kind_to_cstr(avf_model_kind_t k) {
    switch (k) {
        case AVF_MODEL_STT: return "stt";
        case AVF_MODEL_TTS: return "tts";
        case AVF_MODEL_VAD: return "vad";
        case AVF_MODEL_DENOISER: return "denoiser";
    }
    return "";
}

avf_status_t avf_get_resource_usage(avf_resource_usage_t * out_usage) {
    if (!out_usage || out_usage->struct_size < sizeof(avf_resource_usage_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_resource_usage_t");
    }
    std::memset(out_usage, 0, sizeof(*out_usage));
    out_usage->struct_size = sizeof(avf_resource_usage_t);
    out_usage->vram_budget_is_advisory = true;
    out_usage->active_threads = std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
    if (FILE * fp = std::fopen("/proc/self/status", "r")) {
        char line[256]{};
        while (std::fgets(line, sizeof(line), fp)) {
            unsigned long kb = 0;
            if (std::sscanf(line, "VmRSS: %lu kB", &kb) == 1) {
                out_usage->rss_mb = static_cast<uint32_t>(kb / 1024UL);
                break;
            }
        }
        std::fclose(fp);
    }
#endif
    return AVF_OK;
}

avf_status_t avf_estimate_model_memory(avf_model_kind_t kind,
                                       const char * name,
                                       const char * quant,
                                       uint32_t * out_vram_mb,
                                       uint32_t * out_ram_mb) try {
    if (!name || (!out_vram_mb && !out_ram_mb)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "name and at least one output pointer required");
    }
    const auto entry = assistvoxflow::core::find_catalog_entry(kind_to_cstr(kind), name, quant ? quant : "");
    if (!entry.has_value()) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Model not found in catalog");
    }
    if (out_vram_mb) *out_vram_mb = entry->estimated_vram_mb;
    if (out_ram_mb) *out_ram_mb = entry->estimated_ram_mb;
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_cancel_token_t * avf_cancel_token_create(void) {
    return new (std::nothrow) avf_cancel_token{};
}

void avf_cancel_token_cancel(avf_cancel_token_t * token) {
    if (token) token->cancelled.store(true, std::memory_order_release);
}

int avf_cancel_token_is_cancelled(const avf_cancel_token_t * token) {
    return (token && token->cancelled.load(std::memory_order_acquire)) ? 1 : 0;
}

void avf_cancel_token_free(avf_cancel_token_t * token) {
    delete token;
}

avf_status_t avf_catalog_get_json(char ** out_json, size_t * out_len) try {
    if (!out_json) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "out_json must not be NULL");
    }
    *out_json = nullptr;
    if (out_len) *out_len = 0;
    std::string override_storage;
    const auto json = assistvoxflow::core::load_catalog_json(override_storage);
    char * buf = static_cast<char *>(std::malloc(json.size() + 1));
    if (!buf) {
        return assistvoxflow::core::fail(AVF_ERR_OOM, "Out of memory");
    }
    std::memcpy(buf, json.data(), json.size());
    buf[json.size()] = '\0';
    *out_json = buf;
    if (out_len) *out_len = json.size();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_string_free(char * ptr) {
    std::free(ptr);
}

avf_status_t avf_model_default_cache_root(char * out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Valid output buffer required");
    }
    try {
        const std::string dir = assistvoxflow::core::default_cache_root().string();
        if (dir.size() + 1 > out_cap) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Output buffer too small");
        }
        std::memcpy(out_buf, dir.data(), dir.size() + 1);
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

avf_status_t avf_model_default_cache_dir(char * out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Valid output buffer required");
    }
    try {
        const std::string dir = assistvoxflow::core::default_model_cache_dir().string();
        if (dir.size() + 1 > out_cap) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Output buffer too small");
        }
        std::memcpy(out_buf, dir.data(), dir.size() + 1);
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

avf_status_t avf_model_resolve_cached(const char * kind,
                                      const char * name,
                                      const char * quant,
                                      const char * cache_dir,
                                      int verify,
                                      char * out_path,
                                      size_t out_cap) {
    if (!name || !out_path || out_cap == 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "name and valid output buffer required");
    }
    try {
        const auto res = assistvoxflow::core::resolve_cached_model(
            kind ? kind : "", name, quant ? quant : "",
            cache_dir ? std::filesystem::path(cache_dir) : std::filesystem::path{},
            verify != 0);
        if (!res.ok()) {
            return assistvoxflow::core::fail(map_avf_mm_error(res.error), res.message);
        }
        const std::string p = res.path.string();
        if (p.size() + 1 > out_cap) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Output buffer too small");
        }
        std::memcpy(out_path, p.data(), p.size() + 1);
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

avf_status_t avf_model_download(const char * kind,
                                const char * name,
                                const char * quant,
                                const char * cache_dir,
                                avf_cancel_token_t * cancel_token,
                                avf_download_progress_cb_t on_progress,
                                void * user_data,
                                char * out_path,
                                size_t out_cap) {
    if (!name || !out_path || out_cap == 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "name and valid output buffer required");
    }
    try {
        assistvoxflow::core::DownloadProgressFn prog;
        if (on_progress) {
            prog = [on_progress, user_data](std::uint64_t dl, std::uint64_t total) {
                return on_progress(dl, total, user_data) == 0;
            };
        }
        const auto res = assistvoxflow::core::download_model(
            kind ? kind : "", name, quant ? quant : "",
            cache_dir ? std::filesystem::path(cache_dir) : std::filesystem::path{},
            cancel_token ? &cancel_token->cancelled : nullptr, prog);
        if (!res.ok()) {
            return assistvoxflow::core::fail(map_avf_mm_error(res.error), res.message);
        }
        const std::string p = res.path.string();
        if (p.size() + 1 > out_cap) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Output buffer too small");
        }
        std::memcpy(out_path, p.data(), p.size() + 1);
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

avf_status_t avf_model_delete(const char * kind,
                              const char * name,
                              const char * quant,
                              const char * cache_dir) {
    if (!name) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "name must not be NULL");
    }
    try {
        const auto res = assistvoxflow::core::delete_cached_model(
            kind ? kind : "", name, quant ? quant : "",
            cache_dir ? std::filesystem::path(cache_dir) : std::filesystem::path{});
        if (!res.ok()) {
            return assistvoxflow::core::fail(map_avf_mm_error(res.error), res.message);
        }
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

avf_status_t avf_model_verify_sha256(const char * file_path,
                                     const char * expected_sha256_hex) {
    if (!file_path || !expected_sha256_hex) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "file_path and expected_sha256_hex required");
    }
    try {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file_path, ec) || ec) {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "File not found");
        }
        if (!assistvoxflow::core::verify_file_sha256(file_path, expected_sha256_hex)) {
            return assistvoxflow::core::fail(AVF_ERR_CHECKSUM, "SHA-256 verification failed");
        }
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown error");
    }
}

} // extern "C"
