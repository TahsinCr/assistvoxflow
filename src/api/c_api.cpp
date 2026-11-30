#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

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
    }
    return "unknown";
}

const char * avf_last_error(void) {
    return assistvoxflow::core::get_last_error();
}

avf_status_t avf_get_capabilities(avf_capabilities_t * out_caps) {
    if (!out_caps || out_caps->struct_size < sizeof(avf_capabilities_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_capabilities_t pointer or struct_size");
    }
    assistvoxflow::core::clear_last_error();
    const auto devs = assistvoxflow::backend::enumerate_devices();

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
#ifdef __APPLE__
    out_caps->metal_enabled = true;
#else
    out_caps->metal_enabled = false;
#endif
    out_caps->device_count = static_cast<uint32_t>(devs.size());
    return AVF_OK;
}

avf_status_t avf_get_hardware_profile(avf_hardware_profile_t * out_profile) {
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
#ifdef __APPLE__
    out_profile->metal_available = true;
#else
    out_profile->metal_available = false;
#endif
    return AVF_OK;
}

avf_status_t avf_recommend_model(avf_model_kind_t kind,
                                 const char * preferred_model,
                                 const char * preferred_quant,
                                 avf_model_spec_t * out_spec) {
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

    if (kind == AVF_MODEL_STT) {
        if (!auto_model) {
            if (req_model == "balbal-v2-manas") {
                const char * q = (!auto_quant && req_quant == "f16") ? "f16" : "q8_0";
                const char * fn = (!auto_quant && req_quant == "f16") ? "balbal-v2-manas-f16.gguf" : "balbal-v2-manas-q8_0.gguf";
                fill_spec(*out_spec, kind, "balbal-v2-manas", q, fn);
                return AVF_OK;
            }
            if (req_model == "balbal-v2") {
                fill_spec(*out_spec, kind, "balbal-v2", "q8_0", "balbal-v2-q8_0.gguf");
                return AVF_OK;
            }
            if (req_model == "large-v3-turbo") {
                fill_spec(*out_spec, kind, "large-v3-turbo", "q5_0", "ggml-large-v3-turbo-q5_0.bin");
                return AVF_OK;
            }
            if (req_model == "small") {
                fill_spec(*out_spec, kind, "small", "q5_1", "ggml-small-q5_1.bin");
                return AVF_OK;
            }
            if (req_model == "base") {
                fill_spec(*out_spec, kind, "base", "q5_1", "ggml-base-q5_1.bin");
                return AVF_OK;
            }
            if (req_model == "tiny") {
                fill_spec(*out_spec, kind, "tiny", "f16", "ggml-tiny.bin");
                return AVF_OK;
            }
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                             std::string("Unknown STT model: ") + preferred_model);
        }

        avf_hardware_profile_t hw{};
        const avf_status_t st = probe_hw(hw);
        if (st != AVF_OK) return st;

        if ((hw.best_device == AVF_DEVICE_GPU || hw.best_device == AVF_DEVICE_NPU) &&
            (hw.vram_mb == 0 || hw.vram_mb >= 4096)) {
            fill_spec(*out_spec, kind, "large-v3-turbo", "q5_0", "ggml-large-v3-turbo-q5_0.bin");
        } else if ((hw.best_device == AVF_DEVICE_GPU || hw.best_device == AVF_DEVICE_IGPU || hw.best_device == AVF_DEVICE_NPU) &&
                   hw.ram_mb >= 4096) {
            fill_spec(*out_spec, kind, "small", "q5_1", "ggml-small-q5_1.bin");
        } else if (hw.ram_mb >= 4096) {
            fill_spec(*out_spec, kind, "base", "q5_1", "ggml-base-q5_1.bin");
        } else {
            fill_spec(*out_spec, kind, "tiny", "f16", "ggml-tiny.bin");
        }
        return AVF_OK;
    }

    if (kind == AVF_MODEL_TTS) {
        if (!auto_model && req_model != "supertonic-3") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                             std::string("Unknown TTS model: ") + preferred_model);
        }
        bool prefer_f16 = false;
        if (auto_quant) {
            avf_hardware_profile_t hw{};
            const avf_status_t st = probe_hw(hw);
            if (st != AVF_OK) return st;
            prefer_f16 = (hw.best_device == AVF_DEVICE_GPU || hw.best_device == AVF_DEVICE_NPU) &&
                         (hw.vram_mb == 0 || hw.vram_mb >= 2048);
        }
        const char * q = !auto_quant ? req_quant.c_str() : (prefer_f16 ? "f16" : "q8_0");
        if (std::string(q) == "f16") {
            fill_spec(*out_spec, kind, "supertonic-3", "f16", "supertonic-3-f16.gguf");
            return AVF_OK;
        }
        if (std::string(q) == "q8_0") {
            fill_spec(*out_spec, kind, "supertonic-3", "q8_0", "supertonic-3-q8_0.gguf");
            return AVF_OK;
        }
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("Unsupported TTS quant: ") + q);
    }

    if (kind == AVF_MODEL_VAD) {
        if (!auto_model && req_model != "silero-v6.2.0") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                             std::string("Unknown VAD model: ") + preferred_model);
        }
        fill_spec(*out_spec, kind, "silero-v6.2.0", "f32", "ggml-silero-v6.2.0.bin");
        return AVF_OK;
    }

    if (kind == AVF_MODEL_DENOISER) {
        if (!auto_model && req_model != "gtcrn-streaming") {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                             std::string("Unknown denoiser model: ") + preferred_model);
        }
        fill_spec(*out_spec, kind, "gtcrn-streaming", "f32", "gtcrn_streaming.safetensors");
        return AVF_OK;
    }

    return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Unknown avf_model_kind_t");
}

avf_status_t avf_list_devices(avf_device_info_t * out_devices,
                              size_t max_devices,
                              size_t * out_count) {
    if (!out_count) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "out_count must not be NULL");
    }
    assistvoxflow::core::clear_last_error();
    const auto devs = assistvoxflow::backend::enumerate_devices();
    *out_count = devs.size();
    if (out_devices && max_devices > 0) {
        const size_t n = devs.size() < max_devices ? devs.size() : max_devices;
        std::memcpy(out_devices, devs.data(), n * sizeof(avf_device_info_t));
    }
    return AVF_OK;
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

} // extern "C"
