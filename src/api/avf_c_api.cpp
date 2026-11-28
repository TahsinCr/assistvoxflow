#include "assistvoxflow/assistvoxflow.h"
#include "backend/avf_device_policy.hpp"
#include "core/avf_error.hpp"

#include <cstdlib>
#include <cstring>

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
