#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"

#include <whisper.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>

struct avf_vad {
    struct whisper_vad_context * vctx = nullptr;
    float threshold = 0.5f;
    float last_prob = 0.0f;
    bool faulted = false;
};

extern "C" {

avf_status_t avf_vad_create(const avf_vad_config_t * config, avf_vad_t ** out_vad) try {
    if (out_vad) *out_vad = nullptr;
    if (!config || !out_vad || config->struct_size < sizeof(avf_vad_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_vad_config_t or out_vad");
    }
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::isfinite(config->threshold) || config->threshold < 0.0f || config->threshold > 1.0f) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "VAD threshold must be finite and in [0.0, 1.0]");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("VAD model not found: ") + config->model_path);
    }

    auto vparams = whisper_vad_default_context_params();
    vparams.n_threads = config->threads > 0 ? config->threads : 1;
    vparams.use_gpu = false; // Lightweight Silero VAD defaults to CPU

    assistvoxflow::backend::ensure_ggml_loaded();

    std::unique_ptr<whisper_vad_context, decltype(&whisper_vad_free)> vctx(
        whisper_vad_init_from_file_with_params(config->model_path, vparams), whisper_vad_free);
    if (!vctx) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED,
                                         std::string("Failed to load Silero VAD model: ") + config->model_path);
    }
    // Zero-initialize LSTM hidden/cell state buffer before streaming no-reset detection
    whisper_vad_reset_state(vctx.get());

    auto * handle = new avf_vad();
    handle->vctx = vctx.release();
    handle->threshold = config->threshold;

    assistvoxflow::core::clear_last_error();
    *out_vad = handle;
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_vad_free(avf_vad_t * vad) {
    if (!vad) return;
    if (vad->vctx) whisper_vad_free(vad->vctx);
    delete vad;
}

avf_status_t avf_vad_reset(avf_vad_t * vad) try {
    if (!vad || !vad->vctx) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid VAD handle");
    }
    vad->last_prob = 0.0f;
    vad->faulted = true;
    whisper_vad_reset_state(vad->vctx);
    vad->faulted = false;
    assistvoxflow::core::clear_last_error();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_vad_set_threshold(avf_vad_t * vad, float threshold) {
    if (vad && std::isfinite(threshold)) {
        vad->threshold = std::clamp(threshold, 0.0f, 1.0f);
    }
}

float avf_vad_last_prob(const avf_vad_t * vad) {
    return vad ? vad->last_prob : 0.0f;
}

avf_status_t avf_vad_detect(avf_vad_t * vad,
                            const float * samples_16k_f32,
                            size_t n_samples,
                            bool * out_is_speech) try {
    if (!vad || !vad->vctx || !out_is_speech) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid vad or out_is_speech");
    }
    *out_is_speech = false;
    if (vad->faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Reset the VAD before continuing inference");
    }
    if (!samples_16k_f32 && n_samples > 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "PCM pointer is null for a non-empty input");
    }
    if (n_samples > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "PCM input exceeds the maximum supported sample count");
    }
    if (n_samples == 0) {
        return AVF_OK;
    }
    if (!assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "VAD PCM must be finite and within [-16, 16]");
    }

    if (!whisper_vad_detect_speech_no_reset(vad->vctx, samples_16k_f32, static_cast<int>(n_samples))) {
        avf_vad_reset(vad);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "whisper_vad_detect_speech_no_reset failed");
    }

    const int n_probs = whisper_vad_n_probs(vad->vctx);
    const float * probs = whisper_vad_probs(vad->vctx);
    float max_prob = 0.0f;
    if (!probs || n_probs <= 0) {
        avf_vad_reset(vad);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Silero VAD returned no probabilities");
    }
    for (int i = 0; i < n_probs; ++i) {
        if (!(probs[i] >= 0.0f && probs[i] <= 1.0f)) {
            avf_vad_reset(vad);
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Silero VAD returned an invalid probability");
        }
        max_prob = std::max(max_prob, probs[i]);
    }
    vad->last_prob = max_prob;
    *out_is_speech = (max_prob >= vad->threshold);
    assistvoxflow::core::clear_last_error();
    return AVF_OK;
} catch (...) {
    if (vad) avf_vad_reset(vad);
    return assistvoxflow::core::exception_status();
}

} // extern "C"
