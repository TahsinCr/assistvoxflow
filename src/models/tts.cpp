#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "models/tts_internal.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#include <memory>
#include <string>

struct avf_tts {
    std::unique_ptr<assistvoxflow::tts::TtsEngine> engine;
    int32_t stream_chunk_tokens = 80;
    std::string active_backend;
};

extern "C" {

avf_tts_config_t avf_tts_config_default(void) {
    avf_tts_config_t cfg{};
    cfg.struct_size = sizeof(avf_tts_config_t);
    cfg.model_path = nullptr;
    cfg.voice = "F1";
    cfg.language = "tr";
    cfg.steps = 0;
    cfg.speed = 0.0f;
    cfg.seed = 42;
    cfg.backend = AVF_BACKEND_AUTO;
    cfg.device_index = -1;
    cfg.threads = 0;
    cfg.stream_chunk_tokens = 80;
    cfg.prewarm = false;
    cfg.stream_first_chunk_tokens = 45;
    cfg.stream_min_chunk_tokens = 30;
    cfg.stream_chunk_tolerance_pct = 30;
    cfg.stream_max_chunk_tokens = 240;
    cfg.stream_adaptive = true;
    return cfg;
}

avf_status_t avf_tts_create(const avf_tts_config_t * config, avf_tts_t ** out_tts) {
    assistvoxflow::core::configure_allocator_for_large_models();
    if (!config || !out_tts || config->struct_size < sizeof(avf_tts_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_tts_config_t or out_tts");
    }
    *out_tts = nullptr;
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("TTS model not found: ") + config->model_path);
    }

    assistvoxflow::backend::ResolvedDevice dev;
    const avf_status_t st = assistvoxflow::backend::resolve_device(
        config->backend, config->device_index, dev);
    if (st != AVF_OK) return st;

    try {
        auto eng = assistvoxflow::tts::create_supertonic_engine(*config, dev);
        if (config->prewarm && dev.use_gpu) {
            (void)eng->synthesize("Merhaba.");
        }

        auto * handle = new avf_tts();
        handle->engine = std::move(eng);
        handle->stream_chunk_tokens = config->stream_chunk_tokens > 0 ? config->stream_chunk_tokens : 0;
        handle->active_backend = dev.backend_label;

        assistvoxflow::core::clear_last_error();
        *out_tts = handle;
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, e.what());
    }
}

void avf_tts_free(avf_tts_t * tts) {
    if (!tts) return;
    delete tts;
#if defined(__linux__) && defined(__GLIBC__)
    malloc_trim(0);
#endif
}

const char * avf_tts_active_backend(const avf_tts_t * tts) {
    return tts ? tts->active_backend.c_str() : "";
}

avf_status_t avf_tts_synthesize(avf_tts_t * tts,
                                const char * text,
                                avf_audio_buffer_t * out_audio) {
    if (!tts || !tts->engine || !text || !text[0] || !out_audio) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid tts, text, or out_audio");
    }
    std::memset(out_audio, 0, sizeof(*out_audio));
    try {
        assistvoxflow::tts::TtsSynthesis res;
        if (tts->stream_chunk_tokens > 0) {
            // Invoke chunked path with lightweight callback so long texts never saturate duration_predictor
            res = tts->engine->synthesize_stream(text, [](const float *, size_t, int32_t, int32_t, bool) {});
        } else {
            res = tts->engine->synthesize(text);
        }

        const size_t bytes = res.pcm.size() * sizeof(float);
        float * buf = bytes > 0 ? static_cast<float *>(std::malloc(bytes)) : nullptr;
        if (bytes > 0 && !buf) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory allocating PCM buffer");
        }
        if (bytes > 0) std::memcpy(buf, res.pcm.data(), bytes);

        out_audio->samples = buf;
        out_audio->n_samples = res.pcm.size();
        out_audio->sample_rate = res.sample_rate;
        out_audio->channels = 1;
        out_audio->duration_s = res.duration_s;

        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    }
}

avf_status_t avf_tts_synthesize_stream(avf_tts_t * tts,
                                       const char * text,
                                       avf_tts_pcm_callback_t callback,
                                       void * user_data) {
    if (!tts || !tts->engine || !text || !text[0] || !callback) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid tts, text, or callback");
    }
    try {
        if (tts->stream_chunk_tokens > 0) {
            (void)tts->engine->synthesize_stream(text, [&](const float * pcm,
                                                             size_t samples,
                                                             int32_t sr,
                                                             int32_t chunk_index,
                                                             bool is_last) {
                callback(pcm, samples, sr, chunk_index, is_last, user_data);
            });
        } else {
            auto res = tts->engine->synthesize(text);
            callback(res.pcm.data(), res.pcm.size(), res.sample_rate, 0, true, user_data);
        }
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    }
}

void avf_tts_cancel(avf_tts_t * tts) {
    if (tts && tts->engine) {
        tts->engine->cancel();
    }
}

avf_tts_runtime_options_t avf_tts_runtime_options_default(void) {
    avf_tts_runtime_options_t opt{};
    opt.struct_size = sizeof(avf_tts_runtime_options_t);
    opt.voice = nullptr;
    opt.language = nullptr;
    opt.steps = -1;
    opt.speed = -1.0f;
    opt.seed = std::numeric_limits<int32_t>::min();
    opt.stream_chunk_tokens = -1;
    opt.stream_first_chunk_tokens = -1;
    opt.stream_min_chunk_tokens = -1;
    opt.stream_chunk_tolerance_pct = -1;
    opt.stream_max_chunk_tokens = -1;
    opt.stream_adaptive = -1;
    return opt;
}

avf_status_t avf_tts_set_options(avf_tts_t * tts, const avf_tts_runtime_options_t * options) {
    if (!tts || !tts->engine || !options || options->struct_size < sizeof(avf_tts_runtime_options_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid tts or avf_tts_runtime_options_t");
    }
    try {
        tts->engine->set_options(*options);
        if (options->stream_chunk_tokens >= 0) {
            tts->stream_chunk_tokens = options->stream_chunk_tokens;
        }
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, e.what());
    }
}

} // extern "C"
