#include "assistvoxflow/assistvoxflow.h"
#include "backend/avf_device_policy.hpp"
#include "core/avf_error.hpp"

#include <tts-cpp/supertonic/engine.h>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

struct avf_tts {
    std::unique_ptr<tts_cpp::supertonic::Engine> engine;
    int32_t stream_chunk_tokens = 300;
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
    cfg.stream_chunk_tolerance_pct = 20;
    return cfg;
}

avf_status_t avf_tts_create(const avf_tts_config_t * config, avf_tts_t ** out_tts) {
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
        tts_cpp::supertonic::EngineOptions opts;
        opts.model_gguf_path = config->model_path;
        if (config->voice && config->voice[0]) opts.voice = config->voice;
        if (config->language && config->language[0]) opts.language = config->language;
        opts.steps = config->steps;
        opts.speed = config->speed;
        opts.seed = config->seed;
        opts.n_threads = config->threads; // 0 => QVAC optimal auto NoBLAS policy
        opts.stream_chunk_tokens = config->stream_chunk_tokens > 0 ? config->stream_chunk_tokens : 0;
        opts.stream_first_chunk_tokens = config->stream_first_chunk_tokens > 0 ? config->stream_first_chunk_tokens : 0;
        opts.stream_min_chunk_tokens = config->stream_min_chunk_tokens > 0 ? config->stream_min_chunk_tokens : 30;
        opts.stream_chunk_tolerance_pct = config->stream_chunk_tolerance_pct > 0 ? config->stream_chunk_tolerance_pct : 20;

        if (dev.use_gpu) {
            opts.n_gpu_layers = 999;
            opts.backend = dev.qvac_backend;
            if (dev.vulkan_index >= 0) {
                opts.vulkan_device = dev.vulkan_index;
            }
        } else {
            opts.n_gpu_layers = 0;
            opts.backend = "cpu";
        }

        auto eng = std::make_unique<tts_cpp::supertonic::Engine>(opts);
        if (config->prewarm && dev.use_gpu) {
            (void)eng->synthesize("Merhaba.");
        }

        auto * handle = new avf_tts();
        handle->engine = std::move(eng);
        handle->stream_chunk_tokens = opts.stream_chunk_tokens;
        handle->active_backend = dev.backend_label;

        assistvoxflow::core::clear_last_error();
        *out_tts = handle;
        return AVF_OK;
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, e.what());
    }
}

void avf_tts_free(avf_tts_t * tts) {
    delete tts;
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
        tts_cpp::supertonic::SynthesisResult res;
        if (tts->stream_chunk_tokens > 0) {
            // Invoke chunked path with lightweight callback so long texts never saturate duration_predictor
            res = tts->engine->synthesize(text, [](const float *, std::size_t, int, bool) {});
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
        const int sr = 44100; // Supertonic 3 native rate; refined per SynthesisResult below if non-chunked
        if (tts->stream_chunk_tokens > 0) {
            auto res = tts->engine->synthesize(text, [&](const float * pcm,
                                                         std::size_t samples,
                                                         int chunk_index,
                                                         bool is_last) {
                callback(pcm, samples, sr, chunk_index, is_last, user_data);
            });
            (void)res;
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

} // extern "C"
