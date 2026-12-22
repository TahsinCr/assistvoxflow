#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include <stdexcept>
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
#include <atomic>
#include <algorithm>
#include <cmath>
#include <string>
#include <thread>

struct avf_tts {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::unique_ptr<assistvoxflow::tts::TtsEngine> engine;
    std::string active_backend;
};

namespace {

class TtsOperation {
public:
    explicit TtsOperation(avf_tts & tts)
        : tts_(tts), acquired_(!tts_.busy.test_and_set(std::memory_order_acquire)) {}
    ~TtsOperation() {
        if (acquired_) tts_.busy.clear(std::memory_order_release);
    }
    explicit operator bool() const { return acquired_; }
private:
    avf_tts & tts_;
    bool acquired_;
};

} // namespace

extern "C" {

avf_status_t avf_tts_create(const avf_tts_config_t * config, avf_tts_t ** out_tts) {
    assistvoxflow::core::configure_allocator_for_large_models();
    if (!config || !out_tts || config->struct_size < sizeof(avf_tts_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_tts_config_t or out_tts");
    }
    *out_tts = nullptr;
    if (!std::isfinite(config->speed) || config->steps > 100) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "TTS speed must be finite and steps must be at most 100");
    }
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("TTS model not found: ") + config->model_path);
    }

    assistvoxflow::backend::ResolvedDevice dev;
    avf_status_t st = assistvoxflow::backend::resolve_device(
        config->backend, config->device_index, dev);
    if (st != AVF_OK) return st;
    st = assistvoxflow::backend::enforce_vram_budget(
        config->backend, config->device_index, config->model_path, config->max_vram_mb, dev);
    if (st != AVF_OK) return st;

    avf_tts_config_t eff_cfg = *config;
    if (config->max_threads > 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        const int32_t default_threads = static_cast<int32_t>(std::max(1u, std::min(hc ? hc : 4u, 8u)));
        eff_cfg.threads = assistvoxflow::backend::clamp_threads(
            config->threads, config->max_threads, default_threads);
    }

    try {
        auto eng = assistvoxflow::tts::create_supertonic_engine(eff_cfg, dev);

        auto handle = std::make_unique<avf_tts>();
        handle->active_backend = eng->backend_name();
        handle->engine = std::move(eng);

        assistvoxflow::core::clear_last_error();
        *out_tts = handle.release();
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
        const TtsOperation operation(*tts);
        if (!operation) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "TTS handle is busy");
        }
        tts->engine->prepare_synthesis();
        auto res = tts->engine->synthesize(text);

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
        out_audio->duration_s = res.sample_rate > 0
            ? static_cast<float>(out_audio->n_samples) / static_cast<float>(res.sample_rate)
            : 0.0f;

        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const assistvoxflow::tts::Cancelled & cancelled) {
        return assistvoxflow::core::fail(AVF_ERR_CANCELLED, cancelled.what());
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::exception_status();
    }
}

avf_status_t avf_tts_synthesize_stream(avf_tts_t * tts, const char * text,
                                       avf_tts_pcm_callback_t callback, void * user_data) {
    return assistvoxflow::tts::synthesize_stream(tts, text, callback, user_data, nullptr);
}

avf_status_t avf_tts_synthesize_stream_polled(avf_tts_t * tts, const char * text,
        avf_tts_pcm_callback_t callback, avf_tts_cancel_poll_t poll, void * user_data) {
    return assistvoxflow::tts::synthesize_stream(tts, text, callback, user_data, nullptr, poll);
}

void avf_tts_cancel(avf_tts_t * tts) {
    if (tts && tts->engine) {
        tts->engine->cancel();
    }
}

avf_status_t avf_tts_set_options(avf_tts_t * tts, const avf_tts_runtime_options_t * options) {
    if (!tts || !tts->engine || !options || options->struct_size < sizeof(avf_tts_runtime_options_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid tts or avf_tts_runtime_options_t");
    }
    if (!std::isfinite(options->speed) || options->steps > 100) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "TTS speed must be finite and steps must be at most 100");
    }
    try {
        const TtsOperation operation(*tts);
        if (!operation) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "TTS handle is busy");
        }
        tts->engine->set_options(*options);
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const std::invalid_argument & e) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, e.what());
    } catch (...) {
        return assistvoxflow::core::exception_status();
    }
}

} // extern "C"

avf_status_t assistvoxflow::tts::synthesize_stream(avf_tts_t * tts, const char * text,
        avf_tts_pcm_callback_t callback, void * user_data, PreparePlayback prepare, avf_tts_cancel_poll_t poll) {
    if (!tts || !tts->engine || !text || !text[0] || !callback) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid tts, text, or callback");
    }
    try {
        const TtsOperation operation(*tts);
        if (!operation) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "TTS handle is busy");
        }
        tts->engine->prepare_synthesis();
        if (prepare) {
            const auto status = prepare(user_data);
            if (status != AVF_OK) return status;
        }
        std::function<bool()> poll_cancel;
        if (poll) poll_cancel = [=] { return poll(user_data); };
        tts->engine->synthesize_stream(text, [&](const float * pcm,
                                                 size_t samples,
                                                 int32_t sr,
                                                 int32_t chunk_index,
                                                 bool is_last) {
            callback(pcm, samples, sr, chunk_index, is_last, user_data);
        }, poll_cancel);
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const Cancelled & cancelled) {
        return assistvoxflow::core::fail(AVF_ERR_CANCELLED, cancelled.what());
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::exception_status();
    }
}
