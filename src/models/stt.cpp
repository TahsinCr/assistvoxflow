#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "models/stt_internal.hpp"
#include "models/text_normalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#include <string>
#include <thread>
#include <vector>

namespace {
char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

bool is_gguf_file(const char * path) {
    if (!path) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (ifs) {
        char magic[4] = {0, 0, 0, 0};
        ifs.read(magic, 4);
        if (ifs.gcount() == 4 &&
            magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F') {
            return true;
        }
    }
    const std::string sp(path);
    return sp.size() >= 5 && sp.compare(sp.size() - 5, 5, ".gguf") == 0;
}
} // namespace

extern "C" {

avf_whisper_options_t avf_whisper_options_default(void) {
    avf_whisper_options_t opt{};
    opt.translate = false;
    opt.flash_attn = true;
    opt.beam_size = 0;
    opt.initial_prompt = nullptr;
    opt.no_timestamps = false;
    opt.suppress_blank = true;
    return opt;
}

avf_balbal_options_t avf_balbal_options_default(void) {
    avf_balbal_options_t opt{};
    opt.blank_bias = 0.0f;
    opt.itn = true;
    opt.low_memory_idle = false;
    return opt;
}

avf_stt_config_t avf_stt_config_default(void) {
    avf_stt_config_t cfg{};
    cfg.struct_size = sizeof(avf_stt_config_t);
    cfg.model_path = nullptr;
    cfg.language = "auto";
    cfg.backend = AVF_BACKEND_AUTO;
    cfg.device_index = -1;
    cfg.threads = 0;
    cfg.temperature = 0.0f;
    cfg.whisper = avf_whisper_options_default();
    cfg.balbal = avf_balbal_options_default();
    return cfg;
}

avf_status_t avf_stt_create(const avf_stt_config_t * config, avf_stt_t ** out_stt) {
    assistvoxflow::core::configure_allocator_for_large_models();
    if (!config || !out_stt || config->struct_size < sizeof(avf_stt_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_stt_config_t or out_stt");
    }
    *out_stt = nullptr;
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("STT model not found: ") + config->model_path);
    }

    if (is_gguf_file(config->model_path)) {
        avf_balbal_config_t bcfg = avf_balbal_config_default();
        bcfg.model_path = config->model_path;
        bcfg.backend = config->backend;
        bcfg.device_index = config->device_index;
        bcfg.threads = config->threads;
        bcfg.temperature = config->temperature > 0.0f ? config->temperature : 1.0f;
        bcfg.blank_bias = config->balbal.blank_bias;
        bcfg.itn = config->balbal.itn;
        bcfg.low_memory_idle = config->balbal.low_memory_idle;

        avf_balbal_t * balbal = nullptr;
        const avf_status_t bst = avf_balbal_create(&bcfg, &balbal);
        if (bst != AVF_OK) return bst;

        auto * handle = new avf_stt();
        handle->engine = avf_stt::Engine::Balbal;
        handle->balbal = balbal;
        handle->language = (config->language && config->language[0]) ? config->language : "tr";
        if (handle->language == "auto") handle->language = "tr";
        handle->threads = bcfg.threads;
        handle->temperature = bcfg.temperature;
        const char * be = avf_balbal_active_backend(balbal);
        handle->active_backend = be ? be : "";

        assistvoxflow::core::clear_last_error();
        *out_stt = handle;
        return AVF_OK;
    }

    assistvoxflow::backend::ResolvedDevice dev;
    const avf_status_t st = assistvoxflow::backend::resolve_device(
        config->backend, config->device_index, dev);
    if (st != AVF_OK) return st;

    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = dev.use_gpu;
    cparams.flash_attn = dev.use_gpu ? config->whisper.flash_attn : false;
    if (dev.use_gpu && dev.ggml_index >= 0) {
        cparams.gpu_device = dev.vulkan_index >= 0 ? dev.vulkan_index : dev.ggml_index;
    }

    struct whisper_context * ctx = whisper_init_from_file_with_params(config->model_path, cparams);
    if (!ctx) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED,
                                         std::string("Failed to load Whisper model: ") + config->model_path);
    }

    auto * handle = new avf_stt();
    handle->engine = avf_stt::Engine::Whisper;
    handle->ctx = ctx;
    handle->language = (config->language && config->language[0]) ? config->language : "auto";
    if (config->threads > 0) {
        handle->threads = config->threads;
    } else {
        const unsigned hc = std::thread::hardware_concurrency();
        handle->threads = static_cast<int32_t>(std::max(1u, std::min(hc ? hc : 4u, 8u)));
    }
    handle->translate = config->whisper.translate;
    handle->beam_size = config->whisper.beam_size;
    handle->temperature = config->temperature;
    handle->initial_prompt = (config->whisper.initial_prompt && config->whisper.initial_prompt[0]) ? config->whisper.initial_prompt : "";
    handle->no_timestamps = config->whisper.no_timestamps;
    handle->suppress_blank = config->whisper.suppress_blank;
    handle->active_backend = dev.backend_label;

    assistvoxflow::core::clear_last_error();
    *out_stt = handle;
    return AVF_OK;
}

void avf_stt_free(avf_stt_t * stt) {
    if (!stt) return;
    if (stt->ctx) whisper_free(stt->ctx);
    if (stt->balbal) avf_balbal_free(stt->balbal);
    delete stt;
#if defined(__linux__) && defined(__GLIBC__)
    malloc_trim(0);
#endif
}

const char * avf_stt_active_backend(const avf_stt_t * stt) {
    return stt ? stt->active_backend.c_str() : "";
}

const char * avf_stt_engine_name(const avf_stt_t * stt) {
    if (!stt) return "";
    return stt->engine == avf_stt::Engine::Balbal ? "balbal" : "whisper";
}

avf_stt_runtime_options_t avf_stt_runtime_options_default(void) {
    avf_stt_runtime_options_t opt{};
    opt.struct_size = sizeof(avf_stt_runtime_options_t);
    opt.language = nullptr;
    opt.temperature = -1.0f;
    opt.translate = -1;
    opt.beam_size = -1;
    opt.initial_prompt = nullptr;
    opt.no_timestamps = -1;
    opt.suppress_blank = -1;
    opt.balbal_blank_bias = std::numeric_limits<float>::quiet_NaN();
    opt.balbal_itn = -1;
    opt.balbal_low_memory_idle = -1;
    return opt;
}

avf_status_t avf_stt_set_options(avf_stt_t * stt, const avf_stt_runtime_options_t * options) {
    if (!stt || !options || options->struct_size < sizeof(avf_stt_runtime_options_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or avf_stt_runtime_options_t");
    }
    if (options->language) {
        stt->language = options->language[0] ? options->language : "auto";
        if (stt->engine == avf_stt::Engine::Balbal && stt->language == "auto") {
            stt->language = "tr";
        }
    }
    if (options->temperature >= 0.0f) {
        stt->temperature = (stt->engine == avf_stt::Engine::Balbal && options->temperature == 0.0f)
            ? 1.0f
            : options->temperature;
    }
    if (options->translate >= 0) {
        stt->translate = (options->translate != 0);
    }
    if (options->beam_size >= 0) {
        stt->beam_size = options->beam_size;
    }
    if (options->initial_prompt != nullptr) {
        stt->initial_prompt = options->initial_prompt;
    }
    if (options->no_timestamps >= 0) {
        stt->no_timestamps = (options->no_timestamps != 0);
    }
    if (options->suppress_blank >= 0) {
        stt->suppress_blank = (options->suppress_blank != 0);
    }
    if (stt->engine == avf_stt::Engine::Balbal && stt->balbal) {
        avf_balbal_set_runtime_options(
            stt->balbal,
            options->temperature,
            options->balbal_blank_bias,
            options->balbal_itn,
            options->balbal_low_memory_idle);
    }
    assistvoxflow::core::clear_last_error();
    return AVF_OK;
}

avf_status_t avf_stt_transcribe_pcm(avf_stt_t * stt,
                                    const float * samples_16k_f32,
                                    size_t n_samples,
                                    avf_stt_result_t * out_result) {
    if (!stt || !out_result || (!stt->ctx && !stt->balbal)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or out_result");
    }
    if (stt->engine == avf_stt::Engine::Balbal) {
        return avf_balbal_transcribe(stt->balbal, samples_16k_f32, n_samples, out_result);
    }
    if (!samples_16k_f32 && n_samples > 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "PCM pointer is null for a non-empty input");
    }
    if (n_samples > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "PCM input exceeds the maximum supported sample count");
    }
    std::memset(out_result, 0, sizeof(*out_result));
    if (n_samples == 0) {
        out_result->text = dup_cstr("");
        return AVF_OK;
    }

    struct whisper_full_params wparams = whisper_full_default_params(
        stt->beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    wparams.print_progress = false;
    wparams.print_special = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.translate = stt->translate;
    wparams.no_timestamps = stt->no_timestamps;
    wparams.suppress_blank = stt->suppress_blank;
    wparams.temperature = stt->temperature;
    wparams.no_speech_thold = 0.65f;
    // Dynamic audio_ctx for short clips (< 12s) on both CPU and GPU avoids encoding 30s of zero padding.
    const int model_ctx = whisper_model_n_audio_ctx(stt->ctx);
    if (model_ctx >= 1500 && n_samples < 16000u * 12u) {
        const int frames_20ms = static_cast<int>((n_samples + 319u) / 320u);
        const int rounded = ((frames_20ms + 128 + 63) / 64) * 64;
        const int dyn_ctx = std::min(model_ctx, std::max(256, rounded));
        if (dyn_ctx < model_ctx) {
            wparams.audio_ctx = dyn_ctx;
        }
    }
    if (stt->beam_size > 1) {
        wparams.beam_search.beam_size = std::min<int32_t>(stt->beam_size, 8);
    }
    if (!stt->initial_prompt.empty()) {
        wparams.initial_prompt = stt->initial_prompt.c_str();
    }
    wparams.n_threads = stt->threads;
    if (stt->language == "auto") {
        wparams.language = "auto";
        wparams.detect_language = false;
    } else {
        wparams.language = stt->language.c_str();
    }

    const int rc = whisper_full(stt->ctx, wparams, samples_16k_f32, static_cast<int>(n_samples));
    if (rc != 0) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME,
                                         "whisper_full failed with code " + std::to_string(rc));
    }

    const int n_seg = whisper_full_n_segments(stt->ctx);
    std::vector<int> kept_segs;
    kept_segs.reserve(n_seg > 0 ? static_cast<size_t>(n_seg) : 0);
    std::string full_text;
    for (int i = 0; i < n_seg; ++i) {
        const char * stxt = whisper_full_get_segment_text(stt->ctx, i);
        const std::string seg_str = stxt ? stxt : "";
        const float no_sp = whisper_full_get_segment_no_speech_prob(stt->ctx, i);
        const int n_tok = whisper_full_n_tokens(stt->ctx, i);
        float avg_lp = 0.0f;
        int lp_cnt = 0;
        for (int t = 0; t < n_tok; ++t) {
            const whisper_token_data td = whisper_full_get_token_data(stt->ctx, i, t);
            if (td.id < whisper_token_eot(stt->ctx)) {
                avg_lp += td.plog;
                ++lp_cnt;
            }
        }
        if (lp_cnt > 0) avg_lp /= static_cast<float>(lp_cnt);
        if (assistvoxflow::text::is_whisper_hallucination_segment(seg_str, no_sp, avg_lp)) {
            continue;
        }
        kept_segs.push_back(i);
        full_text += seg_str;
    }

    if (!kept_segs.empty()) {
        out_result->segments = static_cast<avf_stt_segment_t *>(
            std::calloc(kept_segs.size(), sizeof(avf_stt_segment_t)));
        if (!out_result->segments) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate STT segments");
        }
        out_result->n_segments = kept_segs.size();
        for (size_t idx = 0; idx < kept_segs.size(); ++idx) {
            const int seg_idx = kept_segs[idx];
            const char * stxt = whisper_full_get_segment_text(stt->ctx, seg_idx);
            const std::string seg_str = assistvoxflow::text::clean_stt_text(stxt ? stxt : "");
            out_result->segments[idx].t0_ms = whisper_full_get_segment_t0(stt->ctx, seg_idx) * 10;
            out_result->segments[idx].t1_ms = whisper_full_get_segment_t1(stt->ctx, seg_idx) * 10;
            out_result->segments[idx].text = dup_cstr(seg_str);
            if (!out_result->segments[idx].text) {
                avf_stt_result_free(out_result);
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate STT segment text");
            }
        }
    }
    full_text = assistvoxflow::text::clean_stt_text(full_text);
    out_result->text = dup_cstr(full_text);
    if (!out_result->text) {
        avf_stt_result_free(out_result);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate STT result text");
    }

    const int lang_id = whisper_full_lang_id(stt->ctx);
    const char * lang_str = (lang_id >= 0) ? whisper_lang_str(lang_id) : stt->language.c_str();
    if (lang_str) {
        std::snprintf(out_result->language, sizeof(out_result->language), "%s", lang_str);
    }

    assistvoxflow::core::clear_last_error();
    return AVF_OK;
}

avf_status_t avf_stt_transcribe_file(avf_stt_t * stt,
                                     const char * audio_path,
                                     avf_denoiser_t * optional_denoiser,
                                     avf_vad_t * optional_vad,
                                     avf_stt_result_t * out_result) {
    if (!stt || !audio_path || !out_result) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_stt_transcribe_file");
    }
    std::memset(out_result, 0, sizeof(*out_result));
    avf_audio_buffer_t raw{};
    avf_status_t st = avf_audio_load_file(audio_path, 16000, 1, &raw);
    if (st != AVF_OK) return st;

    const float * pcm_ptr = raw.samples;
    size_t pcm_len = raw.n_samples;
    avf_audio_buffer_t denoised{};

    if (optional_denoiser && pcm_len > 0) {
        st = avf_denoiser_denoise_offline(optional_denoiser, raw.samples, raw.n_samples, &denoised);
        avf_audio_buffer_free(&raw);
        if (st != AVF_OK) return st;
        pcm_ptr = denoised.samples;
        pcm_len = denoised.n_samples;
    }

    if (optional_vad && pcm_len > 0) {
        bool has_speech = false;
        st = avf_vad_detect(optional_vad, pcm_ptr, pcm_len, &has_speech);
        if (st != AVF_OK) {
            avf_audio_buffer_free(&denoised);
            avf_audio_buffer_free(&raw);
            return st;
        }
        if (!has_speech) {
            out_result->text = dup_cstr("");
            avf_audio_buffer_free(&denoised);
            avf_audio_buffer_free(&raw);
            if (!out_result->text) {
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate empty STT result");
            }
            return AVF_OK;
        }
    }

    st = avf_stt_transcribe_pcm(stt, pcm_ptr, pcm_len, out_result);
    avf_audio_buffer_free(&denoised);
    avf_audio_buffer_free(&raw);
    return st;
}

} // extern "C"
