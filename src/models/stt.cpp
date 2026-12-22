#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"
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
#include <memory>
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

avf_status_t avf_stt_create(const avf_stt_config_t * config, avf_stt_t ** out_stt) try {
    assistvoxflow::core::configure_allocator_for_large_models();
    if (!config || !out_stt || config->struct_size < sizeof(avf_stt_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_stt_config_t or out_stt");
    }
    *out_stt = nullptr;
    if (!std::isfinite(config->temperature)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT temperature must be finite");
    }
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                         std::string("STT model not found: ") + config->model_path);
    }

    std::unique_ptr<avf_stt_t, decltype(&avf_stt_free)> handle(new avf_stt_t(), avf_stt_free);
    if (is_gguf_file(config->model_path)) {
        avf_balbal_config_t bcfg = avf_balbal_config_default();
        bcfg.model_path = config->model_path;
        bcfg.backend = config->backend;
        bcfg.device_index = config->device_index;
        bcfg.threads = config->threads;
        bcfg.max_vram_mb = config->max_vram_mb;
        bcfg.max_threads = config->max_threads;
        bcfg.temperature = config->temperature > 0.0f ? config->temperature : 1.0f;
        bcfg.blank_bias = config->balbal.blank_bias;
        bcfg.itn = config->balbal.itn;
        bcfg.low_memory_idle = config->balbal.low_memory_idle;
        bcfg.turkish_prefix_search = config->balbal.turkish_prefix_search;

        avf_balbal_t * balbal = nullptr;
        const avf_status_t bst = avf_balbal_create(&bcfg, &balbal);
        if (bst != AVF_OK) return bst;

        handle->engine = avf_stt::Engine::Balbal;
        handle->balbal = balbal;
        handle->language = (config->language && config->language[0]) ? config->language : "auto";
        const unsigned hc = std::thread::hardware_concurrency();
        const int32_t default_threads = static_cast<int32_t>(std::max(1u, std::min(hc ? hc : 4u, 8u)));
        handle->threads = assistvoxflow::backend::clamp_threads(
            bcfg.threads, config->max_threads, default_threads);
        handle->temperature = bcfg.temperature;
        const char * be = avf_balbal_active_backend(balbal);
        handle->active_backend = be ? be : "";

        assistvoxflow::core::clear_last_error();
        *out_stt = handle.release();
        return AVF_OK;
    }

    assistvoxflow::backend::ResolvedDevice dev;
    avf_status_t st = assistvoxflow::backend::resolve_device(
        config->backend, config->device_index, dev);
    if (st != AVF_OK) return st;
    st = assistvoxflow::backend::enforce_vram_budget(
        config->backend, config->device_index, config->model_path, config->max_vram_mb, dev);
    if (st != AVF_OK) return st;

    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = dev.use_gpu;
    cparams.flash_attn = dev.use_gpu ? config->whisper.flash_attn : false;
    if (dev.use_gpu && dev.ggml_index >= 0) {
        cparams.gpu_device = dev.vulkan_index >= 0 ? dev.vulkan_index : dev.ggml_index;
    }

    assistvoxflow::backend::ensure_ggml_loaded();

    struct whisper_context * ctx = whisper_init_from_file_with_params(config->model_path, cparams);
    if (!ctx) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED,
                                         std::string("Failed to load Whisper model: ") + config->model_path);
    }

    handle->engine = avf_stt::Engine::Whisper;
    handle->ctx = ctx;
    handle->language = (config->language && config->language[0]) ? config->language : "auto";
    {
        const unsigned hc = std::thread::hardware_concurrency();
        const int32_t default_threads = static_cast<int32_t>(std::max(1u, std::min(hc ? hc : 4u, 8u)));
        handle->threads = assistvoxflow::backend::clamp_threads(
            config->threads, config->max_threads, default_threads);
    }
    handle->translate = config->whisper.translate;
    handle->beam_size = config->whisper.beam_size;
    handle->temperature = config->temperature;
    handle->initial_prompt = (config->whisper.initial_prompt && config->whisper.initial_prompt[0]) ? config->whisper.initial_prompt : "";
    handle->no_timestamps = config->whisper.no_timestamps;
    handle->suppress_blank = config->whisper.suppress_blank;
    const char * active_backend = whisper_get_primary_backend_name(ctx);
    handle->active_backend = active_backend && active_backend[0] ? active_backend : "unknown";

    assistvoxflow::core::clear_last_error();
    *out_stt = handle.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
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

avf_status_t avf_stt_set_options(avf_stt_t * stt, const avf_stt_runtime_options_t * options) try {
    if (!stt || !options || options->struct_size < sizeof(avf_stt_runtime_options_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or avf_stt_runtime_options_t");
    }
    if (!std::isfinite(options->temperature) ||
        (stt->engine == avf_stt::Engine::Balbal && std::isinf(options->balbal_blank_bias))) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT temperature and explicit Balbal blank bias must be finite");
    }
    std::string language, initial_prompt;
    if (options->language) language = options->language[0] ? options->language : "auto";
    if (options->initial_prompt) initial_prompt = options->initial_prompt;
    if (options->language) stt->language = std::move(language);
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
        stt->initial_prompt = std::move(initial_prompt);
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
} catch (...) {
    return assistvoxflow::core::exception_status();
}
avf_status_t avf_stt_transcribe_pcm(avf_stt_t * stt,
                                    const float * samples_16k_f32,
                                    size_t n_samples,
                                    avf_stt_result_t * out_result) try {
    if (!stt || !out_result || (!stt->ctx && !stt->balbal)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or out_result");
    }
    if (stt->engine == avf_stt::Engine::Balbal) {
        return avf_balbal_transcribe_ex(stt->balbal, samples_16k_f32, n_samples, -1, out_result,
                                       false, stt->language.c_str());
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
        if (!out_result->text) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate empty STT result");
        }
        return AVF_OK;
    }
    if (!assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT PCM input must be finite and within [-16, 16]");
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
    // Dynamic audio_ctx for short clips (< 12s) unless AVF_WHISPER_FULL_AUDIO_CTX=1 opts out.
    if (const int dyn_ctx = assistvoxflow::stt::compute_dynamic_whisper_audio_ctx(stt->ctx, n_samples);
        dyn_ctx > 0) {
        wparams.audio_ctx = dyn_ctx;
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
        const float avg_lp = assistvoxflow::stt::compute_whisper_segment_avg_logprob(stt->ctx, i);
        if (assistvoxflow::text::is_whisper_hallucination_segment(seg_str, no_sp, avg_lp)) {
            continue;
        }
        kept_segs.push_back(i);
        full_text += seg_str;
    }

    std::unique_ptr<avf_stt_result_t, decltype(&avf_stt_result_free)> result(out_result, avf_stt_result_free);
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
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate STT segment text");
            }
        }
    }
    full_text = assistvoxflow::text::clean_stt_text(full_text);
    out_result->text = dup_cstr(full_text);
    if (!out_result->text) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate STT result text");
    }

    const int lang_id = whisper_full_lang_id(stt->ctx);
    const char * lang_str = (lang_id >= 0) ? whisper_lang_str(lang_id) : stt->language.c_str();
    if (lang_str) {
        std::snprintf(out_result->language, sizeof(out_result->language), "%s", lang_str);
    }

    assistvoxflow::core::clear_last_error();
    result.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}
avf_status_t avf_stt_transcribe_file(avf_stt_t * stt,
                                     const char * audio_path,
                                     avf_denoiser_t * optional_denoiser,
                                     avf_vad_t * optional_vad,
                                     avf_stt_result_t * out_result) try {
    if (!stt || !audio_path || !out_result) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_stt_transcribe_file");
    }
    std::memset(out_result, 0, sizeof(*out_result));
    avf_audio_buffer_t raw{};
    const auto free_audio = &avf_audio_buffer_free;
    std::unique_ptr<avf_audio_buffer_t, decltype(free_audio)> raw_guard(&raw, free_audio);
    avf_status_t st = avf_audio_load_file(audio_path, 16000, 1, &raw);
    if (st != AVF_OK) return st;

    if (!assistvoxflow::core::valid_speech_pcm(raw.samples, raw.n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Decoded STT PCM must be finite and within [-16, 16]");
    }
    const float * pcm_ptr = raw.samples;
    size_t pcm_len = raw.n_samples;
    avf_audio_buffer_t denoised{};
    std::unique_ptr<avf_audio_buffer_t, decltype(free_audio)> denoised_guard(&denoised, free_audio);

    if (optional_denoiser && pcm_len > 0) {
        st = avf_denoiser_denoise_offline(optional_denoiser, raw.samples, raw.n_samples, &denoised);
        raw_guard.reset();
        if (st != AVF_OK) return st;
        pcm_ptr = denoised.samples;
        pcm_len = denoised.n_samples;
    }

    if (optional_vad && pcm_len > 0) {
        st = avf_vad_reset(optional_vad);
        if (st != AVF_OK) return st;
        bool has_speech = false;
        st = avf_vad_detect(optional_vad, pcm_ptr, pcm_len, &has_speech);
        if (st != AVF_OK) {
            return st;
        }
        if (!has_speech) {
            out_result->text = dup_cstr("");
            if (!out_result->text) {
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate empty STT result");
            }
            return AVF_OK;
        }
    }

    st = avf_stt_transcribe_pcm(stt, pcm_ptr, pcm_len, out_result);
    return st;
} catch (...) {
    return assistvoxflow::core::exception_status();
}
} // extern "C"
