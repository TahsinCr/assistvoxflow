#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"
#include "models/balbal/mel_stream_cache.hpp"
#include "models/stt_internal.hpp"
#include "models/stt_window.hpp"
#include "models/text_normalizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::vector<std::string> split_words(const std::string & text) {
    std::vector<std::string> out;
    std::istringstream iss(text);
    std::string w;
    while (iss >> w) {
        out.push_back(w);
    }
    return out;
}

std::string join_words(const std::vector<std::string> & words, size_t start, size_t end) {
    std::string s;
    for (size_t i = start; i < end && i < words.size(); ++i) {
        if (!s.empty()) s += ' ';
        s += words[i];
    }
    return s;
}

void apply_local_agreement(const std::string & hyp_text,
                           bool is_final,
                           std::vector<std::string> & prev_words,
                           std::string & out_committed,
                           std::string & out_partial) {
    if (is_final) {
        out_committed = hyp_text;
        prev_words.clear();
        return;
    }
    auto cur_words = split_words(hyp_text);
    size_t lcp = 0;
    while (lcp < prev_words.size() && lcp < cur_words.size() &&
           prev_words[lcp] == cur_words[lcp]) {
        ++lcp;
    }
    if (lcp > 0) {
        out_committed = join_words(cur_words, 0, lcp);
    }
    out_partial = join_words(cur_words, lcp, cur_words.size());
    prev_words = std::move(cur_words);
}

void apply_balbal_agreement(std::vector<std::string> words,
                            bool is_final,
                            bool turkish,
                            std::vector<std::string> & previous,
                            std::string & confirmed,
                            std::string & partial) {
    if (is_final) {
        confirmed = join_words(words, 0, words.size());
        previous.clear();
        return;
    }

    // CTC can change the rightmost word as the next PCM chunk arrives.
    // Keep it provisional even if it matches the preceding partial decode.
    const size_t limit = words.empty() ? 0 : std::min(previous.size(), words.size() - 1);
    size_t agreed = 0;
    while (agreed < limit && assistvoxflow::text::detail::same_agreement_word(words[agreed], previous[agreed], turkish)) ++agreed;
    confirmed = join_words(words, 0, agreed);
    partial = join_words(words, agreed, words.size());
    previous = std::move(words);
}

avf_stt_stream_mode_t resolve_auto_mode(const avf_stt_t * stt, int32_t & out_step_ms) {
    const bool is_balbal = stt && stt->engine == avf_stt::Engine::Balbal;
    const std::string backend = avf_stt_active_backend(stt);
    if (backend.empty() || backend.rfind("cpu", 0) == 0 || backend.rfind("CPU", 0) == 0) {
        if (out_step_ms <= 0) out_step_ms = is_balbal ? 1200 : 1400;
        return AVF_STT_STREAM_LOCAL_AGREEMENT;
    }
    const auto devs = assistvoxflow::backend::enumerate_devices();
    for (const auto & d : devs) {
        if (backend.rfind(d.name, 0) == 0) {
            if (d.type == AVF_DEVICE_GPU || d.type == AVF_DEVICE_NPU) {
                if (out_step_ms <= 0) out_step_ms = is_balbal ? 550 : 450;
                return is_balbal ? AVF_STT_STREAM_LOCAL_AGREEMENT : AVF_STT_STREAM_TOKEN_TIMESTAMPS;
            }
            if (d.type == AVF_DEVICE_CPU) {
                if (out_step_ms <= 0) out_step_ms = is_balbal ? 1200 : 1400;
                return AVF_STT_STREAM_LOCAL_AGREEMENT;
            }
            // iGPU: avoid cross-attention readback overhead over shared system RAM
            if (out_step_ms <= 0) out_step_ms = is_balbal ? 900 : 1000;
            return AVF_STT_STREAM_LOCAL_AGREEMENT;
        }
    }
    if (out_step_ms <= 0) out_step_ms = 1000;
    return AVF_STT_STREAM_LOCAL_AGREEMENT;
}

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

} // namespace

struct avf_stt_stream {
    avf_stt_t * stt = nullptr;
    avf_stt_stream_mode_t active_mode = AVF_STT_STREAM_LOCAL_AGREEMENT;
    bool auto_step = false;
    int32_t step_ms = 500;
    int32_t min_step_ms = 300;
    bool adaptive_final_refinement = false;
    double infer_ema_ms = 0.0;
    int32_t max_window_ms = 15000;
    int32_t timestamp_tail_frames = 20; // 200 ms
    avf_stt_stream_callback_t on_transcript = nullptr;
    void * user_data = nullptr;
    avf_stt_stream_event_callback_t on_stream_event = nullptr;
    bool notifying = false;
    int64_t total_pushed_samples = 0;
    double last_infer_ms = 0.0;

    std::vector<float> audio_window;
    assistvoxflow::balbal::MelStreamCache balbal_mel_cache;
    size_t samples_since_last_step = 0;
    std::vector<std::string> prev_words;
    std::string completed_text;
    std::string confirmed_text;
    std::string last_partial;
    std::string locked_language;
    std::string result_language;

    size_t window_size() const { return audio_window.size(); }
    size_t min_partial_samples() const {
        return stt->engine == avf_stt::Engine::Balbal ? 4800u : 12800u; // 0.3s Balbal / 0.8s Whisper
    }

    void notify_transcript(const char * partial, bool final) {
        if (!on_transcript && !on_stream_event) return;
        struct CallbackScope {
            bool & active;
            ~CallbackScope() { active = false; }
        } scope{notifying};
        notifying = true;
        if (on_transcript) {
            on_transcript(confirmed_text.c_str(), partial, final, user_data);
        }
        if (on_stream_event) {
            const int64_t window_ms = static_cast<int64_t>((audio_window.size() * 1000u) / 16000u);
            const int64_t end_ms = (total_pushed_samples * 1000) / 16000;
            const int64_t start_ms = (end_ms > window_ms) ? (end_ms - window_ms) : 0;
            avf_stt_stream_event_t ev{};
            ev.struct_size = sizeof(ev);
            ev.confirmed_text = confirmed_text.c_str();
            ev.partial_text = partial ? partial : "";
            ev.is_final = final;
            ev.t0_ms = start_ms;
            ev.t1_ms = end_ms;
            ev.inference_ms = last_infer_ms;
            ev.segments = nullptr;
            ev.n_segments = 0;
            on_stream_event(&ev, user_data);
        }
    }

    avf_status_t run_step(size_t wsize, bool is_final, bool notify = true) {
        if (!stt || (!stt->ctx && !stt->balbal) || wsize == 0) return AVF_OK;
        const bool is_balbal = stt->engine == avf_stt::Engine::Balbal;
        if (!is_final && wsize < min_partial_samples()) return AVF_OK;

        const bool is_cpu = stt->active_backend.empty() ||
                            stt->active_backend.rfind("cpu", 0) == 0 ||
                            stt->active_backend.rfind("CPU", 0) == 0;
        const auto t_start = std::chrono::steady_clock::now();

        std::string hyp_text;
        std::string newly_committed;
        std::string trailing_partial;

        if (is_balbal) {
            const int32_t max_loops = is_final ? -1 : (is_cpu ? 1 : 2);
            avf_stt_result_t bres{};
            const std::unique_ptr<avf_stt_result_t, decltype(&avf_stt_result_free)> result(
                &bres, avf_stt_result_free);
            const auto status = avf_balbal_transcribe_ex(
                stt->balbal, audio_window.data(), wsize, max_loops, &bres,
                is_final && adaptive_final_refinement, stt->language.c_str(), &balbal_mel_cache);
            if (status != AVF_OK) return status;
            if (bres.text) hyp_text = bres.text;
            result_language = bres.language;

            apply_balbal_agreement(split_words(hyp_text), is_final, result_language == "tr", prev_words,
                                   newly_committed, trailing_partial);
        } else {
            const int32_t eff_beam = is_final ? std::min<int32_t>(stt->beam_size, 8) : 1;
            struct whisper_full_params wparams = whisper_full_default_params(
                eff_beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
            wparams.print_progress = false;
            wparams.print_special = false;
            wparams.print_realtime = false;
            wparams.print_timestamps = false;
            wparams.translate = stt->translate;
            wparams.n_threads = stt->threads;
            wparams.temperature = stt->temperature;
            wparams.suppress_blank = stt->suppress_blank;
            wparams.no_speech_thold = 0.65f;
            wparams.no_context = true;
            wparams.single_segment = !is_final;
            if (const int dyn_ctx = assistvoxflow::stt::compute_dynamic_whisper_audio_ctx(stt->ctx, wsize);
                dyn_ctx > 0) {
                wparams.audio_ctx = dyn_ctx;
            }
            if (eff_beam > 1) wparams.beam_search.beam_size = eff_beam;
            if (!stt->initial_prompt.empty()) wparams.initial_prompt = stt->initial_prompt.c_str();
            if (stt->language == "auto") {
                wparams.language = locked_language.empty() ? "auto" : locked_language.c_str();
            } else {
                wparams.language = stt->language.c_str();
            }
            wparams.detect_language = false;

            if (active_mode == AVF_STT_STREAM_TOKEN_TIMESTAMPS && !is_final) {
                wparams.token_timestamps = true;
            }

            const int rc = whisper_full(stt->ctx, wparams, audio_window.data(),
                                        static_cast<int>(wsize));
            if (rc != 0) {
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME,
                    "Streaming whisper_full failed with code " + std::to_string(rc));
            }
            if (is_final || (stt->language == "auto" && locked_language.empty() && wsize >= 24000)) {
                const int lang_id = whisper_full_lang_id(stt->ctx);
                const char * lang_s = (lang_id >= 0) ? whisper_lang_str(lang_id) : nullptr;
                if (lang_s && lang_s[0]) {
                    result_language = lang_s;
                    if (!is_final) locked_language = lang_s;
                }
            }

            const int n_seg = whisper_full_n_segments(stt->ctx);
            if (active_mode == AVF_STT_STREAM_TOKEN_TIMESTAMPS && !is_final) {
                // Commit tokens that finish outside the trailing window, using DTW timing when available.
                const int64_t total_frames = static_cast<int64_t>((wsize * 100) / 16000);
                const int64_t cutoff_frame = total_frames - timestamp_tail_frames;

                std::string raw_committed;
                std::string raw_partial;
                for (int s = 0; s < n_seg; ++s) {
                    const int n_tok = whisper_full_n_tokens(stt->ctx, s);
                    for (int t = 0; t < n_tok; ++t) {
                        const whisper_token_data td = whisper_full_get_token_data(stt->ctx, s, t);
                        if (td.id >= whisper_token_eot(stt->ctx)) continue;
                        const char * tok_str = whisper_full_get_token_text(stt->ctx, s, t);
                        if (!tok_str) continue;
                        const int64_t tok_frame = (td.t_dtw > 0) ? td.t_dtw : td.t1;
                        if (tok_frame > 0 && tok_frame <= cutoff_frame && raw_partial.empty()) {
                            raw_committed += tok_str;
                        } else {
                            raw_partial += tok_str;
                        }
                    }
                }
                newly_committed = std::move(raw_committed);
                trailing_partial = raw_partial;
            } else {
                for (int s = 0; s < n_seg; ++s) {
                    const char * stxt = whisper_full_get_segment_text(stt->ctx, s);
                    const std::string seg_s = stxt ? stxt : "";
                    const float no_sp = whisper_full_get_segment_no_speech_prob(stt->ctx, s);
                    const float avg_lp = is_final
                        ? assistvoxflow::stt::compute_whisper_segment_avg_logprob(stt->ctx, s)
                        : 0.0f;
                    if (is_final && assistvoxflow::text::is_whisper_hallucination_segment(seg_s, no_sp, avg_lp)) {
                        continue;
                    }
                    hyp_text += seg_s;
                }
                apply_local_agreement(hyp_text, is_final, prev_words, newly_committed, trailing_partial);
            }
        }

        const double infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        last_infer_ms = infer_ms;
        infer_ema_ms = (infer_ema_ms <= 0.0) ? infer_ms : (0.65 * infer_ema_ms + 0.35 * infer_ms);
        if (auto_step && !is_final) {
            step_ms = std::clamp(static_cast<int32_t>(infer_ema_ms * 1.35), min_step_ms, 2000);
        }

        confirmed_text = completed_text;
        const auto segment = assistvoxflow::text::clean_stt_text(newly_committed);
        if (!segment.empty()) {
            if (!confirmed_text.empty()) confirmed_text.push_back(' ');
            confirmed_text += segment;
        }
        last_partial = assistvoxflow::text::clean_stt_text(trailing_partial);

        if (notify) notify_transcript(last_partial.c_str(), is_final);
        return AVF_OK;
    }
    avf_status_t complete_window() {
        // At the configured limit prefer a cut inside a quiet span near the end.
        // Every sample before the cut is finalized, and the entire tail stays queued.
        const size_t cut = assistvoxflow::stt::choose_window_cut(audio_window.data(), window_size());
        const auto status = run_step(cut, true, false);
        if (status != AVF_OK) return status;
        completed_text = confirmed_text;
        prev_words.clear();
        locked_language.clear();
        balbal_mel_cache.reset();
        audio_window.erase(audio_window.begin(), audio_window.begin() + static_cast<ptrdiff_t>(cut));
        samples_since_last_step = 0;
        notify_transcript("", false);
        return AVF_OK;
    }

};

extern "C" {

avf_status_t avf_stt_stream_create(avf_stt_t * stt,
                                   const avf_stt_stream_config_t * config,
                                   avf_stt_stream_t ** out_stream) try {
    if (!stt || !config || !out_stream || config->struct_size < sizeof(avf_stt_stream_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or avf_stt_stream_config_t");
    }
    if (config->mode == AVF_STT_STREAM_NONE) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Cannot create stream with AVF_STT_STREAM_NONE");
    }
    if (config->mode != AVF_STT_STREAM_AUTO && config->mode != AVF_STT_STREAM_LOCAL_AGREEMENT &&
        config->mode != AVF_STT_STREAM_TOKEN_TIMESTAMPS) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid STT stream mode");
    }
    constexpr int32_t max_pcm_ms = (std::numeric_limits<int>::max)() / 16;
    const auto window_limit = stt->engine == avf_stt::Engine::Balbal
        ? static_cast<int32_t>(assistvoxflow::stt::balbal_max_single_pass_samples / 16) : max_pcm_ms;
    if (config->max_window_ms > window_limit || config->step_ms > max_pcm_ms) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT stream duration exceeds sample count limit");
    }
    assistvoxflow::core::clear_last_error();

    auto s = std::make_unique<avf_stt_stream>();
    s->stt = stt;
    s->auto_step = (config->step_ms <= 0);
    s->step_ms = config->step_ms;
    s->adaptive_final_refinement = config->adaptive_final_refinement;
    s->max_window_ms = config->max_window_ms > 1000 ? config->max_window_ms : 15000;
    s->timestamp_tail_frames = config->timestamp_tail_frames > 0 ? config->timestamp_tail_frames : 20;
    s->on_transcript = config->on_transcript;
    s->user_data = config->user_data;
    if (config->struct_size >= sizeof(avf_stt_stream_config_t)) {
        s->on_stream_event = config->on_stream_event;
    }

    if (config->mode == AVF_STT_STREAM_AUTO) {
        s->active_mode = resolve_auto_mode(stt, s->step_ms);
    } else {
        s->active_mode = config->mode;
        if (s->step_ms <= 0) {
            s->step_ms = (s->active_mode == AVF_STT_STREAM_TOKEN_TIMESTAMPS) ? 400 : 500;
        }
    }
    const std::string ab = avf_stt_active_backend(stt);
    const bool cpu_like = ab.empty() || ab.rfind("cpu", 0) == 0 || ab.rfind("CPU", 0) == 0;
    s->min_step_ms = cpu_like ? 500 : 250;

    *out_stream = s.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}
void avf_stt_stream_free(avf_stt_stream_t * stream) {
    if (stream && stream->notifying) {
        assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot free an STT stream from its transcript callback");
        return;
    }
    delete stream;
}

void avf_stt_stream_reset(avf_stt_stream_t * stream) {
    if (!stream) return;
    if (stream->notifying) {
        assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot reset an STT stream from its transcript callback");
        return;
    }
    stream->audio_window.clear();
    stream->balbal_mel_cache.reset();
    if (stream->audio_window.capacity() > 480000) {
        std::vector<float>().swap(stream->audio_window);
    }
    stream->samples_since_last_step = 0;
    stream->prev_words.clear();
    stream->completed_text.clear();
    stream->confirmed_text.clear();
    stream->last_partial.clear();
    stream->locked_language.clear();
    stream->result_language.clear();
    stream->infer_ema_ms = 0.0;
    stream->total_pushed_samples = 0;
    stream->last_infer_ms = 0.0;
}

avf_stt_stream_mode_t avf_stt_stream_active_mode(const avf_stt_stream_t * stream) {
    return stream ? stream->active_mode : AVF_STT_STREAM_NONE;
}

avf_status_t avf_stt_stream_push_pcm(avf_stt_stream_t * stream,
                                     const float * samples_16k_f32,
                                     size_t n_samples) try {
    if (!stream || (!samples_16k_f32 && n_samples > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stream or PCM");
    }
    if (stream->notifying) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot push PCM from the STT stream's transcript callback");
    }
    if (n_samples == 0) return AVF_OK;

    if (n_samples > static_cast<size_t>((std::numeric_limits<int>::max)()) - stream->window_size()) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT stream input exceeds sample count limit");
    }
    if (!assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT stream PCM input must be finite and within [-16, 16]");
    }
    const size_t limit = static_cast<size_t>(stream->max_window_ms) * 16;
    while (n_samples != 0) {
        if (stream->window_size() == limit) {
            const auto status = stream->complete_window();
            if (status != AVF_OK) {
                avf_stt_stream_reset(stream);
                return status;
            }
        }
        const size_t take = std::min(n_samples, limit - stream->window_size());
        stream->audio_window.insert(stream->audio_window.end(), samples_16k_f32, samples_16k_f32 + take);
        stream->samples_since_last_step += take;
        stream->total_pushed_samples += static_cast<int64_t>(take);
        samples_16k_f32 += take;
        n_samples -= take;
    }

    const size_t step_samples = static_cast<size_t>(stream->step_ms) * 16;
    if (stream->samples_since_last_step >= step_samples &&
        stream->window_size() >= stream->min_partial_samples()) {
        stream->samples_since_last_step = 0;
        const auto status = stream->run_step(stream->window_size(), false);
        if (status != AVF_OK) avf_stt_stream_reset(stream);
        return status;
    }
    return AVF_OK;
} catch (...) {
    avf_stt_stream_reset(stream);
    return assistvoxflow::core::exception_status();
}
avf_status_t avf_stt_stream_flush(avf_stt_stream_t * stream,
                                  avf_stt_result_t * out_final) try {
    if (!stream) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stream");
    if (out_final) *out_final = {};
    if (stream->notifying) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot flush an STT stream from its transcript callback");
    }
    const size_t samples = stream->window_size();
    const auto status = stream->run_step(samples, true, false);
    if (status != AVF_OK) {
        avf_stt_stream_reset(stream);
        return status;
    }
    std::unique_ptr<char, decltype(&std::free)> text(nullptr, std::free);
    if (out_final) {
        text.reset(dup_cstr(stream->confirmed_text));
        if (!text) {
            avf_stt_stream_reset(stream);
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate streaming STT result");
        }
        if (stream->stt) {
            std::snprintf(out_final->language, sizeof(out_final->language), "%s",
                          stream->result_language.empty() ? stream->stt->language.c_str()
                                                          : stream->result_language.c_str());
        }
    }
    if (samples != 0) stream->notify_transcript(stream->last_partial.c_str(), true);
    if (out_final) out_final->text = text.release();
    avf_stt_stream_reset(stream);
    return AVF_OK;
} catch (...) {
    if (out_final) *out_final = {};
    avf_stt_stream_reset(stream);
    return assistvoxflow::core::exception_status();
}
} // extern "C"
