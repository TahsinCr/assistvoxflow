#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "models/stt_internal.hpp"
#include "models/text_normalizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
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

bool same_balbal_word(std::string_view a, std::string_view b) {
    const auto trim = [](std::string_view word) {
        while (!word.empty() && std::string_view(".,!?;:").find(word.back()) != std::string_view::npos) {
            word.remove_suffix(1);
        }
        return word;
    };
    a = trim(a);
    b = trim(b);
    if (a.size() != b.size()) return false;
    const auto ascii_lower = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; };
    return std::equal(a.begin(), a.end(), b.begin(),
                      [&](char x, char y) { return ascii_lower(x) == ascii_lower(y); });
}

size_t apply_balbal_agreement(std::vector<std::string> words,
                              bool is_final,
                              std::vector<std::string> & previous,
                              std::string & confirmed,
                              std::string & partial) {
    if (is_final) {
        confirmed = join_words(words, 0, words.size());
        previous.clear();
        return words.size();
    }

    // CTC can change the rightmost word as the next PCM chunk arrives.
    // Keep it provisional even if it matches the preceding partial decode.
    const size_t limit = words.empty() ? 0 : std::min(previous.size(), words.size() - 1);
    size_t agreed = 0;
    while (agreed < limit && same_balbal_word(words[agreed], previous[agreed])) ++agreed;
    confirmed = join_words(words, 0, agreed);
    partial = join_words(words, agreed, words.size());
    previous = std::move(words);
    return agreed;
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
                return is_balbal ? AVF_STT_STREAM_LOCAL_AGREEMENT : AVF_STT_STREAM_ALIGN_ATT;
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
    int32_t align_att_tail_frames = 20; // 200 ms
    avf_stt_stream_callback_t on_transcript = nullptr;
    void * user_data = nullptr;

    std::vector<float> audio_window;
    size_t audio_window_head = 0;
    size_t samples_since_last_step = 0;
    std::vector<std::string> prev_words;
    std::vector<std::string> committed_words;
    std::string confirmed_text;
    std::string last_partial;
    std::string locked_language;
    std::string result_language;

    static size_t overlap_prefix_len(const std::vector<std::string> & hist,
                                     const std::vector<std::string> & cur) {
        if (hist.empty() || cur.empty()) return 0;
        const size_t max_k = std::min({hist.size(), cur.size(), size_t(12)});
        for (size_t k = max_k; k >= 1; --k) {
            bool ok = true;
            for (size_t i = 0; i < k; ++i) {
                if (assistvoxflow::text::detail::ascii_lower(hist[hist.size() - k + i]) !=
                    assistvoxflow::text::detail::ascii_lower(cur[i])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return k;
        }
        return 0;
    }

    const float * window_data() const { return audio_window.data() + audio_window_head; }
    size_t window_size() const { return audio_window.size() - audio_window_head; }

    avf_status_t run_step(bool is_final) {
        const size_t wsize = window_size();
        if (!stt || (!stt->ctx && !stt->balbal) || wsize == 0) return AVF_OK;
        const bool is_balbal = stt->engine == avf_stt::Engine::Balbal;
        const size_t min_partial_samples = is_balbal ? 4800u : 12800u; // 0.3s Balbal / 0.8s Whisper
        if (!is_final && wsize < min_partial_samples) return AVF_OK;

        const bool is_cpu = stt->active_backend.empty() ||
                            stt->active_backend.rfind("cpu", 0) == 0 ||
                            stt->active_backend.rfind("CPU", 0) == 0;
        const auto t_start = std::chrono::steady_clock::now();

        std::string hyp_text;
        std::string newly_committed;
        std::string trailing_partial;
        size_t step_committed_count = 0;

        if (is_balbal) {
            const int32_t max_loops = is_final ? -1 : (is_cpu ? 1 : 2);
            avf_stt_result_t bres{};
            const auto status = avf_balbal_transcribe_ex(
                stt->balbal, window_data(), wsize, max_loops, &bres,
                is_final && adaptive_final_refinement, stt->language.c_str());
            if (status != AVF_OK) {
                avf_stt_result_free(&bres);
                return status;
            }
            if (bres.text) hyp_text = bres.text;
            result_language = bres.language;
            avf_stt_result_free(&bres);

            auto raw_words = split_words(hyp_text);
            const size_t skip = overlap_prefix_len(committed_words, raw_words);
            raw_words.erase(raw_words.begin(), raw_words.begin() + static_cast<ptrdiff_t>(skip));
            step_committed_count = apply_balbal_agreement(
                std::move(raw_words), is_final, prev_words, newly_committed, trailing_partial);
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
            const int model_ctx = whisper_model_n_audio_ctx(stt->ctx);
            if (model_ctx >= 1500 && wsize < 16000u * 12u) {
                const int frames_20ms = static_cast<int>((wsize + 319u) / 320u);
                const int rounded = ((frames_20ms + 128 + 63) / 64) * 64;
                const int dyn_ctx = std::min(model_ctx, std::max(256, rounded));
                if (dyn_ctx < model_ctx) {
                    wparams.audio_ctx = dyn_ctx;
                }
            }
            if (eff_beam > 1) wparams.beam_search.beam_size = eff_beam;
            if (!stt->initial_prompt.empty()) wparams.initial_prompt = stt->initial_prompt.c_str();
            if (stt->language == "auto") {
                wparams.language = locked_language.empty() ? "auto" : locked_language.c_str();
            } else {
                wparams.language = stt->language.c_str();
            }
            wparams.detect_language = false;

            if (active_mode == AVF_STT_STREAM_ALIGN_ATT && !is_final) {
                wparams.token_timestamps = true;
            }

            const int rc = whisper_full(stt->ctx, wparams, window_data(),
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
            if (active_mode == AVF_STT_STREAM_ALIGN_ATT && !is_final) {
                const int64_t total_frames = static_cast<int64_t>((wsize * 100) / 16000);
                const int64_t cutoff_frame = total_frames - align_att_tail_frames;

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
                auto cw = split_words(raw_committed);
                const size_t skip = overlap_prefix_len(committed_words, cw);
                newly_committed = join_words(cw, skip, cw.size());
                step_committed_count = cw.size() > skip ? (cw.size() - skip) : 0;
                trailing_partial = raw_partial;
            } else {
                for (int s = 0; s < n_seg; ++s) {
                    const char * stxt = whisper_full_get_segment_text(stt->ctx, s);
                    const std::string seg_s = stxt ? stxt : "";
                    const float no_sp = whisper_full_get_segment_no_speech_prob(stt->ctx, s);
                    if (is_final && assistvoxflow::text::is_whisper_hallucination_segment(seg_s, no_sp, 0.0f)) {
                        continue;
                    }
                    hyp_text += seg_s;
                }
                auto raw_words = split_words(hyp_text);
                const size_t skip = overlap_prefix_len(committed_words, raw_words);
                std::vector<std::string> trimmed_words(raw_words.begin() + static_cast<ptrdiff_t>(skip), raw_words.end());
                const std::string adj_hyp = join_words(trimmed_words, 0, trimmed_words.size());
                apply_local_agreement(adj_hyp, is_final, prev_words, newly_committed, trailing_partial);
                step_committed_count = split_words(newly_committed).size();
            }
        }

        const double infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        infer_ema_ms = (infer_ema_ms <= 0.0) ? infer_ms : (0.65 * infer_ema_ms + 0.35 * infer_ms);
        if (auto_step && !is_final) {
            step_ms = std::clamp(static_cast<int32_t>(infer_ema_ms * 1.35), min_step_ms, 2000);
        }

        const std::string hist_prefix = join_words(committed_words, 0, committed_words.size());
        std::string full_confirmed = hist_prefix;
        if (!newly_committed.empty()) {
            if (!full_confirmed.empty()) full_confirmed.push_back(' ');
            full_confirmed += newly_committed;
        }
        confirmed_text = assistvoxflow::text::clean_stt_text(full_confirmed);
        last_partial = assistvoxflow::text::clean_stt_text(trailing_partial);

        // Trim rolling window past 8s once >= 6 words are committed, leaving 2.5s overlap tail to anchor alignment.
        constexpr size_t kTrimTriggerSamples = 8u * 16000u;
        constexpr size_t kOverlapKeepSamples = 40000u; // 2.5s
        if (!is_final && window_size() > kTrimTriggerSamples && step_committed_count >= 6) {
            auto new_cw = split_words(newly_committed);
            committed_words.insert(committed_words.end(), new_cw.begin(), new_cw.end());
            prev_words.clear();
            audio_window_head = audio_window.size() - kOverlapKeepSamples;
            if (audio_window_head >= kOverlapKeepSamples) {
                std::memmove(audio_window.data(), audio_window.data() + audio_window_head,
                             kOverlapKeepSamples * sizeof(float));
                audio_window.resize(kOverlapKeepSamples);
                audio_window_head = 0;
            }
        } else {
            // Keep full utterance audio intact up to max_window_ms without O(n) memmove on every step
            const size_t max_samples = static_cast<size_t>(max_window_ms) * 16;
            if (window_size() > max_samples) {
                audio_window_head = audio_window.size() - max_samples;
                if (audio_window_head >= max_samples) {
                    std::memmove(audio_window.data(), audio_window.data() + audio_window_head,
                                 max_samples * sizeof(float));
                    audio_window.resize(max_samples);
                    audio_window_head = 0;
                }
            }
        }

        if (on_transcript) {
            on_transcript(confirmed_text.c_str(), last_partial.c_str(), is_final, user_data);
        }
        return AVF_OK;
    }
};

extern "C" {

avf_stt_stream_config_t avf_stt_stream_config_default(void) {
    avf_stt_stream_config_t cfg{};
    cfg.struct_size = sizeof(avf_stt_stream_config_t);
    cfg.mode = AVF_STT_STREAM_AUTO;
    cfg.step_ms = 0; // auto based on hardware
    cfg.max_window_ms = 15000;
    cfg.align_att_tail_frames = 20;
    cfg.on_transcript = nullptr;
    cfg.user_data = nullptr;
    return cfg;
}

avf_status_t avf_stt_stream_create(avf_stt_t * stt,
                                   const avf_stt_stream_config_t * config,
                                   avf_stt_stream_t ** out_stream) {
    if (!stt || !config || !out_stream || config->struct_size < sizeof(avf_stt_stream_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stt or avf_stt_stream_config_t");
    }
    if (config->mode == AVF_STT_STREAM_NONE) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Cannot create stream with AVF_STT_STREAM_NONE");
    }
    if (config->mode != AVF_STT_STREAM_AUTO && config->mode != AVF_STT_STREAM_LOCAL_AGREEMENT &&
        config->mode != AVF_STT_STREAM_ALIGN_ATT) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid STT stream mode");
    }
    constexpr int32_t max_pcm_ms = (std::numeric_limits<int>::max)() / 16;
    if (config->max_window_ms > max_pcm_ms || config->step_ms > max_pcm_ms) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT stream duration exceeds sample count limit");
    }
    assistvoxflow::core::clear_last_error();

    auto * s = new avf_stt_stream();
    s->stt = stt;
    s->auto_step = (config->step_ms <= 0);
    s->step_ms = config->step_ms;
    s->adaptive_final_refinement = config->adaptive_final_refinement;
    s->max_window_ms = config->max_window_ms > 1000 ? config->max_window_ms : 15000;
    s->align_att_tail_frames = config->align_att_tail_frames > 0 ? config->align_att_tail_frames : 20;
    s->on_transcript = config->on_transcript;
    s->user_data = config->user_data;

    if (config->mode == AVF_STT_STREAM_AUTO) {
        s->active_mode = resolve_auto_mode(stt, s->step_ms);
    } else {
        s->active_mode = config->mode;
        if (s->step_ms <= 0) {
            s->step_ms = (s->active_mode == AVF_STT_STREAM_ALIGN_ATT) ? 400 : 500;
        }
    }
    const std::string ab = avf_stt_active_backend(stt);
    const bool cpu_like = ab.empty() || ab.rfind("cpu", 0) == 0 || ab.rfind("CPU", 0) == 0;
    s->min_step_ms = cpu_like ? 500 : 250;

    *out_stream = s;
    return AVF_OK;
}

void avf_stt_stream_free(avf_stt_stream_t * stream) {
    delete stream;
}

void avf_stt_stream_reset(avf_stt_stream_t * stream) {
    if (!stream) return;
    stream->audio_window.clear();
    stream->audio_window_head = 0;
    if (stream->audio_window.capacity() > 480000) {
        stream->audio_window.shrink_to_fit();
    }
    stream->samples_since_last_step = 0;
    stream->prev_words.clear();
    stream->committed_words.clear();
    stream->confirmed_text.clear();
    stream->last_partial.clear();
    stream->locked_language.clear();
    stream->result_language.clear();
    stream->infer_ema_ms = 0.0;
}

avf_stt_stream_mode_t avf_stt_stream_active_mode(const avf_stt_stream_t * stream) {
    return stream ? stream->active_mode : AVF_STT_STREAM_NONE;
}

avf_status_t avf_stt_stream_push_pcm(avf_stt_stream_t * stream,
                                     const float * samples_16k_f32,
                                     size_t n_samples) {
    if (!stream || (!samples_16k_f32 && n_samples > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stream or PCM");
    }
    if (n_samples == 0) return AVF_OK;

    if (n_samples > static_cast<size_t>((std::numeric_limits<int>::max)()) - stream->window_size()) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "STT stream input exceeds sample count limit");
    }
    stream->audio_window.insert(stream->audio_window.end(),
                                samples_16k_f32, samples_16k_f32 + n_samples);
    stream->samples_since_last_step += n_samples;

    const size_t step_samples = static_cast<size_t>(stream->step_ms) * 16;
    if (stream->samples_since_last_step >= step_samples &&
        stream->window_size() >= 1600) {
        stream->samples_since_last_step = 0;
        return stream->run_step(false);
    }
    return AVF_OK;
}

avf_status_t avf_stt_stream_flush(avf_stt_stream_t * stream,
                                  avf_stt_result_t * out_final) {
    if (!stream) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stream");
    if (out_final) *out_final = {};
    const auto status = stream->run_step(true);
    if (status != AVF_OK) {
        avf_stt_stream_reset(stream);
        return status;
    }
    if (out_final) {
        out_final->text = dup_cstr(stream->confirmed_text);
        if (!out_final->text) {
            avf_stt_stream_reset(stream);
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not allocate streaming STT result");
        }
        if (stream->stt) {
            std::snprintf(out_final->language, sizeof(out_final->language), "%s",
                          stream->result_language.empty() ? stream->stt->language.c_str()
                                                          : stream->result_language.c_str());
        }
    }
    avf_stt_stream_reset(stream);
    return AVF_OK;
}

} // extern "C"
