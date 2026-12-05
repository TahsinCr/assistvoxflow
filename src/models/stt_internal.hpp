#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <whisper.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace assistvoxflow::balbal { struct MelStreamCache; }

struct avf_stt {
    enum class Engine { Whisper, Balbal };
    Engine engine = Engine::Whisper;
    struct whisper_context * ctx = nullptr;
    struct avf_balbal * balbal = nullptr;
    std::string language = "auto";
    int32_t threads = 0;
    bool translate = false;
    int32_t beam_size = 0;
    float temperature = 0.0f;
    std::string initial_prompt;
    bool no_timestamps = false;
    bool suppress_blank = true;
    std::string active_backend;
};

namespace assistvoxflow::stt {

// Dynamic encoder context sizing for clips < 12s; returns 0 to preserve full model_ctx.
inline int compute_dynamic_whisper_audio_ctx(struct whisper_context * ctx, size_t n_samples) {
    const char * full_env = std::getenv("AVF_WHISPER_FULL_AUDIO_CTX");
    if (full_env && (std::strcmp(full_env, "1") == 0 || std::strcmp(full_env, "true") == 0)) {
        return 0;
    }
    const int model_ctx = whisper_model_n_audio_ctx(ctx);
    if (model_ctx >= 1500 && n_samples < 16000u * 12u) {
        const int frames_20ms = static_cast<int>((n_samples + 319u) / 320u);
        const int rounded = ((frames_20ms + 128 + 63) / 64) * 64;
        const int dyn_ctx = std::min(model_ctx, std::max(256, rounded));
        if (dyn_ctx < model_ctx) {
            return dyn_ctx;
        }
    }
    return 0;
}

inline float compute_whisper_segment_avg_logprob(struct whisper_context * ctx, int seg_idx) {
    const int n_tok = whisper_full_n_tokens(ctx, seg_idx);
    const whisper_token eot = whisper_token_eot(ctx);
    float avg_lp = 0.0f;
    int lp_cnt = 0;
    for (int t = 0; t < n_tok; ++t) {
        const whisper_token_data td = whisper_full_get_token_data(ctx, seg_idx, t);
        if (td.id < eot) {
            avg_lp += td.plog;
            ++lp_cnt;
        }
    }
    return (lp_cnt > 0) ? (avg_lp / static_cast<float>(lp_cnt)) : 0.0f;
}

} // namespace assistvoxflow::stt

#ifdef __cplusplus
extern "C" {
#endif
void avf_balbal_set_runtime_options(struct avf_balbal * balbal,
                                    float temperature,
                                    float blank_bias,
                                    int8_t itn,
                                    int8_t low_memory_idle = -1);
avf_status_t avf_balbal_transcribe_ex(struct avf_balbal * balbal,
                                      const float * samples_16k_f32,
                                      size_t n_samples,
                                      int32_t max_refiner_loops,
                                      avf_stt_result_t * out_result,
                                      bool adaptive_final = false,
                                      const char * language = nullptr,
                                      assistvoxflow::balbal::MelStreamCache * mel_cache = nullptr);
#ifdef __cplusplus
}
#endif
