#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <whisper.h>
#include <cstdint>
#include <string>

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
                                      const char * language = nullptr);
#ifdef __cplusplus
}
#endif
