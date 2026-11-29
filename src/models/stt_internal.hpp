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
