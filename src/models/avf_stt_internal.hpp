#pragma once

#include <whisper.h>
#include <cstdint>
#include <string>

struct avf_stt {
    struct whisper_context * ctx = nullptr;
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
