#include "assistvoxflow/assistvoxflow.h"

#include <limits>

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
    cfg.max_vram_mb = 0;
    cfg.max_threads = 0;
    return cfg;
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

avf_stt_stream_config_t avf_stt_stream_config_default(void) {
    avf_stt_stream_config_t cfg{};
    cfg.struct_size = sizeof(avf_stt_stream_config_t);
    cfg.mode = AVF_STT_STREAM_AUTO;
    cfg.step_ms = 0; // auto based on hardware
    cfg.max_window_ms = 15000;
    cfg.timestamp_tail_frames = 20;
    cfg.on_transcript = nullptr;
    cfg.user_data = nullptr;
    cfg.on_stream_event = nullptr;
    return cfg;
}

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
    cfg.stream_chunk_tolerance_pct = 30;
    cfg.stream_max_chunk_tokens = 240;
    cfg.stream_adaptive = true;
    cfg.max_vram_mb = 0;
    cfg.max_threads = 0;
    return cfg;
}

avf_tts_runtime_options_t avf_tts_runtime_options_default(void) {
    avf_tts_runtime_options_t opt{};
    opt.struct_size = sizeof(avf_tts_runtime_options_t);
    opt.voice = nullptr;
    opt.language = nullptr;
    opt.steps = -1;
    opt.speed = -1.0f;
    opt.seed = std::numeric_limits<int32_t>::min();
    opt.stream_chunk_tokens = -1;
    opt.stream_first_chunk_tokens = -1;
    opt.stream_min_chunk_tokens = -1;
    opt.stream_chunk_tolerance_pct = -1;
    opt.stream_max_chunk_tokens = -1;
    opt.stream_adaptive = -1;
    return opt;
}

avf_vad_config_t avf_vad_config_default(void) {
    avf_vad_config_t cfg{};
    cfg.struct_size = sizeof(avf_vad_config_t);
    cfg.model_path = nullptr;
    cfg.threshold = 0.5f;
    cfg.min_speech_ms = 96; /* 3x 32 ms streaming frames: rejects blips without sluggishness */
    cfg.min_silence_ms = 100;
    cfg.max_speech_s = std::numeric_limits<float>::max();
    cfg.speech_pad_ms = 30;
    cfg.threads = 1;
    return cfg;
}

avf_denoiser_config_t avf_denoiser_config_default(void) {
    avf_denoiser_config_t cfg{};
    cfg.struct_size = sizeof(avf_denoiser_config_t);
    cfg.model_path = nullptr;
    cfg.threads = 1;
    return cfg;
}

avf_balbal_config_t avf_balbal_config_default(void) {
    avf_balbal_config_t cfg{};
    cfg.struct_size = sizeof(avf_balbal_config_t);
    cfg.model_path = nullptr;
    cfg.backend = AVF_BACKEND_AUTO;
    cfg.device_index = -1;
    cfg.threads = 0;
    cfg.temperature = 1.0f;
    cfg.blank_bias = 0.0f;
    cfg.itn = true;
    cfg.low_memory_idle = false;
    cfg.max_vram_mb = 0;
    cfg.max_threads = 0;
    return cfg;
}

} // extern "C"
