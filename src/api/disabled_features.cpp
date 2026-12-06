#include "models/tts_internal.hpp"
#include "assistvoxflow/assistvoxflow.h"
#include "core/error.hpp"

#include <string>

namespace {

[[maybe_unused]] avf_status_t disabled(const char * feature) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE,
                                    std::string(feature) + " disabled at compile time");
}

template <typename T>
avf_status_t unavailable(const char * feature, T * out) {
    if (out) *out = {};
    return disabled(feature);
}

} // namespace

extern "C" {

#ifndef AVF_HAS_STT
avf_status_t avf_stt_create(const avf_stt_config_t *, avf_stt_t ** out) {
    return unavailable("STT", out);
}
void avf_stt_free(avf_stt_t *) {}
const char * avf_stt_active_backend(const avf_stt_t *) { return ""; }
const char * avf_stt_engine_name(const avf_stt_t *) { return ""; }
avf_status_t avf_stt_set_options(avf_stt_t *, const avf_stt_runtime_options_t *) {
    return disabled("STT");
}
avf_status_t avf_stt_transcribe_pcm(avf_stt_t *, const float *, size_t, avf_stt_result_t * out) {
    return unavailable("STT", out);
}
avf_status_t avf_stt_transcribe_file(avf_stt_t *, const char *, avf_denoiser_t *, avf_vad_t *,
                                     avf_stt_result_t * out) {
    return unavailable("STT", out);
}
avf_status_t avf_stt_stream_create(avf_stt_t *, const avf_stt_stream_config_t *, avf_stt_stream_t ** out) {
    return unavailable("Streaming STT", out);
}
void avf_stt_stream_free(avf_stt_stream_t *) {}
void avf_stt_stream_reset(avf_stt_stream_t *) {}
avf_stt_stream_mode_t avf_stt_stream_active_mode(const avf_stt_stream_t *) { return AVF_STT_STREAM_NONE; }
avf_status_t avf_stt_stream_push_pcm(avf_stt_stream_t *, const float *, size_t) {
    return disabled("Streaming STT");
}
avf_status_t avf_stt_stream_flush(avf_stt_stream_t *, avf_stt_result_t * out) {
    return unavailable("Streaming STT", out);
}
avf_status_t avf_balbal_create(const avf_balbal_config_t *, avf_balbal_t ** out) {
    return unavailable("Balbal", out);
}
void avf_balbal_free(avf_balbal_t *) {}
const char * avf_balbal_active_backend(const avf_balbal_t *) { return ""; }
avf_status_t avf_balbal_transcribe(avf_balbal_t *, const float *, size_t, avf_stt_result_t * out) {
    return unavailable("Balbal", out);
}
#endif

#ifndef AVF_HAS_TTS
avf_status_t avf_tts_create(const avf_tts_config_t *, avf_tts_t ** out) {
    return unavailable("TTS", out);
}
void avf_tts_free(avf_tts_t *) {}
const char * avf_tts_active_backend(const avf_tts_t *) { return ""; }
avf_status_t avf_tts_synthesize(avf_tts_t *, const char *, avf_audio_buffer_t * out) {
    return unavailable("TTS", out);
}
avf_status_t avf_tts_synthesize_stream(avf_tts_t *, const char *, avf_tts_pcm_callback_t, void *) {
    return disabled("TTS");
}
avf_status_t avf_tts_synthesize_stream_polled(avf_tts_t *, const char *, avf_tts_pcm_callback_t,
                                           avf_tts_cancel_poll_t, void *) {
    return disabled("TTS");
}
void avf_tts_cancel(avf_tts_t *) {}
avf_status_t avf_tts_set_options(avf_tts_t *, const avf_tts_runtime_options_t *) {
    return disabled("TTS");
}
#endif

#ifndef AVF_HAS_VAD
avf_status_t avf_vad_create(const avf_vad_config_t *, avf_vad_t ** out) {
    return unavailable("VAD", out);
}
void avf_vad_free(avf_vad_t *) {}
avf_status_t avf_vad_reset(avf_vad_t *) { return disabled("Silero VAD"); }
void avf_vad_set_threshold(avf_vad_t *, float) {}
avf_status_t avf_vad_detect(avf_vad_t *, const float *, size_t, bool * out) {
    return unavailable("VAD", out);
}
float avf_vad_last_prob(const avf_vad_t *) { return 0.0f; }
#endif

#ifndef AVF_HAS_GTCRN
avf_status_t avf_denoiser_create(const avf_denoiser_config_t *, avf_denoiser_t ** out) {
    return unavailable("GTCRN", out);
}
void avf_denoiser_free(avf_denoiser_t *) {}
avf_status_t avf_denoiser_reset(avf_denoiser_t *) { return disabled("GTCRN"); }
avf_status_t avf_denoiser_process_stft_frame(avf_denoiser_t *, const float *, float *) {
    return disabled("GTCRN");
}
avf_status_t avf_denoiser_process_pcm(avf_denoiser_t *, const float *, size_t, float *, size_t, size_t * out) {
    return unavailable("GTCRN", out);
}
avf_status_t avf_denoiser_flush_pcm(avf_denoiser_t *, float *, size_t, size_t * out) {
    return unavailable("GTCRN", out);
}
avf_status_t avf_denoiser_denoise_offline(avf_denoiser_t *, const float *, size_t, avf_audio_buffer_t * out) {
    return unavailable("GTCRN", out);
}
#endif

} // extern "C"

#ifndef AVF_HAS_TTS
avf_status_t assistvoxflow::tts::synthesize_stream(avf_tts_t * tts, const char * text,
        avf_tts_pcm_callback_t callback, void * data, PreparePlayback, avf_tts_cancel_poll_t) {
    return avf_tts_synthesize_stream(tts, text, callback, data);
}
#endif
