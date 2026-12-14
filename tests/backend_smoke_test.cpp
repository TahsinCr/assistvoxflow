#include <cstdio>
#include <cstdlib>
#include <vector>
#include <ggml-backend.h>
#ifdef AVF_TEST_HAS_WHISPER
#include <whisper.h>
#endif
#include "assistvoxflow/assistvoxflow.h"

int main() {
    size_t avf_dev_count = 0;
    (void)avf_list_devices(nullptr, 0, &avf_dev_count);
    const size_t dev_count = ggml_backend_dev_count();
    std::printf("QVAC GGML backend devices: %zu\n", dev_count);
    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::printf("  [%zu] %s (%s)\n", i,
                    ggml_backend_dev_name(dev),
                    ggml_backend_dev_description(dev));
    }

#ifdef AVF_TEST_HAS_WHISPER
    auto vparams = whisper_vad_default_params();
    std::printf("Whisper version: %s | VAD threshold=%.2f\n",
                whisper_version(), vparams.threshold);
#endif

    if (dev_count == 0) {
        std::fprintf(stderr, "ERROR: no ggml backend devices found\n");
        return 1;
    }

#ifdef AVF_SILERO_TEST_MODEL
    {
        auto vctx_params = whisper_vad_default_context_params();
        vctx_params.n_threads = 2;
        vctx_params.use_gpu = false;
        struct whisper_vad_context * vctx =
            whisper_vad_init_from_file_with_params(AVF_SILERO_TEST_MODEL, vctx_params);
        if (!vctx) {
            std::fprintf(stderr, "ERROR: failed to load Silero VAD model\n");
            return 3;
        }
        std::vector<float> silence(1600, 0.0f);
        bool speech = whisper_vad_detect_speech(vctx, silence.data(), (int)silence.size());
        std::printf("Silero VAD live test OK (1600 samples -> speech=%s)\n",
                    speech ? "true" : "false");
        whisper_vad_free(vctx);
        (void)speech;
    }
#endif

    const char * model_env = std::getenv("AVF_TEST_SUPERTONIC_GGUF");
    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    if (avf_get_capabilities(&caps) != AVF_OK) return 1;
    if (caps.tts_enabled && model_env && model_env[0] != '\0') {
        avf_tts_config_t cfg = avf_tts_config_default();
        cfg.model_path = model_env;
        cfg.language = "tr";
        cfg.voice = "F1";
        cfg.steps = 5;
        cfg.backend = AVF_BACKEND_CPU;
        avf_tts_t * tts = nullptr;
        if (avf_tts_create(&cfg, &tts) != AVF_OK || !tts) return 2;
        avf_audio_buffer_t res{};
        if (avf_tts_synthesize(tts, "Merhaba, AssistVoxFlow temel testi.", &res) != AVF_OK || res.n_samples == 0) {
            avf_tts_free(tts);
            return 2;
        }
        std::printf("Supertonic CPU synth OK: %.2fs @ %d Hz (%zu samples)\n",
                    res.duration_s, res.sample_rate, res.n_samples);
        avf_audio_buffer_free(&res);
        avf_tts_free(tts);
    }
    return 0;
}
