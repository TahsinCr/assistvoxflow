#include <cstdio>
#include <cstdlib>
#include <vector>
#include <ggml-backend.h>
#include <whisper.h>
#include <tts-cpp/supertonic/engine.h>

int main() {
    ggml_backend_load_all();
    const size_t dev_count = ggml_backend_dev_count();
    std::printf("QVAC GGML backend devices: %zu\n", dev_count);
    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::printf("  [%zu] %s (%s)\n", i,
                    ggml_backend_dev_name(dev),
                    ggml_backend_dev_description(dev));
    }

    auto wparams = whisper_context_default_params();
    auto vparams = whisper_vad_default_params();
    std::printf("Whisper version: %s | VAD threshold=%.2f\n",
                whisper_version(), vparams.threshold);

    if (dev_count == 0) {
        std::fprintf(stderr, "ERROR: no ggml backend devices found\n");
        return 1;
    }
    (void)wparams;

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
    if (model_env && model_env[0] != '\0') {
        tts_cpp::supertonic::EngineOptions opts;
        opts.model_gguf_path = model_env;
        opts.language = "tr";
        opts.voice = "F1";
        opts.steps = 5;
        opts.n_gpu_layers = 0;
        opts.backend = "cpu";
        tts_cpp::supertonic::Engine engine(opts);
        auto res = engine.synthesize("Merhaba, AssistVoxFlow temel testi.");
        std::printf("Supertonic CPU synth OK: %.2fs @ %d Hz (%zu samples)\n",
                    res.duration_s, res.sample_rate, res.pcm.size());
        if (res.pcm.empty()) return 2;
    }
    return 0;
}
