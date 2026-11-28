#include "assistvoxflow/assistvoxflow.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

int main() {
    avf_balbal_config_t cfg = avf_balbal_config_default();
    CHECK(cfg.struct_size == sizeof(avf_balbal_config_t));
    CHECK(cfg.backend == AVF_BACKEND_AUTO);
    CHECK(cfg.device_index == -1);
    CHECK(cfg.temperature > 0.0f);
    CHECK(cfg.itn == true);

    avf_balbal_t * handle = nullptr;
    CHECK(avf_balbal_create(nullptr, &handle) == AVF_ERR_INVALID_ARG);
    CHECK(avf_balbal_create(&cfg, nullptr) == AVF_ERR_INVALID_ARG);
    CHECK(avf_balbal_create(&cfg, &handle) == AVF_ERR_INVALID_ARG);

    cfg.model_path = "/tmp/nonexistent_balbal_model.gguf";
    CHECK(avf_balbal_create(&cfg, &handle) == AVF_ERR_NOT_FOUND);
    CHECK(handle == nullptr);

#ifdef AVF_BALBAL_TEST_MODEL
    if (std::filesystem::exists(AVF_BALBAL_TEST_MODEL) && std::filesystem::exists(AVF_BALBAL_TEST_WAV)) {
        cfg = avf_balbal_config_default();
        cfg.model_path = AVF_BALBAL_TEST_MODEL;
        cfg.backend = AVF_BACKEND_CPU;
        CHECK(avf_balbal_create(&cfg, &handle) == AVF_OK);
        CHECK(handle != nullptr);
        const char * be = avf_balbal_active_backend(handle);
        CHECK(be != nullptr && std::strlen(be) > 0);

        avf_audio_buffer_t wav{};
        CHECK(avf_audio_load_file(AVF_BALBAL_TEST_WAV, 16000, 1, &wav) == AVF_OK);
        avf_stt_result_t res{};
        CHECK(avf_balbal_transcribe(handle, wav.samples, wav.n_samples, &res) == AVF_OK);
        CHECK(res.text != nullptr && std::strlen(res.text) > 0);
        std::printf("BalbalSTT [%s]: %s\n", be, res.text);
        CHECK(std::string(res.text).find("Merhaba") != std::string::npos);

        avf_stt_result_free(&res);
        avf_audio_buffer_free(&wav);
        avf_balbal_free(handle);
    }
#endif

    std::printf("Balbal STT C99 tests PASSED.\n");
    return 0;
}
