#include "assistvoxflow/assistvoxflow.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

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
        cfg.threads = 4;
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
        CHECK(std::strcmp(res.language, "tr") == 0);
        avf_stt_result_free(&res);

        CHECK(wav.n_samples > 0 && wav.n_samples <= 16000 * 60);
        std::vector<float> padded(wav.n_samples + 32000, 0.0f);
        std::memcpy(padded.data() + 16000, wav.samples, wav.n_samples * sizeof(float));
        CHECK(avf_balbal_transcribe(handle, padded.data(), padded.size(), &res) == AVF_OK);
        CHECK(res.text != nullptr && std::string(res.text).find("Merhaba") != std::string::npos);
        avf_stt_result_free(&res);

        // Exercise public Level-1 STT wrapper + runtime options + adaptive final streaming
        avf_stt_config_t scfg = avf_stt_config_default();
        scfg.model_path = AVF_BALBAL_TEST_MODEL;
        scfg.language = "tr";
        scfg.backend = AVF_BACKEND_CPU;
        scfg.threads = 4;
        scfg.balbal.itn = false;
        scfg.balbal.low_memory_idle = true;
        avf_stt_t * stt = nullptr;
        CHECK(avf_stt_create(&scfg, &stt) == AVF_OK);
        CHECK(stt != nullptr);
        CHECK(std::strcmp(avf_stt_engine_name(stt), "balbal") == 0);

        avf_stt_runtime_options_t ropts = avf_stt_runtime_options_default();
        ropts.balbal_itn = 1;
        ropts.balbal_low_memory_idle = 1;
        CHECK(avf_stt_set_options(stt, &ropts) == AVF_OK);

        avf_stt_stream_config_t strm_cfg = avf_stt_stream_config_default();
        strm_cfg.mode = AVF_STT_STREAM_LOCAL_AGREEMENT;
        strm_cfg.step_ms = 1200;
        strm_cfg.adaptive_final_refinement = true;
        avf_stt_stream_t * stream = nullptr;
        CHECK(avf_stt_stream_create(stt, &strm_cfg, &stream) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(stream, wav.samples, wav.n_samples) == AVF_OK);
        avf_stt_result_t res_adapt{};
        CHECK(avf_stt_stream_flush(stream, &res_adapt) == AVF_OK);
        CHECK(res_adapt.text != nullptr && std::strlen(res_adapt.text) > 0);
        CHECK(std::string(res_adapt.text).find("Merhaba") != std::string::npos);
        CHECK(std::strcmp(res_adapt.language, "tr") == 0);
        avf_stt_result_free(&res_adapt);
        avf_stt_stream_free(stream);

        ropts.language = "en-US";
        CHECK(avf_stt_set_options(stt, &ropts) == AVF_OK);
        const std::vector<float> silence(32000);
        CHECK(avf_stt_transcribe_pcm(stt, silence.data(), silence.size(), &res) == AVF_OK);
        CHECK(res.text != nullptr && res.text[0] == '\0');
        CHECK(std::strcmp(res.language, "en") == 0);
        avf_stt_result_free(&res);

        if (std::filesystem::exists(AVF_BALBAL_TEST_WAV_EN)) {
            avf_audio_buffer_t english{};
            CHECK(avf_audio_load_file(AVF_BALBAL_TEST_WAV_EN, 16000, 1, &english) == AVF_OK);
            for (const char * language : {"en-US", "auto"}) {
                ropts.language = language;
                CHECK(avf_stt_set_options(stt, &ropts) == AVF_OK);
                CHECK(avf_stt_transcribe_pcm(stt, english.samples, english.n_samples, &res) == AVF_OK);
                CHECK(res.text != nullptr && std::strstr(res.text, "voice") != nullptr);
                CHECK(std::strcmp(res.language, "en") == 0);
                avf_stt_result_free(&res);
            }
            avf_audio_buffer_free(&english);
        }
        avf_stt_free(stt);

        avf_audio_buffer_free(&wav);
        avf_balbal_free(handle);
    }
#endif

    std::printf("Balbal STT C99 tests PASSED.\n");
    return 0;
}
