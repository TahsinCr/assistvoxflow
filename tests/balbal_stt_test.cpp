#include "assistvoxflow/assistvoxflow.h"
#include "models/stt_window.hpp"
#include "models/text_normalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <new>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

int main() {
    using assistvoxflow::text::detail::same_agreement_word;
    CHECK(same_agreement_word(u8"\u0130STANBUL,", "istanbul", true));
    CHECK(same_agreement_word("I" u8"\u015eIK", u8"\u0131\u015f\u0131k", true));
    CHECK(!same_agreement_word("ISIK", "isik", true));
    CHECK(same_agreement_word("ISIK", "isik", false));
    CHECK(same_agreement_word(u8"G\u0306U\u0308S\u0327", u8"\u011f\u00fc\u015f", true));
    {
        using assistvoxflow::stt::choose_window_cut;
        std::vector<float> pcm(16000, 0.2f);
        CHECK(choose_window_cut(pcm.data(), pcm.size()) == pcm.size());

        CHECK(assistvoxflow::text::clean_stt_text("evet  evet evet evet evet evet") ==
              "evet evet evet evet evet evet");
        std::fill_n(pcm.end() - 960, 320, 0.05f);
        CHECK(choose_window_cut(pcm.data(), pcm.size()) == pcm.size() - 800);
        std::fill_n(pcm.end() - 2400, 1600, 0.0f);
        CHECK(choose_window_cut(pcm.data(), pcm.size()) == pcm.size() - 1600);
    }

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

        // AVF3-10: Reject non-finite PCM samples cleanly
        {
            float nan_pcm[160]{};
            nan_pcm[17] = std::numeric_limits<float>::quiet_NaN();
            avf_stt_result_t bad_res{};
            CHECK(avf_balbal_transcribe(handle, nan_pcm, 160, &bad_res) == AVF_ERR_INVALID_ARG);
            avf_stt_result_free(&bad_res);
        }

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

        const char * invalid_wav = "avf_invalid_stt_pcm.wav";
        std::vector<float> bad_pcm(4800, 0.25f);
        bad_pcm[0] = std::numeric_limits<float>::quiet_NaN();
        const avf_audio_buffer_t bad_audio{bad_pcm.data(), bad_pcm.size(), 16000, 1, 0.3f};
        CHECK(avf_audio_save_wav(invalid_wav, &bad_audio) == AVF_OK);
        avf_stt_result_t invalid_result{};
        CHECK(avf_stt_transcribe_file(stt, invalid_wav, nullptr, nullptr, &invalid_result) == AVF_ERR_INVALID_ARG);
        CHECK(std::strstr(avf_last_error(), "Decoded STT PCM") != nullptr);
        std::remove(invalid_wav);

        auto fault_cfg = avf_stt_stream_config_default();
        fault_cfg.step_ms = 200;
        fault_cfg.on_transcript = [](const char *, const char *, bool, void *) { throw std::bad_alloc(); };
        avf_stt_stream_t * fault_stream = nullptr;
        CHECK(avf_stt_stream_create(stt, &fault_cfg, &fault_stream) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(fault_stream, wav.samples, 4800) == AVF_ERR_RUNTIME);
        CHECK(std::strcmp(avf_last_error(), "Out of memory") == 0);
        CHECK(avf_stt_stream_flush(fault_stream, &invalid_result) == AVF_OK);
        CHECK(invalid_result.text && invalid_result.text[0] == '\0');
        avf_stt_result_free(&invalid_result);
        avf_stt_stream_free(fault_stream);

        auto onset_cfg = avf_stt_stream_config_default();
        onset_cfg.step_ms = 200;
        int partials = 0;
        onset_cfg.user_data = &partials;
        onset_cfg.on_transcript = [](const char *, const char *, bool final, void * data) {
            if (!final) ++*static_cast<int *>(data);
        };
        avf_stt_stream_t * onset_stream = nullptr;
        CHECK(avf_stt_stream_create(stt, &onset_cfg, &onset_stream) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(onset_stream, wav.samples, 1600) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(onset_stream, wav.samples + 1600, 1600) == AVF_OK);
        CHECK(partials == 0);
        CHECK(avf_stt_stream_push_pcm(onset_stream, wav.samples + 3200, 1600) == AVF_OK);
        CHECK(partials == 1);
        avf_stt_stream_free(onset_stream);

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
        const float invalid = std::numeric_limits<float>::quiet_NaN();
        CHECK(avf_stt_stream_push_pcm(stream, &invalid, 1) == AVF_ERR_INVALID_ARG);
        for (size_t offset = 0; offset < wav.n_samples; offset += 19200) {
            CHECK(avf_stt_stream_push_pcm(stream, wav.samples + offset,
                                         std::min<size_t>(19200, wav.n_samples - offset)) == AVF_OK);
        }
        avf_stt_result_t res_adapt{};
        CHECK(avf_stt_stream_flush(stream, &res_adapt) == AVF_OK);
        CHECK(res_adapt.text != nullptr && std::strlen(res_adapt.text) > 0);
        CHECK(std::string(res_adapt.text).find("Merhaba") != std::string::npos);
        CHECK(std::strcmp(res_adapt.language, "tr") == 0);
        const std::string cached_final = res_adapt.text;
        avf_stt_result_free(&res_adapt);
        avf_stt_stream_free(stream);

        // A step beyond the utterance runs the final frontend without cached partials.
        strm_cfg.step_ms = static_cast<int32_t>(wav.n_samples / 16) + 100;
        strm_cfg.user_data = &stream;
        strm_cfg.on_transcript = [](const char *, const char *, bool final, void * data) {
            if (!final) return;
            auto * current = *static_cast<avf_stt_stream_t **>(data);
            avf_stt_stream_reset(current);
        };
        CHECK(avf_stt_stream_create(stt, &strm_cfg, &stream) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(stream, wav.samples, wav.n_samples) == AVF_OK);
        CHECK(avf_stt_stream_flush(stream, &res_adapt) == AVF_OK);
        CHECK(cached_final == res_adapt.text);
        CHECK(std::strstr(avf_last_error(), "Cannot reset an STT stream") != nullptr);
        avf_stt_result_free(&res_adapt);
        avf_stt_stream_free(stream);

        strm_cfg.max_window_ms = static_cast<int32_t>(wav.n_samples / 16) + 500;
        strm_cfg.step_ms = strm_cfg.max_window_ms + 1000;
        int final_events = 0;
        strm_cfg.on_transcript = [](const char *, const char *, bool final, void * data) {
            if (final) ++*static_cast<int *>(data);
        };
        strm_cfg.user_data = &final_events;
        std::vector<float> long_audio(wav.samples, wav.samples + wav.n_samples);
        long_audio.resize(long_audio.size() + 16000, 0.0f);
        long_audio.insert(long_audio.end(), wav.samples, wav.samples + wav.n_samples);
        CHECK(avf_stt_stream_create(stt, &strm_cfg, &stream) == AVF_OK);
        CHECK(avf_stt_stream_push_pcm(stream, long_audio.data(), long_audio.size()) == AVF_OK);
        CHECK(final_events == 0);
        CHECK(avf_stt_stream_flush(stream, &res_adapt) == AVF_OK);
        const std::string long_text = res_adapt.text;
        const auto first_greeting = long_text.find("Merhaba");
        CHECK(first_greeting != std::string::npos);
        CHECK(long_text.find("Merhaba", first_greeting + 1) != std::string::npos);
        CHECK(final_events == 1);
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

        struct SessionState {
            avf_session_t * session = nullptr;
            int partials = 0;
            int finals = 0;
            avf_status_t callback_stop = AVF_OK;
            avf_status_t callback_push = AVF_OK;
            size_t captured_samples = 0;
            std::vector<float> pcm;
        } state;
        auto session_cfg = avf_session_config_default();
        session_cfg.stt = scfg;
        session_cfg.enable_audio_io = false;
        session_cfg.enable_audio_proc = false;
        session_cfg.enable_vad = false;
        session_cfg.denoiser.model_path = "unused-denoiser-model.safetensors";
        session_cfg.user_data = &state;
        session_cfg.on_partial_transcript = [](const char *, const char *, bool, void * data) {
            ++static_cast<SessionState *>(data)->partials;
        };
        session_cfg.on_speech_state = [](bool active, void * data) {
            if (!active) return;
            auto & state = *static_cast<SessionState *>(data);
            const float sample = 0.0f;
            state.callback_push = avf_session_push_capture_pcm(state.session, &sample, 1);
        };
        session_cfg.on_utterance = [](const avf_stt_result_t *, const float * pcm, size_t count, void * data) {
            auto & state = *static_cast<SessionState *>(data);
            ++state.finals;
            state.captured_samples = count;
            state.pcm.assign(pcm, pcm + count);
            state.callback_stop = avf_session_stop(state.session);
        };
        CHECK(avf_session_create(&session_cfg, &state.session) == AVF_OK);
        for (int run = 1; run <= 2; ++run) {
            CHECK(avf_session_start(state.session) == AVF_OK);
            CHECK(avf_session_push_capture_pcm(state.session, wav.samples, wav.n_samples) == AVF_OK);
            CHECK(avf_session_stop(state.session) == AVF_OK);
            CHECK(state.finals == run && state.partials == 0);
            CHECK(state.callback_stop != AVF_OK);
            CHECK(state.callback_push != AVF_OK);
            CHECK(state.captured_samples == wav.n_samples);
        }
        (void)avf_session_destroy(&state.session);

#ifdef AVF_SESSION_TEST_DENOISER
        if (std::filesystem::exists(AVF_SESSION_TEST_DENOISER)) {
            auto den_cfg = avf_denoiser_config_default();
            den_cfg.model_path = AVF_SESSION_TEST_DENOISER;
            avf_denoiser_t * denoiser = nullptr;
            CHECK(avf_denoiser_create(&den_cfg, &denoiser) == AVF_OK);
            avf_audio_buffer_t offline{};
            CHECK(avf_denoiser_denoise_offline(denoiser, wav.samples, wav.n_samples, &offline) == AVF_OK);
            CHECK(offline.n_samples == wav.n_samples);
            avf_denoiser_free(denoiser);
            session_cfg.denoiser = den_cfg;
            session_cfg.enable_denoiser = true;
            for (const auto mode : {AVF_DENOISE_VAD_ONLY, AVF_DENOISE_STT_ONLY, AVF_DENOISE_FULL}) {
                state = {};
                session_cfg.denoise_mode = mode;
                CHECK(avf_session_create(&session_cfg, &state.session) == AVF_OK);
                CHECK(avf_session_start(state.session) == AVF_OK);
                constexpr size_t blocks[] = {1, 127, 128, 159, 160, 161, 255, 256, 257, 511, 512, 1024};
                for (size_t offset = 0, block = 0; offset < wav.n_samples; ++block) {
                    const size_t count = std::min(wav.n_samples - offset, blocks[block % std::size(blocks)]);
                    CHECK(avf_session_push_capture_pcm(state.session, wav.samples + offset, count) == AVF_OK);
                    offset += count;
                }
                CHECK(avf_session_stop(state.session) == AVF_OK);
                CHECK(state.finals == 1 && state.captured_samples == wav.n_samples);
                const float * expected = mode == AVF_DENOISE_VAD_ONLY ? wav.samples : offline.samples;
                for (size_t i = 0; i < wav.n_samples; ++i) CHECK(std::abs(state.pcm[i] - expected[i]) <= 1e-6f);
                (void)avf_session_destroy(&state.session);
            }
            avf_audio_buffer_free(&offline);
        }
#endif

        avf_audio_buffer_free(&wav);
        avf_balbal_free(handle);
    }
#endif

    std::printf("Balbal STT C99 tests PASSED.\n");
    return 0;
}
