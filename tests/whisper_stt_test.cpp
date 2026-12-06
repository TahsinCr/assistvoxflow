#include "assistvoxflow/assistvoxflow.h"
#include "whisper.h"

#include <atomic>
#include <cctype>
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

namespace {

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

} // namespace

int main() {
    // 1. Core whisper.h pure-GGML helpers & language table (upstream reference)
    CHECK(whisper_version() != nullptr && std::strlen(whisper_version()) > 0);
    CHECK(!whisper_encoder_on_coreml(nullptr));
    CHECK(whisper_lang_max_id() >= 99);
    const int tr_id = whisper_lang_id("tr");
    const int en_id = whisper_lang_id("en");
    CHECK(tr_id >= 0);
    CHECK(en_id >= 0);
    CHECK(std::strcmp(whisper_lang_str(tr_id), "tr") == 0);
    CHECK(std::strcmp(whisper_lang_str(en_id), "en") == 0);
    CHECK(whisper_lang_id("invalid_lang_xx") == -1);

    // 2. STT config defaults and validation
    avf_stt_config_t cfg = avf_stt_config_default();
    CHECK(cfg.struct_size == sizeof(avf_stt_config_t));
    CHECK(cfg.backend == AVF_BACKEND_AUTO);
    CHECK(cfg.whisper.suppress_blank == true);

    avf_stt_t * stt = nullptr;
    CHECK(avf_stt_create(nullptr, &stt) == AVF_ERR_INVALID_ARG);
    CHECK(avf_stt_create(&cfg, nullptr) == AVF_ERR_INVALID_ARG);
    CHECK(avf_stt_create(&cfg, &stt) == AVF_ERR_INVALID_ARG);

    cfg.model_path = "/tmp/nonexistent_whisper_model.bin";
    CHECK(avf_stt_create(&cfg, &stt) == AVF_ERR_NOT_FOUND);
    CHECK(stt == nullptr);

    // 3. Silero VAD direct + C99 API test using tests/fixtures/
#ifdef AVF_SILERO_TEST_MODEL
    if (std::filesystem::exists(AVF_SILERO_TEST_MODEL)) {
        avf_vad_config_t vcfg = avf_vad_config_default();
        vcfg.model_path = AVF_SILERO_TEST_MODEL;
        vcfg.threshold = 0.35f;
        vcfg.threads = 2;
        avf_vad_t * vad = nullptr;
        CHECK(avf_vad_create(&vcfg, &vad) == AVF_OK);
        CHECK(vad != nullptr);

        std::vector<float> silence(1600, 0.0f);
        bool is_speech = true;
        const float invalid_pcm = std::numeric_limits<float>::quiet_NaN();
        CHECK(avf_vad_detect(vad, &invalid_pcm, 1, &is_speech) == AVF_ERR_INVALID_ARG);
        CHECK(!is_speech);
        CHECK(avf_vad_detect(vad, silence.data(), silence.size(), &is_speech) == AVF_OK);
        CHECK(!is_speech);
        CHECK(avf_vad_last_prob(vad) < 0.35f);
        avf_vad_reset(vad);

#ifdef AVF_WHISPER_TEST_WAV
        if (std::filesystem::exists(AVF_WHISPER_TEST_WAV)) {
            avf_audio_buffer_t wav{};
            CHECK(avf_audio_load_file(AVF_WHISPER_TEST_WAV, 16000, 1, &wav) == AVF_OK);
            CHECK(wav.n_samples > 16000);
            bool any_speech = false;
            for (size_t off = 0; off + 512 <= wav.n_samples; off += 512) {
                bool sp = false;
                CHECK(avf_vad_detect(vad, wav.samples + off, 512, &sp) == AVF_OK);
                if (sp) any_speech = true;
            }
            CHECK(any_speech);

            // Also exercise whisper_vad_segments_from_probs C++ API
            auto vctx_params = whisper_vad_default_context_params();
            vctx_params.n_threads = 2;
            vctx_params.use_gpu = false;
            whisper_vad_context * vctx = whisper_vad_init_from_file_with_params(AVF_SILERO_TEST_MODEL, vctx_params);
            CHECK(vctx != nullptr);
            auto vparams = whisper_vad_default_params();
            vparams.threshold = 0.35f;
            whisper_vad_segments * segs = nullptr;
            if (whisper_vad_detect_speech(vctx, wav.samples, static_cast<int>(wav.n_samples))) {
                segs = whisper_vad_segments_from_probs(vctx, vparams);
                CHECK(segs != nullptr);
                const int n_seg = whisper_vad_segments_n_segments(segs);
                CHECK(n_seg >= 1);
                CHECK(whisper_vad_segments_get_segment_t1(segs, 0) > whisper_vad_segments_get_segment_t0(segs, 0));
            }
            if (segs) whisper_vad_free_segments(segs);
            whisper_vad_free(vctx);
            avf_audio_buffer_free(&wav);
        }
#endif
        avf_vad_free(vad);
    }
#endif

    // 4. Full Whisper STT batch + runtime options + streaming test on local GGML model
#if defined(AVF_WHISPER_TEST_MODEL) && defined(AVF_WHISPER_TEST_WAV)
    if (std::filesystem::exists(AVF_WHISPER_TEST_MODEL) && std::filesystem::exists(AVF_WHISPER_TEST_WAV)) {
        cfg = avf_stt_config_default();
        cfg.model_path = AVF_WHISPER_TEST_MODEL;
        cfg.language = "auto";
        cfg.backend = AVF_BACKEND_CPU;
        cfg.threads = 4;
        cfg.whisper.flash_attn = false;
        cfg.whisper.no_timestamps = false;
        CHECK(avf_stt_create(&cfg, &stt) == AVF_OK);
        CHECK(stt != nullptr);
        CHECK(std::strcmp(avf_stt_engine_name(stt), "whisper") == 0);
        const char * be = avf_stt_active_backend(stt);
        CHECK(be != nullptr && std::strlen(be) > 0);

        avf_audio_buffer_t wav{};
        CHECK(avf_audio_load_file(AVF_WHISPER_TEST_WAV, 16000, 1, &wav) == AVF_OK);
        CHECK(wav.n_samples > 16000);

        // Batch transcribe
        avf_stt_result_t res{};
        CHECK(avf_stt_transcribe_pcm(stt, wav.samples, wav.n_samples, &res) == AVF_OK);
        CHECK(res.text != nullptr && std::strlen(res.text) > 0);
        CHECK(res.n_segments >= 1);
        CHECK(res.segments[0].t1_ms >= res.segments[0].t0_ms);
        std::printf("WhisperSTT [%s]: %s (segs=%zu)\n", be, res.text, res.n_segments);
        const std::string lower = to_lower_ascii(res.text);
        CHECK(lower.find("merhaba") != std::string::npos || lower.find("hava") != std::string::npos);
        avf_stt_result_free(&res);

#ifdef AVF_SILERO_TEST_MODEL
        if (std::filesystem::exists(AVF_SILERO_TEST_MODEL)) {
            auto vcfg = avf_vad_config_default();
            vcfg.model_path = AVF_SILERO_TEST_MODEL;
            avf_vad_t * vad = nullptr;
            CHECK(avf_vad_create(&vcfg, &vad) == AVF_OK);

            std::vector<float> silence(512, 0.0f);
            const char * clip_path = "avf_test_independent_vad.wav";
            avf_audio_buffer_t clip{};
            clip.samples = silence.data();
            clip.n_samples = silence.size();
            clip.sample_rate = 16000;
            clip.channels = 1;
            CHECK(avf_audio_save_wav(clip_path, &clip) == AVF_OK);

            CHECK(avf_stt_transcribe_file(stt, clip_path, nullptr, vad, &res) == AVF_OK);
            CHECK(res.text && res.text[0] == '\0');
            const float independent_prob = avf_vad_last_prob(vad);
            avf_stt_result_free(&res);

            bool ignored = false;
            CHECK(avf_vad_detect(vad, wav.samples, wav.n_samples, &ignored) == AVF_OK);
            CHECK(avf_stt_transcribe_file(stt, clip_path, nullptr, vad, &res) == AVF_OK);
            CHECK(res.text && res.text[0] == '\0');
            CHECK(avf_vad_last_prob(vad) == independent_prob);
            avf_stt_result_free(&res);

            avf_vad_free(vad);
            std::remove(clip_path);
        }
#endif

        // Runtime option mutation without reload
        avf_stt_runtime_options_t ropts = avf_stt_runtime_options_default();
        ropts.no_timestamps = 1;
        ropts.temperature = 0.0f;
        CHECK(avf_stt_set_options(stt, &ropts) == AVF_OK);

        // Streaming STT (LocalAgreement)
        struct StreamState {
            int final_calls = 0;
            std::string final_text;
        } stream_state;

        avf_stt_stream_config_t scfg = avf_stt_stream_config_default();
        scfg.mode = AVF_STT_STREAM_LOCAL_AGREEMENT;
        scfg.step_ms = 1200;
        scfg.max_window_ms = 15000;
        scfg.on_transcript = [](const char * stable, const char * partial, bool is_final, void * ud) {
            auto * st = static_cast<StreamState *>(ud);
            if (is_final) {
                st->final_calls += 1;
                st->final_text = std::string(stable ? stable : "") + (partial ? partial : "");
            }
        };
        scfg.user_data = &stream_state;

        avf_stt_stream_t * stream = nullptr;
        CHECK(avf_stt_stream_create(stt, &scfg, &stream) == AVF_OK);
        CHECK(stream != nullptr);
        CHECK(avf_stt_stream_active_mode(stream) == AVF_STT_STREAM_LOCAL_AGREEMENT);

        for (size_t off = 0; off < wav.n_samples; off += 1600) {
            const size_t n = std::min<size_t>(1600, wav.n_samples - off);
            CHECK(avf_stt_stream_push_pcm(stream, wav.samples + off, n) == AVF_OK);
        }
        avf_stt_result_t sres{};
        CHECK(avf_stt_stream_flush(stream, &sres) == AVF_OK);
        CHECK(sres.text != nullptr && std::strlen(sres.text) > 0);
        CHECK(std::strcmp(sres.language, "tr") == 0);
        CHECK(stream_state.final_calls >= 1);
        CHECK(!stream_state.final_text.empty());
        avf_stt_stream_reset(stream);
        avf_stt_result_free(&sres);
        avf_stt_stream_free(stream);
        avf_audio_buffer_free(&wav);
        avf_stt_free(stt);
    }
#endif

    std::printf("Whisper STT + Silero VAD + Streaming tests PASSED.\n");
    return 0;
}
