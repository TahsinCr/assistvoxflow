#include "assistvoxflow/assistvoxflow.hpp"
#include "../src/pipeline/stt_work_queue.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define AVF_CHECK(cond)                                                               \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

int main() {
    // Simulate a busy worker: B arrives while A is awaiting its final decode.
    using Queue = assistvoxflow::pipeline::SttWorkQueue;
    Queue queue(12);
    const float a[] = {1, 2};
    const float b[] = {3, 4};
    AVF_CHECK(queue.push_partial(a, 1, {2, 7}));
    AVF_CHECK(queue.push_partial(a + 1, 1, {2, 7}));
    AVF_CHECK(queue.push_final({1, 2}, {}));
    AVF_CHECK(queue.push_partial(b, 2, {}));
    AVF_CHECK(queue.push_final({3, 4}, {}));
    const auto first = queue.pop();
    AVF_CHECK(first.pcm == std::vector<float>({1, 2}));
    AVF_CHECK(first.context.utterance == 2 && first.context.playback == 7);
    AVF_CHECK(queue.pop().kind == Queue::Kind::Final);
    AVF_CHECK(queue.pop().pcm == std::vector<float>({3, 4}));
    AVF_CHECK(queue.pop().kind == Queue::Kind::Final && queue.empty());

    Queue limited(5);
    AVF_CHECK(limited.push_final({1, 2, 3}, {}));
    AVF_CHECK(limited.push_partial(b, 2, {}));
    AVF_CHECK(!limited.push_partial(b, 2, {}));
    AVF_CHECK(limited.push_final({3, 4}, {}));
    AVF_CHECK(!limited.pop().replay);
    AVF_CHECK(limited.pop().replay);
    AVF_CHECK(!limited.push_final(std::vector<float>(6), {}));
    AVF_CHECK(limited.push_partial(a, 2, {}));
    AVF_CHECK(limited.pop().kind == Queue::Kind::Reset);
    AVF_CHECK(limited.pop().kind == Queue::Kind::Partial && limited.empty());

    Queue limited_items(30, 2);
    AVF_CHECK(limited_items.push_final({1}, {}));
    AVF_CHECK(limited_items.push_partial(a, 2, {}));
    AVF_CHECK(limited_items.push_final({2}, {}));
    AVF_CHECK(!limited_items.push_final({3}, {}));
    AVF_CHECK(!limited_items.push_final({4}, {}));
    AVF_CHECK(limited_items.pop().kind == Queue::Kind::Final);
    AVF_CHECK(limited_items.pop().replay);
    AVF_CHECK(limited_items.pop().kind == Queue::Kind::Reset && limited_items.empty());

    // 1. C++17 RAII wrapper capabilities & device discovery
    const auto caps = avf::capabilities();
    const auto devs = avf::list_devices();
    AVF_CHECK(!devs.empty());

    {
        auto config = avf_session_config_default();
        config.enable_audio_io = false;
        avf_session_t * invalid = nullptr;
        config.max_utterance_ms = 45000;
        AVF_CHECK(avf_session_create(&config, &invalid) == AVF_ERR_INVALID_ARG);
        config.max_utterance_ms = 30000;
        avf::Session headless(config);
        for (int attempt = 0; attempt < 2; ++attempt) {
            headless.start();
            AVF_CHECK(headless.is_running());
            headless.stop();
            AVF_CHECK(!headless.is_running());
        }
    }
    {
        auto config = avf_session_config_default();
        config.enable_audio_io = false;
        config.enable_audio_proc = false;
        avf_session_t * session = nullptr;
        config.user_data = &session;
        config.on_speech_state = [](bool speaking, void * data) {
            if (!speaking) throw std::runtime_error("test capture drain failure");
            auto ** handle = static_cast<avf_session_t **>(data);
            auto * before = *handle;
            AVF_CHECK(avf_session_destroy(handle) == AVF_ERR_RUNTIME);
            AVF_CHECK(*handle == before);
        };
        AVF_CHECK(avf_session_create(&config, &session) == AVF_OK);
        AVF_CHECK(avf_session_start(session) == AVF_OK);
        const float nonfinite = std::numeric_limits<float>::infinity();
        AVF_CHECK(avf_session_push_capture_pcm(session, &nonfinite, 1) == AVF_ERR_INVALID_ARG);
        const float too_large = std::numeric_limits<float>::max();
        AVF_CHECK(avf_session_push_capture_pcm(session, &too_large, 1) == AVF_ERR_INVALID_ARG);
        const std::vector<float> pcm(16000, 0.25f);
        AVF_CHECK(avf_session_push_capture_pcm(session, pcm.data(), pcm.size()) == AVF_OK);
        AVF_CHECK(avf_session_destroy(&session) == AVF_ERR_RUNTIME);
        AVF_CHECK(session == nullptr);
        AVF_CHECK(std::string(avf_last_error()) == "test capture drain failure");
        AVF_CHECK(avf_session_destroy(&session) == AVF_OK);
        AVF_CHECK(avf_session_destroy(nullptr) == AVF_ERR_INVALID_ARG);
    }

    if (caps.vad_enabled) {
        // 2. Layer 2 Session (Headless PCM injection + AEC3 + AGC2 + Silero VAD)
        avf_session_config_t scfg = avf_session_config_default();
        scfg.audio_proc.enable_aec3 = caps.aec3_enabled;
        scfg.audio_proc.enable_agc2 = caps.agc2_enabled;
        scfg.vad.model_path = AVF_SILERO_TEST_MODEL;
        scfg.vad.threshold = 0.25f;
        scfg.enable_audio_io = false; // deterministic headless test
        scfg.end_silence_ms = 250;

        int speech_starts = 0;
        int speech_ends = 0;
        struct State { int * starts; int * ends; } state{ &speech_starts, &speech_ends };
        scfg.user_data = &state;
        scfg.on_speech_state = [](bool speaking, void * ud) {
            auto * st = static_cast<State *>(ud);
            if (speaking) (*st->starts)++;
            else (*st->ends)++;
        };

        avf::Session session(scfg);
        session.start();
        AVF_CHECK(session.is_running());

        // Feed 32ms brief blip + 400ms silence -> must NOT falsely start utterance (min_speech_ms=250)
        std::vector<float> speech_chunk(160);
        auto fill_speech = [&](int frame_idx) {
            for (size_t i = 0; i < 160; ++i) {
                const float t = static_cast<float>(static_cast<size_t>(frame_idx) * 160 + i) / 16000.0f;
                const float env = 0.4f + 0.4f * std::sin(2.0f * 3.14159265f * 4.0f * t);
                speech_chunk[i] = env * (0.45f * std::sin(2.0f * 3.14159265f * 150.0f * t) +
                                         0.30f * std::sin(2.0f * 3.14159265f * 300.0f * t) +
                                         0.20f * std::sin(2.0f * 3.14159265f * 600.0f * t) +
                                         0.10f * std::sin(2.0f * 3.14159265f * 1200.0f * t));
            }
        };
        std::vector<float> silence_chunk(160, 0.0f);
        for (int f = 0; f < 4; ++f) {
            fill_speech(f);
            session.push_capture_pcm(speech_chunk.data(), speech_chunk.size());
        }
        for (int f = 0; f < 40; ++f) {
            session.push_capture_pcm(silence_chunk.data(), silence_chunk.size());
        }
        AVF_CHECK(speech_starts == 0);

        // Feed 800 ms speech-like 4 Hz syllable-modulated harmonics + 500 ms silence @ 16 kHz in 10 ms chunks
        for (int f = 0; f < 80; ++f) {
            fill_speech(f);
            session.push_capture_pcm(speech_chunk.data(), speech_chunk.size());
        }
        for (int f = 0; f < 50; ++f) {
            session.push_capture_pcm(silence_chunk.data(), silence_chunk.size());
        }

        session.stop();
        AVF_CHECK(!session.is_running());
        std::printf("Session VAD events: starts=%d ends=%d\n", speech_starts, speech_ends);
        AVF_CHECK(speech_starts >= 1 && speech_ends >= 1);

        // AVF3-17: VAD threshold NaN / out-of-range validation
        {
            avf_vad_config_t bad_vcfg = avf_vad_config_default();
            bad_vcfg.model_path = AVF_SILERO_TEST_MODEL;
            bad_vcfg.threshold = std::numeric_limits<float>::quiet_NaN();
            avf_vad_t * bad_vad = nullptr;
            AVF_CHECK(avf_vad_create(&bad_vcfg, &bad_vad) == AVF_ERR_INVALID_ARG);
            AVF_CHECK(bad_vad == nullptr);

            bad_vcfg.threshold = 1.25f;
            AVF_CHECK(avf_vad_create(&bad_vcfg, &bad_vad) == AVF_ERR_INVALID_ARG);

            bad_vcfg.threshold = 0.5f;
            avf_vad_t * ok_vad = nullptr;
            AVF_CHECK(avf_vad_create(&bad_vcfg, &ok_vad) == AVF_OK);
            avf_vad_set_threshold(ok_vad, std::numeric_limits<float>::quiet_NaN());
            avf_vad_set_threshold(ok_vad, -0.1f);
            avf_vad_set_threshold(ok_vad, std::numeric_limits<float>::infinity());
            avf_vad_set_threshold(ok_vad, 0.4f);
            bool is_speech_sil = true;
            std::vector<float> vad_sil(512, 0.0f);
            AVF_CHECK(avf_vad_detect(ok_vad, vad_sil.data(), vad_sil.size(), &is_speech_sil) == AVF_OK);
            AVF_CHECK(!is_speech_sil);
            avf_vad_free(ok_vad);
        }

        // AVF3-18: max_utterance_ms closes utterance cleanly via physical clock even during pause shorter than end_silence_ms
        {
            avf_session_config_t mcfg = avf_session_config_default();
            mcfg.audio_proc.enable_aec3 = caps.aec3_enabled;
            mcfg.audio_proc.enable_agc2 = caps.agc2_enabled;
            mcfg.vad.model_path = AVF_SILERO_TEST_MODEL;
            mcfg.vad.threshold = 0.25f;
            mcfg.vad.min_speech_ms = 100;
            mcfg.enable_audio_io = false;
            mcfg.pre_roll_ms = 100;
            mcfg.end_silence_ms = 5000;
            mcfg.max_utterance_ms = 800;

            int max_starts = 0;
            int max_ends = 0;
            struct MaxState { int * starts; int * ends; } max_state{ &max_starts, &max_ends };
            mcfg.user_data = &max_state;
            mcfg.on_speech_state = [](bool speaking, void * ud) {
                auto * st = static_cast<MaxState *>(ud);
                if (speaking) (*st->starts)++;
                else (*st->ends)++;
            };

            avf::Session max_sess(mcfg);
            max_sess.start();
            for (int f = 0; f < 60; ++f) {
                fill_speech(f);
                max_sess.push_capture_pcm(speech_chunk.data(), speech_chunk.size());
            }
            // Push silence shorter than end_silence_ms (5000ms) so total pushed span exceeds max_utterance_ms (800ms).
            for (int f = 0; f < 50; ++f) {
                max_sess.push_capture_pcm(silence_chunk.data(), silence_chunk.size());
            }
            AVF_CHECK(max_starts == 1 && max_ends == 1);
            max_sess.stop();
        }
    }

    // 3. Also test avf_denoiser_process_pcm symbol linkage & validation
    size_t written = 0;
    AVF_CHECK(avf_denoiser_process_pcm(nullptr, nullptr, 0, nullptr, 0, &written) ==
        (caps.gtcrn_enabled ? AVF_ERR_INVALID_ARG : AVF_ERR_DISABLED_FEATURE));

    std::printf("Phase 6 Session + C++17 RAII wrapper tests PASSED.\n");
    return 0;
}
