#include "assistvoxflow/assistvoxflow.hpp"
#include "../src/pipeline/stt_work_queue.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    AVF_CHECK(queue.push_partial(a, 1));
    AVF_CHECK(queue.push_partial(a + 1, 1));
    AVF_CHECK(queue.push_final({1, 2}));
    AVF_CHECK(queue.push_partial(b, 2));
    AVF_CHECK(queue.push_final({3, 4}));
    AVF_CHECK(queue.pop().pcm == std::vector<float>({1, 2}));
    AVF_CHECK(queue.pop().kind == Queue::Kind::Final);
    AVF_CHECK(queue.pop().pcm == std::vector<float>({3, 4}));
    AVF_CHECK(queue.pop().kind == Queue::Kind::Final && queue.empty());

    Queue limited(5);
    AVF_CHECK(limited.push_final({1, 2, 3}));
    AVF_CHECK(limited.push_partial(b, 2));
    AVF_CHECK(!limited.push_partial(b, 2));
    AVF_CHECK(limited.push_final({3, 4}));
    AVF_CHECK(!limited.pop().replay);
    AVF_CHECK(limited.pop().replay);
    AVF_CHECK(!limited.push_final(std::vector<float>(6)));
    AVF_CHECK(limited.push_partial(a, 2));
    AVF_CHECK(limited.pop().kind == Queue::Kind::Reset);
    AVF_CHECK(limited.pop().kind == Queue::Kind::Partial && limited.empty());

    // 1. C++17 RAII wrapper capabilities & device discovery
    const auto caps = avf::capabilities();
    AVF_CHECK(caps.stt_enabled && caps.tts_enabled && caps.vad_enabled);
    const auto devs = avf::list_devices();
    AVF_CHECK(!devs.empty());

    // 2. Layer 2 Session (Headless PCM injection + AEC3 + AGC2 + Silero VAD)
    avf_session_config_t scfg = avf_session_config_default();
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

    // 3. Also test avf_denoiser_process_pcm symbol linkage & validation
    size_t written = 0;
    AVF_CHECK(avf_denoiser_process_pcm(nullptr, nullptr, 0, nullptr, 0, &written) == AVF_ERR_INVALID_ARG);

    std::printf("Phase 6 Session + C++17 RAII wrapper tests PASSED.\n");
    return 0;
}
