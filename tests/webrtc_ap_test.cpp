#include "assistvoxflow/assistvoxflow.h"

#include <chrono>
#include <cmath>
#include <limits>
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

static double rms_energy(const float * x, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    return std::sqrt(sum / static_cast<double>(n));
}

// Deterministic broadband speech-like signal for AEC3 matched-filter convergence
static float next_speech_like(uint32_t & rng, size_t sample_idx) {
    rng = rng * 1664525u + 1013904223u;
    const float noise = (static_cast<float>(rng >> 8) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
    const float env = 0.5f + 0.5f * std::sin(2.0f * 3.14159265f * 4.0f * static_cast<float>(sample_idx) / 16000.0f);
    return 0.35f * env * (0.6f * noise + 0.4f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(sample_idx) / 16000.0f));
}

int main() {
    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    AVF_CHECK(avf_get_capabilities(&caps) == AVF_OK);
    AVF_CHECK(caps.aec3_enabled);
    AVF_CHECK(caps.agc2_enabled);

    constexpr size_t kFrame = 160; // 10 ms @ 16 kHz

    // Stereo needs planar scratch, mono must work directly on caller buffers.
    for (int channels : {1, 2}) {
        auto cfg = avf_audio_proc_config_default();
        cfg.sample_rate = 16000;
        cfg.channels = channels;
        cfg.enable_aec3 = cfg.enable_agc2 = cfg.enable_high_pass_filter = false;
        avf_audio_proc_t * proc = nullptr;
        AVF_CHECK(avf_audio_proc_create(&cfg, &proc) == AVF_OK);
        std::vector<float> frame(kFrame * channels);
        for (size_t i = 0; i < frame.size(); ++i) frame[i] = i % 2 ? 0.25f : -0.5f;
        std::vector<float> out(frame.size());
        AVF_CHECK(avf_audio_proc_analyze_render(proc, frame.data(), kFrame) == AVF_OK);
        AVF_CHECK(avf_audio_proc_process_capture(proc, frame.data(), kFrame, out.data()) == AVF_OK);
        AVF_CHECK(out == frame);
        avf_audio_proc_free(proc);
    }

    // 1. AEC3 Echo Cancellation test (broadband far-end + 10ms delayed echo)
    {
        avf_audio_proc_config_t cfg = avf_audio_proc_config_default();
        cfg.sample_rate = 16000;
        cfg.channels = 1;
        cfg.enable_aec3 = true;
        cfg.enable_agc2 = false;
        cfg.enable_high_pass_filter = true;

        avf_audio_proc_t * proc = nullptr;
        AVF_CHECK(avf_audio_proc_create(&cfg, &proc) == AVF_OK);

        std::vector<float> render(kFrame);
        std::vector<float> prev_render(kFrame, 0.0f);
        std::vector<float> capture(kFrame);
        std::vector<float> out(kFrame);
        capture[0] = std::numeric_limits<float>::quiet_NaN();
        AVF_CHECK(avf_audio_proc_analyze_render(proc, capture.data(), kFrame) == AVF_ERR_INVALID_ARG);
        AVF_CHECK(avf_audio_proc_process_capture(proc, capture.data(), kFrame, out.data()) == AVF_ERR_INVALID_ARG);

        uint32_t rng = 0x12345678u;
        double in_echo_rms = 0.0;
        double out_echo_rms = 0.0;
        constexpr int kFrames = 200; // 2.0 sec

        for (int f = 0; f < kFrames; ++f) {
            for (size_t i = 0; i < kFrame; ++i) {
                render[i] = next_speech_like(rng, static_cast<size_t>(f) * kFrame + i);
                capture[i] = 0.6f * prev_render[i];
            }
            prev_render = render;

            AVF_CHECK(avf_audio_proc_analyze_render(proc, render.data(), kFrame) == AVF_OK);
            AVF_CHECK(avf_audio_proc_process_capture(proc, capture.data(), kFrame, out.data()) == AVF_OK);

            if (f >= kFrames - 40) {
                in_echo_rms += rms_energy(capture.data(), kFrame);
                out_echo_rms += rms_energy(out.data(), kFrame);
            }
        }
        in_echo_rms /= 40.0;
        out_echo_rms /= 40.0;
        std::printf("AEC3 echo suppression: input_echo_rms=%.4f -> residual_rms=%.4f\n",
                    in_echo_rms, out_echo_rms);
        AVF_CHECK(out_echo_rms < in_echo_rms * 0.25);
        avf_audio_proc_free(proc);
    }

    // 2. AGC2 Adaptive Gain Control test (quiet near-end speech boosted cleanly)
    {
        avf_audio_proc_config_t cfg = avf_audio_proc_config_default();
        cfg.sample_rate = 16000;
        cfg.channels = 1;
        cfg.enable_aec3 = false;
        cfg.enable_agc2 = true;
        cfg.enable_high_pass_filter = true;

        avf_audio_proc_t * proc = nullptr;
        AVF_CHECK(avf_audio_proc_create(&cfg, &proc) == AVF_OK);

        std::vector<float> in(kFrame);
        std::vector<float> out(kFrame);
        uint32_t rng = 0xCAFEBABEu;
        double in_rms = 0.0;
        double out_rms = 0.0;

        for (int f = 0; f < 100; ++f) {
            for (size_t i = 0; i < kFrame; ++i) {
                in[i] = 0.05f * next_speech_like(rng, static_cast<size_t>(f) * kFrame + i);
            }
            AVF_CHECK(avf_audio_proc_process_capture(proc, in.data(), kFrame, out.data()) == AVF_OK);
            if (f >= 60) {
                in_rms += rms_energy(in.data(), kFrame);
                out_rms += rms_energy(out.data(), kFrame);
            }
        }
        in_rms /= 40.0;
        out_rms /= 40.0;
        std::printf("AGC2 adaptive gain: in_rms=%.5f -> out_rms=%.5f\n", in_rms, out_rms);
        AVF_CHECK(out_rms > in_rms * 1.5);
        avf_audio_proc_free(proc);
    }

    // 3. Combined AEC3 + AGC2 + HPF 10ms frame latency check
    {
        avf_audio_proc_config_t cfg = avf_audio_proc_config_default();
        avf_audio_proc_t * proc = nullptr;
        AVF_CHECK(avf_audio_proc_create(&cfg, &proc) == AVF_OK);

        std::vector<float> render(kFrame, 0.01f);
        std::vector<float> capture(kFrame, 0.01f);
        std::vector<float> out(kFrame, 0.0f);

        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 200; ++f) {
            AVF_CHECK(avf_audio_proc_analyze_render(proc, render.data(), kFrame) == AVF_OK);
            AVF_CHECK(avf_audio_proc_process_capture(proc, capture.data(), kFrame, out.data()) == AVF_OK);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 200.0;
        std::printf("Combined AEC3+AGC2+HPF 10ms frame avg=%.3f ms\n", avg_ms);
        AVF_CHECK(avg_ms < 2.0);
        avf_audio_proc_reset(proc);
        avf_audio_proc_free(proc);
    }

    std::printf("Phase 5 WebRTC AEC3 + AGC2 tests PASSED.\n");
    return 0;
}
