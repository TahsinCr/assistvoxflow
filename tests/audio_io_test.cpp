#include "assistvoxflow/assistvoxflow.h"
#include "audio/polyphase_sinc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <thread>
#include <vector>

#define AVF_CHECK(cond)                                                               \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

int main() {
    // 1. Capabilities check
    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    AVF_CHECK(avf_get_capabilities(&caps) == AVF_OK);
    AVF_CHECK(caps.audio_io_enabled);

    // 2. Device enumeration (works even with 0 physical devices via null backend)
    size_t cap_count = 0;
    size_t pb_count = 0;
    AVF_CHECK(avf_audio_list_devices(true, nullptr, 0, &cap_count) == AVF_OK);
    AVF_CHECK(avf_audio_list_devices(false, nullptr, 0, &pb_count) == AVF_OK);
    std::printf("Audio devices: capture=%zu playback=%zu\n", cap_count, pb_count);

    std::vector<avf_audio_device_info_t> cap_devs(cap_count > 0 ? cap_count : 1);
    if (cap_count > 0) {
        size_t got = 0;
        AVF_CHECK(avf_audio_list_devices(true, cap_devs.data(), cap_devs.size(), &got) == AVF_OK);
        AVF_CHECK(got == cap_count);
        std::printf("  Default/First Capture: [%d] %s (default=%d)\n",
                    cap_devs[0].index, cap_devs[0].name, cap_devs[0].is_default ? 1 : 0);
    }

    // 3. Standalone Resampler (48 kHz -> 16 kHz) accuracy & speed check
    avf_resampler_config_t rcfg = avf_resampler_config_default();
    rcfg.in_sample_rate = 48000;
    rcfg.out_sample_rate = 16000;
    rcfg.in_channels = 1;
    rcfg.out_channels = 1;
    rcfg.quality = AVF_RESAMPLE_SINC;

    avf_resampler_t * resampler = nullptr;
    AVF_CHECK(avf_resampler_create(&rcfg, &resampler) == AVF_OK);
    const float invalid_pcm = std::numeric_limits<float>::infinity();
    float invalid_output[32]{};
    size_t invalid_written = 42;
    AVF_CHECK(avf_resampler_process(resampler, &invalid_pcm, 1, invalid_output, 32,
                                    &invalid_written) == AVF_ERR_INVALID_ARG);
    AVF_CHECK(invalid_written == 0);
    AVF_CHECK(resampler != nullptr);

    constexpr size_t kInFrames = 48000; // 1.0 sec @ 48 kHz
    std::vector<float> in_48k(kInFrames);
    for (size_t i = 0; i < kInFrames; ++i) {
        in_48k[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    std::vector<float> out_16k(17000, 0.0f);
    size_t out_written = 0;

    auto t0 = std::chrono::steady_clock::now();
    AVF_CHECK(avf_resampler_process(resampler, in_48k.data(), kInFrames,
                                    out_16k.data(), out_16k.size(), &out_written) == AVF_OK);
    auto t1 = std::chrono::steady_clock::now();
    double resample_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    AVF_CHECK(out_written >= 15900 && out_written <= 16100);
    std::printf("Resampler 48k->16k (1.0s SINC): %zu frames in %.3f ms\n", out_written, resample_ms);

    // 3b. Anti-aliasing & passband check: 440 Hz passband + 14 kHz stopband -> 16 kHz (alias at 2 kHz must be suppressed >40 dB)
    avf_resampler_reset(resampler);
    std::vector<float> alias_in(kInFrames);
    for (size_t i = 0; i < kInFrames; ++i) {
        const float t = static_cast<float>(i) / 48000.0f;
        alias_in[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * t) +
                      0.5f * std::sin(2.0f * 3.14159265f * 14000.0f * t);
    }
    size_t alias_written = 0;
    AVF_CHECK(avf_resampler_process(resampler, alias_in.data(), kInFrames,
                                    out_16k.data(), out_16k.size(), &alias_written) == AVF_OK);
    auto tone_mag = [&](double freq_hz) {
        double re = 0.0, im = 0.0;
        const size_t start = 1000;
        const size_t end = alias_written > 1000 ? alias_written - 200 : alias_written;
        for (size_t i = start; i < end; ++i) {
            const double ang = 2.0 * 3.14159265358979323846 * freq_hz * static_cast<double>(i) / 16000.0;
            re += out_16k[i] * std::cos(ang);
            im += out_16k[i] * std::sin(ang);
        }
        const double n = static_cast<double>(end - start);
        return (2.0 / n) * std::hypot(re, im);
    };
    const double mag_440 = tone_mag(440.0);
    const double mag_alias_2k = tone_mag(2000.0);
    const double rej_db = 20.0 * std::log10(std::max(1e-9, mag_440) / std::max(1e-9, mag_alias_2k));
    std::printf("Sinc 48k->16k passband(440Hz)=%.3f alias(2kHz)=%.6f rejection=%.1f dB\n",
                mag_440, mag_alias_2k, rej_db);
    AVF_CHECK(mag_440 > 0.45 && rej_db > 40.0);
    avf_resampler_free(resampler);

    // Arbitrary block boundaries and flush must match a complete sinc stream.
    struct Rates { int in_rate, out_rate, channels; };
    for (const auto [in_rate, out_rate, channels] : {
             Rates{48000, 16000, 1}, {48000, 16000, 2}, {44100, 16000, 2}, {16000, 48000, 1},
             {24000, 44100, 1}, {48000, 48000, 2}, {8000, 192000, 1}}) {
        rcfg.in_sample_rate = in_rate;
        rcfg.out_sample_rate = out_rate;
        rcfg.in_channels = rcfg.out_channels = channels;
        AVF_CHECK(avf_resampler_create(&rcfg, &resampler) == AVF_OK);
        constexpr size_t frames = 4411;
        std::vector<float> stereo(frames * channels);
        for (size_t i = 0; i < stereo.size(); ++i) stereo[i] = std::sin(static_cast<float>(i) * 0.0123f);
        const size_t capacity = frames * rcfg.out_sample_rate / in_rate + 512;
        std::vector<float> whole(capacity * channels), blocked(capacity * channels);
        size_t head = 0, tail = 0;
        AVF_CHECK(avf_resampler_process(resampler, stereo.data(), frames, whole.data(), 1, &head) == AVF_ERR_INVALID_ARG);
        AVF_CHECK(avf_resampler_process(resampler, stereo.data(), frames, whole.data(), capacity, &head) == AVF_OK);
        AVF_CHECK(avf_resampler_flush(resampler, whole.data() + head * channels, capacity - head, &tail) == AVF_OK);
        AVF_CHECK(head + tail == (frames * rcfg.out_sample_rate + in_rate - 1) / in_rate);
        whole.resize((head + tail) * channels);

        size_t pos = 0, used = 0;
        uint32_t seed = 0xB4B4u;
        while (pos < frames) {
            seed = seed * 1664525u + 1013904223u;
            const size_t n = std::min(frames - pos, size_t{1} + (seed >> 16) % 197);
            size_t written = 0;
            AVF_CHECK(avf_resampler_process(resampler, stereo.data() + pos * channels, n,
                                           blocked.data() + used * channels, capacity - used, &written) == AVF_OK);
            pos += n;
            used += written;
        }
        AVF_CHECK(avf_resampler_flush(resampler, blocked.data() + used * channels, capacity - used, &tail) == AVF_OK);
        blocked.resize((used + tail) * channels);
        AVF_CHECK(whole == blocked);
        AVF_CHECK(avf_resampler_flush(resampler, blocked.data(), 0, &tail) == AVF_OK && tail == 0);
        avf_resampler_free(resampler);
    }

    // 4. WAV Save + Load + Resample round-trip
    {
        // The callback receives a one-second burst with ~200 ms of stereo scratch.
        using assistvoxflow::audio::PolyphaseSincResampler;
        PolyphaseSincResampler whole, split;
        AVF_CHECK(whole.init(44100, 16000, 2) && split.init(44100, 16000, 2));
        constexpr size_t frames = 44103;
        std::vector<float> stereo(frames * 2);
        for (size_t i = 0; i < stereo.size(); ++i) stereo[i] = in_48k[i % in_48k.size()];
        std::vector<float> expected(whole.output_frames_for(frames, true) * 2);
        AVF_CHECK(whole.process(stereo.data(), frames, expected.data(), expected.size() / 2, true) * 2 == expected.size());
        std::vector<float> scratch((16000 / 5 + 256) * 2), actual;
        int blocks = 0;
        AVF_CHECK(split.process_capture(stereo.data(), frames, scratch.data(), scratch.size() / 2,
            [&](const float * data, size_t count) {
                ++blocks;
                actual.insert(actual.end(), data, data + count * 2);
            }) == frames);
        const size_t tail = split.process(nullptr, 0, scratch.data(), scratch.size() / 2, true);
        actual.insert(actual.end(), scratch.data(), scratch.data() + tail * 2);
        AVF_CHECK(blocks > 1 && actual == expected);
    }

    const char * tmp_wav = "avf_phase4_test.wav";
    avf_audio_buffer_t save_buf{};
    save_buf.samples = out_16k.data();
    save_buf.n_samples = out_written;
    save_buf.sample_rate = 16000;
    save_buf.channels = 1;
    save_buf.duration_s = static_cast<float>(out_written) / 16000.0f;
    AVF_CHECK(avf_audio_save_wav(tmp_wav, &save_buf) == AVF_OK);

    avf_audio_buffer_t loaded{};
    AVF_CHECK(avf_audio_load_file(tmp_wav, 16000, 1, &loaded) == AVF_OK);
    AVF_CHECK(loaded.sample_rate == 16000);
    AVF_CHECK(loaded.channels == 1);
    AVF_CHECK(loaded.n_samples == out_written);
    avf_audio_buffer_free(&loaded);

    avf_audio_buffer_t incomplete = save_buf;
    incomplete.channels = 2;
    incomplete.n_samples = 3;
    AVF_CHECK(avf_audio_save_wav(tmp_wav, &incomplete) == AVF_ERR_INVALID_ARG);
    AVF_CHECK(avf_audio_load_file(tmp_wav, 16000, 1, &loaded) == AVF_OK);
    AVF_CHECK(loaded.n_samples == out_written);
    avf_audio_buffer_free(&loaded);
    save_buf.samples = in_48k.data();
    save_buf.n_samples = in_48k.size();
    save_buf.sample_rate = 48000;
    save_buf.duration_s = 1.0f;
    AVF_CHECK(avf_audio_save_wav(tmp_wav, &save_buf) == AVF_OK);
    AVF_CHECK(avf_audio_load_file(tmp_wav, 16000, 1, &loaded) == AVF_OK);
    rcfg.in_sample_rate = 48000;
    rcfg.out_sample_rate = 16000;
    rcfg.in_channels = rcfg.out_channels = 1;
    AVF_CHECK(avf_resampler_create(&rcfg, &resampler) == AVF_OK);
    size_t expected = 0;
    size_t tail = 0;
    AVF_CHECK(avf_resampler_process(resampler, in_48k.data(), in_48k.size(),
                                    out_16k.data(), out_16k.size(), &expected) == AVF_OK);
    AVF_CHECK(avf_resampler_flush(resampler, out_16k.data() + expected,
                                  out_16k.size() - expected, &tail) == AVF_OK);
    avf_resampler_free(resampler);
    AVF_CHECK(loaded.n_samples == expected + tail);
    AVF_CHECK(std::equal(loaded.samples, loaded.samples + loaded.n_samples, out_16k.begin()));
    avf_audio_buffer_free(&loaded);
    std::filesystem::resize_file(tmp_wav, std::filesystem::file_size(tmp_wav) - 16);
    AVF_CHECK(avf_audio_load_file(tmp_wav, 16000, 1, &loaded) == AVF_ERR_LOAD_FAILED);
    AVF_CHECK(loaded.samples == nullptr && loaded.n_samples == 0);
    std::remove(tmp_wav);

    AVF_CHECK(avf_audio_load_file(AVF_AUDIO_TEST_MP3, 16000, 1, &loaded) == AVF_OK);
    AVF_CHECK(loaded.n_samples > 10000);
    avf_audio_buffer_free(&loaded);
    const char * tmp_mp3 = "avf_truncated_test.mp3";
    std::filesystem::copy_file(AVF_AUDIO_TEST_MP3, tmp_mp3, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::resize_file(tmp_mp3, std::filesystem::file_size(tmp_mp3) / 2);
    AVF_CHECK(avf_audio_load_file(tmp_mp3, 16000, 1, &loaded) == AVF_ERR_LOAD_FAILED);
    AVF_CHECK(loaded.samples == nullptr && loaded.n_samples == 0);
    std::remove(tmp_mp3);

    avf_audio_stream_config_t oversized = avf_audio_stream_config_default();
    oversized.ring_buffer_ms = std::numeric_limits<int32_t>::max();
    avf_audio_stream_t * rejected_stream = nullptr;
    oversized.mode = AVF_AUDIO_CAPTURE;
    AVF_CHECK(avf_audio_stream_create(&oversized, &rejected_stream) == AVF_ERR_INVALID_ARG);
    AVF_CHECK(rejected_stream == nullptr);
    oversized.mode = AVF_AUDIO_PLAYBACK;
    oversized.capture_sample_rate = 16000;
    oversized.playback_sample_rate = 0;
    oversized.playback_channels = 1;
    // Fits in the frame count type, but exceeds the signed byte offset range.
    oversized.ring_buffer_ms = std::numeric_limits<int32_t>::max() / (16 * sizeof(float)) + 1;
    AVF_CHECK(avf_audio_stream_create(&oversized, &rejected_stream) == AVF_ERR_INVALID_ARG);
    AVF_CHECK(rejected_stream == nullptr);

    // AVF3-16: Linear resampler must report error when output buffer is smaller than resampled frame count.
    {
        avf_resampler_config_t lcfg = avf_resampler_config_default();
        lcfg.in_sample_rate = 16000;
        lcfg.out_sample_rate = 48000;
        lcfg.in_channels = 1;
        lcfg.out_channels = 1;
        lcfg.quality = AVF_RESAMPLE_LINEAR;
        avf_resampler_t * lin = nullptr;
        AVF_CHECK(avf_resampler_create(&lcfg, &lin) == AVF_OK);
        std::vector<float> lin_in(10, 0.25f);
        std::vector<float> lin_out(2, 0.0f);
        size_t lin_written = 999;
        AVF_CHECK(avf_resampler_process(lin, lin_in.data(), lin_in.size(),
                                        lin_out.data(), lin_out.size(), &lin_written) == AVF_ERR_INVALID_ARG);
        AVF_CHECK(lin_written == 0);
        std::vector<float> retry(64), reference(64);
        size_t ref_written = 0;
        AVF_CHECK(avf_resampler_process(lin, lin_in.data(), lin_in.size(),
                                        retry.data(), retry.size(), &lin_written) == AVF_OK);
        avf_resampler_reset(lin);
        AVF_CHECK(avf_resampler_process(lin, lin_in.data(), lin_in.size(),
                                        reference.data(), reference.size(), &ref_written) == AVF_OK);
        AVF_CHECK(lin_written == ref_written && retry == reference);
        avf_resampler_free(lin);
    }

    // 5. Real-time Duplex Stream create / write_playback / start / stop / clear_playback
    if (cap_count == 0 || pb_count == 0) {
        AVF_CHECK(std::getenv("AVF_TEST_REQUIRE_AUDIO_DEVICES") == nullptr);
        std::printf("Skipping duplex stream test because a capture or playback device is unavailable.\n");
        return 0;
    }
    avf_audio_stream_config_t scfg = avf_audio_stream_config_default();
    scfg.mode = AVF_AUDIO_DUPLEX;
    scfg.capture_sample_rate = 16000;
    scfg.playback_sample_rate = 48000;
    scfg.period_size_ms = 10;
    scfg.ring_buffer_ms = 500;

    avf_audio_stream_t * stream = nullptr;
    AVF_CHECK(avf_audio_stream_create(&scfg, &stream) == AVF_OK);
    AVF_CHECK(stream != nullptr);
    AVF_CHECK(!avf_audio_stream_is_running(stream));

    const size_t playback_capacity = static_cast<size_t>(scfg.playback_sample_rate) * scfg.ring_buffer_ms / 1000;
    std::vector<float> silence_48k(playback_capacity + 1, 0.0f);
    size_t pb_written = 0;
    AVF_CHECK(avf_audio_stream_write_playback(stream, silence_48k.data(), silence_48k.size(), &pb_written) == AVF_OK);
    AVF_CHECK(pb_written == playback_capacity);
    AVF_CHECK(avf_audio_stream_playback_available(stream) == 0);

    AVF_CHECK(avf_audio_stream_start(stream) == AVF_OK);
    AVF_CHECK(avf_audio_stream_is_running(stream));
    const auto wait_until = [stream](const char * phase, const auto & ready) {
        // PulseAudio's virtual devices can take about two seconds to start
        // delivering PCM. CI also runs the model tests on the same runner.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!ready()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                avf_audio_stream_telemetry_t counters{};
                avf_audio_stream_get_telemetry(stream, &counters);
                std::fprintf(stderr,
                    "Timed out waiting for %s (capture=%llu, written=%llu, rendered=%llu, underrun=%llu frames)\n",
                    phase, static_cast<unsigned long long>(counters.capture_input_frames),
                    static_cast<unsigned long long>(counters.playback_frames_written),
                    static_cast<unsigned long long>(counters.playback_frames_rendered),
                    static_cast<unsigned long long>(counters.playback_underrun_frames));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    };
    avf_audio_stream_telemetry_t telemetry{};
    const auto snapshot = [&] { AVF_CHECK(avf_audio_stream_get_telemetry(stream, &telemetry)); };
    AVF_CHECK(wait_until("initial playback", [&] {
        snapshot();
        return telemetry.playback_frames_rendered > 0;
    }));

    // A write immediately after an interrupt waits for the consumer's
    // acknowledgement. The first accepted frames must survive the clear.
    avf_audio_stream_clear_playback(stream);
    constexpr size_t next_frames = 480;
    const auto write_next = [&] {
        size_t accepted = 0;
        return wait_until("PCM acceptance after clear", [&] {
            size_t written = 0;
            AVF_CHECK(avf_audio_stream_write_playback(
                stream, silence_48k.data() + accepted, next_frames - accepted, &written) == AVF_OK);
            accepted += written;
            return accepted == next_frames;
        });
    };
    const auto initially_rendered = telemetry.playback_frames_rendered;
    AVF_CHECK(write_next());
    AVF_CHECK(wait_until("playback after clear", [&] {
        snapshot();
        return avf_audio_stream_playback_available(stream) == playback_capacity &&
            telemetry.playback_frames_rendered >= initially_rendered + next_frames &&
            telemetry.playback_frames_written == telemetry.playback_frames_rendered +
                avf_audio_stream_playback_frames_discarded(stream);
    }));
    AVF_CHECK(telemetry.playback_frames_written == playback_capacity + next_frames);
    AVF_CHECK(telemetry.playback_underrun_frames == 0);
    AVF_CHECK(telemetry.capture_input_rate == 48000 && telemetry.capture_output_rate == 16000);
    AVF_CHECK(telemetry.playback_rate == 48000);

    // The short completed write above is a normal end. Only a starvation
    // while the caller still expects more PCM counts as an underrun.
    avf_audio_stream_clear_playback(stream);
    avf_audio_stream_set_playback_expected(stream, true);
    AVF_CHECK(write_next());
    AVF_CHECK(wait_until("playback underrun", [&] {
        snapshot();
        return telemetry.playback_underrun_frames > 0;
    }));
    avf_audio_stream_set_playback_expected(stream, false);

    std::vector<float> cap_buf(4096, 0.0f);
    size_t cap_read = 0;
    AVF_CHECK(avf_audio_stream_read_capture(stream, cap_buf.data(), cap_buf.size(), &cap_read) == AVF_OK);
    std::printf("Duplex stream: capture_read=%zu frames, avail=%zu\n",
                cap_read, avf_audio_stream_capture_available(stream));

    AVF_CHECK(avf_audio_stream_stop(stream) == AVF_OK);
    AVF_CHECK(!avf_audio_stream_is_running(stream));
    avf_audio_stream_free(stream);

    std::printf("Phase 4 Miniaudio I/O + Resampler tests PASSED.\n");
    return 0;
}
