#include "assistvoxflow/assistvoxflow.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#define AVF_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
    float fill;
};

void write_synthetic_gtcrn_safetensors(const std::string & path) {
    std::vector<TensorSpec> specs;
    auto add = [&](const std::string & n, std::vector<int64_t> s, float fill = 0.01f) {
        specs.push_back({n, std::move(s), fill});
    };
    auto add_bn = [&](const std::string & p, int64_t c) {
        add(p + ".__bn_scale", {c}, 1.0f);
        add(p + ".__bn_bias", {c}, 0.0f);
    };
    auto add_conv = [&](const std::string & p, std::vector<int64_t> s, int64_t out_c, bool transp) {
        add(p + ".weight", s, 0.01f);
        if (transp) add(p + ".__stream_weight", s, 0.01f);
        add(p + ".bias", {out_c}, 0.0f);
    };
    auto add_gru = [&](const std::string & p, int64_t in_s, int64_t hid_s) {
        add(p + ".weight_ih_l0", {3 * hid_s, in_s}, 0.01f);
        add(p + ".bias_ih_l0", {3 * hid_s}, 0.0f);
        add(p + ".weight_hh_l0", {3 * hid_s, hid_s}, 0.01f);
        add(p + ".bias_hh_l0", {3 * hid_s}, 0.0f);
    };
    auto add_gt = [&](const std::string & p, bool transp) {
        add_conv(p + ".point_conv1", {16, 24, 1, 1}, 16, transp);
        add_conv(p + ".point_conv2", {8, 16, 1, 1}, 8, transp);
        add_bn(p + ".point_bn1", 16);
        add(p + ".point_act.weight", {1}, 0.25f);
        add_conv(p + ".depth_conv", {16, 1, 3, 3}, 16, transp);
        add_bn(p + ".depth_bn", 16);
        add(p + ".depth_act.weight", {1}, 0.25f);
        add_bn(p + ".point_bn2", 8);
        add_gru(p + ".tra.att_gru", 8, 16);
        add(p + ".tra.att_fc.weight", {8, 16}, 0.01f);
        add(p + ".tra.att_fc.bias", {8}, 0.0f);
    };
    auto add_dpgrnn = [&](const std::string & p) {
        add_gru(p + ".intra_rnn.rnn1", 8, 4);
        add_gru(p + ".intra_rnn.rnn2", 8, 4);
        add_gru(p + ".intra_rnn.rnn1_reverse", 8, 4);
        add_gru(p + ".intra_rnn.rnn2_reverse", 8, 4);
        add(p + ".intra_fc.weight", {16, 16}, 0.01f);
        add(p + ".intra_fc.bias", {16}, 0.0f);
        add(p + ".intra_ln.weight", {33, 16}, 1.0f);
        add(p + ".intra_ln.bias", {33, 16}, 0.0f);

        add_gru(p + ".inter_rnn.rnn1", 8, 8);
        add_gru(p + ".inter_rnn.rnn2", 8, 8);
        add(p + ".inter_fc.weight", {16, 16}, 0.01f);
        add(p + ".inter_fc.bias", {16}, 0.0f);
        add(p + ".inter_ln.weight", {33, 16}, 1.0f);
        add(p + ".inter_ln.bias", {33, 16}, 0.0f);
    };

    add("erb.erb_fc.weight", {64, 192}, 0.01f);
    add("erb.ierb_fc.weight", {192, 64}, 0.01f);

    add_conv("encoder.en_convs.0.conv", {16, 9, 1, 5}, 16, false);
    add_bn("encoder.en_convs.0.bn", 16);
    add("encoder.en_convs.0.act.weight", {1}, 0.25f);

    add_conv("encoder.en_convs.1.conv", {16, 8, 1, 5}, 16, false);
    add_bn("encoder.en_convs.1.bn", 16);
    add("encoder.en_convs.1.act.weight", {1}, 0.25f);

    add_gt("encoder.en_convs.2", false);
    add_gt("encoder.en_convs.3", false);
    add_gt("encoder.en_convs.4", false);

    add_dpgrnn("dpgrnn1");
    add_dpgrnn("dpgrnn2");

    add_gt("decoder.de_convs.0", true);
    add_gt("decoder.de_convs.1", true);
    add_gt("decoder.de_convs.2", true);

    add_conv("decoder.de_convs.3.conv", {16, 8, 1, 5}, 16, true);
    add_bn("decoder.de_convs.3.bn", 16);
    add("decoder.de_convs.3.act.weight", {1}, 0.25f);

    add_conv("decoder.de_convs.4.conv", {2, 16, 1, 5}, 2, true);
    add_bn("decoder.de_convs.4.bn", 2);

    std::ostringstream json;
    json << "{";
    size_t offset = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        size_t n = 1;
        for (int64_t d : specs[i].shape) n *= static_cast<size_t>(d);
        const size_t bytes = n * sizeof(float);
        if (i > 0) json << ",";
        json << "\"" << specs[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t k = 0; k < specs[i].shape.size(); ++k) {
            if (k > 0) json << ",";
            json << specs[i].shape[k];
        }
        json << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    json << "}";
    const std::string hdr = json.str();
    const uint64_t hdr_len = hdr.size();

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hdr_len), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr_len));
    for (const auto & s : specs) {
        size_t n = 1;
        for (int64_t d : s.shape) n *= static_cast<size_t>(d);
        std::vector<float> buf(n, s.fill);
        out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
    }
}

} // namespace

int main() {
    const std::string model_path = "avf_gtcrn_synth.safetensors";
    write_synthetic_gtcrn_safetensors(model_path);

    avf_denoiser_config_t cfg = avf_denoiser_config_default();
    cfg.model_path = model_path.c_str();
    cfg.threads = 1;

    avf_denoiser_t * den = nullptr;
    if (avf_denoiser_create(&cfg, &den) != AVF_OK) {
        std::fprintf(stderr, "avf_denoiser_create failed: %s\n", avf_last_error());
        std::abort();
    }
    AVF_CHECK(den != nullptr);

    std::vector<float> in_frame(257 * 2, 0.1f);
    std::vector<float> out_frame(257 * 2, 0.0f);
    in_frame[0] = std::numeric_limits<float>::infinity();
    AVF_CHECK(avf_denoiser_process_stft_frame(den, in_frame.data(), out_frame.data()) == AVF_ERR_INVALID_ARG);
    size_t invalid_written = 42;
    AVF_CHECK(avf_denoiser_process_pcm(den, in_frame.data(), 1, out_frame.data(), out_frame.size(),
                                      &invalid_written) == AVF_ERR_INVALID_ARG);
    AVF_CHECK(invalid_written == 0);
    in_frame[0] = 0.1f;

    for (int i = 0; i < 5; ++i) {
        AVF_CHECK(avf_denoiser_process_stft_frame(den, in_frame.data(), out_frame.data()) == AVF_OK);
    }

    std::vector<double> times_ms;
    times_ms.reserve(100);
    for (int i = 0; i < 100; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        AVF_CHECK(avf_denoiser_process_stft_frame(den, in_frame.data(), out_frame.data()) == AVF_OK);
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    const double p50 = times_ms[50];
    const double p99 = times_ms[98];
    const double mx = times_ms.back();
    std::printf("GTCRN streaming 16kHz frame (16ms hop): P50=%.3fms P99=%.3fms max=%.3fms\n",
                p50, p99, mx);
    AVF_CHECK(p99 < 16.0);

    size_t written = 0;
    AVF_CHECK(avf_denoiser_process_pcm(den, in_frame.data(), 1, out_frame.data(), out_frame.size(),
                                      &written) == AVF_ERR_INVALID_ARG);
    avf_denoiser_reset(den);

    std::vector<float> pcm(16000);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.2f * std::sin(2.0f * 3.1415926f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    avf_audio_buffer_t out_audio{};
    AVF_CHECK(avf_denoiser_denoise_offline(den, pcm.data(), pcm.size(), &out_audio) == AVF_OK);
    AVF_CHECK(out_audio.sample_rate == 16000);
    AVF_CHECK(out_audio.n_samples == pcm.size());
    for (size_t length : {1u, 255u, 256u, 257u, 512u, 16000u}) {
        std::vector<float> result(length);
        size_t processed = 0;
        for (size_t offset = 0; offset < length;) {
            const size_t count = std::min<size_t>(317, length - offset);
            AVF_CHECK(avf_denoiser_process_pcm(den, pcm.data() + offset, count, result.data() + processed,
                                              length - processed, &written) == AVF_OK);
            processed += written;
            offset += count;
        }
        AVF_CHECK(avf_denoiser_process_stft_frame(den, in_frame.data(), out_frame.data()) == AVF_ERR_INVALID_ARG);
        AVF_CHECK(processed < length);
        AVF_CHECK(avf_denoiser_flush_pcm(den, result.data() + processed, length - processed - 1,
                                        &written) == AVF_ERR_INVALID_ARG);
        AVF_CHECK(written == 0);
        AVF_CHECK(avf_denoiser_flush_pcm(den, result.data() + processed, length - processed, &written) == AVF_OK);
        AVF_CHECK(processed + written == length);
        avf_audio_buffer_t reference{};
        AVF_CHECK(avf_denoiser_denoise_offline(den, pcm.data(), length, &reference) == AVF_OK);
        AVF_CHECK(std::equal(result.begin(), result.end(), reference.samples));
        avf_audio_buffer_free(&reference);
        AVF_CHECK(avf_denoiser_flush_pcm(den, nullptr, 0, &written) == AVF_OK && written == 0);
    }
    avf_audio_buffer_free(&out_audio);
    std::vector<float> buffered(32000);
    AVF_CHECK(avf_denoiser_process_pcm(den, buffered.data(), buffered.size(), nullptr, 0, &written) == AVF_OK);
    AVF_CHECK(avf_denoiser_process_pcm(den, buffered.data(), 256, nullptr, 0, &written) == AVF_OK);
    AVF_CHECK(avf_denoiser_process_pcm(den, buffered.data(), 1, nullptr, 0, &written) == AVF_ERR_INVALID_ARG);
    buffered.resize(256);
    AVF_CHECK(avf_denoiser_process_pcm(den, nullptr, 0, buffered.data(), buffered.size(), &written) == AVF_OK);
    AVF_CHECK(written == 256);
    AVF_CHECK(avf_denoiser_process_pcm(den, buffered.data(), 1, nullptr, 0, &written) == AVF_OK);
    buffered.resize(32001);
    AVF_CHECK(avf_denoiser_flush_pcm(den, buffered.data(), buffered.size(), &written) == AVF_OK);
    AVF_CHECK(written == buffered.size());
    avf_denoiser_free(den);

    std::remove(model_path.c_str());

    // Negative SafeTensors JSON header test (verifies mini_json.hpp malformed rejection)
    {
        const std::string bad_path = "avf_bad_gtcrn.safetensors";
        std::ofstream bf(bad_path, std::ios::binary | std::ios::trunc);
        const std::string bad_json = "{malformed_json";
        const uint64_t hdr_len = bad_json.size();
        bf.write(reinterpret_cast<const char *>(&hdr_len), 8);
        bf.write(bad_json.data(), static_cast<std::streamsize>(bad_json.size()));
        bf.close();

        avf_denoiser_config_t bad_cfg = avf_denoiser_config_default();
        bad_cfg.model_path = bad_path.c_str();
        avf_denoiser_t * bad_den = nullptr;
        AVF_CHECK(avf_denoiser_create(&bad_cfg, &bad_den) != AVF_OK);
        AVF_CHECK(bad_den == nullptr);
        std::remove(bad_path.c_str());
    }

#ifdef AVF_GTCRN_TEST_MODEL
    if (std::ifstream(AVF_GTCRN_TEST_MODEL).good()) {
        avf_denoiser_config_t rcfg = avf_denoiser_config_default();
        rcfg.model_path = AVF_GTCRN_TEST_MODEL;
        rcfg.threads = 2;
        avf_denoiser_t * rden = nullptr;
        AVF_CHECK(avf_denoiser_create(&rcfg, &rden) == AVF_OK);
        AVF_CHECK(rden != nullptr);
        std::vector<float> out_pcm(pcm.size(), 0.0f);
        size_t out_written = 0;
        AVF_CHECK(avf_denoiser_process_pcm(rden, pcm.data(), pcm.size(), out_pcm.data(), out_pcm.size(), &out_written) == AVF_OK);
        AVF_CHECK(out_written > 0 && out_written <= out_pcm.size());
        for (size_t i = 0; i < out_written; ++i) AVF_CHECK(std::isfinite(out_pcm[i]));
        avf_denoiser_free(rden);
    }
#endif

    std::printf("Phase 3 GTCRN streaming + offline tests PASSED.\n");
    return 0;
}
