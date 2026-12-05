#include "models/balbal/balbal_internal.hpp"
#include "models/balbal/mel_stream_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace assistvoxflow::balbal::detail {

void build_sin_pos_emb(int64_t T, int32_t d_model, std::vector<float> & out) {
    // Ordered [T-1, T-2, ..., 0, -1, ..., -(T-1)] -> length 2*T - 1, width d_model
    const int64_t L = 2 * T - 1;
    out.resize(static_cast<size_t>(L * d_model));
    const double scale = -std::log(10000.0) / static_cast<double>(d_model);
    std::vector<double> frequencies(static_cast<size_t>((d_model + 1) / 2));
    for (size_t k = 0; k < frequencies.size(); ++k) frequencies[k] = std::exp(2.0 * k * scale);
    for (int64_t i = 0; i < L; ++i) {
        const double pos = static_cast<double>((T - 1) - i);
        float * row = out.data() + i * d_model;
        for (int32_t k = 0; k < d_model; k += 2) {
            const double div = frequencies[k / 2];
            row[k] = static_cast<float>(std::sin(pos * div));
            if (k + 1 < d_model) {
                row[k + 1] = static_cast<float>(std::cos(pos * div));
            }
        }
    }
}

void build_refiner_pos_emb(int64_t T, int32_t width, std::vector<float> & out) {
    out.resize(static_cast<size_t>(T * width));
    const double scale = -std::log(10000.0) / static_cast<double>(width);
    std::vector<double> frequencies(static_cast<size_t>((width + 1) / 2));
    for (size_t k = 0; k < frequencies.size(); ++k) frequencies[k] = std::exp(2.0 * k * scale);
    for (int64_t i = 0; i < T; ++i) {
        const double pos = static_cast<double>(i);
        float * row = out.data() + i * width;
        for (int32_t k = 0; k < width; k += 2) {
            const double div = frequencies[k / 2];
            row[k] = static_cast<float>(std::sin(pos * div));
            if (k + 1 < width) {
                row[k + 1] = static_cast<float>(std::cos(pos * div));
            }
        }
    }
}

void compute_balbal_mel(
    const avf_balbal & b,
    const float * pcm,
    size_t n_samples,
    std::vector<float> & out_mel,
    int64_t & out_frames,
    MelStreamCache * cache) {
    if (n_samples == 0) {
        out_frames = 0;
        out_mel.clear();
        if (cache) cache->reset();
        return;
    }
    // frontend.basis is [514, 1, 512] -> 514 rows (257 cos + 257 sin) of length 512
    // Center pad with 256 zeros on each side, hop = 160, win = 512
    const int64_t pad = kFrontendFftSize / 2;
    const int64_t win = kFrontendFftSize;
    const int64_t hop = 160;
    const int64_t padded_len = static_cast<int64_t>(n_samples) + 2 * pad;
    out_frames = (padded_len >= win) ? (1 + (padded_len - win) / hop) : 0;
    if (out_frames <= 0) {
        out_mel.clear();
        return;
    }

    constexpr int32_t n_fft_bins = kFrontendBins;
    const int32_t n_mels = b.hp.n_mels; // 80
    // Store in [n_mels, out_frames] (ne[0]=n_mels, ne[1]=out_frames) matching PyTorch [B, 1, T, 80]
    out_mel.resize(static_cast<size_t>(n_mels * out_frames));
    std::vector<double> means(n_mels), variances(n_mels);

    int64_t stable_frames = 0;
    int64_t cached_frames = 0;
    if (cache && n_samples >= static_cast<size_t>(pad)) {
        stable_frames = std::min(
            1 + (static_cast<int64_t>(n_samples) - pad) / hop,
            static_cast<int64_t>(MelStreamCache::max_values / n_mels));
        cached_frames = std::min(stable_frames, static_cast<int64_t>(cache->rows.size() / n_mels));
        std::copy_n(cache->rows.begin(), cached_frames * n_mels, out_mel.begin());
        for (int64_t t = 0; t < cached_frames; ++t) {
            const float * row = out_mel.data() + t * n_mels;
            for (int32_t m = 0; m < n_mels; ++m) means[m] += row[m];
        }
    }

    // Apply preemphasis only over the samples needed by the uncached frames.
    const int64_t first_sample = cached_frames * hop;
    std::vector<float> padded(static_cast<size_t>(padded_len - first_sample), 0.0f);
    if (first_sample <= pad) padded[pad - first_sample] = pcm[0];
    for (int64_t pos = std::max(pad + 1, first_sample); pos < padded_len - pad; ++pos) {
        const auto i = pos - pad;
        padded[pos - first_sample] = pcm[i] - 0.97f * pcm[i - 1];
    }

    std::array<float, n_fft_bins> pow_spec;
    const float log_guard = std::ldexp(1.0f, -24);

    // 512-point portable Radix-2 Cooley-Tukey FFT using Hann window from frontend.basis[0..511]
    constexpr int32_t N = kFrontendFftSize;
    static const struct FftTables {
        std::array<uint16_t, N> bitrev{};
        std::array<float, N / 2> tw_re{};
        std::array<float, N / 2> tw_im{};
        FftTables() {
            for (int32_t i = 0; i < N; ++i) {
                uint32_t r = 0, x = static_cast<uint32_t>(i);
                for (int32_t b = 0; b < 9; ++b) {
                    r = (r << 1) | (x & 1u);
                    x >>= 1;
                }
                bitrev[i] = static_cast<uint16_t>(r);
            }
            const double two_pi_n = -2.0 * 3.14159265358979323846 / static_cast<double>(N);
            for (int32_t k = 0; k < N / 2; ++k) {
                tw_re[k] = static_cast<float>(std::cos(two_pi_n * k));
                tw_im[k] = static_cast<float>(std::sin(two_pi_n * k));
            }
        }
    } fft_tbl;

    const float * hann_win = b.hann_window.data(); // k=0 cosine row == Hann window
    std::array<float, N> re_buf{};
    std::array<float, N> im_buf{};

    for (int64_t t = cached_frames; t < out_frames; ++t) {
        const float * frame = padded.data() + (t - cached_frames) * hop;
        for (int32_t i = 0; i < N; ++i) {
            const uint16_t j = fft_tbl.bitrev[i];
            re_buf[i] = frame[j] * hann_win[j];
            im_buf[i] = 0.0f;
        }
        for (int32_t len = 2; len <= N; len <<= 1) {
            const int32_t half = len >> 1;
            const int32_t step = N / len;
            for (int32_t i = 0; i < N; i += len) {
                for (int32_t j = 0; j < half; ++j) {
                    const float wr = fft_tbl.tw_re[j * step];
                    const float wi = fft_tbl.tw_im[j * step];
                    const int32_t i1 = i + j;
                    const int32_t i2 = i1 + half;
                    const float tr = wr * re_buf[i2] - wi * im_buf[i2];
                    const float ti = wr * im_buf[i2] + wi * re_buf[i2];
                    re_buf[i2] = re_buf[i1] - tr;
                    im_buf[i2] = im_buf[i1] - ti;
                    re_buf[i1] += tr;
                    im_buf[i1] += ti;
                }
            }
        }
        bool finite_power = true;
        for (int32_t k = 0; k < n_fft_bins; ++k) {
            pow_spec[k] = re_buf[k] * re_buf[k] + im_buf[k] * im_buf[k];
            finite_power &= std::isfinite(pow_spec[k]);
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            const float * fb_row = b.fb_host.data() + static_cast<size_t>(m) * n_fft_bins;
            // Keep dense arithmetic for nonfinite power, where zero weights still affect the result.
            const auto band = finite_power ? b.mel_bands[m] : avf_balbal::MelBand{0, n_fft_bins};
            float s = 0.0f;
            for (int32_t k = band.begin; k < band.end; ++k) {
                s += pow_spec[k] * fb_row[k];
            }
            const float mel = std::log(s + log_guard);
            out_mel[static_cast<size_t>(t) * n_mels + m] = mel;
            means[m] += mel;
        }
    }

    if (cache) {
        const auto cached_values = static_cast<size_t>(cached_frames * n_mels);
        const auto stable_values = static_cast<size_t>(stable_frames * n_mels);
        if (stable_values > cache->rows.capacity()) {
            cache->rows.reserve(std::min(MelStreamCache::max_values,
                std::max(stable_values, cache->rows.capacity() * 2)));
        }
        cache->rows.resize(stable_values);
        std::copy(out_mel.begin() + cached_values, out_mel.begin() + stable_values,
                  cache->rows.begin() + cached_values);
    }

    // Keep the exporter’s whole-window statistics, including its final reference frame.
    for (double & mean : means) mean /= static_cast<double>(out_frames);
    for (int64_t t = 0; t < out_frames; ++t) {
        const float * row = out_mel.data() + t * n_mels;
        for (int32_t m = 0; m < n_mels; ++m) {
            const double d = row[m] - means[m];
            variances[m] += d * d;
        }
    }
    std::vector<float> mean_f32(n_mels), inv_std(n_mels);
    for (int32_t m = 0; m < n_mels; ++m) {
        mean_f32[m] = static_cast<float>(means[m]);
        inv_std[m] = 1.0f / std::sqrt(static_cast<float>(
            variances[m] / std::max<int64_t>(1, out_frames - 1)) + 1e-5f);
    }
    if (out_frames > 1) {
        --out_frames;
        out_mel.resize(static_cast<size_t>(out_frames * n_mels));
    }
    for (int64_t t = 0; t < out_frames; ++t) {
        float * row = out_mel.data() + t * n_mels;
        for (int32_t m = 0; m < n_mels; ++m) row[m] = (row[m] - mean_f32[m]) * inv_std[m];
    }
}

} // namespace assistvoxflow::balbal::detail
