#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace assistvoxflow::audio {

// Zero-dependency Kaiser-windowed polyphase sinc resampler (32 taps, 256 phases).
// Eliminates aliasing on downsampling (e.g. 48 kHz -> 16 kHz) and preserves HF detail
// on upsampling (e.g. 44.1 kHz -> 48 kHz), unlike linear interpolation.
class PolyphaseSincResampler {
public:
    static constexpr int32_t kHalfTaps = 16;
    static constexpr int32_t kTaps = kHalfTaps * 2;
    static constexpr int32_t kPhases = 256;

    PolyphaseSincResampler() = default;

    bool init(int32_t in_sr, int32_t out_sr, int32_t channels) {
        if (in_sr <= 0 || out_sr <= 0 || channels <= 0) return false;
        in_sr_ = in_sr;
        out_sr_ = out_sr;
        channels_ = channels;
        step_ = static_cast<double>(in_sr) / static_cast<double>(out_sr);
        history_.assign(static_cast<size_t>(kTaps * channels_), 0.0f);
        hist_len_ = kHalfTaps;
        in_consumed_ = 0.0;
        if (in_sr_ == out_sr_) {
            table_.clear();
            return true;
        }
        build_table();
        return true;
    }

    void reset() {
        std::fill(history_.begin(), history_.end(), 0.0f);
        hist_len_ = kHalfTaps;
        in_consumed_ = 0.0;
    }

    // Stateful streaming process: resamples interleaved float32 frames.
    // Input history is maintained internally across calls with zero allocations.
    size_t process(const float * in_f32,
                   size_t in_frames,
                   float * out_f32,
                   size_t out_frames_cap) {
        if (!in_f32 || !out_f32 || in_frames == 0 || out_frames_cap == 0) return 0;
        if (in_sr_ == out_sr_) {
            const size_t n = std::min(in_frames, out_frames_cap);
            std::memcpy(out_f32, in_f32, n * static_cast<size_t>(channels_) * sizeof(float));
            return n;
        }

        const size_t ch = static_cast<size_t>(channels_);
        size_t out_written = 0;

        // Helper to read frame idx where idx < kTaps reads from history_ tail
        // (anchored so history_ ends right before in_f32[0]) or from in_f32.
        // We index input position `p` relative to the start of the pre-padded stream:
        // virtual index in [-kHalfTaps .. in_frames - 1].
        const double limit = static_cast<double>(in_frames) - 1e-9;

        auto sample_at = [&](int64_t idx, size_t c) -> float {
            if (idx < 0) {
                const int64_t h_idx = static_cast<int64_t>(kHalfTaps) + idx;
                if (h_idx >= 0 && h_idx < kTaps) {
                    return history_[static_cast<size_t>(h_idx) * ch + c];
                }
                return 0.0f;
            }
            if (static_cast<size_t>(idx) < in_frames) {
                return in_f32[static_cast<size_t>(idx) * ch + c];
            }
            return 0.0f;
        };

        while (in_consumed_ < limit && out_written < out_frames_cap) {
            const double center = in_consumed_;
            const int64_t base_i = static_cast<int64_t>(std::floor(center));
            const double frac = center - static_cast<double>(base_i); // [0, 1)

            // Phase p corresponds to sub-sample offset frac.
            const double phase_f = frac * static_cast<double>(kPhases);
            int32_t p0 = static_cast<int32_t>(phase_f);
            if (p0 >= kPhases) p0 = kPhases - 1;
            const int32_t p1 = p0 + 1;
            const float alpha = static_cast<float>(phase_f - static_cast<double>(p0));
            const float * w0 = &table_[static_cast<size_t>(p0) * kTaps];
            const float * w1 = &table_[static_cast<size_t>(p1) * kTaps];

            const int64_t start_idx = base_i - (kHalfTaps - 1);
            if (start_idx >= 0 && start_idx + kTaps <= static_cast<int64_t>(in_frames)) {
                const float * src = in_f32 + static_cast<size_t>(start_idx) * ch;
                if (ch == 1) {
                    double acc0 = 0.0;
                    double acc1 = 0.0;
                    for (int32_t t = 0; t < kTaps; ++t) {
                        const double s = static_cast<double>(src[t]);
                        acc0 += s * static_cast<double>(w0[t]);
                        acc1 += s * static_cast<double>(w1[t]);
                    }
                    out_f32[out_written] = static_cast<float>(acc0 + (acc1 - acc0) * static_cast<double>(alpha));
                } else {
                    for (size_t c = 0; c < ch; ++c) {
                        double acc0 = 0.0;
                        double acc1 = 0.0;
                        for (int32_t t = 0; t < kTaps; ++t) {
                            const double s = static_cast<double>(src[static_cast<size_t>(t) * ch + c]);
                            acc0 += s * static_cast<double>(w0[t]);
                            acc1 += s * static_cast<double>(w1[t]);
                        }
                        out_f32[out_written * ch + c] =
                            static_cast<float>(acc0 + (acc1 - acc0) * static_cast<double>(alpha));
                    }
                }
            } else {
                for (size_t c = 0; c < ch; ++c) {
                    double acc0 = 0.0;
                    double acc1 = 0.0;
                    for (int32_t t = 0; t < kTaps; ++t) {
                        const double s = static_cast<double>(sample_at(start_idx + t, c));
                        acc0 += s * static_cast<double>(w0[t]);
                        acc1 += s * static_cast<double>(w1[t]);
                    }
                    out_f32[out_written * ch + c] =
                        static_cast<float>(acc0 + (acc1 - acc0) * static_cast<double>(alpha));
                }
            }

            ++out_written;
            in_consumed_ += step_;
        }

        // Shift in_f32 tail into history_ and advance in_consumed_ by in_frames
        if (in_frames >= static_cast<size_t>(kHalfTaps)) {
            const float * tail = in_f32 + (in_frames - static_cast<size_t>(kHalfTaps)) * ch;
            std::memcpy(history_.data(), tail, static_cast<size_t>(kHalfTaps) * ch * sizeof(float));
        } else {
            const size_t keep = static_cast<size_t>(kHalfTaps) - in_frames;
            std::memmove(history_.data(), history_.data() + in_frames * ch, keep * ch * sizeof(float));
            std::memcpy(history_.data() + keep * ch, in_f32, in_frames * ch * sizeof(float));
        }
        in_consumed_ -= static_cast<double>(in_frames);
        return out_written;
    }

private:
    static double bessel_i0(double x) {
        double sum = 1.0;
        double term = 1.0;
        const double half_x = 0.5 * x;
        for (int k = 1; k <= 24; ++k) {
            const double y = half_x / static_cast<double>(k);
            term *= y * y;
            sum += term;
            if (term < 1e-12 * sum) break;
        }
        return sum;
    }

    void build_table() {
        constexpr double kBeta = 7.0;
        constexpr double kPi = 3.14159265358979323846;
        const double i0_beta = bessel_i0(kBeta);
        const double fc = 0.92 * std::min(1.0, static_cast<double>(out_sr_) / static_cast<double>(in_sr_));

        table_.assign(static_cast<size_t>((kPhases + 1) * kTaps), 0.0f);
        for (int32_t p = 0; p <= kPhases; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(kPhases);
            double sum = 0.0;
            double tmp[kTaps];
            for (int32_t t = 0; t < kTaps; ++t) {
                // Tap t corresponds to sample at (base_i - (kHalfTaps - 1) + t),
                // offset from center (base_i + frac) is:
                const double x = static_cast<double>(t - (kHalfTaps - 1)) - frac;
                const double norm_pos = x / static_cast<double>(kHalfTaps);
                double win = 0.0;
                if (std::abs(norm_pos) <= 1.0) {
                    const double arg = kBeta * std::sqrt(std::max(0.0, 1.0 - norm_pos * norm_pos));
                    win = bessel_i0(arg) / i0_beta;
                }
                double s = 1.0;
                if (std::abs(x) > 1e-9) {
                    const double px = kPi * fc * x;
                    s = std::sin(px) / px;
                }
                tmp[t] = fc * s * win;
                sum += tmp[t];
            }
            const double inv = (std::abs(sum) > 1e-12) ? (1.0 / sum) : 1.0;
            float * dst = &table_[static_cast<size_t>(p) * kTaps];
            for (int32_t t = 0; t < kTaps; ++t) {
                dst[t] = static_cast<float>(tmp[t] * inv);
            }
        }
    }

    int32_t in_sr_ = 48000;
    int32_t out_sr_ = 16000;
    int32_t channels_ = 1;
    double step_ = 3.0;
    double in_consumed_ = 0.0;
    int32_t hist_len_ = kHalfTaps;
    std::vector<float> history_;
    std::vector<float> table_;
};

} // namespace assistvoxflow::audio
