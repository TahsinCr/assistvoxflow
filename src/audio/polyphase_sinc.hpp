#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace assistvoxflow::audio {

// Zero-dependency Kaiser-windowed polyphase sinc resampler (256 phases).
template<int32_t HalfTaps>
class KaiserSincResampler {
public:
    static_assert(HalfTaps >= 2, "At least four taps are needed");
    static constexpr int32_t kHalfTaps = HalfTaps;
    static constexpr int32_t kTaps = kHalfTaps * 2;
    static constexpr int32_t kPhases = 256;

    bool init(int32_t in_sr, int32_t out_sr, int32_t channels) {
        if (in_sr <= 0 || out_sr <= 0 || channels <= 0) return false;
        in_sr_ = in_sr;
        out_sr_ = out_sr;
        channels_ = channels;
        history_.assign(static_cast<size_t>(kTaps) * channels_, 0.0f);
        reset();
        if (in_sr_ == out_sr_) {
            table_.clear();
            return true;
        }
        build_table();
        return true;
    }

    void reset() {
        std::fill(history_.begin(), history_.end(), 0.0f);
        next_frame_ = 0;
        phase_ = 0;
        has_input_ = false;
    }

    size_t output_frames_for(size_t in_frames, bool final = false) const {
        if (in_sr_ == out_sr_) return in_frames;
        if (in_frames == 0 && (!final || !has_input_)) return 0;
        constexpr auto max_count = std::numeric_limits<size_t>::max();
        const uint64_t rate = static_cast<uint64_t>(out_sr_);
        if (in_frames > (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / rate) - kTaps) {
            return max_count;
        }
        const int64_t limit = static_cast<int64_t>(in_frames) - (final ? 0 : kHalfTaps);
        if (limit <= next_frame_) return 0;
        const uint64_t ticks = static_cast<uint64_t>(limit - next_frame_) * rate - phase_;
        const uint64_t frames = 1 + (ticks - 1) / static_cast<uint64_t>(in_sr_);
        return frames > max_count ? max_count : static_cast<size_t>(frames);
    }

    // Stateful streaming process: resamples interleaved float32 frames.
    // Input history is maintained internally across calls with zero allocations.
    size_t process(const float * in_f32,
                   size_t in_frames,
                   float * out_f32,
                   size_t out_frames_cap,
                   bool final = false) {
        if ((!in_f32 && in_frames > 0) || !out_f32 || (in_frames == 0 && !final)) return 0;
        const size_t needed = output_frames_for(in_frames, final);
        if (needed > out_frames_cap) return 0;
        if (in_sr_ == out_sr_) {
            if (in_frames > 0 && out_f32 != in_f32) {
                std::memmove(out_f32, in_f32, in_frames * static_cast<size_t>(channels_) * sizeof(float));
            }
            return in_frames;
        }

        const size_t ch = static_cast<size_t>(channels_);
        size_t out_written = 0;

        auto sample_at = [&](int64_t idx, size_t c) -> float {
            if (idx < 0) {
                const int64_t h_idx = kTaps + idx;
                if (h_idx >= 0) {
                    return history_[static_cast<size_t>(h_idx) * ch + c];
                }
                return 0.0f;
            }
            if (static_cast<size_t>(idx) < in_frames) {
                return in_f32[static_cast<size_t>(idx) * ch + c];
            }
            return 0.0f;
        };

        const uint64_t rate = static_cast<uint64_t>(out_sr_);
        const int64_t step = in_sr_ / out_sr_;
        const uint64_t step_remainder = static_cast<uint64_t>(in_sr_ % out_sr_);
        const double phase_scale = static_cast<double>(kPhases) / static_cast<double>(rate);
        while (out_written < needed) {
            const int64_t base_i = next_frame_;

            // Phase p corresponds to sub-sample offset frac.
            const double phase_f = static_cast<double>(phase_) * phase_scale;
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
                    // At an exact phase interpolation contributes zero. In
                    // particular, integer downsampling stays here throughout.
                    if (phase_ == 0) {
                        for (int32_t t = 0; t < kTaps; ++t) {
                            acc0 += static_cast<double>(src[t]) * static_cast<double>(w0[t]);
                        }
                        // Keep the IEEE NaN result of multiplying a nonfinite
                        // interpolation delta by zero.
                        if (!std::isfinite(acc0)) acc0 += acc0 * 0.0;
                    } else {
                        for (int32_t t = 0; t < kTaps; ++t) {
                            const double s = static_cast<double>(src[t]);
                            acc0 += s * static_cast<double>(w0[t]);
                            acc1 += s * static_cast<double>(w1[t]);
                        }
                        acc0 += (acc1 - acc0) * static_cast<double>(alpha);
                    }
                    out_f32[out_written] = static_cast<float>(acc0);
                } else if (ch == 2) {
                    double left = 0.0;
                    double right = 0.0;
                    if (phase_ == 0) {
                        for (int32_t t = 0; t < kTaps; ++t) {
                            const double weight = w0[t];
                            left += src[2 * t] * weight;
                            right += src[2 * t + 1] * weight;
                        }
                        if (!std::isfinite(left)) left += left * 0.0;
                        if (!std::isfinite(right)) right += right * 0.0;
                    } else {
                        double next_left = 0.0;
                        double next_right = 0.0;
                        for (int32_t t = 0; t < kTaps; ++t) {
                            const double left_sample = src[2 * t];
                            const double right_sample = src[2 * t + 1];
                            left += left_sample * w0[t];
                            right += right_sample * w0[t];
                            next_left += left_sample * w1[t];
                            next_right += right_sample * w1[t];
                        }
                        left += (next_left - left) * static_cast<double>(alpha);
                        right += (next_right - right) * static_cast<double>(alpha);
                    }
                    out_f32[2 * out_written] = static_cast<float>(left);
                    out_f32[2 * out_written + 1] = static_cast<float>(right);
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
            phase_ += step_remainder;
            next_frame_ += step;
            if (phase_ >= rate) {
                phase_ -= rate;
                ++next_frame_;
            }
        }

        if (final) {
            reset();
        } else if (in_frames > 0) {
            const size_t added = std::min(in_frames, static_cast<size_t>(kTaps));
            const size_t keep = kTaps - added;
            if (keep > 0) {
                std::memmove(history_.data(), history_.data() + added * ch, keep * ch * sizeof(float));
            }
            std::memcpy(history_.data() + keep * ch, in_f32 + (in_frames - added) * ch,
                        added * ch * sizeof(float));
            next_frame_ -= static_cast<int64_t>(in_frames);
            has_input_ = true;
        }
        return out_written;
    }

    // Consume a capture burst with fixed output scratch. Only split input if the
    // current state would produce more than the available output capacity.
    template<class Sink>
    size_t process_capture(const float * input, size_t frames, float * scratch, size_t capacity, Sink && sink) {
        size_t consumed = 0;
        while (consumed < frames) {
            size_t count = frames - consumed;
            if (output_frames_for(count) > capacity) {
                size_t lower = 0;
                size_t upper = count;
                while (upper - lower > 1) {
                    const size_t middle = lower + (upper - lower) / 2;
                    if (output_frames_for(middle) <= capacity) lower = middle;
                    else upper = middle;
                }
                if (lower == 0) break;
                count = lower;
            }
            const size_t written = process(input + consumed * channels_, count, scratch, capacity);
            if (written != 0) sink(scratch, written);
            consumed += count;
        }
        return consumed;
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
    int64_t next_frame_ = 0;
    uint64_t phase_ = 0;
    bool has_input_ = false;
    std::vector<float> history_;
    std::vector<float> table_;
};

using PolyphaseSincResampler = KaiserSincResampler<16>;

} // namespace assistvoxflow::audio
