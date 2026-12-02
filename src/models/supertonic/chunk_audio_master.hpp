#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace tts_cpp::supertonic::detail {

inline constexpr double kPi = 3.14159265358979323846;

struct BiquadState {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void set_low_shelf(double sr, double freq_hz, double gain_db, double q = 0.707) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * kPi * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        const double a0 = (A + 1.0) + (A - 1.0) * cw + two_sqrt_a_alpha;
        b0 = (A * ((A + 1.0) - (A - 1.0) * cw + two_sqrt_a_alpha)) / a0;
        b1 = (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        b2 = (A * ((A + 1.0) - (A - 1.0) * cw - two_sqrt_a_alpha)) / a0;
        a1 = (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        a2 = ((A + 1.0) + (A - 1.0) * cw - two_sqrt_a_alpha) / a0;
    }

    void set_high_shelf(double sr, double freq_hz, double gain_db, double q = 0.707) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * kPi * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        const double a0 = (A + 1.0) - (A - 1.0) * cw + two_sqrt_a_alpha;
        b0 = (A * ((A + 1.0) + (A - 1.0) * cw + two_sqrt_a_alpha)) / a0;
        b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        b2 = (A * ((A + 1.0) + (A - 1.0) * cw - two_sqrt_a_alpha)) / a0;
        a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        a2 = ((A + 1.0) - (A - 1.0) * cw - two_sqrt_a_alpha) / a0;
    }

    void set_peaking(double sr, double freq_hz, double gain_db, double q = 0.9) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * kPi * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double a0 = 1.0 + alpha / A;
        b0 = (1.0 + alpha * A) / a0;
        b1 = (-2.0 * cw) / a0;
        b2 = (1.0 - alpha * A) / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha / A) / a0;
    }

    float step(float x) {
        const double dx = static_cast<double>(x);
        const double y = b0 * dx + z1;
        z1 = b1 * dx - a1 * y + z2;
        z2 = b2 * dx - a2 * y;
        return static_cast<float>(y);
    }
};

struct ChunkAudioMaster {
    float dc_prev_x = 0.0f;
    float dc_prev_y = 0.0f;
    int configured_sr = 0;
    float previous_gain = 1.0f;
    bool has_previous_level = false;
    BiquadState warmth_shelf;
    BiquadState presence_peak;
    BiquadState high_shelf;

    void process(std::vector<float> & pcm, bool level_rms = true, int sr = 44100) {
        if (pcm.empty()) return;
        if (sr > 0 && configured_sr != sr) {
            configured_sr = sr;
            // Balanced studio presence: subtle low warmth (+0.9 dB @ 220 Hz),
            // vocal presence/clarity (+1.4 dB @ 3.2 kHz), gentle top-end taming (-0.8 dB @ 6.8 kHz).
            warmth_shelf.set_low_shelf(static_cast<double>(sr), 220.0, 0.9);
            presence_peak.set_peaking(static_cast<double>(sr), 3200.0, 1.4, 0.9);
            high_shelf.set_high_shelf(static_cast<double>(sr), 6800.0, -0.8);
        }
        // 1. 1-pole DC blocker + stateful tonal shaping (zero inter-chunk clicks)
        double sq_sum = 0.0;
        size_t active = 0;
        for (float & s : pcm) {
            const float x = s;
            const float y = x - dc_prev_x + 0.995f * dc_prev_y;
            dc_prev_x = x;
            dc_prev_y = y;
            s = configured_sr > 0
                ? high_shelf.step(presence_peak.step(warmth_shelf.step(y)))
                : y;
            if (level_rms && std::abs(s) > 0.01f) {
                sq_sum += static_cast<double>(s) * static_cast<double>(s);
                ++active;
            }
        }
        // 2. Gentle active-speech RMS leveling across chunks (~ -18 dBFS target = 0.125)
        if (level_rms) {
            float gain = previous_gain;
            if (active >= 512) {
                const float cur_rms = static_cast<float>(std::sqrt(sq_sum / static_cast<double>(active)));
                if (cur_rms > 0.02f) {
                    gain = std::clamp(0.125f / cur_rms, 0.75f, 1.35f);
                }
            }
            const float initial_gain = has_previous_level ? previous_gain : gain;
            const size_t ramp = std::min(pcm.size(), static_cast<size_t>(std::max(sr, 1)) * 35 / 1000);
            for (size_t i = 0; i < ramp; ++i) {
                pcm[i] *= initial_gain + (gain - initial_gain) * (static_cast<float>(i + 1) / ramp);
            }
            for (size_t i = ramp; i < pcm.size(); ++i) pcm[i] *= gain;
            previous_gain = gain;
            has_previous_level = true;
        }
        // 3. Smooth soft limiter with an asymptotic peak of 0.98 (about -0.18 dBFS).
        constexpr float kThr = 0.85f;
        constexpr float kKnee = 0.13f;
        for (float & s : pcm) {
            const float ax = std::abs(s);
            if (ax > kThr) {
                const float sign = (s >= 0.0f) ? 1.0f : -1.0f;
                s = sign * (kThr + kKnee * std::tanh((ax - kThr) / kKnee));
            }
        }
    }
};


} // namespace tts_cpp::supertonic::detail
