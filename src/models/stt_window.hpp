#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace assistvoxflow::stt {

inline constexpr size_t balbal_max_single_pass_samples = 16000u * 60u;

inline size_t choose_window_cut(const float * audio_window, size_t count) {
    constexpr size_t quiet_span = 1600;
    constexpr size_t search_span = 16000;
    size_t cut = count;
    size_t quiet = 0;
    for (size_t i = count; i > count - std::min(count, search_span); --i) {
        quiet = std::abs(audio_window[i - 1]) < 0.015f ? quiet + 1 : 0;
        if (quiet == quiet_span) {
            cut = i - 1 + quiet_span / 2;
            break;
        }
    }
    if (cut == count && count > 3200) {
        // Continuous speech has no quiet span. Prefer a distinct local
        // energy trough near the cap. Keep the full tail for the next window.
        constexpr size_t energy_span = 320; // 20 ms
        constexpr size_t max_rewind = 3200; // 200 ms
        const auto power = [](float value) {
            return std::isfinite(value) ? static_cast<double>(value) * value : 1.0;
        };
        size_t begin = count - energy_span;
        double energy = 0.0;
        for (size_t i = begin; i < count; ++i) energy += power(audio_window[i]);
        double best = energy * 0.65;
        for (size_t end = count; end > count - max_rewind + energy_span; --end) {
            if (energy < best) {
                best = energy;
                cut = end - energy_span / 2;
            }
            energy += power(audio_window[--begin]) - power(audio_window[end - 1]);
        }
    }
    return cut;
}

} // namespace assistvoxflow::stt
