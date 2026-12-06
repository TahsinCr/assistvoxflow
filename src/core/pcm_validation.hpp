#pragma once

#include <cmath>
#include <cstddef>

namespace assistvoxflow::core {

inline bool valid_signal(const float * values, std::size_t count, float limit) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!(std::abs(values[i]) <= limit)) return false;
    }
    return true;
}

inline bool valid_speech_pcm(const float * pcm, std::size_t count) noexcept {
    // Preserve over-unity headroom while rejecting invalid numeric inputs.
    return valid_signal(pcm, count, 16.0f);
}

} // namespace assistvoxflow::core
