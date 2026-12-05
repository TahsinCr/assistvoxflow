#pragma once

#include <cmath>
#include <cstddef>

namespace assistvoxflow::core {

inline bool valid_speech_pcm(const float * pcm, std::size_t count) noexcept {
    // Preserve over-unity headroom while rejecting invalid numeric inputs.
    for (std::size_t i = 0; i < count; ++i) {
        if (!(std::abs(pcm[i]) <= 16.0f)) return false;
    }
    return true;
}

} // namespace assistvoxflow::core
