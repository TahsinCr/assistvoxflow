#pragma once

#include <cstddef>
#include <vector>

namespace assistvoxflow::balbal {

// The PCM window only grows between resets. Store rows whose FFT
// aperture does not touch right padding, before window normalization.
struct MelStreamCache {
    static constexpr std::size_t max_values = 512 * 1024 / sizeof(float);

    std::size_t input_offset = 0; // Left trim in samples, relative to the current PCM window.
    std::vector<float> rows;

    void reset() { rows.clear(); }
};

} // namespace assistvoxflow::balbal
