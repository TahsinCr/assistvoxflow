#pragma once

#include "assistvoxflow/assistvoxflow.h"

#include <array>

namespace assistvoxflow::audio {

inline constexpr size_t denoiser_hop_samples = 256;
using DenoiserTail = std::array<float, 2 * denoiser_hop_samples>;

} // namespace assistvoxflow::audio
