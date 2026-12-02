#pragma once

#include "assistvoxflow/assistvoxflow.h"

#include <array>

namespace assistvoxflow::audio {

inline constexpr size_t denoiser_hop_samples = 256;
using DenoiserTail = std::array<float, 2 * denoiser_hop_samples>;

// Drain the lookahead and remaining partial hop before resetting a live session.
avf_status_t finish_denoiser_pcm(avf_denoiser_t & denoiser, DenoiserTail & out, size_t & written);

} // namespace assistvoxflow::audio
