#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace assistvoxflow::audio {

// Inspect the full backend name before truncating it for the public device record.
// Fixed backend storage keeps enumeration allocation-free inside the C boundary.
template <size_t N>
bool is_loopback_name(const char (&name)[N]) noexcept {
    char lower[N];
    size_t len = 0;
    while (len < N && name[len]) {
        const char c = name[len];
        lower[len++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    const std::string_view normalized(lower, len);
    constexpr std::string_view markers[] = {
        "monitor of ", ".monitor", "loopback", "stereo mix", "what u hear",
        "wave out mix", "blackhole", "vb-cable", "soundflower"
    };
    for (auto marker : markers) {
        if (normalized.find(marker) != std::string_view::npos) return true;
    }
    return false;
}

// Reads playback frames already emitted to hardware speakers for synchronized AEC3 render analysis.
size_t read_stream_render_tap(avf_audio_stream_t * stream,
                              float * out_f32,
                              size_t max_frames);

// Returns queued playback frames waiting to be rendered by the audio output device.
size_t stream_playback_queued_frames(const avf_audio_stream_t * stream);
// Estimate a tail already submitted to the audio backend.
bool stream_playback_tail_active(const avf_audio_stream_t * stream);

} // namespace assistvoxflow::audio
