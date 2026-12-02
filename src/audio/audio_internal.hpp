#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <cstddef>
#include <cstdint>

namespace assistvoxflow::audio {

struct AudioStreamTelemetry {
    uint64_t capture_frames_received = 0;
    uint64_t capture_frames_dropped = 0;
    uint64_t render_frames_dropped = 0;
    uint64_t playback_frames_written = 0;
    uint64_t playback_frames_rendered = 0;
    uint64_t playback_underrun_frames = 0;
    uint64_t capture_resampler_errors = 0;
};

// Reads playback frames already emitted to hardware speakers for synchronized AEC3 render analysis.
size_t read_stream_render_tap(avf_audio_stream_t * stream,
                              float * out_f32,
                              size_t max_frames);

// Returns queued playback frames waiting to be rendered by the audio output device.
size_t stream_playback_queued_frames(const avf_audio_stream_t * stream);

// Returns lock-free atomic telemetry counters for an audio stream.
AudioStreamTelemetry get_stream_telemetry(const avf_audio_stream_t * stream);

} // namespace assistvoxflow::audio
