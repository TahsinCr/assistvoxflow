#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <cstddef>
#include <cstdint>

namespace assistvoxflow::audio {

// Reads playback frames already emitted to hardware speakers for synchronized AEC3 render analysis.
size_t read_stream_render_tap(avf_audio_stream_t * stream,
                              float * out_f32,
                              size_t max_frames);

// Returns queued playback frames waiting to be rendered by the audio output device.
size_t stream_playback_queued_frames(const avf_audio_stream_t * stream);
// Estimate a tail already submitted to the audio backend.
bool stream_playback_tail_active(const avf_audio_stream_t * stream);

} // namespace assistvoxflow::audio
