#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include <cstddef>

namespace assistvoxflow::audio {

// Reads playback frames already emitted to hardware speakers for synchronized AEC3 render analysis.
size_t read_stream_render_tap(avf_audio_stream_t * stream,
                              float * out_f32,
                              size_t max_frames);

} // namespace assistvoxflow::audio
