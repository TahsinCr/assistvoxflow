#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace assistvoxflow::tts {

struct TtsSynthesis {
    std::vector<float> pcm;
    int32_t sample_rate = 44100;
    float duration_s = 0.0f;
};

using TtsChunkFn = std::function<void(
    const float * pcm,
    size_t n_samples,
    int32_t sample_rate,
    int32_t chunk_index,
    bool is_last)>;

/** Abstract TTS engine interface implemented by Supertonic and future engines. */
class TtsEngine {
public:
    virtual ~TtsEngine() = default;
    virtual int32_t native_sample_rate() const = 0;
    virtual TtsSynthesis synthesize(const std::string & text) = 0;
    virtual TtsSynthesis synthesize_stream(const std::string & text, const TtsChunkFn & on_chunk) = 0;
    virtual void set_options(const avf_tts_runtime_options_t & opts) = 0;
    virtual void cancel() = 0;
};

/** Instantiate the Supertonic 3 GGUF TTS engine. */
std::unique_ptr<TtsEngine> create_supertonic_engine(
    const avf_tts_config_t & config,
    const assistvoxflow::backend::ResolvedDevice & dev);

} // namespace assistvoxflow::tts
