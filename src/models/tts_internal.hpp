#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace assistvoxflow::tts {

class Cancelled final : public std::exception {
public:
    const char * what() const noexcept override { return "Synthesis cancelled"; }
};

struct TtsSynthesis {
    std::vector<float> pcm;
    int32_t sample_rate = 44100;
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
    virtual TtsSynthesis synthesize(const std::string & text) = 0;
    virtual void synthesize_stream(const std::string & text, const TtsChunkFn & on_chunk,
                                   const std::function<bool()> & poll) = 0;
    virtual void set_options(const avf_tts_runtime_options_t & opts) = 0;
    virtual void prepare_synthesis() = 0;
    virtual void cancel() = 0;
    virtual std::string backend_name() const = 0;
};

// Runs prepare after the handle is acquired and cancellation is reset.
using PreparePlayback = avf_status_t (*)(void *);
avf_status_t synthesize_stream(avf_tts_t *, const char *, avf_tts_pcm_callback_t,
                               void *, PreparePlayback, avf_tts_cancel_poll_t poll = nullptr);

/** Instantiate the Supertonic 3 GGUF TTS engine. */
std::unique_ptr<TtsEngine> create_supertonic_engine(
    const avf_tts_config_t & config,
    const assistvoxflow::backend::ResolvedDevice & dev);

} // namespace assistvoxflow::tts
