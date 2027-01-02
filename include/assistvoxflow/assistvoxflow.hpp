#ifndef ASSISTVOXFLOW_HPP
#define ASSISTVOXFLOW_HPP

#include "assistvoxflow/assistvoxflow.h"

#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace avf {

inline const char * version() noexcept { return avf_version(); }

class Error : public std::runtime_error {
public:
    explicit Error(avf_status_t status, const std::string & msg)
        : std::runtime_error(msg), status_(status) {}
    avf_status_t status() const noexcept { return status_; }

private:
    avf_status_t status_;
};

namespace detail {
inline void require_abi() {
    static const bool compatible = avf_abi_version() == AVF_ABI_VERSION;
    if (!compatible) throw Error(AVF_ERR_LOAD_FAILED, "AssistVoxFlow runtime ABI does not match C++ headers");
}

// A by-value default argument runs before the constructor body.
template <typename Config>
Config checked_default(Config (*make_default)()) {
    require_abi();
    return make_default();
}
} // namespace detail

inline void check(avf_status_t st) {
    if (st != AVF_OK) {
        const char * err = avf_last_error();
        throw Error(st, (err && err[0]) ? err : avf_status_string(st));
    }
}

inline avf_capabilities_t capabilities() {
    detail::require_abi();
    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    check(avf_get_capabilities(&caps));
    return caps;
}

inline avf_hardware_profile_t hardware_profile() {
    detail::require_abi();
    avf_hardware_profile_t prof{};
    prof.struct_size = sizeof(prof);
    check(avf_get_hardware_profile(&prof));
    return prof;
}

inline avf_model_spec_t recommend_model(avf_model_kind_t kind,
                                        const std::string & model = "auto",
                                        const std::string & quant = "auto") {
    detail::require_abi();
    avf_model_spec_t spec{};
    spec.struct_size = sizeof(spec);
    check(avf_recommend_model(kind, model.c_str(), quant.c_str(), &spec));
    return spec;
}

inline std::vector<avf_device_info_t> list_devices() {
    detail::require_abi();
    size_t count = 0;
    check(avf_list_devices(nullptr, 0, &count));
    std::vector<avf_device_info_t> out(count);
    if (count > 0) {
        check(avf_list_devices(out.data(), out.size(), &count));
        if (count < out.size()) out.resize(count);
    }
    return out;
}

inline std::vector<avf_audio_device_info_t> list_audio_devices(bool capture) {
    detail::require_abi();
    size_t count = 0;
    check(avf_audio_list_devices(capture, nullptr, 0, &count));
    std::vector<avf_audio_device_info_t> out(count);
    if (count > 0) {
        check(avf_audio_list_devices(capture, out.data(), out.size(), &count));
        if (count < out.size()) out.resize(count);
    }
    return out;
}

struct AudioBuffer {
    std::vector<float> samples;
    int32_t sample_rate = 0;
    int32_t channels = 0;
    float duration_s = 0.0f;

    static AudioBuffer from_c(avf_audio_buffer_t * buf) {
        std::unique_ptr<avf_audio_buffer_t, decltype(&avf_audio_buffer_free)> owner(buf, avf_audio_buffer_free);
        AudioBuffer out;
        if (buf && buf->samples && buf->n_samples > 0) {
            out.samples.assign(buf->samples, buf->samples + buf->n_samples);
        }
        if (buf) {
            out.sample_rate = buf->sample_rate;
            out.channels = buf->channels;
            out.duration_s = buf->duration_s;
        }
        return out;
    }
};

struct SttSegment {
    int64_t t0_ms = 0;
    int64_t t1_ms = 0;
    std::string text;
};

struct SttResult {
    std::string text;
    std::string language;
    std::vector<SttSegment> segments;

    static SttResult from_c(avf_stt_result_t * res) {
        std::unique_ptr<avf_stt_result_t, decltype(&avf_stt_result_free)> owner(res, avf_stt_result_free);
        SttResult out;
        if (res) {
            if (res->text) out.text = res->text;
            out.language = res->language;
            out.segments.reserve(res->n_segments);
            for (size_t i = 0; i < res->n_segments; ++i) {
                out.segments.push_back({
                    res->segments[i].t0_ms,
                    res->segments[i].t1_ms,
                    res->segments[i].text ? res->segments[i].text : ""
                });
            }
        }
        return out;
    }
};

inline AudioBuffer load_audio(const std::string & path, int32_t target_sr = 16000, int32_t target_ch = 1) {
    detail::require_abi();
    avf_audio_buffer_t raw{};
    check(avf_audio_load_file(path.c_str(), target_sr, target_ch, &raw));
    return AudioBuffer::from_c(&raw);
}

inline void save_wav(const std::string & path, const float * samples, size_t n_samples, int32_t sr, int32_t ch = 1) {
    detail::require_abi();
    avf_audio_buffer_t buf{};
    buf.samples = const_cast<float *>(samples);
    buf.n_samples = n_samples;
    buf.sample_rate = sr;
    buf.channels = ch;
    check(avf_audio_save_wav(path.c_str(), &buf));
}

class Resampler {
public:
    explicit Resampler(const avf_resampler_config_t & config = detail::checked_default(avf_resampler_config_default)) {
        detail::require_abi();
        avf_resampler_t * raw = nullptr;
        check(avf_resampler_create(&config, &raw));
        handle_.reset(raw);
    }
    void reset() noexcept { avf_resampler_reset(handle_.get()); }
    size_t process(const float * input, size_t input_frames, float * output, size_t capacity_frames) {
        size_t written = 0;
        check(avf_resampler_process(handle_.get(), input, input_frames, output, capacity_frames, &written));
        return written;
    }
    size_t flush(float * output, size_t capacity_frames) {
        size_t written = 0;
        check(avf_resampler_flush(handle_.get(), output, capacity_frames, &written));
        return written;
    }

private:
    struct Deleter { void operator()(avf_resampler_t * p) const noexcept { avf_resampler_free(p); } };
    std::unique_ptr<avf_resampler_t, Deleter> handle_;
};

class AudioProcessor {
public:
    explicit AudioProcessor(const avf_audio_proc_config_t & config = detail::checked_default(avf_audio_proc_config_default)) {
        detail::require_abi();
        avf_audio_proc_t * raw = nullptr;
        check(avf_audio_proc_create(&config, &raw));
        handle_.reset(raw);
    }
    void reset() { check(avf_audio_proc_reset(handle_.get())); }
    void set_stream_delay_ms(int32_t delay) {
        check(avf_audio_proc_set_stream_delay_ms(handle_.get(), delay));
    }
    void analyze_render(const float * samples, size_t frames) {
        check(avf_audio_proc_analyze_render(handle_.get(), samples, frames));
    }
    void process_capture(const float * input, size_t frames, float * output) {
        check(avf_audio_proc_process_capture(handle_.get(), input, frames, output));
    }

private:
    struct Deleter { void operator()(avf_audio_proc_t * p) const noexcept { avf_audio_proc_free(p); } };
    std::unique_ptr<avf_audio_proc_t, Deleter> handle_;
};

class Denoiser {
public:
    explicit Denoiser(const avf_denoiser_config_t & cfg) {
        detail::require_abi();
        avf_denoiser_t * raw = nullptr;
        check(avf_denoiser_create(&cfg, &raw));
        handle_.reset(raw);
    }
    explicit Denoiser(const std::string & model_path, int32_t threads = 1) {
        detail::require_abi();
        auto cfg = avf_denoiser_config_default();
        cfg.model_path = model_path.c_str();
        cfg.threads = threads;
        avf_denoiser_t * raw = nullptr;
        check(avf_denoiser_create(&cfg, &raw));
        handle_.reset(raw);
    }
    void reset() { check(avf_denoiser_reset(handle_.get())); }
    size_t process_pcm(const float * in_16k, size_t n_samples, float * out_16k, size_t out_cap) {
        size_t written = 0;
        check(avf_denoiser_process_pcm(handle_.get(), in_16k, n_samples, out_16k, out_cap, &written));
        return written;
    }
    size_t flush_pcm(float * out_16k, size_t out_cap) {
        size_t written = 0;
        check(avf_denoiser_flush_pcm(handle_.get(), out_16k, out_cap, &written));
        return written;
    }
    AudioBuffer denoise_offline(const float * in_16k, size_t n_samples) {
        avf_audio_buffer_t raw{};
        check(avf_denoiser_denoise_offline(handle_.get(), in_16k, n_samples, &raw));
        return AudioBuffer::from_c(&raw);
    }
    avf_denoiser_t * raw() const noexcept { return handle_.get(); }

private:
    struct Deleter { void operator()(avf_denoiser_t * p) const { avf_denoiser_free(p); } };
    std::unique_ptr<avf_denoiser_t, Deleter> handle_;
};

class VAD {
public:
    explicit VAD(const avf_vad_config_t & cfg) {
        detail::require_abi();
        avf_vad_t * raw = nullptr;
        check(avf_vad_create(&cfg, &raw));
        handle_.reset(raw);
    }
    explicit VAD(const std::string & model_path, float threshold = 0.5f) {
        detail::require_abi();
        auto cfg = avf_vad_config_default();
        cfg.model_path = model_path.c_str();
        cfg.threshold = threshold;
        avf_vad_t * raw = nullptr;
        check(avf_vad_create(&cfg, &raw));
        handle_.reset(raw);
    }
    void reset() { check(avf_vad_reset(handle_.get())); }
    bool detect(const float * samples_16k, size_t n_samples) {
        bool speech = false;
        check(avf_vad_detect(handle_.get(), samples_16k, n_samples, &speech));
        return speech;
    }
    void set_threshold(float threshold) noexcept { avf_vad_set_threshold(handle_.get(), threshold); }
    float last_probability() const noexcept { return avf_vad_last_prob(handle_.get()); }
    avf_vad_t * raw() const noexcept { return handle_.get(); }

private:
    struct Deleter { void operator()(avf_vad_t * p) const { avf_vad_free(p); } };
    std::unique_ptr<avf_vad_t, Deleter> handle_;
};

class STT {
public:
    STT(STT &&) noexcept = default;
    STT & operator=(STT &&) noexcept = default;
    explicit STT(const avf_stt_config_t & cfg) {
        detail::require_abi();
        avf_stt_t * raw = nullptr;
        check(avf_stt_create(&cfg, &raw));
        handle_.reset(raw, avf_stt_free);
    }
    explicit STT(const std::string & model_path, const std::string & language = "auto",
                 avf_backend_mode_t backend = AVF_BACKEND_AUTO) {
        detail::require_abi();
        auto cfg = avf_stt_config_default();
        cfg.model_path = model_path.c_str();
        cfg.language = language.c_str();
        cfg.backend = backend;
        avf_stt_t * raw = nullptr;
        check(avf_stt_create(&cfg, &raw));
        handle_.reset(raw, avf_stt_free);
    }
    std::string active_backend() const { return avf_stt_active_backend(handle_.get()); }
    SttResult transcribe(const float * samples_16k, size_t n_samples) {
        avf_stt_result_t raw{};
        check(avf_stt_transcribe_pcm(handle_.get(), samples_16k, n_samples, &raw));
        return SttResult::from_c(&raw);
    }
    SttResult transcribe_file(const std::string & path, Denoiser * denoiser = nullptr, VAD * vad = nullptr) {
        avf_stt_result_t raw{};
        check(avf_stt_transcribe_file(handle_.get(), path.c_str(),
                                      denoiser ? denoiser->raw() : nullptr,
                                      vad ? vad->raw() : nullptr, &raw));
        return SttResult::from_c(&raw);
    }
    void set_options(const avf_stt_runtime_options_t & options) {
        check(avf_stt_set_options(handle_.get(), &options));
    }
    std::string engine_name() const { return avf_stt_engine_name(handle_.get()); }
    avf_stt_t * raw() const noexcept { return handle_.get(); }

private:
    friend class SttStream;
    std::shared_ptr<avf_stt_t> handle_;
};

class SttStream {
public:
    explicit SttStream(const STT & stt, const avf_stt_stream_config_t & cfg = detail::checked_default(avf_stt_stream_config_default))
        : owner_(stt.handle_) {
        avf_stt_stream_t * raw = nullptr;
        check(avf_stt_stream_create(stt.raw(), &cfg, &raw));
        handle_.reset(raw);
    }
    void reset() { avf_stt_stream_reset(handle_.get()); }
    avf_stt_stream_mode_t active_mode() const { return avf_stt_stream_active_mode(handle_.get()); }
    void push_pcm(const float * samples_16k, size_t n_samples) {
        check(avf_stt_stream_push_pcm(handle_.get(), samples_16k, n_samples));
    }
    SttResult flush() {
        avf_stt_result_t raw{};
        check(avf_stt_stream_flush(handle_.get(), &raw));
        return SttResult::from_c(&raw);
    }
    avf_stt_stream_t * raw() const noexcept { return handle_.get(); }

private:
    struct Deleter { void operator()(avf_stt_stream_t * p) const { avf_stt_stream_free(p); } };
    std::shared_ptr<avf_stt_t> owner_;
    std::unique_ptr<avf_stt_stream_t, Deleter> handle_;
};

class TTS {
public:
    explicit TTS(const avf_tts_config_t & cfg) {
        detail::require_abi();
        avf_tts_t * raw = nullptr;
        check(avf_tts_create(&cfg, &raw));
        handle_.reset(raw);
    }
    explicit TTS(const std::string & model_path, const std::string & language = "en",
                 avf_backend_mode_t backend = AVF_BACKEND_AUTO) {
        detail::require_abi();
        auto cfg = avf_tts_config_default();
        cfg.model_path = model_path.c_str();
        cfg.language = language.c_str();
        cfg.backend = backend;
        avf_tts_t * raw = nullptr;
        check(avf_tts_create(&cfg, &raw));
        handle_.reset(raw);
    }
    std::string active_backend() const { return avf_tts_active_backend(handle_.get()); }
    AudioBuffer synthesize(const std::string & text) {
        avf_audio_buffer_t raw{};
        check(avf_tts_synthesize(handle_.get(), text.c_str(), &raw));
        return AudioBuffer::from_c(&raw);
    }
    using ChunkCallback = std::function<void(const float *, size_t, int32_t, int32_t, bool)>;

    void set_options(const avf_tts_runtime_options_t & options) {
        check(avf_tts_set_options(handle_.get(), &options));
    }

    void synthesize_stream(const std::string & text, const ChunkCallback & callback) {
        if (!callback) throw std::invalid_argument("Expected a TTS chunk callback");
        struct State {
            avf_tts_t * handle;
            const ChunkCallback & callback;
            std::exception_ptr error;
        };
        State state{handle_.get(), callback, {}};
        auto thunk = [](const float * pcm, size_t n, int32_t sr, int32_t index, bool last, void * data) noexcept {
            auto & state = *static_cast<State *>(data);
            if (state.error) return;
            try {
                state.callback(pcm, n, sr, index, last);
            } catch (...) {
                state.error = std::current_exception();
                avf_tts_cancel(state.handle);
            }
        };
        const auto status = avf_tts_synthesize_stream(handle_.get(), text.c_str(), thunk, &state);
        if (state.error) std::rethrow_exception(state.error);
        check(status);
    }
    void cancel() { avf_tts_cancel(handle_.get()); }
    avf_tts_t * raw() const noexcept { return handle_.get(); }

private:
    struct Deleter { void operator()(avf_tts_t * p) const { avf_tts_free(p); } };
    std::unique_ptr<avf_tts_t, Deleter> handle_;
};

class Session {
public:
    explicit Session(const avf_session_config_t & cfg) {
        detail::require_abi();
        avf_session_t * raw = nullptr;
        check(avf_session_create(&cfg, &raw));
        handle_.reset(raw);
    }
    void start() { check(avf_session_start(handle_.get())); }
    void stop() { check(avf_session_stop(handle_.get())); }
    void close() {
        auto * raw = handle_.get();
        const auto status = avf_session_destroy(&raw);
        if (!raw) handle_.release();
        check(status);
    }
    bool is_running() const { return avf_session_is_running(handle_.get()); }
    void speak(const std::string & text) { check(avf_session_speak_text(handle_.get(), text.c_str())); }
    void interrupt() { avf_session_interrupt(handle_.get()); }
    void push_capture_pcm(const float * samples_16k, size_t n) {
        check(avf_session_push_capture_pcm(handle_.get(), samples_16k, n));
    }
    float last_vad_probability() const noexcept { return avf_session_last_vad_prob(handle_.get()); }
    avf_session_t * raw() const noexcept { return handle_.get(); }

private:
    struct Deleter { void operator()(avf_session_t * p) const { (void)avf_session_destroy(&p); } };
    std::unique_ptr<avf_session_t, Deleter> handle_;
};

} // namespace avf

#endif /* ASSISTVOXFLOW_HPP */
