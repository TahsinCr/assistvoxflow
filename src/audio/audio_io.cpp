#include "assistvoxflow/assistvoxflow.h"
#include "audio/audio_internal.hpp"
#include "audio/polyphase_sinc.hpp"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

extern "C" avf_audio_stream_config_t avf_audio_stream_config_default(void) {
    avf_audio_stream_config_t cfg{};
    cfg.struct_size = sizeof(avf_audio_stream_config_t);
    cfg.mode = AVF_AUDIO_DUPLEX;
    cfg.capture_device_index = -1;
    cfg.playback_device_index = -1;
    cfg.capture_sample_rate = 16000;
    cfg.capture_channels = 1;
    cfg.playback_sample_rate = 48000;
    cfg.playback_channels = 1;
    cfg.period_size_ms = 10;
    cfg.ring_buffer_ms = 500;
    cfg.resample_quality = AVF_RESAMPLE_SINC;
    cfg.on_capture = nullptr;
    cfg.user_data = nullptr;
    cfg.on_device_event = nullptr;
    return cfg;
}

#ifdef AVF_HAS_AUDIO_IO

#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

namespace {

bool wav_data_is_complete(ma_decoder & decoder) {
    auto & wav = static_cast<ma_wav *>(decoder.pBackend)->dr;
    if (wav.container != ma_dr_wav_container_riff && wav.container != ma_dr_wav_container_rifx) {
        return true;
    }

    // Miniaudio clamps the data size to EOF. Read the original RIFF data
    // size from the same file and restore the decoder's initial position.
    ma_uint8 size[4];
    if (wav.dataChunkDataPos < sizeof(size) ||
        !ma_dr_wav__seek_from_start(wav.onSeek, wav.dataChunkDataPos - sizeof(size), wav.pUserData)) {
        return false;
    }
    const auto read = wav.onRead(wav.pUserData, size, sizeof(size));
    if (!ma_dr_wav__seek_from_start(wav.onSeek, wav.dataChunkDataPos, wav.pUserData) ||
        read != sizeof(size)) {
        return false;
    }
    if (wav.container == ma_dr_wav_container_rifx) std::reverse(std::begin(size), std::end(size));
    const auto declared = ma_dr_wav_bytes_to_u32(size);
    return declared == std::numeric_limits<ma_uint32>::max() || declared <= wav.dataChunkDataSize;
}

int64_t playback_clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool audio_ring_capacity(int32_t sample_rate, int32_t channels, int32_t duration_ms,
                         ma_uint32 fallback_frames, ma_uint32 & capacity_frames) {
    // Miniaudio reserves the high offset bit for wraparound and aligns the buffer.
    constexpr uint64_t max_bytes = std::numeric_limits<int32_t>::max() - (MA_SIMD_ALIGNMENT - 1);
    const uint64_t bytes_per_frame = static_cast<uint64_t>(channels) * sizeof(float);
    const uint64_t requested_frames =
        static_cast<uint64_t>(sample_rate) * static_cast<uint64_t>(duration_ms) / 1000;
    const uint64_t frames = requested_frames == 0 ? fallback_frames : requested_frames;
    if (frames > max_bytes / bytes_per_frame) {
        return false;
    }
    capacity_frames = static_cast<ma_uint32>(frames);
    return true;
}

inline size_t avf_rb_write_f32(ma_pcm_rb * rb, const float * src, size_t frames, ma_uint32 channels) {
    const size_t capacity = ma_pcm_rb_get_subbuffer_size(rb);
    size_t total_written = 0;
    while (total_written < frames) {
        // Miniaudio converts the request to bytes before applying its ring limits.
        ma_uint32 to_write = static_cast<ma_uint32>((std::min)(frames - total_written, capacity));
        void * dst_ptr = nullptr;
        if (ma_pcm_rb_acquire_write(rb, &to_write, &dst_ptr) != MA_SUCCESS || to_write == 0) {
            break;
        }
        std::memcpy(dst_ptr,
                    src + total_written * channels,
                    static_cast<size_t>(to_write) * channels * sizeof(float));
        ma_pcm_rb_commit_write(rb, to_write);
        total_written += to_write;
    }
    return total_written;
}

inline size_t avf_rb_read_f32(ma_pcm_rb * rb, float * dst, size_t max_frames, ma_uint32 channels) {
    const size_t capacity = ma_pcm_rb_get_subbuffer_size(rb);
    size_t total_read = 0;
    while (total_read < max_frames) {
        ma_uint32 to_read = static_cast<ma_uint32>((std::min)(max_frames - total_read, capacity));
        void * src_ptr = nullptr;
        if (ma_pcm_rb_acquire_read(rb, &to_read, &src_ptr) != MA_SUCCESS || to_read == 0) {
            break;
        }
        std::memcpy(dst + total_read * channels,
                    src_ptr,
                    static_cast<size_t>(to_read) * channels * sizeof(float));
        ma_pcm_rb_commit_read(rb, to_read);
        total_read += to_read;
    }
    return total_read;
}

inline uint64_t avf_rb_drain_consumer(ma_pcm_rb * rb) {
    uint64_t discarded = 0;
    for (;;) {
        ma_uint32 avail = ma_pcm_rb_available_read(rb);
        if (avail == 0) break;
        void * ptr = nullptr;
        if (ma_pcm_rb_acquire_read(rb, &avail, &ptr) != MA_SUCCESS || avail == 0) break;
        ma_pcm_rb_commit_read(rb, avail);
        discarded += avail;
    }
    return discarded;
}

} // namespace

struct avf_resampler {
    ma_data_converter converter{};
    bool use_polyphase_sinc = false;
    assistvoxflow::audio::PolyphaseSincResampler sinc;
    int32_t in_channels = 1;
    int32_t out_channels = 1;
};

struct avf_audio_stream {
    ma_context context{};
    ma_device device{};
    bool context_init = false;
    bool device_init = false;

    avf_audio_mode_t mode = AVF_AUDIO_DUPLEX;
    int32_t capture_sample_rate = 16000;
    int32_t capture_channels = 1;
    int32_t playback_sample_rate = 48000;
    int32_t playback_channels = 1;

    ma_pcm_rb capture_rb{};
    ma_pcm_rb playback_rb{};
    ma_pcm_rb render_tap_rb{};
    bool capture_rb_init = false;
    bool playback_rb_init = false;
    bool render_tap_rb_init = false;

    bool has_duplex_cap_converter = false;
    bool use_duplex_cap_sinc = false;
    ma_data_converter duplex_cap_converter{};
    assistvoxflow::audio::PolyphaseSincResampler duplex_cap_sinc;
    std::vector<float> duplex_cap_scratch;

    avf_audio_capture_callback_t on_capture = nullptr;
    void * user_data = nullptr;
    avf_device_event_callback_t on_device_event = nullptr;
    int32_t capture_device_index = -1;
    int32_t playback_device_index = -1;

    std::atomic<bool> running{false};
    std::mutex device_control_mutex;
    std::mutex playback_writer_mutex;
    bool playback_callback_enabled = false;
    std::atomic<uint64_t> playback_clear_requested{0};
    std::atomic<uint64_t> playback_clear_completed{0};
    std::atomic<bool> playback_active{false};
    std::atomic<bool> playback_expected{false};
    int64_t playback_tail_ns = 0;
    std::atomic<int64_t> playback_tail_deadline{0};

    std::atomic<uint64_t> capture_input_frames{0};
    std::atomic<uint64_t> capture_input_frames_dropped{0};
    std::atomic<uint64_t> capture_output_frames{0};
    std::atomic<uint64_t> capture_ring_frames_dropped{0};
    std::atomic<uint64_t> render_frames_dropped{0};
    std::atomic<uint64_t> playback_frames_written{0};
    std::atomic<uint64_t> playback_frames_rendered{0};
    std::atomic<uint64_t> playback_frames_discarded{0};
    std::atomic<uint64_t> playback_underrun_frames{0};
    std::atomic<uint64_t> capture_resampler_errors{0};
};

static void acknowledge_playback_clear(avf_audio_stream_t & stream) {
    const auto requested = stream.playback_clear_requested.load(std::memory_order_acquire);
    if (requested == stream.playback_clear_completed.load(std::memory_order_relaxed)) return;
    stream.playback_frames_discarded.fetch_add(avf_rb_drain_consumer(&stream.playback_rb), std::memory_order_relaxed);
    stream.playback_active.store(false, std::memory_order_relaxed);
    stream.playback_clear_completed.store(requested, std::memory_order_release);
}

static void avf_audio_data_callback(ma_device * pDevice,
                                    void * pOutput,
                                    const void * pInput,
                                    ma_uint32 frameCount) {
    auto * stream = static_cast<avf_audio_stream *>(pDevice->pUserData);
    if (!stream) return;

    if ((stream->mode == AVF_AUDIO_CAPTURE || stream->mode == AVF_AUDIO_DUPLEX) && pInput) {
        const float * cap_ptr = static_cast<const float *>(pInput);
        size_t cap_frames = frameCount;
        stream->capture_input_frames.fetch_add(frameCount, std::memory_order_relaxed);

        const auto deliver_capture = [&](const float * samples, size_t frames) {
            stream->capture_output_frames.fetch_add(frames, std::memory_order_relaxed);
            if (stream->on_capture) {
                stream->on_capture(samples, frames, stream->capture_sample_rate,
                                   stream->capture_channels, stream->user_data);
            } else if (stream->capture_rb_init) {
                const size_t written = avf_rb_write_f32(&stream->capture_rb, samples, frames,
                                                        static_cast<ma_uint32>(stream->capture_channels));
                if (written < frames) {
                    stream->capture_ring_frames_dropped.fetch_add(frames - written, std::memory_order_relaxed);
                }
            }
        };
        if (stream->use_duplex_cap_sinc) {
            const size_t cap = stream->duplex_cap_scratch.size() /
                               static_cast<size_t>(stream->capture_channels);
            const size_t consumed = stream->duplex_cap_sinc.process_capture(
                cap_ptr, frameCount, stream->duplex_cap_scratch.data(), cap, deliver_capture);
            if (consumed < frameCount) {
                stream->capture_resampler_errors.fetch_add(1, std::memory_order_relaxed);
                stream->capture_input_frames_dropped.fetch_add(frameCount - consumed, std::memory_order_relaxed);
            }
            cap_frames = 0;
        } else if (stream->has_duplex_cap_converter) {
            ma_uint64 in_f = frameCount;
            ma_uint64 out_f = stream->duplex_cap_scratch.size() /
                              static_cast<size_t>(stream->capture_channels);
            if (ma_data_converter_process_pcm_frames(&stream->duplex_cap_converter,
                                                     pInput,
                                                     &in_f,
                                                     stream->duplex_cap_scratch.data(),
                                                     &out_f) == MA_SUCCESS) {
                if (in_f < frameCount) {
                    stream->capture_input_frames_dropped.fetch_add(frameCount - in_f, std::memory_order_relaxed);
                    stream->capture_resampler_errors.fetch_add(1, std::memory_order_relaxed);
                }
                cap_ptr = stream->duplex_cap_scratch.data();
                cap_frames = static_cast<size_t>(out_f);
            } else {
                stream->capture_resampler_errors.fetch_add(1, std::memory_order_relaxed);
                stream->capture_input_frames_dropped.fetch_add(frameCount, std::memory_order_relaxed);
                cap_frames = 0;
            }
        }

        if (cap_frames > 0) {
            deliver_capture(cap_ptr, cap_frames);
        }
    }

    if ((stream->mode == AVF_AUDIO_PLAYBACK || stream->mode == AVF_AUDIO_DUPLEX) && pOutput) {
        float * out_ptr = static_cast<float *>(pOutput);
        if (stream->playback_rb_init) {
            acknowledge_playback_clear(*stream);
            const size_t read_frames = avf_rb_read_f32(&stream->playback_rb,
                                                       out_ptr,
                                                       frameCount,
                                                       static_cast<ma_uint32>(stream->playback_channels));
            if (read_frames > 0) {
                stream->playback_active.store(true, std::memory_order_relaxed);
                stream->playback_frames_rendered.fetch_add(read_frames, std::memory_order_relaxed);
                if (stream->playback_tail_ns > 0) {
                    stream->playback_tail_deadline.store(
                        playback_clock_ns() + stream->playback_tail_ns, std::memory_order_relaxed);
                }
            }
            if (read_frames < frameCount) {
                if (stream->playback_expected.load(std::memory_order_acquire) &&
                    stream->playback_active.load(std::memory_order_relaxed)) {
                    stream->playback_underrun_frames.fetch_add(frameCount - read_frames, std::memory_order_relaxed);
                } else if (read_frames == 0) {
                    stream->playback_active.store(false, std::memory_order_relaxed);
                }
                const size_t rem_samples =
                    (static_cast<size_t>(frameCount) - read_frames) *
                    static_cast<size_t>(stream->playback_channels);
                std::memset(out_ptr + read_frames * static_cast<size_t>(stream->playback_channels),
                            0,
                            rem_samples * sizeof(float));
            }
        } else {
            std::memset(out_ptr,
                        0,
                        static_cast<size_t>(frameCount) *
                            static_cast<size_t>(stream->playback_channels) * sizeof(float));
        }
        if (stream->render_tap_rb_init && frameCount > 0) {
            const size_t tap_written = avf_rb_write_f32(&stream->render_tap_rb,
                                                        out_ptr,
                                                        frameCount,
                                                        static_cast<ma_uint32>(stream->playback_channels));
            if (tap_written < frameCount) {
                stream->render_frames_dropped.fetch_add(frameCount - tap_written, std::memory_order_relaxed);
            }
        }
    }
}

extern "C" {

avf_resampler_config_t avf_resampler_config_default(void) {
    avf_resampler_config_t cfg{};
    cfg.struct_size = sizeof(avf_resampler_config_t);
    cfg.in_sample_rate = 48000;
    cfg.out_sample_rate = 16000;
    cfg.in_channels = 1;
    cfg.out_channels = 1;
    cfg.quality = AVF_RESAMPLE_LINEAR;
    return cfg;
}

avf_status_t avf_resampler_create(const avf_resampler_config_t * config,
                                  avf_resampler_t ** out_resampler) try {
    if (!config || !out_resampler || config->struct_size < sizeof(avf_resampler_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid resampler config or output pointer");
    }
    if (config->in_sample_rate <= 0 || config->out_sample_rate <= 0 ||
        config->in_channels <= 0 || config->out_channels <= 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Sample rates and channels must be positive");
    }
    if (config->quality != AVF_RESAMPLE_LINEAR && config->quality != AVF_RESAMPLE_SINC) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid resampling quality");
    }
    assistvoxflow::core::clear_last_error();

    auto r = std::make_unique<avf_resampler>();
    r->in_channels = config->in_channels;
    r->out_channels = config->out_channels;

    if (config->quality == AVF_RESAMPLE_SINC && config->in_channels == config->out_channels) {
        if (!r->sinc.init(config->in_sample_rate, config->out_sample_rate, config->in_channels)) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize polyphase sinc resampler");
        }
        r->use_polyphase_sinc = true;
    } else {
        ma_data_converter_config dc_cfg = ma_data_converter_config_init(
            ma_format_f32,
            ma_format_f32,
            static_cast<ma_uint32>(config->in_channels),
            static_cast<ma_uint32>(config->out_channels),
            static_cast<ma_uint32>(config->in_sample_rate),
            static_cast<ma_uint32>(config->out_sample_rate));
        dc_cfg.resampling.algorithm = ma_resample_algorithm_linear;
        dc_cfg.resampling.linear.lpfOrder = (config->quality == AVF_RESAMPLE_SINC) ? 8 : 2;

        if (ma_data_converter_init(&dc_cfg, nullptr, &r->converter) != MA_SUCCESS) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize miniaudio data converter");
        }
    }

    *out_resampler = r.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}
void avf_resampler_free(avf_resampler_t * resampler) {
    if (!resampler) return;
    if (!resampler->use_polyphase_sinc) {
        ma_data_converter_uninit(&resampler->converter, nullptr);
    }
    delete resampler;
}

void avf_resampler_reset(avf_resampler_t * resampler) {
    if (!resampler) return;
    if (resampler->use_polyphase_sinc) {
        resampler->sinc.reset();
    } else {
        ma_data_converter_reset(&resampler->converter);
    }
}

avf_status_t avf_resampler_process(avf_resampler_t * resampler,
                                   const float * in_f32,
                                   size_t in_frames,
                                   float * out_f32,
                                   size_t out_frames_capacity,
                                   size_t * out_frames_written) {
    if (out_frames_written) *out_frames_written = 0;
    if (!resampler || !in_f32 || !out_f32 || !out_frames_written) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_resampler_process");
    }
    const auto channels = static_cast<size_t>(resampler->in_channels);
    if (in_frames > std::numeric_limits<size_t>::max() / sizeof(float) / channels) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Resampler input exceeds the sample count limit");
    }
    assistvoxflow::core::clear_last_error();

    if (resampler->use_polyphase_sinc) {
        if (resampler->sinc.output_frames_for(in_frames) > out_frames_capacity) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Insufficient sinc resampler output capacity");
        }
        if (!assistvoxflow::core::valid_speech_pcm(in_f32, in_frames * channels)) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Resampler PCM must be finite and within [-16, 16]");
        }
        *out_frames_written = resampler->sinc.process(in_f32, in_frames, out_f32, out_frames_capacity);
        return AVF_OK;
    }

    ma_uint64 in_f = static_cast<ma_uint64>(in_frames);
    ma_uint64 out_f = static_cast<ma_uint64>(out_frames_capacity);
    ma_uint64 expected = 0;
    ma_uint64 consumed_at_capacity = 0;
    if (in_f > std::numeric_limits<ma_uint64>::max() / std::numeric_limits<ma_uint32>::max() ||
        ma_data_converter_get_expected_output_frame_count(&resampler->converter, in_f, &expected) != MA_SUCCESS ||
        out_f < expected ||
        (out_f == expected &&
         (ma_data_converter_get_required_input_frame_count(&resampler->converter, expected, &consumed_at_capacity) != MA_SUCCESS ||
          consumed_at_capacity < in_f))) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Insufficient linear resampler output capacity");
    }
    if (!assistvoxflow::core::valid_speech_pcm(in_f32, in_frames * channels)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Resampler PCM must be finite and within [-16, 16]");
    }
    if (ma_data_converter_process_pcm_frames(&resampler->converter,
                                             in_f32,
                                             &in_f,
                                             out_f32,
                                             &out_f) != MA_SUCCESS) {
        *out_frames_written = 0;
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Resampling failed");
    }
    *out_frames_written = static_cast<size_t>(out_f);
    if (in_f < static_cast<ma_uint64>(in_frames)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG,
                                         "Insufficient linear resampler output capacity to consume all input frames");
    }
    return AVF_OK;
}

avf_status_t avf_resampler_flush(avf_resampler_t * resampler, float * out_f32,
                                 size_t out_frames_capacity, size_t * out_frames_written) {
    if (!resampler || !out_f32 || !out_frames_written) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid resampler flush arguments");
    }
    *out_frames_written = 0;
    if (resampler->use_polyphase_sinc) {
        if (resampler->sinc.output_frames_for(0, true) > out_frames_capacity) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Insufficient sinc resampler flush capacity");
        }
        *out_frames_written = resampler->sinc.process(nullptr, 0, out_f32, out_frames_capacity, true);
    } else {
        ma_data_converter_reset(&resampler->converter);
    }
    assistvoxflow::core::clear_last_error();
    return AVF_OK;
}

avf_status_t avf_audio_list_devices(bool capture,
                                    avf_audio_device_info_t * out_devices,
                                    size_t max_devices,
                                    size_t * out_count) {
    if (!out_count) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "out_count must not be NULL");
    }
    assistvoxflow::core::clear_last_error();

    ma_context ctx{};
    if (ma_context_init(nullptr, 0, nullptr, &ctx) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize miniaudio context");
    }

    ma_device_info * playback_infos = nullptr;
    ma_uint32 playback_count = 0;
    ma_device_info * capture_infos = nullptr;
    ma_uint32 capture_count = 0;
    if (ma_context_get_devices(&ctx, &playback_infos, &playback_count,
                               &capture_infos, &capture_count) != MA_SUCCESS) {
        ma_context_uninit(&ctx);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to enumerate audio devices");
    }

    const ma_device_info * infos = capture ? capture_infos : playback_infos;
    const ma_uint32 count = capture ? capture_count : playback_count;
    *out_count = static_cast<size_t>(count);

    if (out_devices && max_devices > 0 && infos) {
        const size_t n = (static_cast<size_t>(count) < max_devices) ? static_cast<size_t>(count) : max_devices;
        for (size_t i = 0; i < n; ++i) {
            std::memset(&out_devices[i], 0, sizeof(avf_audio_device_info_t));
            out_devices[i].index = static_cast<int32_t>(i);
            out_devices[i].is_capture = capture;
            out_devices[i].is_playback = !capture;
            out_devices[i].is_default = (infos[i].isDefault == MA_TRUE);
            std::string dev_lower(infos[i].name);
            for (char & c : dev_lower) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            const bool looks_loopback = capture && (
                dev_lower.find("monitor of ") != std::string::npos ||
                dev_lower.find(".monitor") != std::string::npos ||
                dev_lower.find("loopback") != std::string::npos ||
                dev_lower.find("stereo mix") != std::string::npos ||
                dev_lower.find("what u hear") != std::string::npos ||
                dev_lower.find("wave out mix") != std::string::npos ||
                dev_lower.find("blackhole") != std::string::npos ||
                dev_lower.find("vb-cable") != std::string::npos ||
                dev_lower.find("soundflower") != std::string::npos);
            out_devices[i].is_loopback = looks_loopback;
            std::snprintf(out_devices[i].name, sizeof(out_devices[i].name), "%s", infos[i].name);
        }
    }

    ma_context_uninit(&ctx);
    return AVF_OK;
}

avf_status_t avf_audio_load_file(const char * path,
                                 int32_t target_sample_rate,
                                 int32_t target_channels,
                                 avf_audio_buffer_t * out_audio) {
    if (!path || !out_audio || target_sample_rate < 0 || target_channels < 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_audio_load_file");
    }
    assistvoxflow::core::clear_last_error();
    std::memset(out_audio, 0, sizeof(*out_audio));

    ma_decoder_config dec_cfg = ma_decoder_config_init(
        ma_format_f32,
        static_cast<ma_uint32>(target_channels),
        0);

    ma_decoder decoder{};
    if (ma_decoder_init_file(path, &dec_cfg, &decoder) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Failed to open audio file");
    }

    const auto uninit = [](ma_decoder * value) { ma_decoder_uninit(value); };
    const std::unique_ptr<ma_decoder, decltype(uninit)> decoder_guard(&decoder, uninit);
    if (decoder.pBackendVTable == &g_ma_decoding_backend_vtable_wav && !wav_data_is_complete(decoder)) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "WAV ended before its declared data size");
    }
    try {
        const ma_uint32 ch = decoder.outputChannels;
        const ma_uint32 sr = decoder.outputSampleRate;
        constexpr auto max_format_value = static_cast<ma_uint32>(std::numeric_limits<int32_t>::max());
        if (ch == 0 || ch > max_format_value || sr == 0 || sr > max_format_value) {
            return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Invalid decoded audio format");
        }
        ma_uint64 declared_frames = 0;
        // Use counts that the decoder already read from the file headers.
        if (decoder.pBackendVTable == &g_ma_decoding_backend_vtable_wav ||
            decoder.pBackendVTable == &g_ma_decoding_backend_vtable_flac) {
            ma_decoder_get_length_in_pcm_frames(&decoder, &declared_frames);
        }
#ifdef MA_HAS_MP3
        if (decoder.pBackendVTable == &g_ma_decoding_backend_vtable_mp3) {
            auto & mp3 = static_cast<ma_mp3 *>(decoder.pBackend)->dr;
            if (mp3.totalPCMFrameCount != MA_UINT64_MAX) {
                declared_frames = ma_dr_mp3_get_pcm_frame_count(&mp3);
            }
        }
#endif

        std::unique_ptr<float, decltype(&std::free)> pcm(nullptr, std::free);
        size_t size = 0;
        size_t capacity = 0;
        const auto reserve_tail = [&](size_t count) {
            constexpr size_t max_samples = std::numeric_limits<size_t>::max() / sizeof(float);
            if (count > max_samples - size) throw std::length_error("Decoded PCM exceeds audio buffer size");
            const size_t total = size + count;
            if (total > capacity) {
                const size_t grown = capacity + std::min(capacity / 2, max_samples - capacity);
                const size_t next = std::max(total, grown);
                auto * previous = pcm.release();
                auto * buffer = static_cast<float *>(std::realloc(previous, next * sizeof(float)));
                if (!buffer) {
                    pcm.reset(previous);
                    throw std::bad_alloc();
                }
                pcm.reset(buffer);
                capacity = next;
            }
        };
        constexpr ma_uint64 kChunkFrames = 4096;
        std::vector<float> tmp(static_cast<size_t>(kChunkFrames) * ch);
        ma_uint64 decoded_frames = 0;
        const bool resample = target_sample_rate > 0 && static_cast<ma_uint32>(target_sample_rate) != sr;
        assistvoxflow::audio::PolyphaseSincResampler sinc;
        if (resample && !sinc.init(static_cast<int32_t>(sr), target_sample_rate, static_cast<int32_t>(ch))) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Could not initialize file resampler");
        }
        const auto append_resampled = [&](const float * input, size_t frames, bool final) {
            const auto needed = sinc.output_frames_for(frames, final);
            if (needed > std::numeric_limits<size_t>::max() / ch) {
                throw std::length_error("Resampled PCM exceeds audio buffer size");
            }
            reserve_tail(needed * ch);
            float unused = 0.0f;
            auto * dst = needed == 0 ? &unused : pcm.get() + size;
            const auto written = sinc.process(input, frames, dst, needed, final);
            size += written * ch;
        };
        for (;;) {
            ma_uint64 frames_read = 0;
            // Reuse owned output space when available. Scratch handles the
            // growth boundary so an EOF probe cannot grow the output buffer.
            const bool direct = !resample && capacity - size >= tmp.size();
            float * decode_target = direct ? pcm.get() + size : tmp.data();
            const ma_result res = ma_decoder_read_pcm_frames(&decoder, decode_target, kChunkFrames, &frames_read);
            if (res != MA_AT_END && (res != MA_SUCCESS || frames_read == 0)) {
                return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Failed while decoding audio file");
            }
            if (frames_read > 0) {
                decoded_frames += frames_read;
                if (resample) append_resampled(tmp.data(), static_cast<size_t>(frames_read), false);
                else if (direct) size += static_cast<size_t>(frames_read) * ch;
                else {
                    const size_t count = static_cast<size_t>(frames_read) * ch;
                    reserve_tail(count);
                    std::memcpy(pcm.get() + size, tmp.data(), count * sizeof(float));
                    size += count;
                }
            }
            if (res == MA_AT_END) break;
        }

        if (decoded_frames < declared_frames) {
            return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Audio ended before its declared frame count");
        }
        if (resample && decoded_frames != 0) append_resampled(nullptr, 0, true);
        if (size == 0) {
            return AVF_OK;
        }

        out_audio->samples = pcm.release();
        out_audio->n_samples = size;
        out_audio->sample_rate = resample ? target_sample_rate : static_cast<int32_t>(sr);
        out_audio->channels = static_cast<int32_t>(ch);
        out_audio->duration_s = static_cast<float>(size / ch) / static_cast<float>(out_audio->sample_rate);
        return AVF_OK;
    } catch (const std::exception & error) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, error.what());
    }
}

avf_status_t avf_audio_save_wav(const char * path,
                                const avf_audio_buffer_t * audio) {
    if (!path || !audio || (!audio->samples && audio->n_samples > 0) ||
        audio->sample_rate <= 0 || audio->channels <= 0 ||
        audio->n_samples % static_cast<size_t>(audio->channels) != 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_audio_save_wav");
    }
    assistvoxflow::core::clear_last_error();

    ma_encoder_config enc_cfg = ma_encoder_config_init(
        ma_encoding_format_wav,
        ma_format_f32,
        static_cast<ma_uint32>(audio->channels),
        static_cast<ma_uint32>(audio->sample_rate));

    ma_encoder encoder{};
    if (ma_encoder_init_file(path, &enc_cfg, &encoder) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Failed to open WAV file for writing");
    }

    const ma_uint64 total_frames =
        static_cast<ma_uint64>(audio->n_samples) / static_cast<ma_uint64>(audio->channels);
    ma_uint64 frames_written = 0;
    const ma_result res = ma_encoder_write_pcm_frames(&encoder, audio->samples, total_frames, &frames_written);
    ma_encoder_uninit(&encoder);

    if (res != MA_SUCCESS || frames_written != total_frames) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to write all PCM frames to WAV");
    }
    return AVF_OK;
}

avf_status_t avf_audio_stream_create(const avf_audio_stream_config_t * config,
                                     avf_audio_stream_t ** out_stream) try {
    if (!config || !out_stream || config->struct_size < sizeof(avf_audio_stream_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid stream config or output pointer");
    }
    if (config->mode != AVF_AUDIO_CAPTURE && config->mode != AVF_AUDIO_PLAYBACK &&
        config->mode != AVF_AUDIO_DUPLEX) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid audio stream mode");
    }
    if (config->resample_quality != AVF_RESAMPLE_LINEAR &&
        config->resample_quality != AVF_RESAMPLE_SINC) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid resampling quality");
    }
    if (config->capture_sample_rate <= 0 || config->capture_channels <= 0 ||
        config->playback_sample_rate < 0 || config->playback_channels <= 0 ||
        config->period_size_ms <= 0 || config->ring_buffer_ms <= 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid sample rates, channels, or buffer sizes");
    }
    const int32_t playback_sample_rate =
        config->playback_sample_rate == 0 ? config->capture_sample_rate : config->playback_sample_rate;
    ma_uint32 capture_ring_frames = 0;
    ma_uint32 playback_ring_frames = 0;
    if (config->mode != AVF_AUDIO_PLAYBACK && !config->on_capture &&
        !audio_ring_capacity(config->capture_sample_rate, config->capture_channels,
                             config->ring_buffer_ms, 1600, capture_ring_frames)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Capture ring buffer exceeds the supported byte capacity");
    }
    if (config->mode != AVF_AUDIO_CAPTURE &&
        !audio_ring_capacity(playback_sample_rate, config->playback_channels,
                             config->ring_buffer_ms, 4800, playback_ring_frames)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Playback ring buffer exceeds the supported byte capacity");
    }
    assistvoxflow::core::clear_last_error();

    std::unique_ptr<avf_audio_stream_t, decltype(&avf_audio_stream_free)> stream(new avf_audio_stream_t(), avf_audio_stream_free);
    stream->mode = config->mode;
    stream->capture_sample_rate = config->capture_sample_rate;
    stream->capture_channels = config->capture_channels;
    stream->playback_sample_rate = playback_sample_rate;
    stream->playback_channels = config->playback_channels;
    stream->on_capture = config->on_capture;
    stream->user_data = config->user_data;
    if (config->struct_size >= sizeof(avf_audio_stream_config_t)) {
        stream->on_device_event = config->on_device_event;
    }
    stream->capture_device_index = config->capture_device_index;
    stream->playback_device_index = config->playback_device_index;

    if (ma_context_init(nullptr, 0, nullptr, &stream->context) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize miniaudio context");
    }
    stream->context_init = true;

    ma_device_info * pb_infos = nullptr;
    ma_uint32 pb_count = 0;
    ma_device_info * cap_infos = nullptr;
    ma_uint32 cap_count = 0;
    if (config->capture_device_index >= 0 || config->playback_device_index >= 0) {
        if (ma_context_get_devices(&stream->context, &pb_infos, &pb_count,
                                   &cap_infos, &cap_count) != MA_SUCCESS) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to query audio devices");
        }
    }

    ma_device_type dev_type = ma_device_type_duplex;
    if (config->mode == AVF_AUDIO_CAPTURE) dev_type = ma_device_type_capture;
    else if (config->mode == AVF_AUDIO_PLAYBACK) dev_type = ma_device_type_playback;

    ma_device_config dev_cfg = ma_device_config_init(dev_type);
    dev_cfg.periodSizeInMilliseconds = static_cast<ma_uint32>(config->period_size_ms);
    dev_cfg.dataCallback = avf_audio_data_callback;
    dev_cfg.notificationCallback = [](const ma_device_notification * pNotification) {
        if (!pNotification || !pNotification->pDevice) return;
        auto * st = static_cast<avf_audio_stream *>(pNotification->pDevice->pUserData);
        if (!st || !st->on_device_event) return;
        avf_device_event_t ev{};
        ev.struct_size = sizeof(ev);
        ev.timestamp_ms = playback_clock_ns() / 1000000;
        ev.is_capture = (st->mode != AVF_AUDIO_PLAYBACK);
        ev.device_index = ev.is_capture ? st->capture_device_index : st->playback_device_index;
        switch (pNotification->type) {
            case ma_device_notification_type_started:
                ev.type = AVF_DEVICE_EVENT_STARTED;
                break;
            case ma_device_notification_type_stopped:
                ev.type = AVF_DEVICE_EVENT_DISCONNECTED;
                break;
            case ma_device_notification_type_rerouted:
                ev.type = AVF_DEVICE_EVENT_REROUTED;
                break;
            case ma_device_notification_type_interruption_began:
                ev.type = AVF_DEVICE_EVENT_INTERRUPTED;
                break;
            case ma_device_notification_type_interruption_ended:
                ev.type = AVF_DEVICE_EVENT_RESUMED;
                break;
            default:
                return;
        }
        st->on_device_event(&ev, st->user_data);
    };
    dev_cfg.pUserData = stream.get();
    dev_cfg.resampling.algorithm = ma_resample_algorithm_linear;
    dev_cfg.resampling.linear.lpfOrder = (config->resample_quality == AVF_RESAMPLE_SINC) ? 8 : 2;

    if (config->mode == AVF_AUDIO_CAPTURE) {
        dev_cfg.sampleRate = static_cast<ma_uint32>(stream->capture_sample_rate);
    } else if (config->mode == AVF_AUDIO_PLAYBACK) {
        dev_cfg.sampleRate = static_cast<ma_uint32>(stream->playback_sample_rate);
    } else {
        // Duplex: run callback at playback rate for full-bandwidth TTS, and
        // convert capture down to capture_sample_rate if they differ.
        dev_cfg.sampleRate = static_cast<ma_uint32>(stream->playback_sample_rate);
    }

    if (config->mode == AVF_AUDIO_CAPTURE || config->mode == AVF_AUDIO_DUPLEX) {
        dev_cfg.capture.format = ma_format_f32;
        dev_cfg.capture.channels = static_cast<ma_uint32>(stream->capture_channels);
        if (config->capture_device_index >= 0) {
            if (static_cast<ma_uint32>(config->capture_device_index) >= cap_count) {
                return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Capture device index out of range");
            }
            dev_cfg.capture.pDeviceID = &cap_infos[config->capture_device_index].id;
        }
        if (!stream->on_capture) {
            if (ma_pcm_rb_init(ma_format_f32,
                               static_cast<ma_uint32>(stream->capture_channels),
                               capture_ring_frames,
                               nullptr, nullptr, &stream->capture_rb) != MA_SUCCESS) {
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to init capture ring buffer");
            }
            stream->capture_rb_init = true;
        }
        if (config->mode == AVF_AUDIO_DUPLEX &&
            stream->playback_sample_rate != stream->capture_sample_rate) {
            if (config->resample_quality == AVF_RESAMPLE_SINC) {
                if (!stream->duplex_cap_sinc.init(stream->playback_sample_rate,
                                                  stream->capture_sample_rate,
                                                  stream->capture_channels)) {
                    return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to init duplex capture sinc resampler");
                }
                stream->use_duplex_cap_sinc = true;
            } else {
                ma_data_converter_config dc_cfg = ma_data_converter_config_init(
                    ma_format_f32,
                    ma_format_f32,
                    static_cast<ma_uint32>(stream->capture_channels),
                    static_cast<ma_uint32>(stream->capture_channels),
                    static_cast<ma_uint32>(stream->playback_sample_rate),
                    static_cast<ma_uint32>(stream->capture_sample_rate));
                dc_cfg.resampling.algorithm = dev_cfg.resampling.algorithm;
                if (ma_data_converter_init(&dc_cfg, nullptr, &stream->duplex_cap_converter) != MA_SUCCESS) {
                    return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to init duplex capture resampler");
                }
                stream->has_duplex_cap_converter = true;
            }
            // Pre-allocate scratch for up to 200ms capture callback bursts (zero RT allocs).
            const size_t scratch_frames = static_cast<size_t>(stream->capture_sample_rate) / 5 + 256;
            stream->duplex_cap_scratch.resize(scratch_frames * static_cast<size_t>(stream->capture_channels));
        }
    }

    if (config->mode == AVF_AUDIO_PLAYBACK || config->mode == AVF_AUDIO_DUPLEX) {
        dev_cfg.playback.format = ma_format_f32;
        dev_cfg.playback.channels = static_cast<ma_uint32>(stream->playback_channels);
        if (config->playback_device_index >= 0) {
            if (static_cast<ma_uint32>(config->playback_device_index) >= pb_count) {
                return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, "Playback device index out of range");
            }
            dev_cfg.playback.pDeviceID = &pb_infos[config->playback_device_index].id;
        }
        if (ma_pcm_rb_init(ma_format_f32,
                           static_cast<ma_uint32>(stream->playback_channels),
                           playback_ring_frames,
                           nullptr, nullptr, &stream->playback_rb) != MA_SUCCESS) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to init playback ring buffer");
        }
        stream->playback_rb_init = true;
        if (ma_pcm_rb_init(ma_format_f32,
                           static_cast<ma_uint32>(stream->playback_channels),
                           playback_ring_frames,
                           nullptr, nullptr, &stream->render_tap_rb) == MA_SUCCESS) {
            stream->render_tap_rb_init = true;
        }
    }

    if (ma_device_init(&stream->context, &dev_cfg, &stream->device) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize miniaudio device");
    }
    stream->device_init = true;
    if (stream->playback_rb_init && stream->device.playback.internalSampleRate != 0) {
        const auto & playback = stream->device.playback;
        const double period_ns = 1.0e9 * playback.internalPeriodSizeInFrames / playback.internalSampleRate;
        stream->playback_tail_ns = static_cast<int64_t>(std::min(1.0e9, period_ns * playback.internalPeriods));
    }

    *out_stream = stream.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}
void avf_audio_stream_free(avf_audio_stream_t * stream) {
    if (!stream) return;
    if (stream->device_init) {
        if (stream->running.load(std::memory_order_acquire)) {
            ma_device_stop(&stream->device);
            stream->running.store(false, std::memory_order_release);
        }
        ma_device_uninit(&stream->device);
    }
    if (stream->has_duplex_cap_converter) {
        ma_data_converter_uninit(&stream->duplex_cap_converter, nullptr);
    }
    if (stream->capture_rb_init) {
        ma_pcm_rb_uninit(&stream->capture_rb);
    }
    if (stream->playback_rb_init) {
        ma_pcm_rb_uninit(&stream->playback_rb);
    }
    if (stream->render_tap_rb_init) {
        ma_pcm_rb_uninit(&stream->render_tap_rb);
    }
    if (stream->context_init) {
        ma_context_uninit(&stream->context);
    }
    delete stream;
}

avf_status_t avf_audio_stream_start(avf_audio_stream_t * stream) try {
    if (!stream || !stream->device_init) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid audio stream");
    }
    assistvoxflow::core::clear_last_error();
    const std::lock_guard<std::mutex> control(stream->device_control_mutex);
    if (stream->running.load(std::memory_order_relaxed)) return AVF_OK;
    {
        const std::lock_guard<std::mutex> writer(stream->playback_writer_mutex);
        stream->playback_callback_enabled = true;
    }
    if (ma_device_start(&stream->device) != MA_SUCCESS) {
        const std::lock_guard<std::mutex> writer(stream->playback_writer_mutex);
        stream->playback_callback_enabled = false;
        if (stream->playback_rb_init) acknowledge_playback_clear(*stream);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to start audio device");
    }
    stream->running.store(true, std::memory_order_release);
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_audio_stream_stop(avf_audio_stream_t * stream) try {
    if (!stream || !stream->device_init) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid audio stream");
    }
    assistvoxflow::core::clear_last_error();
    const std::lock_guard<std::mutex> control(stream->device_control_mutex);
    if (!stream->running.load(std::memory_order_relaxed)) return AVF_OK;
    if (ma_device_stop(&stream->device) != MA_SUCCESS) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to stop audio device");
    }
    {
        const std::lock_guard<std::mutex> writer(stream->playback_writer_mutex);
        stream->playback_callback_enabled = false;
        if (stream->playback_rb_init) acknowledge_playback_clear(*stream);
    }
    stream->playback_tail_deadline.store(0, std::memory_order_relaxed);
    stream->running.store(false, std::memory_order_release);
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

bool avf_audio_stream_is_running(const avf_audio_stream_t * stream) {
    return stream && stream->running.load(std::memory_order_acquire);
}

avf_status_t avf_audio_stream_read_capture(avf_audio_stream_t * stream,
                                           float * out_f32,
                                           size_t max_frames,
                                           size_t * out_frames_read) {
    if (!stream || !out_f32 || !out_frames_read) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_audio_stream_read_capture");
    }
    if (!stream->capture_rb_init) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Capture ring buffer not active");
    }
    assistvoxflow::core::clear_last_error();
    *out_frames_read = avf_rb_read_f32(&stream->capture_rb,
                                       out_f32,
                                       max_frames,
                                       static_cast<ma_uint32>(stream->capture_channels));
    return AVF_OK;
}

avf_status_t avf_audio_stream_write_playback(avf_audio_stream_t * stream,
                                             const float * samples_f32,
                                             size_t n_frames,
                                             size_t * out_frames_written) try {
    if (out_frames_written) *out_frames_written = 0;
    if (!stream || (!samples_f32 && n_frames > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_audio_stream_write_playback");
    }
    if (!stream->playback_rb_init) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Playback ring buffer not active");
    }
    assistvoxflow::core::clear_last_error();

    const std::lock_guard<std::mutex> lock(stream->playback_writer_mutex);
    if (stream->playback_clear_requested.load(std::memory_order_relaxed) !=
        stream->playback_clear_completed.load(std::memory_order_acquire)) {
        if (out_frames_written) *out_frames_written = 0;
        return AVF_OK;
    }
    const size_t written = avf_rb_write_f32(&stream->playback_rb, samples_f32, n_frames,
                                            static_cast<ma_uint32>(stream->playback_channels));
    if (written > 0) {
        stream->playback_frames_written.fetch_add(written, std::memory_order_relaxed);
    }
    if (out_frames_written) *out_frames_written = written;
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

size_t avf_audio_stream_capture_available(const avf_audio_stream_t * stream) {
    if (!stream || !stream->capture_rb_init) return 0;
    return static_cast<size_t>(ma_pcm_rb_available_read(const_cast<ma_pcm_rb *>(&stream->capture_rb)));
}

size_t avf_audio_stream_playback_available(const avf_audio_stream_t * stream) {
    if (!stream || !stream->playback_rb_init) return 0;
    return static_cast<size_t>(ma_pcm_rb_available_write(const_cast<ma_pcm_rb *>(&stream->playback_rb)));
}

bool avf_audio_stream_get_telemetry(const avf_audio_stream_t * stream, avf_audio_stream_telemetry_t * out) {
    if (!stream || !out) return false;
    out->capture_input_frames = stream->capture_input_frames.load(std::memory_order_relaxed);
    out->capture_input_frames_dropped = stream->capture_input_frames_dropped.load(std::memory_order_relaxed);
    out->capture_output_frames = stream->capture_output_frames.load(std::memory_order_relaxed);
    out->capture_ring_frames_dropped = stream->capture_ring_frames_dropped.load(std::memory_order_relaxed);
    out->capture_resampler_errors = stream->capture_resampler_errors.load(std::memory_order_relaxed);
    out->render_frames_dropped = stream->render_frames_dropped.load(std::memory_order_relaxed);
    out->playback_frames_written = stream->playback_frames_written.load(std::memory_order_relaxed);
    out->playback_frames_rendered = stream->playback_frames_rendered.load(std::memory_order_relaxed);
    out->playback_underrun_frames = stream->playback_underrun_frames.load(std::memory_order_relaxed);
    out->capture_input_rate = stream->mode == AVF_AUDIO_PLAYBACK ? 0 : static_cast<int32_t>(stream->device.sampleRate);
    out->capture_output_rate = stream->capture_sample_rate;
    out->playback_rate = stream->playback_sample_rate;
    return true;
}

uint64_t avf_audio_stream_playback_frames_discarded(const avf_audio_stream_t * stream) {
    return stream ? stream->playback_frames_discarded.load(std::memory_order_relaxed) : 0;
}

void avf_audio_stream_set_playback_expected(avf_audio_stream_t * stream, bool expected) {
    if (stream) stream->playback_expected.store(expected, std::memory_order_release);
}

void avf_audio_stream_clear_playback(avf_audio_stream_t * stream) try {
    if (!stream || !stream->playback_rb_init) return;
    const std::lock_guard<std::mutex> lock(stream->playback_writer_mutex);
    stream->playback_clear_requested.fetch_add(1, std::memory_order_release);
    if (!stream->playback_callback_enabled) acknowledge_playback_clear(*stream);
} catch (...) {
    (void)assistvoxflow::core::exception_status();
}

} // extern "C"

namespace assistvoxflow::audio {

size_t read_stream_render_tap(avf_audio_stream_t * stream,
                              float * out_f32,
                              size_t max_frames) {
    if (!stream || !stream->render_tap_rb_init || !out_f32 || max_frames == 0) {
        return 0;
    }
    return avf_rb_read_f32(&stream->render_tap_rb,
                           out_f32,
                           max_frames,
                           static_cast<ma_uint32>(stream->playback_channels));
}

size_t stream_playback_queued_frames(const avf_audio_stream_t * stream) {
    if (!stream || !stream->playback_rb_init) return 0;
    return static_cast<size_t>(ma_pcm_rb_available_read(const_cast<ma_pcm_rb *>(&stream->playback_rb)));
}

bool stream_playback_tail_active(const avf_audio_stream_t * stream) {
    return stream && stream->running.load(std::memory_order_acquire) &&
           stream->playback_tail_deadline.load(std::memory_order_relaxed) > playback_clock_ns();
}

} // namespace assistvoxflow::audio

#else // !AVF_HAS_AUDIO_IO

namespace assistvoxflow::audio {

size_t read_stream_render_tap(avf_audio_stream_t *, float *, size_t) {
    return 0;
}

size_t stream_playback_queued_frames(const avf_audio_stream_t *) {
    return 0;
}
bool stream_playback_tail_active(const avf_audio_stream_t *) { return false; }


} // namespace assistvoxflow::audio

extern "C" {

avf_resampler_config_t avf_resampler_config_default(void) {
    avf_resampler_config_t cfg{};
    cfg.struct_size = sizeof(avf_resampler_config_t);
    return cfg;
}

avf_status_t avf_resampler_create(const avf_resampler_config_t *, avf_resampler_t **) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
void avf_resampler_free(avf_resampler_t *) {}
void avf_resampler_reset(avf_resampler_t *) {}
avf_status_t avf_resampler_process(avf_resampler_t *, const float *, size_t, float *, size_t, size_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}

avf_status_t avf_resampler_flush(avf_resampler_t *, float *, size_t, size_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled");
}
avf_status_t avf_audio_list_devices(bool, avf_audio_device_info_t *, size_t, size_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
avf_status_t avf_audio_load_file(const char *, int32_t, int32_t, avf_audio_buffer_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
avf_status_t avf_audio_save_wav(const char *, const avf_audio_buffer_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}

avf_status_t avf_audio_stream_create(const avf_audio_stream_config_t *, avf_audio_stream_t **) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
void avf_audio_stream_free(avf_audio_stream_t *) {}
avf_status_t avf_audio_stream_start(avf_audio_stream_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
avf_status_t avf_audio_stream_stop(avf_audio_stream_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
bool avf_audio_stream_is_running(const avf_audio_stream_t *) { return false; }
avf_status_t avf_audio_stream_read_capture(avf_audio_stream_t *, float *, size_t, size_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
avf_status_t avf_audio_stream_write_playback(avf_audio_stream_t *, const float *, size_t, size_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "Audio I/O disabled at compile time");
}
size_t avf_audio_stream_capture_available(const avf_audio_stream_t *) { return 0; }
size_t avf_audio_stream_playback_available(const avf_audio_stream_t *) { return 0; }
void avf_audio_stream_clear_playback(avf_audio_stream_t *) {}
bool avf_audio_stream_get_telemetry(const avf_audio_stream_t *, avf_audio_stream_telemetry_t *) { return false; }
uint64_t avf_audio_stream_playback_frames_discarded(const avf_audio_stream_t *) { return 0; }
void avf_audio_stream_set_playback_expected(avf_audio_stream_t *, bool) {}

} // extern "C"

#endif // AVF_HAS_AUDIO_IO
