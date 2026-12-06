#include "assistvoxflow/assistvoxflow.h"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"
#include "models/denoiser_internal.hpp"

#include "engine/framework/audio/fft.h"
#include "engine/framework/audio/utilities/gtcrn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr size_t kGtcrnFft = 512;
constexpr size_t kGtcrnHop = assistvoxflow::audio::denoiser_hop_samples;
constexpr size_t kGtcrnBins = 257;
constexpr float kGtcrnPi = 3.14159265358979323846F;
} // namespace

struct avf_denoiser {
    engine::audio::GTCRNModel model;
    std::unique_ptr<engine::audio::GTCRNStreamingSession> session;
    engine::audio::RealFFTPlan fft_plan{kGtcrnFft};
    std::array<float, kGtcrnFft> window{};
    std::array<float, kGtcrnHop> previous_hop{};
    std::array<float, kGtcrnHop> overlap_buf{};
    std::vector<float> in_fifo;
    size_t in_fifo_head = 0;
    bool has_previous_hop = false;
    bool streaming_faulted = false;
    std::array<float, kGtcrnFft> windowed{};
    std::array<std::complex<float>, kGtcrnBins> fft_out{};
    std::array<std::complex<float>, kGtcrnBins> ifft_in{};
    std::array<float, kGtcrnFft> ifft_out{};

    avf_denoiser() {
        for (size_t i = 0; i < kGtcrnFft; ++i) {
            const float hann = 0.5F - 0.5F * std::cos(2.0F * kGtcrnPi * static_cast<float>(i) / static_cast<float>(kGtcrnFft));
            window[i] = std::sqrt(std::max(0.0F, hann));
        }
    }

    void reset_streaming_pcm() {
        previous_hop.fill(0.0F);
        overlap_buf.fill(0.0F);
        in_fifo.clear();
        in_fifo_head = 0;
        has_previous_hop = false;
    }

    void process_hop(
        engine::audio::GTCRNStreamingSession & sess,
        const float * hop,
        std::array<float, kGtcrnHop> & prev_hop,
        std::array<float, kGtcrnHop> & overlap,
        float * out_hop) {
        static const engine::audio::TensorShape shape{kGtcrnFft};
        static const engine::audio::TensorStrideBytes in_strides{sizeof(float)};
        static const engine::audio::TensorStrideBytes c_strides{sizeof(std::complex<float>)};

        for (size_t i = 0; i < kGtcrnHop; ++i) {
            windowed[i] = prev_hop[i] * window[i];
            windowed[kGtcrnHop + i] = hop[i] * window[kGtcrnHop + i];
        }
        std::copy_n(hop, kGtcrnHop, prev_hop.begin());

        fft_plan.forward(shape, in_strides, c_strides, 0,
                         windowed.data(), fft_out.data(), 1.0F, 1);
        // std::complex<float> arrays expose adjacent real and imaginary floats.
        sess.process_stft_frame(
            reinterpret_cast<const float *>(fft_out.data()),
            reinterpret_cast<float *>(ifft_in.data()));
        fft_plan.inverse(shape, c_strides, in_strides, 0,
                         ifft_in.data(), ifft_out.data(),
                         1.0F / static_cast<float>(kGtcrnFft), 1);

        if (out_hop) {
            for (size_t i = 0; i < kGtcrnHop; ++i) {
                out_hop[i] = overlap[i] + ifft_out[i] * window[i];
            }
        }
        for (size_t i = 0; i < kGtcrnHop; ++i) {
            overlap[i] = ifft_out[kGtcrnHop + i] * window[kGtcrnHop + i];
        }
    }
};

extern "C" {

avf_status_t avf_denoiser_create(const avf_denoiser_config_t * config, avf_denoiser_t ** out_denoiser) try {
    if (out_denoiser) *out_denoiser = nullptr;
    if (!config || !out_denoiser || config->struct_size < sizeof(avf_denoiser_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_denoiser_config_t or out_denoiser");
    }
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    try {
        if (!std::filesystem::exists(config->model_path)) {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND,
                                             std::string("GTCRN model not found: ") + config->model_path);
        }
        engine::core::BackendConfig bcfg{};
        bcfg.type = engine::core::BackendType::Cpu;
        bcfg.threads = config->threads > 0 ? config->threads : 1;

        auto model = engine::audio::GTCRNModel::load_from_safetensors(config->model_path, bcfg);
        auto sess = model.create_streaming_session();

        auto handle = std::make_unique<avf_denoiser>();
        handle->model = std::move(model);
        handle->session = std::move(sess);

        assistvoxflow::core::clear_last_error();
        *out_denoiser = handle.release();
        return AVF_OK;
    } catch (const std::bad_alloc &) {
        return assistvoxflow::core::exception_status();
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, e.what());
    }
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_denoiser_free(avf_denoiser_t * denoiser) {
    delete denoiser;
}

void avf_denoiser_reset(avf_denoiser_t * denoiser) {
    if (!denoiser) return;
    try {
        if (denoiser->session) denoiser->session->reset();
        denoiser->reset_streaming_pcm();
        denoiser->streaming_faulted = false;
    } catch (...) {
        denoiser->streaming_faulted = true;
        (void)assistvoxflow::core::exception_status();
    }
}

avf_status_t avf_denoiser_process_stft_frame(avf_denoiser_t * denoiser,
                                             const float * spec_frame_257x2,
                                             float * out_spec_frame_257x2) {
    if (!denoiser || !denoiser->session || !spec_frame_257x2 || !out_spec_frame_257x2) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid denoiser or STFT frame pointers");
    }
    if (denoiser->streaming_faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Reset the denoiser before continuing streaming inference");
    }
    if (!assistvoxflow::core::valid_signal(spec_frame_257x2, 2 * kGtcrnBins, 16.0f * kGtcrnFft)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid GTCRN STFT sample magnitude");
    }
    try {
        denoiser->session->process_stft_frame(spec_frame_257x2, out_spec_frame_257x2);
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (...) {
        denoiser->streaming_faulted = true;
        return assistvoxflow::core::exception_status();
    }
}

avf_status_t avf_denoiser_process_pcm(avf_denoiser_t * denoiser,
                                      const float * in_16k_f32,
                                      size_t n_samples,
                                      float * out_16k_f32,
                                      size_t out_capacity,
                                      size_t * out_written) {
    if (!denoiser || !denoiser->session || (!in_16k_f32 && n_samples > 0) ||
        (!out_16k_f32 && out_capacity > 0) || !out_written) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid arguments to avf_denoiser_process_pcm");
    }
    *out_written = 0;
    if (denoiser->streaming_faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Reset the denoiser before continuing streaming inference");
    }
    constexpr size_t max_pending = 2 * 16000;
    constexpr size_t max_batch = 16 * 16000;
    const size_t pending = denoiser->in_fifo.size() - denoiser->in_fifo_head;
    const size_t writable = out_capacity - out_capacity % kGtcrnHop;
    if (n_samples > max_batch ||
        (pending + n_samples > writable && pending + n_samples - writable > max_pending)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Denoiser input exceeds bounded PCM capacity; drain pending output first");
    }
    if (!assistvoxflow::core::valid_speech_pcm(in_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Denoiser PCM must be finite and within [-16, 16]");
    }
    try {
        if (n_samples > 0) {
            denoiser->in_fifo.insert(denoiser->in_fifo.end(), in_16k_f32, in_16k_f32 + n_samples);
        }

        size_t consumed = denoiser->in_fifo_head;
        size_t written = 0;
        while (denoiser->in_fifo.size() - consumed >= kGtcrnHop &&
               out_capacity - written >= kGtcrnHop) {
            denoiser->process_hop(
                *denoiser->session,
                denoiser->in_fifo.data() + consumed,
                denoiser->previous_hop,
                denoiser->overlap_buf,
                out_16k_f32 + written);
            denoiser->has_previous_hop = true;
            consumed += kGtcrnHop;
            written += kGtcrnHop;
            denoiser->in_fifo_head = consumed;
            *out_written = written;
        }

        denoiser->in_fifo_head = consumed;
        if (denoiser->in_fifo_head == denoiser->in_fifo.size()) {
            denoiser->in_fifo.clear();
            denoiser->in_fifo_head = 0;
        } else if (denoiser->in_fifo_head >= 16384) {
            const size_t rem = denoiser->in_fifo.size() - denoiser->in_fifo_head;
            std::memmove(denoiser->in_fifo.data(), denoiser->in_fifo.data() + denoiser->in_fifo_head, rem * sizeof(float));
            denoiser->in_fifo.resize(rem);
            denoiser->in_fifo_head = 0;
        }
        *out_written = written;
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (...) {
        denoiser->streaming_faulted = true;
        return assistvoxflow::core::exception_status();
    }
}

avf_status_t avf_denoiser_denoise_offline(avf_denoiser_t * denoiser,
                                          const float * samples_16k_f32,
                                          size_t n_samples,
                                          avf_audio_buffer_t * out_audio) {
    if (!denoiser || !samples_16k_f32 || n_samples == 0 || !out_audio ||
        n_samples > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid denoiser, input PCM, or out_audio");
    }
    std::memset(out_audio, 0, sizeof(*out_audio));
    if (!assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Denoiser PCM must be finite and within [-16, 16]");
    }
    try {
        auto sess = denoiser->model.create_streaming_session();
        std::array<float, kGtcrnHop> prev_hop{};
        std::array<float, kGtcrnHop> overlap{};
        std::array<float, kGtcrnHop> scratch_hop{};
        std::array<float, kGtcrnHop> out_hop{};

        std::unique_ptr<float, decltype(&std::free)> buf(
            static_cast<float *>(std::malloc(n_samples * sizeof(float))), &std::free);
        if (!buf) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory allocating denoised PCM");
        }

        // Prime first hop (STFT window aligns output frame 1 with input sample 0)
        const size_t first_n = std::min(kGtcrnHop, n_samples);
        scratch_hop.fill(0.0F);
        std::copy_n(samples_16k_f32, first_n, scratch_hop.data());
        denoiser->process_hop(*sess, scratch_hop.data(), prev_hop, overlap, nullptr);

        size_t pos = first_n;
        size_t out_pos = 0;
        while (out_pos < n_samples) {
            scratch_hop.fill(0.0F);
            if (pos < n_samples) {
                const size_t take = std::min(kGtcrnHop, n_samples - pos);
                std::copy_n(samples_16k_f32 + pos, take, scratch_hop.data());
                pos += take;
            }
            denoiser->process_hop(*sess, scratch_hop.data(), prev_hop, overlap, out_hop.data());
            const size_t emit = std::min(kGtcrnHop, n_samples - out_pos);
            std::copy_n(out_hop.data(), emit, buf.get() + out_pos);
            out_pos += emit;
        }

        out_audio->samples = buf.release();
        out_audio->n_samples = n_samples;
        out_audio->sample_rate = 16000;
        out_audio->channels = 1;
        out_audio->duration_s = static_cast<float>(n_samples) / 16000.0f;
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (...) {
        return assistvoxflow::core::exception_status();
    }
}

} // extern "C"

namespace assistvoxflow::audio {

avf_status_t finish_denoiser_pcm(avf_denoiser_t & denoiser, DenoiserTail & out, size_t & written) {
    written = 0;
    if (denoiser.streaming_faulted) {
        return core::fail(AVF_ERR_RUNTIME, "Reset the denoiser before continuing streaming inference");
    }
    const size_t pending = denoiser.in_fifo.size() - denoiser.in_fifo_head;
    if (!denoiser.has_previous_hop && pending == 0) return AVF_OK;
    if (pending >= kGtcrnHop) {
        return core::fail(AVF_ERR_RUNTIME, "Denoiser has unprocessed full hops at session stop");
    }
    try {
        std::array<float, kGtcrnHop> hop{};
        auto & sess = *denoiser.session;
        if (pending != 0) {
            std::copy_n(denoiser.in_fifo.data() + denoiser.in_fifo_head, pending, hop.data());
            denoiser.process_hop(sess, hop.data(), denoiser.previous_hop, denoiser.overlap_buf,
                                 denoiser.has_previous_hop ? out.data() : nullptr);
            if (denoiser.has_previous_hop) written = kGtcrnHop;
            hop.fill(0.0f);
        }
        denoiser.process_hop(sess, hop.data(), denoiser.previous_hop, denoiser.overlap_buf, out.data() + written);
        written += pending == 0 ? kGtcrnHop : pending;
        return AVF_OK;
    } catch (const std::exception & e) {
        denoiser.streaming_faulted = true;
        written = 0;
        return core::fail(AVF_ERR_RUNTIME, e.what());
    }
}

} // namespace assistvoxflow::audio
