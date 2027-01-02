#include "assistvoxflow/assistvoxflow.h"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"

#include <cstring>
#include <memory>
#include <vector>

extern "C" avf_audio_proc_config_t avf_audio_proc_config_default(void) {
    avf_audio_proc_config_t cfg{};
    cfg.struct_size = sizeof(avf_audio_proc_config_t);
    cfg.sample_rate = 16000;
    cfg.channels = 1;
#ifdef AVF_HAS_AEC3
    cfg.enable_aec3 = true;
#else
    cfg.enable_aec3 = false;
#endif
#ifdef AVF_HAS_AGC2
    cfg.enable_agc2 = true;
#else
    cfg.enable_agc2 = false;
#endif
    cfg.enable_high_pass_filter = true;
    cfg.stream_delay_ms = 0;
    cfg.agc2_fixed_gain_db = 0.0f;
    cfg.agc2_headroom_db = 6.0f;
    cfg.agc2_max_gain_db = 18.0f;
    cfg.agc2_initial_gain_db = 8.0f;
    return cfg;
}

#if defined(AVF_HAS_AEC3) || defined(AVF_HAS_AGC2)

#include "api/audio/audio_processing.h"
#include "api/scoped_refptr.h"

struct avf_audio_proc {
    webrtc::scoped_refptr<webrtc::AudioProcessing> apm;
    webrtc::StreamConfig stream_cfg;
    int32_t sample_rate = 16000;
    int32_t channels = 1;
    size_t frame_samples_per_ch = 160;
    std::vector<float> deinterleaved_in;
    std::vector<float> deinterleaved_out;
    std::vector<const float *> in_ptrs;
    std::vector<float *> out_ptrs;
    bool faulted = false;
};

static bool avf_is_supported_webrtc_rate(int32_t sr) {
    return sr == 8000 || sr == 16000 || sr == 32000 || sr == 48000;
}

extern "C" {

avf_status_t avf_audio_proc_create(const avf_audio_proc_config_t * config,
                                   avf_audio_proc_t ** out_proc) try {
    if (out_proc) *out_proc = nullptr;
    if (!config || !out_proc || config->struct_size < sizeof(avf_audio_proc_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_audio_proc_config_t");
    }
    if (!avf_is_supported_webrtc_rate(config->sample_rate) || config->channels <= 0) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG,
            "WebRTC AP requires sample_rate in {8000,16000,32000,48000} and channels > 0");
    }
#ifndef AVF_HAS_AEC3
    if (config->enable_aec3) {
        return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "AEC3 disabled at compile time");
    }
#endif
#ifndef AVF_HAS_AGC2
    if (config->enable_agc2) {
        return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "AGC2 disabled at compile time");
    }
#endif
    assistvoxflow::core::clear_last_error();

    webrtc::AudioProcessing::Config apm_cfg;
    apm_cfg.high_pass_filter.enabled = config->enable_high_pass_filter;
    apm_cfg.echo_canceller.enabled = config->enable_aec3;
    apm_cfg.echo_canceller.mobile_mode = false; // Full AEC3
    apm_cfg.noise_suppression.enabled = false;  // GTCRN handles neural denoising
    apm_cfg.gain_controller1.enabled = false;
    apm_cfg.gain_controller2.enabled = config->enable_agc2;
    if (config->enable_agc2) {
        if (config->agc2_fixed_gain_db > 0.0f) {
            apm_cfg.gain_controller2.fixed_digital.gain_db = config->agc2_fixed_gain_db;
            apm_cfg.gain_controller2.adaptive_digital.enabled = false;
        } else {
            apm_cfg.gain_controller2.fixed_digital.gain_db = 0.0f;
            apm_cfg.gain_controller2.adaptive_digital.enabled = true;
            apm_cfg.gain_controller2.adaptive_digital.headroom_db = config->agc2_headroom_db;
            apm_cfg.gain_controller2.adaptive_digital.max_gain_db = config->agc2_max_gain_db;
            apm_cfg.gain_controller2.adaptive_digital.initial_gain_db = config->agc2_initial_gain_db;
        }
    }

    auto apm = webrtc::AudioProcessingBuilder().SetConfig(apm_cfg).Create();
    if (!apm) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to create webrtc::AudioProcessing");
    }

    auto proc = std::make_unique<avf_audio_proc>();
    proc->apm = apm;
    proc->sample_rate = config->sample_rate;
    proc->channels = config->channels;
    proc->frame_samples_per_ch = static_cast<size_t>(config->sample_rate / 100);
    proc->stream_cfg = webrtc::StreamConfig(config->sample_rate, static_cast<size_t>(config->channels));

    const webrtc::ProcessingConfig pcfg = {
        proc->stream_cfg,
        proc->stream_cfg,
        proc->stream_cfg,
        proc->stream_cfg,
    };
    if (proc->apm->Initialize(pcfg) != webrtc::AudioProcessing::kNoError) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to initialize webrtc::AudioProcessing");
    }
    if (config->stream_delay_ms != 0) {
        proc->apm->set_stream_delay_ms(config->stream_delay_ms);
    }

    const size_t total = proc->frame_samples_per_ch * static_cast<size_t>(proc->channels);
    // Mono capture uses caller buffers directly. Only reverse processing needs scratch.
    proc->deinterleaved_out.resize(total);
    if (proc->channels > 1) {
        proc->deinterleaved_in.resize(total);
        proc->in_ptrs.resize(proc->channels);
        proc->out_ptrs.resize(proc->channels);
        for (int32_t ch = 0; ch < proc->channels; ++ch) {
            const size_t offset = static_cast<size_t>(ch) * proc->frame_samples_per_ch;
            proc->in_ptrs[ch] = proc->deinterleaved_in.data() + offset;
            proc->out_ptrs[ch] = proc->deinterleaved_out.data() + offset;
        }
    }

    *out_proc = proc.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_audio_proc_free(avf_audio_proc_t * proc) {
    delete proc;
}

avf_status_t avf_audio_proc_reset(avf_audio_proc_t * proc) try {
    if (!proc || !proc->apm) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid audio processor");
    proc->faulted = true;
    if (proc->apm->Initialize() != webrtc::AudioProcessing::kNoError) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to reset WebRTC AudioProcessing");
    }
    proc->faulted = false;
    assistvoxflow::core::clear_last_error();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_audio_proc_set_stream_delay_ms(avf_audio_proc_t * proc, int32_t delay_ms) try {
    if (!proc || !proc->apm) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_audio_proc_t");
    }
    assistvoxflow::core::clear_last_error();
    proc->apm->set_stream_delay_ms(delay_ms);
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_audio_proc_analyze_render(avf_audio_proc_t * proc,
                                           const float * render_10ms_f32,
                                           size_t n_frames) try {
    if (!proc || !proc->apm || !render_10ms_f32 || n_frames != proc->frame_samples_per_ch) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid render frame (must be 10 ms)");
    }
    if (proc->faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Reset the audio processor before continuing");
    }
    if (!assistvoxflow::core::valid_speech_pcm(render_10ms_f32, n_frames * static_cast<size_t>(proc->channels))) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Render PCM must be finite and within [-16, 16]");
    }
    assistvoxflow::core::clear_last_error();

    if (proc->channels == 1) {
        const float * ptrs[1] = { render_10ms_f32 };
        float * dummy_out[1] = { proc->deinterleaved_out.data() };
        const int rc = proc->apm->ProcessReverseStream(ptrs, proc->stream_cfg, proc->stream_cfg, dummy_out);
        if (rc != webrtc::AudioProcessing::kNoError) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "WebRTC ProcessReverseStream failed");
        }
        return AVF_OK;
    }

    for (size_t i = 0; i < n_frames; ++i) {
        for (int32_t ch = 0; ch < proc->channels; ++ch) {
            proc->deinterleaved_in[static_cast<size_t>(ch) * n_frames + i] =
                render_10ms_f32[i * static_cast<size_t>(proc->channels) + static_cast<size_t>(ch)];
        }
    }
    const int rc = proc->apm->ProcessReverseStream(
        proc->in_ptrs.data(), proc->stream_cfg, proc->stream_cfg, proc->out_ptrs.data());
    if (rc != webrtc::AudioProcessing::kNoError) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "WebRTC ProcessReverseStream failed");
    }
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_audio_proc_process_capture(avf_audio_proc_t * proc,
                                            const float * in_10ms_f32,
                                            size_t n_frames,
                                            float * out_10ms_f32) try {
    if (!proc || !proc->apm || !in_10ms_f32 || !out_10ms_f32 ||
        n_frames != proc->frame_samples_per_ch) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid capture frame (must be 10 ms)");
    }
    if (proc->faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Reset the audio processor before continuing");
    }
    if (!assistvoxflow::core::valid_speech_pcm(in_10ms_f32, n_frames * static_cast<size_t>(proc->channels))) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Capture PCM must be finite and within [-16, 16]");
    }
    assistvoxflow::core::clear_last_error();

    if (proc->channels == 1) {
        const float * in_ptr[1] = { in_10ms_f32 };
        float * out_ptr[1] = { out_10ms_f32 };
        const int rc = proc->apm->ProcessStream(in_ptr, proc->stream_cfg, proc->stream_cfg, out_ptr);
        if (rc != webrtc::AudioProcessing::kNoError) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "WebRTC ProcessStream failed");
        }
        return AVF_OK;
    }

    for (size_t i = 0; i < n_frames; ++i) {
        for (int32_t ch = 0; ch < proc->channels; ++ch) {
            proc->deinterleaved_in[static_cast<size_t>(ch) * n_frames + i] =
                in_10ms_f32[i * static_cast<size_t>(proc->channels) + static_cast<size_t>(ch)];
        }
    }
    const int rc = proc->apm->ProcessStream(
        proc->in_ptrs.data(), proc->stream_cfg, proc->stream_cfg, proc->out_ptrs.data());
    if (rc != webrtc::AudioProcessing::kNoError) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "WebRTC ProcessStream failed");
    }
    for (size_t i = 0; i < n_frames; ++i) {
        for (int32_t ch = 0; ch < proc->channels; ++ch) {
            out_10ms_f32[i * static_cast<size_t>(proc->channels) + static_cast<size_t>(ch)] =
                proc->deinterleaved_out[static_cast<size_t>(ch) * n_frames + i];
        }
    }
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

} // extern "C"

#else

extern "C" {

avf_status_t avf_audio_proc_create(const avf_audio_proc_config_t *, avf_audio_proc_t **) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "WebRTC AEC3/AGC2 disabled at compile time");
}
void avf_audio_proc_free(avf_audio_proc_t *) {}
avf_status_t avf_audio_proc_reset(avf_audio_proc_t *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "WebRTC audio processing was disabled at build time");
}
avf_status_t avf_audio_proc_set_stream_delay_ms(avf_audio_proc_t *, int32_t) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "WebRTC AEC3/AGC2 disabled at compile time");
}
avf_status_t avf_audio_proc_analyze_render(avf_audio_proc_t *, const float *, size_t) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "WebRTC AEC3/AGC2 disabled at compile time");
}
avf_status_t avf_audio_proc_process_capture(avf_audio_proc_t *, const float *, size_t, float *) {
    return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "WebRTC AEC3/AGC2 disabled at compile time");
}

} // extern "C"

#endif
