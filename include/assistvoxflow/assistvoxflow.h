#ifndef ASSISTVOXFLOW_H
#define ASSISTVOXFLOW_H

#include "assistvoxflow/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Forward-declared opaque runtime handles */
typedef struct avf_stt avf_stt_t;
typedef struct avf_stt_stream avf_stt_stream_t;
typedef struct avf_tts avf_tts_t;
typedef struct avf_vad avf_vad_t;
typedef struct avf_denoiser avf_denoiser_t;
typedef struct avf_resampler avf_resampler_t;
typedef struct avf_audio_stream avf_audio_stream_t;
typedef struct avf_audio_proc avf_audio_proc_t;
typedef struct avf_session avf_session_t;
typedef struct avf_cancel_token avf_cancel_token_t;

/* Return 0 to continue downloading, non-zero to cancel. */
typedef int (*avf_download_progress_cb_t)(uint64_t downloaded_bytes,
                                          uint64_t total_bytes,
                                          void * user_data);

typedef void (*avf_stt_stream_event_callback_t)(const avf_stt_stream_event_t * event,
                                                  void * user_data);

typedef void (*avf_device_event_callback_t)(const avf_device_event_t * event,
                                              void * user_data);

typedef void (*avf_session_processed_pcm_callback_t)(const float * pcm_16k,
                                                       size_t n_samples,
                                                       int64_t timestamp_ms,
                                                       void * user_data);

typedef void (*avf_session_vad_event_callback_t)(const avf_vad_event_t * event,
                                                   void * user_data);

typedef enum avf_barge_in_strategy_t {
    AVF_BARGE_IN_IMMEDIATE      = 0, /* Interrupt on first 32 ms speech frame (default) */
    AVF_BARGE_IN_SUSTAINED      = 1, /* Interrupt after barge_in_min_speech_ms continuous speech */
    AVF_BARGE_IN_HIGH_THRESHOLD = 2, /* Raise VAD threshold to barge_in_vad_threshold while TTS speaks */
    AVF_BARGE_IN_STT_CONFIRMED  = 3  /* Recognized speech can interrupt playback active at its onset. */
} avf_barge_in_strategy_t;

/* -------------------------------------------------------------------------- */
/* Error & Capability Discovery                                               */
/* -------------------------------------------------------------------------- */

/* Release version of the loaded runtime. The string has static lifetime. */
AVF_API const char * avf_version(void);
AVF_API uint32_t avf_abi_version(void);
AVF_API const char * avf_status_string(avf_status_t status);
AVF_API const char * avf_last_error(void);

AVF_API avf_status_t avf_get_capabilities(avf_capabilities_t * out_caps);
AVF_API avf_status_t avf_get_hardware_profile(avf_hardware_profile_t * out_profile);
AVF_API avf_status_t avf_recommend_model(avf_model_kind_t kind,
                                         const char * preferred_model,
                                         const char * preferred_quant,
                                         avf_model_spec_t * out_spec);
AVF_API avf_status_t avf_list_devices(avf_device_info_t * out_devices,
                                      size_t max_devices,
                                      size_t * out_count);

AVF_API void avf_audio_buffer_free(avf_audio_buffer_t * buf);
AVF_API void avf_stt_result_free(avf_stt_result_t * res);

/* -------------------------------------------------------------------------- */
/* Level 1: Unified STT (Whisper GGML & Balbal CTC/PKM GGUF, auto-detected)   */
/* -------------------------------------------------------------------------- */

typedef struct avf_stt avf_stt_t;

typedef struct avf_whisper_options_t {
    bool translate;
    bool flash_attn;
    int32_t beam_size;           /* 0 => greedy/auto; >1 => beam search */
    const char * initial_prompt; /* optional prompt/vocabulary hint (NULL => none) */
    bool no_timestamps;          /* true => faster token-only decoding */
    bool suppress_blank;         /* true => default blank suppression */
} avf_whisper_options_t;

typedef struct avf_balbal_options_t {
    float blank_bias;            /* CTC blank logit bias (0.0f => default) */
    bool itn;                    /* Turkish inverse text normalization (default true) */
    bool low_memory_idle;        /* release mmap PKM pages (madvise DONTNEED) after transcribe (default false) */
    bool turkish_prefix_search;  /* opt-in bounded CTC search for uncertain Turkish final results */
} avf_balbal_options_t;

typedef struct avf_stt_config_t {
    uint32_t struct_size;
    const char * model_path;
    const char * language;       /* e.g. "tr", "en", "auto" (NULL => "auto") */
    avf_backend_mode_t backend;
    int32_t device_index;        /* -1 => auto-select best matching device */
    int32_t threads;             /* 0 => auto */
    float temperature;           /* <=0.0f => engine default (Whisper 0.0 / Balbal 1.0) */
    avf_whisper_options_t whisper;
    avf_balbal_options_t balbal;
    /* Added in ABI 1.5.0 (guarded by struct_size) */
    uint32_t max_vram_mb;        /* 0 => auto; advisory VRAM budget */
    uint32_t max_threads;        /* 0 => auto; upper bound on CPU threads */
} avf_stt_config_t;

AVF_API avf_whisper_options_t avf_whisper_options_default(void);
AVF_API avf_balbal_options_t avf_balbal_options_default(void);
AVF_API avf_stt_config_t avf_stt_config_default(void);
AVF_API avf_status_t avf_stt_create(const avf_stt_config_t * config, avf_stt_t ** out_stt);
AVF_API void avf_stt_free(avf_stt_t * stt);
AVF_API const char * avf_stt_active_backend(const avf_stt_t * stt);
AVF_API const char * avf_stt_engine_name(const avf_stt_t * stt); /* "whisper" or "balbal" */

/* Runtime-mutable STT inference options (zero-reload).
 * Sentinels mean "keep current": NULL (strings), -1 / <0 (bools / counts / temperature), NaN (balbal_blank_bias). */
typedef struct avf_stt_runtime_options_t {
    uint32_t struct_size;
    const char * language;       /* NULL => keep current */
    float temperature;           /* < 0.0f => keep current; 0.0f => engine default */
    int8_t translate;            /* -1 => keep current, 0 => false, 1 => true */
    int32_t beam_size;           /* < 0 => keep current; 0 => greedy */
    const char * initial_prompt; /* NULL => keep current; "" => clear */
    int8_t no_timestamps;        /* -1 => keep current, 0 => false, 1 => true */
    int8_t suppress_blank;       /* -1 => keep current, 0 => false, 1 => true */
    float balbal_blank_bias;     /* NaN => keep current */
    int8_t balbal_itn;           /* -1 => keep current, 0 => false, 1 => true */
    int8_t balbal_low_memory_idle; /* -1 => keep current, 0 => false, 1 => true */
} avf_stt_runtime_options_t;

AVF_API avf_stt_runtime_options_t avf_stt_runtime_options_default(void);
AVF_API avf_status_t avf_stt_set_options(avf_stt_t * stt, const avf_stt_runtime_options_t * options);

/* Input must be 16 kHz mono float32 PCM. */
AVF_API avf_status_t avf_stt_transcribe_pcm(avf_stt_t * stt,
                                            const float * samples_16k_f32,
                                            size_t n_samples,
                                            avf_stt_result_t * out_result);

/* File transcription loads 16 kHz mono PCM and resets optional_vad before screening the clip.
 * Use a separate VAD handle to preserve the state of a live stream. */
AVF_API avf_status_t avf_stt_transcribe_file(avf_stt_t * stt,
                                             const char * audio_path,
                                             avf_denoiser_t * optional_denoiser,
                                             avf_vad_t * optional_vad,
                                             avf_stt_result_t * out_result);

/* Streaming STT (LocalAgreement-2 and Whisper token timestamps). */
/* Agreed text is a revisable snapshot until is_final is true. */
typedef void (*avf_stt_stream_callback_t)(const char * agreed_text,
                                          const char * partial_text,
                                          bool is_final,
                                          void * user_data);

typedef struct avf_stt_stream_config_t {
    uint32_t struct_size;
    avf_stt_stream_mode_t mode;       /* default AVF_STT_STREAM_AUTO */
    int32_t step_ms;                  /* inference interval in ms (0 => auto: 400 GPU / 600 CPU) */
    int32_t max_window_ms;            /* max PCM per decoded window in ms (default 15000) */
    int32_t timestamp_tail_frames;    /* Token timestamp tail margin in 10ms frames (default 20 = 200ms) */
    bool adaptive_final_refinement;  /* Balbal only. Opt in to skip the last pass on stable, high-margin text. */
    avf_stt_stream_callback_t on_transcript;
    void * user_data;
    /* Added in ABI 1.5.0 (guarded by struct_size; on_transcript preserved) */
    avf_stt_stream_event_callback_t on_stream_event;
} avf_stt_stream_config_t;

AVF_API avf_stt_stream_config_t avf_stt_stream_config_default(void);
/* Keep the model alive and serialize stream calls outside the transcript callback.
 * Invalid input leaves the stream intact. If processing fails after accepting input,
 * push and flush discard the buffered utterance. Replay its PCM to retry. */
AVF_API avf_status_t avf_stt_stream_create(avf_stt_t * stt,
                                           const avf_stt_stream_config_t * config,
                                           avf_stt_stream_t ** out_stream);
AVF_API void avf_stt_stream_free(avf_stt_stream_t * stream);
AVF_API void avf_stt_stream_reset(avf_stt_stream_t * stream);
AVF_API avf_stt_stream_mode_t avf_stt_stream_active_mode(const avf_stt_stream_t * stream);
AVF_API avf_status_t avf_stt_stream_push_pcm(avf_stt_stream_t * stream,
                                             const float * samples_16k_f32,
                                             size_t n_samples);
AVF_API avf_status_t avf_stt_stream_flush(avf_stt_stream_t * stream,
                                          avf_stt_result_t * out_final);

/* -------------------------------------------------------------------------- */
/* Level 1: Independent Supertonic 3 TTS                                      */
/* -------------------------------------------------------------------------- */

typedef struct avf_tts avf_tts_t;

typedef void (*avf_tts_pcm_callback_t)(const float * samples,
                                       size_t n_samples,
                                       int32_t sample_rate,
                                       int32_t chunk_index,
                                       bool is_last,
                                       void * user_data);

typedef struct avf_tts_config_t {
    uint32_t struct_size;
    const char * model_path;
    const char * voice;          /* e.g. "F1".."F5", "M1".."M5" (NULL => GGUF default) */
    const char * language;       /* e.g. "tr", "en" */
    int32_t steps;               /* 0 => GGUF default */
    float speed;                 /* 0.0f => GGUF default */
    int32_t seed;                /* 42 default */
    avf_backend_mode_t backend;
    int32_t device_index;        /* -1 => auto-select best matching device */
    int32_t threads;             /* 0 => auto (optimal NoBLAS CPU auto-policy) */
    int32_t stream_chunk_tokens; /* default 80 (~1.5-3s per chunk); 0 = single pass */
    bool prewarm;                /* warm up shader/graph caches on creation */
    int32_t stream_first_chunk_tokens;  /* default 45 for low TTFA; 0 = same as stream_chunk_tokens */
    int32_t stream_min_chunk_tokens;    /* default 30 hard floor to prevent phoneme glitches */
    int32_t stream_chunk_tolerance_pct; /* default 30 boundary-snap window (%) */
    int32_t stream_max_chunk_tokens;    /* Unicode code-point limit when chunking is enabled; 0 => 240 */
    bool stream_adaptive;               /* default true; scale chunk size dynamically by hardware RTF EMA */
    /* Added in ABI 1.5.0 (guarded by struct_size) */
    uint32_t max_vram_mb;               /* 0 => auto; advisory VRAM budget */
    uint32_t max_threads;               /* 0 => auto; upper bound on CPU threads */
} avf_tts_config_t;

AVF_API avf_tts_config_t avf_tts_config_default(void);
AVF_API avf_status_t avf_tts_create(const avf_tts_config_t * config, avf_tts_t ** out_tts);
/* The caller must wait for active synthesis, option updates and cancellation
 * calls to finish before freeing a TTS handle. Do not free it from a callback. */
AVF_API void avf_tts_free(avf_tts_t * tts);
AVF_API const char * avf_tts_active_backend(const avf_tts_t * tts);

AVF_API avf_status_t avf_tts_synthesize(avf_tts_t * tts,
                                        const char * text,
                                        avf_audio_buffer_t * out_audio);

AVF_API avf_status_t avf_tts_synthesize_stream(avf_tts_t * tts,
                                               const char * text,
                                               avf_tts_pcm_callback_t callback,
                                               void * user_data);
/* Poll on the synthesis thread at existing cancellation points. A true result
 * requests cancellation. The poll must be brief and must not free the handle. */
typedef bool (*avf_tts_cancel_poll_t)(void * user_data);
AVF_API avf_status_t avf_tts_synthesize_stream_polled(avf_tts_t * tts, const char * text,
                                                    avf_tts_pcm_callback_t callback,
                                                    avf_tts_cancel_poll_t poll, void * user_data);

AVF_API void avf_tts_cancel(avf_tts_t * tts);

/* Runtime-mutable TTS synthesis & streaming options (zero-reload).
 * Sentinels mean "keep current": NULL (strings), <0 (steps / speed / stream_*), INT32_MIN (seed). */
typedef struct avf_tts_runtime_options_t {
    uint32_t struct_size;
    const char * voice;                 /* NULL => keep current; "" => GGUF default */
    const char * language;              /* NULL => keep current */
    int32_t steps;                      /* < 0 => keep current; 0 => GGUF default */
    float speed;                        /* < 0.0f => keep current; 0.0f => GGUF default */
    int32_t seed;                       /* INT32_MIN => keep current */
    int32_t stream_chunk_tokens;        /* < 0 => keep current; 0 => single pass */
    int32_t stream_first_chunk_tokens;  /* < 0 => keep current; 0 => same as stream_chunk_tokens */
    int32_t stream_min_chunk_tokens;    /* < 0 => keep current; 0 => default floor (30) */
    int32_t stream_chunk_tolerance_pct; /* < 0 => keep current; 0..100 => tolerance % */
    int32_t stream_max_chunk_tokens;    /* < 0 => keep current; 0 => default ceiling (240) */
    int32_t stream_adaptive;            /* < 0 => keep current; 0 => off, 1 => on */
} avf_tts_runtime_options_t;

AVF_API avf_tts_runtime_options_t avf_tts_runtime_options_default(void);
/* Set options between requests. An active synthesis returns AVF_ERR_RUNTIME (busy). */
AVF_API avf_status_t avf_tts_set_options(avf_tts_t * tts, const avf_tts_runtime_options_t * options);

/* -------------------------------------------------------------------------- */
/* Level 1: Independent Silero VAD                                            */
/* -------------------------------------------------------------------------- */

typedef struct avf_vad avf_vad_t;

typedef struct avf_vad_config_t {
    uint32_t struct_size;
    const char * model_path;
    float threshold;
    int32_t min_speech_ms;
    int32_t min_silence_ms;
    float max_speech_s;
    int32_t speech_pad_ms;
    int32_t threads;             /* 0 => 2 */
} avf_vad_config_t;

AVF_API avf_vad_config_t avf_vad_config_default(void);
AVF_API avf_status_t avf_vad_create(const avf_vad_config_t * config, avf_vad_t ** out_vad);
AVF_API void avf_vad_free(avf_vad_t * vad);
AVF_API avf_status_t avf_vad_reset(avf_vad_t * vad);
AVF_API void avf_vad_set_threshold(avf_vad_t * vad, float threshold);

/* Evaluates 16 kHz mono float32 PCM without resetting LSTM state between calls. */
AVF_API avf_status_t avf_vad_detect(avf_vad_t * vad,
                                    const float * samples_16k_f32,
                                    size_t n_samples,
                                    bool * out_is_speech);
AVF_API float avf_vad_last_prob(const avf_vad_t * vad);

/* -------------------------------------------------------------------------- */
/* Level 1: Independent GTCRN Neural Denoiser                                 */
/* -------------------------------------------------------------------------- */

typedef struct avf_denoiser avf_denoiser_t;

typedef struct avf_denoiser_config_t {
    uint32_t struct_size;
    const char * model_path; /* gtcrn_streaming.safetensors */
    int32_t threads;         /* 0 => 1 (single-thread CPU default) */
} avf_denoiser_config_t;

AVF_API avf_denoiser_config_t avf_denoiser_config_default(void);
AVF_API avf_status_t avf_denoiser_create(const avf_denoiser_config_t * config,
                                         avf_denoiser_t ** out_denoiser);
AVF_API void avf_denoiser_free(avf_denoiser_t * denoiser);
AVF_API avf_status_t avf_denoiser_reset(avf_denoiser_t * denoiser);

/* Processes one 512-FFT (257 complex bins = 514 floats) STFT frame with persistent state.
 * Reset the handle before switching between STFT and PCM. */
AVF_API avf_status_t avf_denoiser_process_stft_frame(avf_denoiser_t * denoiser,
                                                     const float * spec_frame_257x2,
                                                     float * out_spec_frame_257x2);

/* Streaming 16 kHz mono PCM denoising, with a 256-sample lookahead.
 * Only input-aligned output is emitted. Finish the stream with flush_pcm. */
AVF_API avf_status_t avf_denoiser_process_pcm(avf_denoiser_t * denoiser,
                                              const float * in_16k_f32,
                                              size_t n_samples,
                                              float * out_16k_f32,
                                              size_t out_capacity,
                                              size_t * out_written);
/* Drain buffered PCM and reset the stream. Process and flush together emit
 * exactly as many samples as were submitted. Too little capacity leaves the stream
 * unchanged. Allow 512 samples if process always drains full hops, or 32256 when
 * intentionally buffering with limited output capacity. An empty flush emits zero. */
AVF_API avf_status_t avf_denoiser_flush_pcm(avf_denoiser_t * denoiser,
                                           float * out_16k_f32,
                                           size_t out_capacity,
                                           size_t * out_written);

/* Offline full-waveform denoising for 16 kHz mono float32 PCM. */
AVF_API avf_status_t avf_denoiser_denoise_offline(avf_denoiser_t * denoiser,
                                                  const float * samples_16k_f32,
                                                  size_t n_samples,
                                                  avf_audio_buffer_t * out_audio);

/* -------------------------------------------------------------------------- */
/* Level 1: Miniaudio Unified Audio I/O & Resampler                           */
/* -------------------------------------------------------------------------- */

typedef struct avf_resampler avf_resampler_t;
typedef struct avf_audio_stream avf_audio_stream_t;

typedef void (*avf_audio_capture_callback_t)(const float * samples_f32,
                                             size_t n_frames,
                                             int32_t sample_rate,
                                             int32_t channels,
                                             void * user_data);

typedef struct avf_resampler_config_t {
    uint32_t struct_size;
    int32_t in_sample_rate;
    int32_t out_sample_rate;
    int32_t in_channels;
    int32_t out_channels;
    avf_resample_quality_t quality;
} avf_resampler_config_t;

AVF_API avf_resampler_config_t avf_resampler_config_default(void);
AVF_API avf_status_t avf_resampler_create(const avf_resampler_config_t * config,
                                          avf_resampler_t ** out_resampler);
AVF_API void avf_resampler_free(avf_resampler_t * resampler);
AVF_API void avf_resampler_reset(avf_resampler_t * resampler);
AVF_API avf_status_t avf_resampler_process(avf_resampler_t * resampler,
                                           const float * in_f32,
                                           size_t in_frames,
                                           float * out_f32,
                                           size_t out_frames_capacity,
                                           size_t * out_frames_written);
/* Finish a finite sinc stream, emit the samples waiting for input and reset.
 * Use output capacity for at least 16 * out_rate / in_rate + 1 frames.
 * Linear conversion has no additional output at the end of a stream. */
AVF_API avf_status_t avf_resampler_flush(avf_resampler_t * resampler,
                                         float * out_f32,
                                         size_t out_frames_capacity,
                                         size_t * out_frames_written);

AVF_API avf_status_t avf_audio_list_devices(bool capture,
                                            avf_audio_device_info_t * out_devices,
                                            size_t max_devices,
                                            size_t * out_count);

AVF_API avf_status_t avf_audio_load_file(const char * path,
                                         int32_t target_sample_rate,
                                         int32_t target_channels,
                                         avf_audio_buffer_t * out_audio);

AVF_API avf_status_t avf_audio_save_wav(const char * path,
                                        const avf_audio_buffer_t * audio);

typedef struct avf_audio_stream_config_t {
    uint32_t struct_size;
    avf_audio_mode_t mode;
    int32_t capture_device_index;  /* -1 => system default */
    int32_t playback_device_index; /* -1 => system default */
    int32_t capture_sample_rate;   /* default 16000 */
    int32_t capture_channels;      /* default 1 */
    int32_t playback_sample_rate;  /* default 48000; 0 => device native */
    int32_t playback_channels;     /* default 1 */
    int32_t period_size_ms;        /* default 10 ms (WebRTC/VAD aligned) */
    int32_t ring_buffer_ms;        /* default 500 ms lock-free ring capacity */
    avf_resample_quality_t resample_quality;
    avf_audio_capture_callback_t on_capture; /* optional RT callback; NULL => ring buffer */
    void * user_data;
    /* Added in ABI 1.5.0 (guarded by struct_size) */
    avf_device_event_callback_t on_device_event;
} avf_audio_stream_config_t;

AVF_API avf_audio_stream_config_t avf_audio_stream_config_default(void);
AVF_API avf_status_t avf_audio_stream_create(const avf_audio_stream_config_t * config,
                                             avf_audio_stream_t ** out_stream);
AVF_API void avf_audio_stream_free(avf_audio_stream_t * stream);

AVF_API avf_status_t avf_audio_stream_start(avf_audio_stream_t * stream);
AVF_API avf_status_t avf_audio_stream_stop(avf_audio_stream_t * stream);
AVF_API bool avf_audio_stream_is_running(const avf_audio_stream_t * stream);

AVF_API avf_status_t avf_audio_stream_read_capture(avf_audio_stream_t * stream,
                                                   float * out_f32,
                                                   size_t max_frames,
                                                   size_t * out_frames_read);

AVF_API avf_status_t avf_audio_stream_write_playback(avf_audio_stream_t * stream,
                                                     const float * samples_f32,
                                                     size_t n_frames,
                                                     size_t * out_frames_written);

AVF_API size_t avf_audio_stream_capture_available(const avf_audio_stream_t * stream);
AVF_API size_t avf_audio_stream_playback_available(const avf_audio_stream_t * stream);
/* Capture callback frames are counted at capture_input_rate; ring frames at capture_output_rate.
 * Snapshots are lock-free and individual counters can advance between reads. */
typedef struct avf_audio_stream_telemetry_t {
    uint64_t capture_input_frames;
    uint64_t capture_input_frames_dropped;
    uint64_t capture_output_frames;
    uint64_t capture_ring_frames_dropped;
    uint64_t capture_resampler_errors;
    uint64_t render_frames_dropped;
    uint64_t playback_frames_written;
    uint64_t playback_frames_rendered;
    uint64_t playback_underrun_frames;
    int32_t capture_input_rate;
    int32_t capture_output_rate;
    int32_t playback_rate;
} avf_audio_stream_telemetry_t;

AVF_API bool avf_audio_stream_get_telemetry(const avf_audio_stream_t * stream, avf_audio_stream_telemetry_t * out);
/* Counts queued PCM discarded by clear_playback over the stream lifetime. */
AVF_API uint64_t avf_audio_stream_playback_frames_discarded(const avf_audio_stream_t * stream);
/* Declare that more stream PCM is expected. Clear this at normal end of stream. */
AVF_API void avf_audio_stream_set_playback_expected(avf_audio_stream_t * stream, bool expected);
/* While a clear is pending, write_playback reports zero frames until the device has drained it. */
AVF_API void avf_audio_stream_clear_playback(avf_audio_stream_t * stream);

/* -------------------------------------------------------------------------- */
/* Level 1: WebRTC Audio Processing (AEC3 + AGC2 + High-Pass Filter)          */
/* -------------------------------------------------------------------------- */

typedef struct avf_audio_proc avf_audio_proc_t;

typedef struct avf_audio_proc_config_t {
    uint32_t struct_size;
    int32_t sample_rate;           /* 8000, 16000, 32000, or 48000 (default 16000) */
    int32_t channels;              /* default 1 */
    bool enable_aec3;              /* Acoustic Echo Cancellation 3 (requires AVF_ENABLE_AEC3) */
    bool enable_agc2;              /* Automatic Gain Control 2 (requires AVF_ENABLE_AGC2) */
    bool enable_high_pass_filter;  /* DC / <80 Hz rumble removal (default true) */
    int32_t stream_delay_ms;       /* initial echo delay hint in ms (default 0) */
    float agc2_fixed_gain_db;      /* 0.0f => adaptive digital AGC2; >0 => fixed digital gain */
    float agc2_headroom_db;        /* default 6.0f */
    float agc2_max_gain_db;        /* default 30.0f */
    float agc2_initial_gain_db;    /* default 8.0f */
} avf_audio_proc_config_t;

/* Serialize capture, render, configuration, reset and destruction per handle. */
AVF_API avf_audio_proc_config_t avf_audio_proc_config_default(void);
AVF_API avf_status_t avf_audio_proc_create(const avf_audio_proc_config_t * config,
                                           avf_audio_proc_t ** out_proc);
AVF_API void avf_audio_proc_free(avf_audio_proc_t * proc);
AVF_API avf_status_t avf_audio_proc_reset(avf_audio_proc_t * proc);
AVF_API avf_status_t avf_audio_proc_set_stream_delay_ms(avf_audio_proc_t * proc, int32_t delay_ms);

/* Feed 10 ms speaker reference frame (n_frames == sample_rate / 100) for AEC3. */
AVF_API avf_status_t avf_audio_proc_analyze_render(avf_audio_proc_t * proc,
                                                   const float * render_10ms_f32,
                                                   size_t n_frames);

/* Process 10 ms microphone frame (in_10ms_f32 and out_10ms_f32 may alias). */
AVF_API avf_status_t avf_audio_proc_process_capture(avf_audio_proc_t * proc,
                                                    const float * in_10ms_f32,
                                                    size_t n_frames,
                                                    float * out_10ms_f32);

/* -------------------------------------------------------------------------- */
/* Level 2: Composable Live Duplex Voice Session                              */
/* -------------------------------------------------------------------------- */

typedef struct avf_session avf_session_t;

typedef void (*avf_session_utterance_callback_t)(const avf_stt_result_t * result,
                                                 const float * pcm_16k,
                                                 size_t n_samples,
                                                 void * user_data);

typedef void (*avf_session_speech_callback_t)(bool is_speaking, void * user_data);

typedef void (*avf_session_vad_callback_t)(float vad_prob,
                                           bool is_speaking,
                                           void * user_data);

typedef void (*avf_session_error_callback_t)(avf_status_t status,
                                             const char * message,
                                             void * user_data);

typedef struct avf_session_config_t {
    uint32_t struct_size;

    /* Embedded Layer 1 configs (zero duplication; full expert override). */
    avf_stt_config_t stt;
    avf_stt_stream_config_t stt_stream;
    avf_tts_config_t tts;
    avf_vad_config_t vad;
    avf_denoiser_config_t denoiser;
    avf_audio_proc_config_t audio_proc;
    avf_audio_stream_config_t audio_stream;

    /* Modular stage switches (auto-enabled when corresponding model_path is set). */
    bool enable_stt;
    bool enable_tts;
    bool enable_vad;
    bool enable_denoiser;
    bool enable_audio_proc;
    bool enable_audio_io;
    bool enable_barge_in;
    avf_stt_stream_mode_t stt_stream_mode; /* NONE by default, including with callbacks */
    avf_denoise_mode_t denoise_mode;       /* OFF by default, including with a model path */

    /* Turn-taking & utterance segmentation (auto defaults). */
    int32_t end_silence_ms;     /* default 450 ms */
    int32_t max_utterance_ms;   /* 1–30000 ms, default 15000 */
    int32_t pre_roll_ms;        /* up to 2000 ms, nonpositive selects 200 ms */

    avf_session_utterance_callback_t on_utterance;
    avf_stt_stream_callback_t on_partial_transcript;
    avf_session_speech_callback_t on_speech_state;
    avf_session_error_callback_t on_error;
    void * user_data;

    /* Barge-in strategy tuning (defaults: IMMEDIATE, 180 ms, 0.75f). */
    avf_barge_in_strategy_t barge_in_strategy;
    int32_t barge_in_min_speech_ms;
    float barge_in_vad_threshold;
    avf_session_vad_callback_t on_vad_prob;
    /* Added in ABI 1.5.0 (guarded by struct_size): standalone PCM, rich VAD, device events, timestamps */
    avf_session_processed_pcm_callback_t on_processed_pcm;
    avf_session_vad_event_callback_t on_vad_event;
    avf_device_event_callback_t on_device_event;
    avf_stt_stream_event_callback_t on_stream_event;
} avf_session_config_t;

AVF_API avf_session_config_t avf_session_config_default(void);
/* Enabled session capture and audio processing require 16 kHz mono.
 * Session TTS playback requires mono output. Standalone audio APIs support multiple channels. */
AVF_API avf_status_t avf_session_create(const avf_session_config_t * config,
                                        avf_session_t ** out_session);
/* Terminal cleanup. Serialize with other calls and call outside session callbacks.
 * On return, NULL means ownership was consumed, even if draining reported an error.
 * A retained handle still requires cleanup and may be passed to close again. */
AVF_API avf_status_t avf_session_destroy(avf_session_t ** session);

AVF_API avf_status_t avf_session_start(avf_session_t * session);
/* Finalizes active speech and waits for queued work. Call from outside session callbacks. */
AVF_API avf_status_t avf_session_stop(avf_session_t * session);
AVF_API bool avf_session_is_running(const avf_session_t * session);

/* Synthesize via Supertonic 3 and feed playback and AEC3. Call outside capture and synthesis callbacks. */
AVF_API avf_status_t avf_session_speak_text(avf_session_t * session, const char * text);

/* Instant barge-in: cancel active TTS synthesis and drain playback buffer. */
AVF_API void avf_session_interrupt(avf_session_t * session);

/* Feed 16 kHz mono capture PCM directly. Call outside capture and synthesis callbacks. */
AVF_API avf_status_t avf_session_push_capture_pcm(avf_session_t * session,
                                                  const float * samples_16k_f32,
                                                  size_t n_samples);
/* Returns false when the session has no native audio device. */
AVF_API bool avf_session_get_audio_telemetry(const avf_session_t * session, avf_audio_stream_telemetry_t * out);
AVF_API uint64_t avf_session_playback_frames_discarded(const avf_session_t * session);
AVF_API float avf_session_last_vad_prob(const avf_session_t * session);

/* -------------------------------------------------------------------------- */
/* Level 1b: Independent Balbal CTC/PKM STT (GGUF + GGML/Vulkan/CPU)         */
/* -------------------------------------------------------------------------- */

typedef struct avf_balbal avf_balbal_t;

typedef struct avf_balbal_config_t {
    uint32_t struct_size;
    const char * model_path;     /* path to balbal-*.gguf */
    avf_backend_mode_t backend;  /* AUTO, VULKAN, GPU, CPU */
    int32_t device_index;        /* -1 => auto */
    int32_t threads;             /* 0 => auto */
    float temperature;           /* default 1.0f */
    float blank_bias;            /* default 0.0f */
    bool itn;                    /* default true */
    bool low_memory_idle;        /* default false */
    bool turkish_prefix_search;  /* default false */
    /* Added in ABI 1.5.0 (guarded by struct_size) */
    uint32_t max_vram_mb;        /* 0 => auto; advisory VRAM budget */
    uint32_t max_threads;        /* 0 => auto; upper bound on CPU threads */
} avf_balbal_config_t;

AVF_API avf_balbal_config_t avf_balbal_config_default(void);
AVF_API avf_status_t avf_balbal_create(const avf_balbal_config_t * config, avf_balbal_t ** out_balbal);
AVF_API void avf_balbal_free(avf_balbal_t * balbal);
AVF_API const char * avf_balbal_active_backend(const avf_balbal_t * balbal);
AVF_API avf_status_t avf_balbal_transcribe(avf_balbal_t * balbal,
                                           const float * samples_16k_f32,
                                           size_t n_samples,
                                           avf_stt_result_t * out_result);

/* -------------------------------------------------------------------------- */
/* ABI 1.5.0: Session Flush/Reset/Telemetry, Resource Usage & Model Manager   */
/* -------------------------------------------------------------------------- */

AVF_API avf_status_t avf_session_flush(avf_session_t * session);
AVF_API avf_status_t avf_session_reset(avf_session_t * session);
AVF_API bool avf_session_get_telemetry(const avf_session_t * session,
                                       avf_session_telemetry_t * out_telemetry);

AVF_API avf_status_t avf_get_resource_usage(avf_resource_usage_t * out_usage);
AVF_API avf_status_t avf_estimate_model_memory(avf_model_kind_t kind,
                                               const char * name,
                                               const char * quant,
                                               uint32_t * out_vram_mb,
                                               uint32_t * out_ram_mb);

AVF_API avf_cancel_token_t * avf_cancel_token_create(void);
AVF_API void avf_cancel_token_cancel(avf_cancel_token_t * token);
AVF_API int avf_cancel_token_is_cancelled(const avf_cancel_token_t * token);
AVF_API void avf_cancel_token_free(avf_cancel_token_t * token);

AVF_API avf_status_t avf_catalog_get_json(char ** out_json, size_t * out_len);
AVF_API void avf_string_free(char * ptr);
AVF_API avf_status_t avf_model_default_cache_root(char * out_buf, size_t out_cap);
AVF_API avf_status_t avf_model_default_cache_dir(char * out_buf, size_t out_cap);
AVF_API avf_status_t avf_model_resolve_cached(const char * kind,
                                              const char * name,
                                              const char * quant,
                                              const char * cache_dir, /* NULL => default */
                                              int verify,             /* 0 => fast sidecar, non-zero => full SHA-256 */
                                              char * out_path,
                                              size_t out_cap);
AVF_API avf_status_t avf_model_download(const char * kind,
                                        const char * name,
                                        const char * quant,
                                        const char * cache_dir, /* NULL => default */
                                        avf_cancel_token_t * cancel_token,
                                        avf_download_progress_cb_t on_progress,
                                        void * user_data,
                                        char * out_path,
                                        size_t out_cap);
AVF_API avf_status_t avf_model_delete(const char * kind,
                                      const char * name,
                                      const char * quant,
                                      const char * cache_dir /* NULL => default */);
AVF_API avf_status_t avf_model_verify_sha256(const char * file_path,
                                             const char * expected_sha256_hex);

#ifdef __cplusplus
}
#endif

#endif /* ASSISTVOXFLOW_H */
