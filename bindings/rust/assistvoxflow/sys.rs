#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

use std::os::raw::{c_char, c_int, c_void};

pub const AVF_ABI_VERSION_MAJOR: u32 = 2;
pub const AVF_ABI_VERSION_MINOR: u32 = 0;
pub const AVF_ABI_VERSION_PATCH: u32 = 0;
pub const AVF_ABI_VERSION: u32 =
    (AVF_ABI_VERSION_MAJOR << 16) | (AVF_ABI_VERSION_MINOR << 8) | AVF_ABI_VERSION_PATCH;

#[repr(C)]
pub struct avf_stt_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_stt_stream_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_tts_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_vad_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_denoiser_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_resampler_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_audio_stream_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_audio_proc_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_session_t { _p: [u8; 0] }
#[repr(C)]
pub struct avf_cancel_token_t { _p: [u8; 0] }

pub type avf_status_t = c_int;
pub const AVF_OK: avf_status_t = 0;
pub const AVF_ERR_INVALID_ARG: avf_status_t = 1;
pub const AVF_ERR_NOT_FOUND: avf_status_t = 2;
pub const AVF_ERR_LOAD_FAILED: avf_status_t = 3;
pub const AVF_ERR_UNSUPPORTED_BACKEND: avf_status_t = 4;
pub const AVF_ERR_NO_GPU: avf_status_t = 5;
pub const AVF_ERR_RUNTIME: avf_status_t = 6;
pub const AVF_ERR_CANCELLED: avf_status_t = 7;
pub const AVF_ERR_DISABLED_FEATURE: avf_status_t = 8;
pub const AVF_ERR_OOM: avf_status_t = 9;
pub const AVF_ERR_NETWORK: avf_status_t = 10;
pub const AVF_ERR_CHECKSUM: avf_status_t = 11;
pub const AVF_ERR_DEVICE_DISCONNECTED: avf_status_t = 12;

pub type avf_backend_mode_t = c_int;
pub const AVF_BACKEND_AUTO: avf_backend_mode_t = 0;
pub const AVF_BACKEND_CPU: avf_backend_mode_t = 1;
pub const AVF_BACKEND_GPU: avf_backend_mode_t = 2;
pub const AVF_BACKEND_VULKAN: avf_backend_mode_t = 3;
pub const AVF_BACKEND_METAL: avf_backend_mode_t = 4;
pub const AVF_BACKEND_CUDA: avf_backend_mode_t = 5;
pub const AVF_BACKEND_OPENCL: avf_backend_mode_t = 6;
pub const AVF_BACKEND_NPU: avf_backend_mode_t = 7;

pub type avf_device_type_t = c_int;
pub const AVF_DEVICE_CPU: avf_device_type_t = 0;
pub const AVF_DEVICE_IGPU: avf_device_type_t = 1;
pub const AVF_DEVICE_GPU: avf_device_type_t = 2;
pub const AVF_DEVICE_NPU: avf_device_type_t = 3;

pub type avf_model_kind_t = c_int;
pub const AVF_MODEL_STT: avf_model_kind_t = 0;
pub const AVF_MODEL_TTS: avf_model_kind_t = 1;
pub const AVF_MODEL_VAD: avf_model_kind_t = 2;
pub const AVF_MODEL_DENOISER: avf_model_kind_t = 3;

pub type avf_audio_mode_t = c_int;
pub const AVF_AUDIO_CAPTURE: avf_audio_mode_t = 1;
pub const AVF_AUDIO_PLAYBACK: avf_audio_mode_t = 2;
pub const AVF_AUDIO_DUPLEX: avf_audio_mode_t = 3;

pub type avf_resample_quality_t = c_int;
pub const AVF_RESAMPLE_LINEAR: avf_resample_quality_t = 0;
pub const AVF_RESAMPLE_SINC: avf_resample_quality_t = 1;

pub type avf_stt_stream_mode_t = c_int;
pub const AVF_STT_STREAM_NONE: avf_stt_stream_mode_t = 0;
pub const AVF_STT_STREAM_AUTO: avf_stt_stream_mode_t = 1;
pub const AVF_STT_STREAM_LOCAL_AGREEMENT: avf_stt_stream_mode_t = 2;
pub const AVF_STT_STREAM_TOKEN_TIMESTAMPS: avf_stt_stream_mode_t = 3;

pub type avf_denoise_mode_t = c_int;
pub const AVF_DENOISE_OFF: avf_denoise_mode_t = 0;
pub const AVF_DENOISE_VAD_ONLY: avf_denoise_mode_t = 1;
pub const AVF_DENOISE_STT_ONLY: avf_denoise_mode_t = 2;
pub const AVF_DENOISE_FULL: avf_denoise_mode_t = 3;

pub type avf_barge_in_strategy_t = c_int;
pub const AVF_BARGE_IN_IMMEDIATE: avf_barge_in_strategy_t = 0;
pub const AVF_BARGE_IN_SUSTAINED: avf_barge_in_strategy_t = 1;
pub const AVF_BARGE_IN_HIGH_THRESHOLD: avf_barge_in_strategy_t = 2;
pub const AVF_BARGE_IN_STT_CONFIRMED: avf_barge_in_strategy_t = 3;

pub type avf_vad_event_type_t = c_int;
pub const AVF_VAD_EVENT_FRAME: avf_vad_event_type_t = 0;
pub const AVF_VAD_EVENT_SPEECH_START: avf_vad_event_type_t = 1;
pub const AVF_VAD_EVENT_SPEECH_END: avf_vad_event_type_t = 2;

pub type avf_device_event_type_t = c_int;
pub const AVF_DEVICE_EVENT_STARTED: avf_device_event_type_t = 0;
pub const AVF_DEVICE_EVENT_STOPPED: avf_device_event_type_t = 1;
pub const AVF_DEVICE_EVENT_REROUTED: avf_device_event_type_t = 2;
pub const AVF_DEVICE_EVENT_DISCONNECTED: avf_device_event_type_t = 3;
pub const AVF_DEVICE_EVENT_INTERRUPTED: avf_device_event_type_t = 4;
pub const AVF_DEVICE_EVENT_RESUMED: avf_device_event_type_t = 5;

#[repr(C)]
#[derive(Debug, Clone)]
pub struct avf_device_info_t {
    pub index: i32,
    pub vulkan_index: i32,
    pub device_type: avf_device_type_t,
    pub name: [c_char; 128],
    pub description: [c_char; 256],
    pub free_memory_bytes: u64,
    pub total_memory_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_capabilities_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub stt_enabled: bool,
    pub tts_enabled: bool,
    pub vad_enabled: bool,
    pub gtcrn_enabled: bool,
    pub aec3_enabled: bool,
    pub agc2_enabled: bool,
    pub audio_io_enabled: bool,
    pub vulkan_enabled: bool,
    pub cuda_enabled: bool,
    pub metal_enabled: bool,
    pub device_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_hardware_profile_t {
    pub struct_size: u32,
    pub best_device: avf_device_type_t,
    pub vram_mb: u32,
    pub ram_mb: u32,
    pub cpu_cores: u32,
    pub vulkan_available: bool,
    pub cuda_available: bool,
    pub metal_available: bool,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct avf_model_spec_t {
    pub struct_size: u32,
    pub kind: avf_model_kind_t,
    pub name: [c_char; 64],
    pub quant: [c_char; 32],
    pub filename: [c_char; 128],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_audio_buffer_t {
    pub samples: *mut f32,
    pub n_samples: usize,
    pub sample_rate: i32,
    pub channels: i32,
    pub duration_s: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_stt_segment_t {
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub text: *mut c_char,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct avf_stt_result_t {
    pub text: *mut c_char,
    pub language: [c_char; 16],
    pub segments: *mut avf_stt_segment_t,
    pub n_segments: usize,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct avf_audio_device_info_t {
    pub index: i32,
    pub is_capture: bool,
    pub is_playback: bool,
    pub is_default: bool,
    pub is_loopback: bool,
    pub name: [c_char; 256],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_vad_event_t {
    pub struct_size: u32,
    pub event_type: avf_vad_event_type_t,
    pub speech_prob: f32,
    pub is_speaking: bool,
    pub silence_duration_ms: i32,
    pub speech_duration_ms: i32,
    pub timestamp_ms: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_device_event_t {
    pub struct_size: u32,
    pub event_type: avf_device_event_type_t,
    pub is_capture: bool,
    pub device_index: i32,
    pub timestamp_ms: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_stt_stream_event_t {
    pub struct_size: u32,
    pub confirmed_text: *const c_char,
    pub partial_text: *const c_char,
    pub is_final: bool,
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub inference_ms: f64,
    pub segments: *const avf_stt_segment_t,
    pub n_segments: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_resource_usage_t {
    pub struct_size: u32,
    pub rss_mb: u32,
    pub estimated_vram_mb: u32,
    pub vram_budget_mb: u32,
    pub active_threads: u32,
    pub vram_budget_is_advisory: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_session_telemetry_t {
    pub struct_size: u32,
    pub capture_input_frames_dropped: u64,
    pub capture_ring_frames_dropped: u64,
    pub playback_underrun_frames: u64,
    pub processed_pcm_samples: u64,
    pub utterances_completed: u64,
    pub last_vad_ms: f64,
    pub last_denoise_ms: f64,
    pub last_stt_ms: f64,
    pub last_end_to_end_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct avf_audio_stream_telemetry_t {
    pub capture_input_frames: u64,
    pub capture_input_frames_dropped: u64,
    pub capture_output_frames: u64,
    pub capture_ring_frames_dropped: u64,
    pub capture_resampler_errors: u64,
    pub render_frames_dropped: u64,
    pub playback_frames_written: u64,
    pub playback_frames_rendered: u64,
    pub playback_underrun_frames: u64,
    pub capture_input_rate: i32,
    pub capture_output_rate: i32,
    pub playback_rate: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_whisper_options_t {
    pub translate: bool,
    pub flash_attn: bool,
    pub beam_size: i32,
    pub initial_prompt: *const c_char,
    pub no_timestamps: bool,
    pub suppress_blank: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_balbal_options_t {
    pub blank_bias: f32,
    pub itn: bool,
    pub low_memory_idle: bool,
    pub turkish_prefix_search: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_stt_config_t {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub language: *const c_char,
    pub backend: avf_backend_mode_t,
    pub device_index: i32,
    pub threads: i32,
    pub temperature: f32,
    pub whisper: avf_whisper_options_t,
    pub balbal: avf_balbal_options_t,
    pub max_vram_mb: u32,
    pub max_threads: u32,
}

pub type avf_stt_stream_callback_t = Option<
    extern "C" fn(agreed_text: *const c_char, partial_text: *const c_char, is_final: bool, user_data: *mut c_void),
>;
pub type avf_stt_stream_event_callback_t =
    Option<extern "C" fn(event: *const avf_stt_stream_event_t, user_data: *mut c_void)>;
pub type avf_tts_pcm_callback_t = Option<
    extern "C" fn(samples: *const f32, n_samples: usize, sample_rate: i32, chunk_index: i32, is_last: bool, user_data: *mut c_void),
>;
pub type avf_audio_capture_callback_t = Option<
    extern "C" fn(samples: *const f32, n_frames: usize, sample_rate: i32, channels: i32, user_data: *mut c_void),
>;
pub type avf_device_event_callback_t =
    Option<extern "C" fn(event: *const avf_device_event_t, user_data: *mut c_void)>;
pub type avf_session_utterance_callback_t = Option<
    extern "C" fn(result: *const avf_stt_result_t, pcm_16k: *const f32, n_samples: usize, user_data: *mut c_void),
>;
pub type avf_session_speech_callback_t = Option<extern "C" fn(is_speaking: bool, user_data: *mut c_void)>;
pub type avf_session_vad_callback_t = Option<extern "C" fn(vad_prob: f32, is_speaking: bool, user_data: *mut c_void)>;
pub type avf_session_error_callback_t =
    Option<extern "C" fn(status: avf_status_t, message: *const c_char, user_data: *mut c_void)>;
pub type avf_session_processed_pcm_callback_t =
    Option<extern "C" fn(pcm_16k: *const f32, n_samples: usize, timestamp_ms: i64, user_data: *mut c_void)>;
pub type avf_session_vad_event_callback_t =
    Option<extern "C" fn(event: *const avf_vad_event_t, user_data: *mut c_void)>;
pub type avf_download_progress_cb_t =
    Option<extern "C" fn(downloaded_bytes: u64, total_bytes: u64, user_data: *mut c_void) -> c_int>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_stt_stream_config_t {
    pub struct_size: u32,
    pub mode: avf_stt_stream_mode_t,
    pub step_ms: i32,
    pub max_window_ms: i32,
    pub timestamp_tail_frames: i32,
    pub adaptive_final_refinement: bool,
    pub on_transcript: avf_stt_stream_callback_t,
    pub user_data: *mut c_void,
    pub on_stream_event: avf_stt_stream_event_callback_t,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_tts_config_t {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub voice: *const c_char,
    pub language: *const c_char,
    pub steps: i32,
    pub speed: f32,
    pub seed: i32,
    pub backend: avf_backend_mode_t,
    pub device_index: i32,
    pub threads: i32,
    pub stream_chunk_tokens: i32,
    pub prewarm: bool,
    pub stream_first_chunk_tokens: i32,
    pub stream_min_chunk_tokens: i32,
    pub stream_chunk_tolerance_pct: i32,
    pub stream_max_chunk_tokens: i32,
    pub stream_adaptive: bool,
    pub max_vram_mb: u32,
    pub max_threads: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_vad_config_t {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub threshold: f32,
    pub min_speech_ms: i32,
    pub min_silence_ms: i32,
    pub max_speech_s: f32,
    pub speech_pad_ms: i32,
    pub threads: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_denoiser_config_t {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub threads: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_audio_stream_config_t {
    pub struct_size: u32,
    pub mode: avf_audio_mode_t,
    pub capture_device_index: i32,
    pub playback_device_index: i32,
    pub capture_sample_rate: i32,
    pub capture_channels: i32,
    pub playback_sample_rate: i32,
    pub playback_channels: i32,
    pub period_size_ms: i32,
    pub ring_buffer_ms: i32,
    pub resample_quality: avf_resample_quality_t,
    pub on_capture: avf_audio_capture_callback_t,
    pub user_data: *mut c_void,
    pub on_device_event: avf_device_event_callback_t,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_audio_proc_config_t {
    pub struct_size: u32,
    pub sample_rate: i32,
    pub channels: i32,
    pub enable_aec3: bool,
    pub enable_agc2: bool,
    pub enable_high_pass_filter: bool,
    pub stream_delay_ms: i32,
    pub agc2_fixed_gain_db: f32,
    pub agc2_headroom_db: f32,
    pub agc2_max_gain_db: f32,
    pub agc2_initial_gain_db: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct avf_session_config_t {
    pub struct_size: u32,
    pub stt: avf_stt_config_t,
    pub stt_stream: avf_stt_stream_config_t,
    pub tts: avf_tts_config_t,
    pub vad: avf_vad_config_t,
    pub denoiser: avf_denoiser_config_t,
    pub audio_proc: avf_audio_proc_config_t,
    pub audio_stream: avf_audio_stream_config_t,
    pub enable_stt: bool,
    pub enable_tts: bool,
    pub enable_vad: bool,
    pub enable_denoiser: bool,
    pub enable_audio_proc: bool,
    pub enable_audio_io: bool,
    pub enable_barge_in: bool,
    pub stt_stream_mode: avf_stt_stream_mode_t,
    pub denoise_mode: avf_denoise_mode_t,
    pub end_silence_ms: i32,
    pub max_utterance_ms: i32,
    pub pre_roll_ms: i32,
    pub on_utterance: avf_session_utterance_callback_t,
    pub on_partial_transcript: avf_stt_stream_callback_t,
    pub on_speech_state: avf_session_speech_callback_t,
    pub on_error: avf_session_error_callback_t,
    pub user_data: *mut c_void,
    pub barge_in_strategy: avf_barge_in_strategy_t,
    pub barge_in_min_speech_ms: i32,
    pub barge_in_vad_threshold: f32,
    pub on_vad_prob: avf_session_vad_callback_t,
    pub on_processed_pcm: avf_session_processed_pcm_callback_t,
    pub on_vad_event: avf_session_vad_event_callback_t,
    pub on_device_event: avf_device_event_callback_t,
    pub on_stream_event: avf_stt_stream_event_callback_t,
}

extern "C" {
    pub fn avf_version() -> *const c_char;
    pub fn avf_abi_version() -> u32;
    pub fn avf_status_string(status: avf_status_t) -> *const c_char;
    pub fn avf_last_error() -> *const c_char;

    pub fn avf_get_capabilities(out_caps: *mut avf_capabilities_t) -> avf_status_t;
    pub fn avf_get_hardware_profile(out_profile: *mut avf_hardware_profile_t) -> avf_status_t;
    pub fn avf_recommend_model(kind: avf_model_kind_t, preferred_model: *const c_char, preferred_quant: *const c_char, out_spec: *mut avf_model_spec_t) -> avf_status_t;
    pub fn avf_list_devices(out_devices: *mut avf_device_info_t, max_devices: usize, out_count: *mut usize) -> avf_status_t;
    pub fn avf_audio_list_devices(capture: bool, out_devices: *mut avf_audio_device_info_t, max_devices: usize, out_count: *mut usize) -> avf_status_t;
    pub fn avf_audio_buffer_free(buf: *mut avf_audio_buffer_t);
    pub fn avf_stt_result_free(res: *mut avf_stt_result_t);

    pub fn avf_stt_config_default() -> avf_stt_config_t;
    pub fn avf_stt_create(config: *const avf_stt_config_t, out_stt: *mut *mut avf_stt_t) -> avf_status_t;
    pub fn avf_stt_free(stt: *mut avf_stt_t);
    pub fn avf_stt_active_backend(stt: *const avf_stt_t) -> *const c_char;
    pub fn avf_stt_transcribe_pcm(stt: *mut avf_stt_t, samples_16k_f32: *const f32, n_samples: usize, out_result: *mut avf_stt_result_t) -> avf_status_t;
    pub fn avf_stt_transcribe_file(stt: *mut avf_stt_t, audio_path: *const c_char, optional_denoiser: *mut avf_denoiser_t, optional_vad: *mut avf_vad_t, out_result: *mut avf_stt_result_t) -> avf_status_t;

    pub fn avf_stt_stream_config_default() -> avf_stt_stream_config_t;
    pub fn avf_stt_stream_create(stt: *mut avf_stt_t, config: *const avf_stt_stream_config_t, out_stream: *mut *mut avf_stt_stream_t) -> avf_status_t;
    pub fn avf_stt_stream_free(stream: *mut avf_stt_stream_t);
    pub fn avf_stt_stream_reset(stream: *mut avf_stt_stream_t);
    pub fn avf_stt_stream_push_pcm(stream: *mut avf_stt_stream_t, samples_16k_f32: *const f32, n_samples: usize) -> avf_status_t;
    pub fn avf_stt_stream_flush(stream: *mut avf_stt_stream_t, out_final: *mut avf_stt_result_t) -> avf_status_t;

    pub fn avf_tts_config_default() -> avf_tts_config_t;
    pub fn avf_tts_create(config: *const avf_tts_config_t, out_tts: *mut *mut avf_tts_t) -> avf_status_t;
    pub fn avf_tts_free(tts: *mut avf_tts_t);
    pub fn avf_tts_synthesize(tts: *mut avf_tts_t, text: *const c_char, out_audio: *mut avf_audio_buffer_t) -> avf_status_t;
    pub fn avf_tts_cancel(tts: *mut avf_tts_t);

    pub fn avf_vad_config_default() -> avf_vad_config_t;
    pub fn avf_denoiser_config_default() -> avf_denoiser_config_t;
    pub fn avf_audio_proc_config_default() -> avf_audio_proc_config_t;
    pub fn avf_audio_proc_create(config: *const avf_audio_proc_config_t, out_proc: *mut *mut avf_audio_proc_t) -> avf_status_t;
    pub fn avf_audio_proc_free(proc: *mut avf_audio_proc_t);
    pub fn avf_audio_proc_reset(proc: *mut avf_audio_proc_t) -> avf_status_t;
    pub fn avf_audio_proc_process_capture(proc: *mut avf_audio_proc_t, in_10ms_f32: *const f32, n_frames: usize, out_10ms_f32: *mut f32) -> avf_status_t;

    pub fn avf_audio_stream_config_default() -> avf_audio_stream_config_t;
    pub fn avf_audio_stream_create(config: *const avf_audio_stream_config_t, out_stream: *mut *mut avf_audio_stream_t) -> avf_status_t;
    pub fn avf_audio_stream_free(stream: *mut avf_audio_stream_t);
    pub fn avf_audio_stream_start(stream: *mut avf_audio_stream_t) -> avf_status_t;
    pub fn avf_audio_stream_stop(stream: *mut avf_audio_stream_t) -> avf_status_t;
    pub fn avf_audio_stream_get_telemetry(stream: *const avf_audio_stream_t, out: *mut avf_audio_stream_telemetry_t) -> bool;

    pub fn avf_session_config_default() -> avf_session_config_t;
    pub fn avf_session_create(config: *const avf_session_config_t, out_session: *mut *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_destroy(session: *mut *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_start(session: *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_stop(session: *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_is_running(session: *const avf_session_t) -> bool;
    pub fn avf_session_speak_text(session: *mut avf_session_t, text: *const c_char) -> avf_status_t;
    pub fn avf_session_interrupt(session: *mut avf_session_t);
    pub fn avf_session_push_capture_pcm(session: *mut avf_session_t, samples_16k_f32: *const f32, n_samples: usize) -> avf_status_t;
    pub fn avf_session_flush(session: *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_reset(session: *mut avf_session_t) -> avf_status_t;
    pub fn avf_session_get_telemetry(session: *const avf_session_t, out_telemetry: *mut avf_session_telemetry_t) -> bool;
    pub fn avf_session_get_audio_telemetry(session: *const avf_session_t, out: *mut avf_audio_stream_telemetry_t) -> bool;
    pub fn avf_session_last_vad_prob(session: *const avf_session_t) -> f32;

    pub fn avf_get_resource_usage(out_usage: *mut avf_resource_usage_t) -> avf_status_t;
    pub fn avf_estimate_model_memory(kind: avf_model_kind_t, name: *const c_char, quant: *const c_char, out_vram_mb: *mut u32, out_ram_mb: *mut u32) -> avf_status_t;

    pub fn avf_cancel_token_create() -> *mut avf_cancel_token_t;
    pub fn avf_cancel_token_cancel(token: *mut avf_cancel_token_t);
    pub fn avf_cancel_token_is_cancelled(token: *const avf_cancel_token_t) -> c_int;
    pub fn avf_cancel_token_free(token: *mut avf_cancel_token_t);

    pub fn avf_catalog_get_json(out_json: *mut *mut c_char, out_len: *mut usize) -> avf_status_t;
    pub fn avf_string_free(ptr: *mut c_char);
    pub fn avf_model_default_cache_root(out_buf: *mut c_char, out_cap: usize) -> avf_status_t;
    pub fn avf_model_default_cache_dir(out_buf: *mut c_char, out_cap: usize) -> avf_status_t;
    pub fn avf_model_resolve_cached(kind: *const c_char, name: *const c_char, quant: *const c_char, cache_dir: *const c_char, verify: c_int, out_path: *mut c_char, out_cap: usize) -> avf_status_t;
    pub fn avf_model_download(kind: *const c_char, name: *const c_char, quant: *const c_char, cache_dir: *const c_char, cancel_token: *mut avf_cancel_token_t, on_progress: avf_download_progress_cb_t, user_data: *mut c_void, out_path: *mut c_char, out_cap: usize) -> avf_status_t;
    pub fn avf_model_delete(kind: *const c_char, name: *const c_char, quant: *const c_char, cache_dir: *const c_char) -> avf_status_t;
    pub fn avf_model_verify_sha256(file_path: *const c_char, expected_sha256_hex: *const c_char) -> avf_status_t;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn device_array_layout() {
        // addr_of! keeps this test compatible with Rust 1.75.
        let item = std::mem::MaybeUninit::<avf_audio_device_info_t>::uninit();
        let ptr = item.as_ptr();
        assert_eq!(std::mem::align_of::<avf_audio_device_info_t>(), 4);
        assert_eq!(size_of::<[avf_audio_device_info_t; 2]>(), 528);
        unsafe {
            assert_eq!(std::ptr::addr_of!((*ptr).is_loopback) as usize - ptr as usize, 7);
            assert_eq!(std::ptr::addr_of!((*ptr).name) as usize - ptr as usize, 8);
        }
    }

    #[test]
    fn abi_struct_sizes_match_c_defaults() {
        unsafe {
            assert_eq!(avf_abi_version(), AVF_ABI_VERSION);
            assert_eq!(avf_stt_config_default().struct_size as usize, size_of::<avf_stt_config_t>());
            assert_eq!(avf_stt_stream_config_default().struct_size as usize, size_of::<avf_stt_stream_config_t>());
            assert_eq!(avf_tts_config_default().struct_size as usize, size_of::<avf_tts_config_t>());
            assert_eq!(avf_audio_stream_config_default().struct_size as usize, size_of::<avf_audio_stream_config_t>());
            assert_eq!(avf_audio_proc_config_default().struct_size as usize, size_of::<avf_audio_proc_config_t>());
            assert_eq!(avf_session_config_default().struct_size as usize, size_of::<avf_session_config_t>());
        }
    }
}
