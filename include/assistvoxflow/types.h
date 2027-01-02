#ifndef ASSISTVOXFLOW_TYPES_H
#define ASSISTVOXFLOW_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(AVF_BUILD_SHARED)
#    define AVF_API __declspec(dllexport)
#  elif defined(AVF_USE_SHARED)
#    define AVF_API __declspec(dllimport)
#  else
#    define AVF_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define AVF_API __attribute__((visibility("default")))
#else
#  define AVF_API
#endif

#define AVF_VERSION_STRING "1.5.1"

/* Independent of the product release. Array strides and by-value layouts are frozen per ABI. */
#define AVF_ABI_VERSION_MAJOR 2
#define AVF_ABI_VERSION_MINOR 0
#define AVF_ABI_VERSION_PATCH 0
#define AVF_ABI_VERSION \
    (((uint32_t)AVF_ABI_VERSION_MAJOR << 16) | \
     ((uint32_t)AVF_ABI_VERSION_MINOR << 8)  | \
     ((uint32_t)AVF_ABI_VERSION_PATCH))

typedef enum avf_status_t {
    AVF_OK = 0,
    AVF_ERR_INVALID_ARG = 1,
    AVF_ERR_NOT_FOUND = 2,
    AVF_ERR_LOAD_FAILED = 3,
    AVF_ERR_UNSUPPORTED_BACKEND = 4,
    AVF_ERR_NO_GPU = 5,
    AVF_ERR_RUNTIME = 6,
    AVF_ERR_CANCELLED = 7,
    AVF_ERR_DISABLED_FEATURE = 8,
    /* Added in ABI 1.5.0 (numeric values 0..8 preserved) */
    AVF_ERR_OOM = 9,
    AVF_ERR_NETWORK = 10,
    AVF_ERR_CHECKSUM = 11,
    AVF_ERR_DEVICE_DISCONNECTED = 12
} avf_status_t;

typedef enum avf_backend_mode_t {
    AVF_BACKEND_AUTO = 0,   /* Best available: NPU > Discrete GPU > iGPU > CPU */
    AVF_BACKEND_CPU = 1,    /* Force CPU execution */
    AVF_BACKEND_GPU = 2,    /* Force GPU (no silent CPU fallback) */
    AVF_BACKEND_VULKAN = 3, /* Force Vulkan (no silent CPU fallback) */
    AVF_BACKEND_METAL = 4,  /* Force Metal (no silent CPU fallback) */
    AVF_BACKEND_CUDA = 5,   /* Force CUDA (no silent CPU fallback) */
    AVF_BACKEND_OPENCL = 6, /* Force OpenCL (no silent CPU fallback) */
    AVF_BACKEND_NPU = 7     /* Force NPU (no silent CPU fallback) */
} avf_backend_mode_t;

typedef enum avf_device_type_t {
    AVF_DEVICE_CPU = 0,
    AVF_DEVICE_IGPU = 1,
    AVF_DEVICE_GPU = 2,
    AVF_DEVICE_NPU = 3
} avf_device_type_t;

typedef struct avf_device_info_t {
    int32_t index;
    int32_t vulkan_index; /* -1 if not a Vulkan device */
    avf_device_type_t type;
    char name[128];
    char description[256];
    uint64_t free_memory_bytes;
    uint64_t total_memory_bytes;
} avf_device_info_t;

typedef struct avf_capabilities_t {
    uint32_t struct_size;
    uint32_t abi_version;
    bool stt_enabled;
    bool tts_enabled;
    bool vad_enabled;
    bool gtcrn_enabled;
    bool aec3_enabled;
    bool agc2_enabled;
    bool audio_io_enabled;
    bool vulkan_enabled;
    bool cuda_enabled;
    bool metal_enabled;
    uint32_t device_count;
} avf_capabilities_t;

typedef enum avf_model_kind_t {
    AVF_MODEL_STT      = 0,
    AVF_MODEL_TTS      = 1,
    AVF_MODEL_VAD      = 2,
    AVF_MODEL_DENOISER = 3
} avf_model_kind_t;

typedef struct avf_hardware_profile_t {
    uint32_t struct_size;
    avf_device_type_t best_device;
    uint32_t vram_mb;
    uint32_t ram_mb;
    uint32_t cpu_cores;
    bool vulkan_available;
    bool cuda_available;
    bool metal_available;
} avf_hardware_profile_t;

typedef struct avf_model_spec_t {
    uint32_t struct_size;
    avf_model_kind_t kind;
    char name[64];
    char quant[32];
    char filename[128];
} avf_model_spec_t;

typedef struct avf_audio_buffer_t {
    float * samples;
    size_t n_samples;
    int32_t sample_rate;
    int32_t channels;
    float duration_s;
} avf_audio_buffer_t;

typedef struct avf_stt_segment_t {
    int64_t t0_ms;
    int64_t t1_ms;
    char * text;
} avf_stt_segment_t;

typedef struct avf_stt_result_t {
    char * text;
    char language[16];
    avf_stt_segment_t * segments;
    size_t n_segments;
} avf_stt_result_t;

typedef enum avf_audio_mode_t {
    AVF_AUDIO_CAPTURE  = 1,
    AVF_AUDIO_PLAYBACK = 2,
    AVF_AUDIO_DUPLEX   = 3
} avf_audio_mode_t;

typedef enum avf_resample_quality_t {
    AVF_RESAMPLE_LINEAR = 0,
    AVF_RESAMPLE_SINC   = 1
} avf_resample_quality_t;

typedef struct avf_audio_device_info_t {
    int32_t index;
    bool is_capture;
    bool is_playback;
    bool is_default;
    bool is_loopback;
    char name[256];
} avf_audio_device_info_t;

/* C99-compatible compile-time guard against short enums and incompatible packing. */
typedef char avf_require_native_layout[
    sizeof(bool) == 1 && sizeof(avf_device_type_t) == 4 &&
    offsetof(avf_audio_device_info_t, name) == 8 && sizeof(avf_audio_device_info_t) == 264 &&
    (sizeof(void *) != 8 || offsetof(avf_device_info_t, free_memory_bytes) == 400) ? 1 : -1];

typedef enum avf_stt_stream_mode_t {
    AVF_STT_STREAM_NONE            = 0, /* Turn-based: decode once at speech end (lightest CPU/energy) */
    AVF_STT_STREAM_AUTO            = 1, /* GPU/NPU => token timestamps, iGPU/CPU => LocalAgreement-2 */
    AVF_STT_STREAM_LOCAL_AGREEMENT = 2, /* Prefix agreement across consecutive windows (flash_attn safe) */
    AVF_STT_STREAM_TOKEN_TIMESTAMPS = 3  /* Whisper token timestamps with a trailing margin */
} avf_stt_stream_mode_t;

typedef enum avf_denoise_mode_t {
    AVF_DENOISE_OFF      = 0, /* GTCRN disabled */
    AVF_DENOISE_VAD_ONLY = 1, /* GTCRN feeds VAD only; Whisper gets AEC/AGC PCM */
    AVF_DENOISE_STT_ONLY = 2, /* GTCRN feeds Whisper only; VAD gets AEC/AGC PCM */
    AVF_DENOISE_FULL     = 3  /* GTCRN feeds both VAD and Whisper */
} avf_denoise_mode_t;

/* Added in ABI 1.5.0: enriched VAD, device disconnect, stream timestamps, and telemetry */
typedef enum avf_vad_event_type_t {
    AVF_VAD_EVENT_FRAME        = 0,
    AVF_VAD_EVENT_SPEECH_START = 1,
    AVF_VAD_EVENT_SPEECH_END   = 2
} avf_vad_event_type_t;

typedef struct avf_vad_event_t {
    uint32_t struct_size;
    avf_vad_event_type_t type;
    float speech_prob;
    bool is_speaking;
    int32_t silence_duration_ms;
    int32_t speech_duration_ms;
    int64_t timestamp_ms;
} avf_vad_event_t;

typedef enum avf_device_event_type_t {
    AVF_DEVICE_EVENT_STARTED      = 0,
    AVF_DEVICE_EVENT_STOPPED      = 1,
    AVF_DEVICE_EVENT_REROUTED     = 2,
    AVF_DEVICE_EVENT_DISCONNECTED = 3,
    AVF_DEVICE_EVENT_INTERRUPTED  = 4,
    AVF_DEVICE_EVENT_RESUMED      = 5
} avf_device_event_type_t;

typedef struct avf_device_event_t {
    uint32_t struct_size;
    avf_device_event_type_t type;
    bool is_capture;
    int32_t device_index;
    int64_t timestamp_ms;
} avf_device_event_t;

typedef struct avf_stt_stream_event_t {
    uint32_t struct_size;
    const char * confirmed_text;
    const char * partial_text;
    bool is_final;
    int64_t t0_ms;
    int64_t t1_ms;
    double inference_ms;
    const avf_stt_segment_t * segments;
    size_t n_segments;
} avf_stt_stream_event_t;

typedef struct avf_resource_usage_t {
    uint32_t struct_size;
    uint32_t rss_mb;
    uint32_t estimated_vram_mb;
    uint32_t vram_budget_mb;
    uint32_t active_threads;
    bool vram_budget_is_advisory; /* always true */
} avf_resource_usage_t;

typedef struct avf_session_telemetry_t {
    uint32_t struct_size;
    uint64_t capture_input_frames_dropped;
    uint64_t capture_ring_frames_dropped;
    uint64_t playback_underrun_frames;
    uint64_t processed_pcm_samples;
    uint64_t utterances_completed;
    double last_vad_ms;
    double last_denoise_ms;
    double last_stt_ms;
    double last_end_to_end_ms;
} avf_session_telemetry_t;

#ifdef __cplusplus
}
#endif

#endif /* ASSISTVOXFLOW_TYPES_H */
