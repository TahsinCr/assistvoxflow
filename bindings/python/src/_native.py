from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import sys
from ctypes import (
    CDLL,
    CFUNCTYPE,
    POINTER,
    Structure,
    c_bool,
    c_char,
    c_char_p,
    c_float,
    c_int8,
    c_int32,
    c_int64,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from ctypes.util import find_library
from pathlib import Path


def _lib_names() -> list[str]:
    if sys.platform == "win32":
        return ["assistvoxflow-2.dll", "libassistvoxflow-2.dll"]
    if sys.platform == "darwin":
        return ["libassistvoxflow.dylib"]
    return ["libassistvoxflow.so"]


_DLL_DIR_HANDLES: list[object] = []


def _register_dll_dir(path: Path) -> None:
    if sys.platform == "win32" and hasattr(os, "add_dll_directory") and path.is_dir():
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(path)))


def _prepend_ld_library_path(paths: list[Path]) -> None:
    if sys.platform == "win32":
        for p in paths:
            _register_dll_dir(p)
        return
    var = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    existing = [x for x in os.environ.get(var, "").split(os.pathsep) if x]
    additions = [str(p) for p in paths if p.is_dir() and str(p) not in existing]
    if additions:
        os.environ[var] = os.pathsep.join([*additions, *existing])


def configure_cuda_backend_env() -> None:
    if not os.environ.get("GGML_BACKEND_PATH"):
        try:
            spec = importlib.util.find_spec("assistvoxflow_cuda")
        except ModuleNotFoundError:
            spec = None
        if spec is not None:
            cuda_mod = importlib.import_module("assistvoxflow_cuda")
            backend = cuda_mod.backend_path()
            if isinstance(backend, str) and backend:
                os.environ["GGML_BACKEND_PATH"] = backend

    lib_dirs: list[Path] = []
    subdir = "bin" if sys.platform == "win32" else "lib"
    for pkg_name in ("nvidia.cublas", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except ModuleNotFoundError:
            spec = None
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                cand = Path(loc) / subdir
                if cand.is_dir():
                    lib_dirs.append(cand)
    if lib_dirs:
        _prepend_ld_library_path(lib_dirs)


def _find_library() -> str:
    env_path = os.environ.get("ASSISTVOXFLOW_LIB")
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"ASSISTVOXFLOW_LIB does not point to a file: {candidate}")
        _register_dll_dir(candidate.parent)
        return str(candidate)

    here = Path(__file__).resolve()
    root = here.parents[3]
    search_dirs = [
        here.parent / "_libs",
        here.parent / "_bin",
        here.parent,
        root / "build-package-vulkan",
        root / "build-package-cuda",
        root / "build-package-metal",
        root / "build-package",
        root / "build-cpu",
        root / "build",
        root / "build" / "Release",
        root / "install" / "lib",
        Path("/usr/local/lib"),
        Path("/usr/lib"),
    ]
    for d in search_dirs:
        for name in _lib_names():
            cand = d / name
            if cand.is_file():
                _register_dll_dir(d)
                return str(cand)

    installed = find_library("assistvoxflow-2" if sys.platform == "win32" else "assistvoxflow")
    if installed:
        return installed

    raise RuntimeError(
        "Could not locate libassistvoxflow shared library. "
        "Build with -DAVF_BUILD_SHARED=ON or set ASSISTVOXFLOW_LIB=/path/to/libassistvoxflow.so"
    )


class AvfDeviceInfo(Structure):
    _fields_ = [
        ("index", c_int32),
        ("vulkan_index", c_int32),
        ("type", c_int32),
        ("name", c_char * 128),
        ("description", c_char * 256),
        ("free_memory_bytes", c_uint64),
        ("total_memory_bytes", c_uint64),
    ]


class AvfCapabilities(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("abi_version", c_uint32),
        ("stt_enabled", c_bool),
        ("tts_enabled", c_bool),
        ("vad_enabled", c_bool),
        ("gtcrn_enabled", c_bool),
        ("aec3_enabled", c_bool),
        ("agc2_enabled", c_bool),
        ("audio_io_enabled", c_bool),
        ("vulkan_enabled", c_bool),
        ("cuda_enabled", c_bool),
        ("metal_enabled", c_bool),
        ("device_count", c_uint32),
    ]


class AvfHardwareProfile(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("best_device", c_int32),
        ("vram_mb", c_uint32),
        ("ram_mb", c_uint32),
        ("cpu_cores", c_uint32),
        ("vulkan_available", c_bool),
        ("cuda_available", c_bool),
        ("metal_available", c_bool),
    ]


class AvfModelSpec(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_int32),
        ("name", c_char * 64),
        ("quant", c_char * 32),
        ("filename", c_char * 128),
    ]


class AvfAudioBuffer(Structure):
    _fields_ = [
        ("samples", POINTER(c_float)),
        ("n_samples", c_size_t),
        ("sample_rate", c_int32),
        ("channels", c_int32),
        ("duration_s", c_float),
    ]


class AvfSttSegment(Structure):
    _fields_ = [
        ("t0_ms", c_int64),
        ("t1_ms", c_int64),
        ("text", c_char_p),
    ]


class AvfSttResult(Structure):
    _fields_ = [
        ("text", c_char_p),
        ("language", c_char * 16),
        ("segments", POINTER(AvfSttSegment)),
        ("n_segments", c_size_t),
    ]


class AvfAudioDeviceInfo(Structure):
    _fields_ = [
        ("index", c_int32),
        ("is_capture", c_bool),
        ("is_playback", c_bool),
        ("is_default", c_bool),
        ("is_loopback", c_bool),
        ("name", c_char * 256),
    ]


class AvfWhisperOptions(Structure):
    _fields_ = [
        ("translate", c_bool),
        ("flash_attn", c_bool),
        ("beam_size", c_int32),
        ("initial_prompt", c_char_p),
        ("no_timestamps", c_bool),
        ("suppress_blank", c_bool),
    ]


class AvfBalbalOptions(Structure):
    _fields_ = [
        ("blank_bias", c_float),
        ("itn", c_bool),
        ("low_memory_idle", c_bool),
        ("turkish_prefix_search", c_bool),
    ]


class AvfSttConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("model_path", c_char_p),
        ("language", c_char_p),
        ("backend", c_int32),
        ("device_index", c_int32),
        ("threads", c_int32),
        ("temperature", c_float),
        ("whisper", AvfWhisperOptions),
        ("balbal", AvfBalbalOptions),
        ("max_vram_mb", c_uint32),
        ("max_threads", c_uint32),
    ]


class AvfSttRuntimeOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("language", c_char_p),
        ("temperature", c_float),
        ("translate", c_int8),
        ("beam_size", c_int32),
        ("initial_prompt", c_char_p),
        ("no_timestamps", c_int8),
        ("suppress_blank", c_int8),
        ("balbal_blank_bias", c_float),
        ("balbal_itn", c_int8),
        ("balbal_low_memory_idle", c_int8),
    ]


class AvfSttStreamConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_int32),
        ("step_ms", c_int32),
        ("max_window_ms", c_int32),
        ("timestamp_tail_frames", c_int32),
        ("adaptive_final_refinement", c_bool),
        ("on_transcript", c_void_p),
        ("user_data", c_void_p),
        ("on_stream_event", c_void_p),
    ]


class AvfBalbalConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("model_path", c_char_p),
        ("backend", c_int32),
        ("device_index", c_int32),
        ("threads", c_int32),
        ("temperature", c_float),
        ("blank_bias", c_float),
        ("itn", c_bool),
        ("low_memory_idle", c_bool),
        ("turkish_prefix_search", c_bool),
        ("max_vram_mb", c_uint32),
        ("max_threads", c_uint32),
    ]


class AvfTtsConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("model_path", c_char_p),
        ("voice", c_char_p),
        ("language", c_char_p),
        ("steps", c_int32),
        ("speed", c_float),
        ("seed", c_int32),
        ("backend", c_int32),
        ("device_index", c_int32),
        ("threads", c_int32),
        ("stream_chunk_tokens", c_int32),
        ("prewarm", c_bool),
        ("stream_first_chunk_tokens", c_int32),
        ("stream_min_chunk_tokens", c_int32),
        ("stream_chunk_tolerance_pct", c_int32),
        ("stream_max_chunk_tokens", c_int32),
        ("stream_adaptive", c_bool),
        ("max_vram_mb", c_uint32),
        ("max_threads", c_uint32),
    ]


class AvfTtsRuntimeOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("voice", c_char_p),
        ("language", c_char_p),
        ("steps", c_int32),
        ("speed", c_float),
        ("seed", c_int32),
        ("stream_chunk_tokens", c_int32),
        ("stream_first_chunk_tokens", c_int32),
        ("stream_min_chunk_tokens", c_int32),
        ("stream_chunk_tolerance_pct", c_int32),
        ("stream_max_chunk_tokens", c_int32),
        ("stream_adaptive", c_int32),
    ]


class AvfVadConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("model_path", c_char_p),
        ("threshold", c_float),
        ("min_speech_ms", c_int32),
        ("min_silence_ms", c_int32),
        ("max_speech_s", c_float),
        ("speech_pad_ms", c_int32),
        ("threads", c_int32),
    ]


class AvfDenoiserConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("model_path", c_char_p),
        ("threads", c_int32),
    ]


class AvfResamplerConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("in_sample_rate", c_int32),
        ("out_sample_rate", c_int32),
        ("in_channels", c_int32),
        ("out_channels", c_int32),
        ("quality", c_int32),
    ]


class AvfAudioStreamConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_int32),
        ("capture_device_index", c_int32),
        ("playback_device_index", c_int32),
        ("capture_sample_rate", c_int32),
        ("capture_channels", c_int32),
        ("playback_sample_rate", c_int32),
        ("playback_channels", c_int32),
        ("period_size_ms", c_int32),
        ("ring_buffer_ms", c_int32),
        ("resample_quality", c_int32),
        ("on_capture", c_void_p),
        ("user_data", c_void_p),
        ("on_device_event", c_void_p),
    ]


class AvfAudioProcConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("sample_rate", c_int32),
        ("channels", c_int32),
        ("enable_aec3", c_bool),
        ("enable_agc2", c_bool),
        ("enable_high_pass_filter", c_bool),
        ("stream_delay_ms", c_int32),
        ("agc2_fixed_gain_db", c_float),
        ("agc2_headroom_db", c_float),
        ("agc2_max_gain_db", c_float),
        ("agc2_initial_gain_db", c_float),
    ]


class AvfAudioStreamTelemetry(Structure):
    _fields_ = [
        ("capture_input_frames", c_uint64),
        ("capture_input_frames_dropped", c_uint64),
        ("capture_output_frames", c_uint64),
        ("capture_ring_frames_dropped", c_uint64),
        ("capture_resampler_errors", c_uint64),
        ("render_frames_dropped", c_uint64),
        ("playback_frames_written", c_uint64),
        ("playback_frames_rendered", c_uint64),
        ("playback_underrun_frames", c_uint64),
        ("capture_input_rate", c_int32),
        ("capture_output_rate", c_int32),
        ("playback_rate", c_int32),
    ]


class AvfSessionConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("stt", AvfSttConfig),
        ("stt_stream", AvfSttStreamConfig),
        ("tts", AvfTtsConfig),
        ("vad", AvfVadConfig),
        ("denoiser", AvfDenoiserConfig),
        ("audio_proc", AvfAudioProcConfig),
        ("audio_stream", AvfAudioStreamConfig),
        ("enable_stt", c_bool),
        ("enable_tts", c_bool),
        ("enable_vad", c_bool),
        ("enable_denoiser", c_bool),
        ("enable_audio_proc", c_bool),
        ("enable_audio_io", c_bool),
        ("enable_barge_in", c_bool),
        ("stt_stream_mode", c_int32),
        ("denoise_mode", c_int32),
        ("end_silence_ms", c_int32),
        ("max_utterance_ms", c_int32),
        ("pre_roll_ms", c_int32),
        ("on_utterance", c_void_p),
        ("on_partial_transcript", c_void_p),
        ("on_speech_state", c_void_p),
        ("on_error", c_void_p),
        ("user_data", c_void_p),
        ("barge_in_strategy", c_int32),
        ("barge_in_min_speech_ms", c_int32),
        ("barge_in_vad_threshold", c_float),
        ("on_vad_prob", c_void_p),
        ("on_processed_pcm", c_void_p),
        ("on_vad_event", c_void_p),
        ("on_device_event", c_void_p),
        ("on_stream_event", c_void_p),
    ]


STT_STREAM_CB = CFUNCTYPE(None, c_char_p, c_char_p, c_bool, c_void_p)


TTS_CHUNK_CB = CFUNCTYPE(None, POINTER(c_float), c_size_t, c_int32, c_int32, c_bool, c_void_p)
AUDIO_CAPTURE_CB = CFUNCTYPE(None, POINTER(c_float), c_size_t, c_int32, c_int32, c_void_p)
SESSION_UTTERANCE_CB = CFUNCTYPE(None, POINTER(AvfSttResult), POINTER(c_float), c_size_t, c_void_p)
SESSION_PARTIAL_CB = CFUNCTYPE(None, c_char_p, c_char_p, c_bool, c_void_p)
SESSION_SPEECH_CB = CFUNCTYPE(None, c_bool, c_void_p)
SESSION_VAD_CB = CFUNCTYPE(None, c_float, c_bool, c_void_p)
SESSION_ERROR_CB = CFUNCTYPE(None, c_int32, c_char_p, c_void_p)


class AssistVoxFlowError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


_ABI_VERSION = 0x020000


def _bind_all(lib: CDLL) -> CDLL:
    try:
        probe = lib.avf_abi_version
    except AttributeError as exc:
        raise RuntimeError("Missing native AssistVoxFlow ABI probe") from exc
    probe.argtypes = []
    probe.restype = c_uint32
    version = probe()
    if version != _ABI_VERSION:
        found = ".".join(str((version >> shift) & 0xff) for shift in (16, 8, 0))
        raise RuntimeError(f"Native AssistVoxFlow ABI {found} does not match Python SDK ABI 2.0.0")
    lib.avf_status_string.argtypes = [c_int32]
    lib.avf_status_string.restype = c_char_p
    lib.avf_last_error.restype = c_char_p

    lib.avf_get_capabilities.argtypes = [POINTER(AvfCapabilities)]
    lib.avf_get_capabilities.restype = c_int32
    lib.avf_get_hardware_profile.argtypes = [POINTER(AvfHardwareProfile)]
    lib.avf_get_hardware_profile.restype = c_int32
    lib.avf_recommend_model.argtypes = [c_int32, c_char_p, c_char_p, POINTER(AvfModelSpec)]
    lib.avf_recommend_model.restype = c_int32
    lib.avf_list_devices.argtypes = [POINTER(AvfDeviceInfo), c_size_t, POINTER(c_size_t)]
    lib.avf_list_devices.restype = c_int32
    lib.avf_audio_buffer_free.argtypes = [POINTER(AvfAudioBuffer)]
    lib.avf_audio_buffer_free.restype = None
    lib.avf_stt_result_free.argtypes = [POINTER(AvfSttResult)]
    lib.avf_stt_result_free.restype = None

    # STT
    lib.avf_stt_config_default.restype = AvfSttConfig
    lib.avf_stt_create.argtypes = [POINTER(AvfSttConfig), POINTER(c_void_p)]
    lib.avf_stt_create.restype = c_int32
    lib.avf_stt_free.argtypes = [c_void_p]
    lib.avf_stt_free.restype = None
    lib.avf_stt_active_backend.argtypes = [c_void_p]
    lib.avf_stt_active_backend.restype = c_char_p
    lib.avf_stt_engine_name.argtypes = [c_void_p]
    lib.avf_stt_engine_name.restype = c_char_p
    lib.avf_stt_runtime_options_default.restype = AvfSttRuntimeOptions
    lib.avf_stt_set_options.argtypes = [c_void_p, POINTER(AvfSttRuntimeOptions)]
    lib.avf_stt_set_options.restype = c_int32
    lib.avf_stt_transcribe_pcm.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(AvfSttResult)]
    lib.avf_stt_transcribe_pcm.restype = c_int32
    lib.avf_stt_transcribe_file.argtypes = [c_void_p, c_char_p, c_void_p, c_void_p, POINTER(AvfSttResult)]
    lib.avf_stt_transcribe_file.restype = c_int32

    lib.avf_stt_stream_config_default.restype = AvfSttStreamConfig
    lib.avf_stt_stream_create.argtypes = [c_void_p, POINTER(AvfSttStreamConfig), POINTER(c_void_p)]
    lib.avf_stt_stream_create.restype = c_int32
    lib.avf_stt_stream_free.argtypes = [c_void_p]
    lib.avf_stt_stream_free.restype = None
    lib.avf_stt_stream_reset.argtypes = [c_void_p]
    lib.avf_stt_stream_reset.restype = None
    lib.avf_stt_stream_active_mode.argtypes = [c_void_p]
    lib.avf_stt_stream_active_mode.restype = c_int32
    lib.avf_stt_stream_push_pcm.argtypes = [c_void_p, POINTER(c_float), c_size_t]
    lib.avf_stt_stream_push_pcm.restype = c_int32
    lib.avf_stt_stream_flush.argtypes = [c_void_p, POINTER(AvfSttResult)]
    lib.avf_stt_stream_flush.restype = c_int32

    # Balbal STT (GGML + Vulkan/CPU)
    lib.avf_balbal_config_default.restype = AvfBalbalConfig
    lib.avf_balbal_create.argtypes = [POINTER(AvfBalbalConfig), POINTER(c_void_p)]
    lib.avf_balbal_create.restype = c_int32
    lib.avf_balbal_free.argtypes = [c_void_p]
    lib.avf_balbal_active_backend.argtypes = [c_void_p]
    lib.avf_balbal_active_backend.restype = c_char_p
    lib.avf_balbal_transcribe.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(AvfSttResult)]
    lib.avf_balbal_transcribe.restype = c_int32

    # TTS
    lib.avf_tts_config_default.restype = AvfTtsConfig
    lib.avf_tts_create.argtypes = [POINTER(AvfTtsConfig), POINTER(c_void_p)]
    lib.avf_tts_create.restype = c_int32
    lib.avf_tts_free.argtypes = [c_void_p]
    lib.avf_tts_free.restype = None
    lib.avf_tts_active_backend.argtypes = [c_void_p]
    lib.avf_tts_active_backend.restype = c_char_p
    lib.avf_tts_synthesize.argtypes = [c_void_p, c_char_p, POINTER(AvfAudioBuffer)]
    lib.avf_tts_synthesize.restype = c_int32
    lib.avf_tts_synthesize_stream.argtypes = [c_void_p, c_char_p, TTS_CHUNK_CB, c_void_p]
    lib.avf_tts_synthesize_stream.restype = c_int32
    lib.avf_tts_cancel.argtypes = [c_void_p]
    lib.avf_tts_cancel.restype = None
    lib.avf_tts_runtime_options_default.restype = AvfTtsRuntimeOptions
    lib.avf_tts_set_options.argtypes = [c_void_p, POINTER(AvfTtsRuntimeOptions)]
    lib.avf_tts_set_options.restype = c_int32

    # VAD
    lib.avf_vad_config_default.restype = AvfVadConfig
    lib.avf_vad_create.argtypes = [POINTER(AvfVadConfig), POINTER(c_void_p)]
    lib.avf_vad_create.restype = c_int32
    lib.avf_vad_free.argtypes = [c_void_p]
    lib.avf_vad_free.restype = None
    lib.avf_vad_reset.argtypes = [c_void_p]
    lib.avf_vad_reset.restype = c_int32
    lib.avf_vad_detect.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_bool)]
    lib.avf_vad_detect.restype = c_int32
    lib.avf_vad_last_prob.argtypes = [c_void_p]
    lib.avf_vad_last_prob.restype = c_float

    # Denoiser
    lib.avf_denoiser_config_default.restype = AvfDenoiserConfig
    lib.avf_denoiser_create.argtypes = [POINTER(AvfDenoiserConfig), POINTER(c_void_p)]
    lib.avf_denoiser_create.restype = c_int32
    lib.avf_denoiser_free.argtypes = [c_void_p]
    lib.avf_denoiser_free.restype = None
    lib.avf_denoiser_reset.argtypes = [c_void_p]
    lib.avf_denoiser_reset.restype = c_int32
    lib.avf_denoiser_process_pcm.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_denoiser_process_pcm.restype = c_int32
    lib.avf_denoiser_flush_pcm.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_denoiser_flush_pcm.restype = c_int32
    lib.avf_denoiser_denoise_offline.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(AvfAudioBuffer)]
    lib.avf_denoiser_denoise_offline.restype = c_int32

    # Audio IO & Resampler
    lib.avf_resampler_config_default.restype = AvfResamplerConfig
    lib.avf_resampler_create.argtypes = [POINTER(AvfResamplerConfig), POINTER(c_void_p)]
    lib.avf_resampler_create.restype = c_int32
    lib.avf_resampler_free.argtypes = [c_void_p]
    lib.avf_resampler_free.restype = None
    lib.avf_resampler_reset.argtypes = [c_void_p]
    lib.avf_resampler_reset.restype = None
    lib.avf_resampler_process.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_resampler_process.restype = c_int32
    lib.avf_resampler_flush.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_resampler_flush.restype = c_int32

    lib.avf_audio_list_devices.argtypes = [c_bool, POINTER(AvfAudioDeviceInfo), c_size_t, POINTER(c_size_t)]
    lib.avf_audio_list_devices.restype = c_int32
    lib.avf_audio_load_file.argtypes = [c_char_p, c_int32, c_int32, POINTER(AvfAudioBuffer)]
    lib.avf_audio_load_file.restype = c_int32
    lib.avf_audio_save_wav.argtypes = [c_char_p, POINTER(AvfAudioBuffer)]
    lib.avf_audio_save_wav.restype = c_int32

    lib.avf_audio_stream_config_default.restype = AvfAudioStreamConfig
    lib.avf_audio_stream_create.argtypes = [POINTER(AvfAudioStreamConfig), POINTER(c_void_p)]
    lib.avf_audio_stream_create.restype = c_int32
    lib.avf_audio_stream_free.argtypes = [c_void_p]
    lib.avf_audio_stream_start.argtypes = [c_void_p]
    lib.avf_audio_stream_start.restype = c_int32
    lib.avf_audio_stream_stop.argtypes = [c_void_p]
    lib.avf_audio_stream_stop.restype = c_int32
    lib.avf_audio_stream_is_running.argtypes = [c_void_p]
    lib.avf_audio_stream_is_running.restype = c_bool
    lib.avf_audio_stream_read_capture.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_audio_stream_read_capture.restype = c_int32
    lib.avf_audio_stream_write_playback.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_size_t)]
    lib.avf_audio_stream_write_playback.restype = c_int32
    lib.avf_audio_stream_capture_available.argtypes = [c_void_p]
    lib.avf_audio_stream_capture_available.restype = c_size_t
    lib.avf_audio_stream_playback_available.argtypes = [c_void_p]
    lib.avf_audio_stream_playback_available.restype = c_size_t
    lib.avf_audio_stream_clear_playback.argtypes = [c_void_p]

    # AudioProc (AEC3 + AGC2)
    lib.avf_audio_proc_config_default.restype = AvfAudioProcConfig
    lib.avf_audio_proc_create.argtypes = [POINTER(AvfAudioProcConfig), POINTER(c_void_p)]
    lib.avf_audio_proc_create.restype = c_int32
    lib.avf_audio_proc_free.argtypes = [c_void_p]
    lib.avf_audio_proc_free.restype = None
    lib.avf_audio_proc_reset.argtypes = [c_void_p]
    lib.avf_audio_proc_reset.restype = c_int32
    lib.avf_audio_proc_set_stream_delay_ms.argtypes = [c_void_p, c_int32]
    lib.avf_audio_proc_set_stream_delay_ms.restype = c_int32
    lib.avf_audio_proc_analyze_render.argtypes = [c_void_p, POINTER(c_float), c_size_t]
    lib.avf_audio_proc_analyze_render.restype = c_int32
    lib.avf_audio_proc_process_capture.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_float)]
    lib.avf_audio_proc_process_capture.restype = c_int32

    # Session
    lib.avf_session_config_default.restype = AvfSessionConfig
    lib.avf_session_create.argtypes = [POINTER(AvfSessionConfig), POINTER(c_void_p)]
    lib.avf_session_create.restype = c_int32
    lib.avf_session_destroy.argtypes = [POINTER(c_void_p)]
    lib.avf_session_destroy.restype = c_int32
    lib.avf_session_start.argtypes = [c_void_p]
    lib.avf_session_start.restype = c_int32
    lib.avf_session_stop.argtypes = [c_void_p]
    lib.avf_session_stop.restype = c_int32
    lib.avf_session_is_running.argtypes = [c_void_p]
    lib.avf_session_is_running.restype = c_bool
    lib.avf_session_speak_text.argtypes = [c_void_p, c_char_p]
    lib.avf_session_speak_text.restype = c_int32
    lib.avf_session_interrupt.argtypes = [c_void_p]
    lib.avf_session_interrupt.restype = None
    lib.avf_session_push_capture_pcm.argtypes = [c_void_p, POINTER(c_float), c_size_t]
    lib.avf_session_push_capture_pcm.restype = c_int32
    lib.avf_session_playback_frames_discarded.argtypes = [c_void_p]
    lib.avf_session_playback_frames_discarded.restype = c_uint64
    lib.avf_session_get_audio_telemetry.argtypes = [c_void_p, POINTER(AvfAudioStreamTelemetry)]
    lib.avf_session_get_audio_telemetry.restype = c_bool
    lib.avf_session_last_vad_prob.argtypes = [c_void_p]
    lib.avf_session_last_vad_prob.restype = c_float
    return lib


_LIB: CDLL | None = None


def get_lib() -> CDLL:
    global _LIB
    if _LIB is None:
        configure_cuda_backend_env()
        _LIB = _bind_all(CDLL(_find_library()))
    return _LIB


def check(status: int) -> None:
    if status != 0:
        lib = get_lib()
        msg_b = lib.avf_last_error()
        msg = msg_b.decode("utf-8", errors="replace") if msg_b else ""
        if not msg:
            st_b = lib.avf_status_string(status)
            msg = st_b.decode("utf-8", errors="replace") if st_b else f"error {status}"
        raise AssistVoxFlowError(status, msg)
