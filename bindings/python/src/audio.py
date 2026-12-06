"""Audio I/O, resampling, WebRTC HPF/AEC3/AGC2, GTCRN denoiser, and Silero VAD."""

from __future__ import annotations

import ctypes
from pathlib import Path

from ._marshal import NativeHandle, c_str, empty_c_float_array, to_c_float_array
from ._typing import Float32Array, PcmInput, ResampleQuality
from ._native import AvfAudioBuffer, check, get_lib
from .models import DEFAULT_REGISTRY, ModelRegistry
from .types import AudioData, audio_from_c


def load_audio(path: str | Path, sample_rate: int = 16000, channels: int = 1) -> AudioData:
    lib = get_lib()
    buf = AvfAudioBuffer()
    check(lib.avf_audio_load_file(str(path).encode("utf-8"), sample_rate, channels, ctypes.byref(buf)))
    return audio_from_c(buf)


def save_wav(path: str | Path, samples: PcmInput, sample_rate: int, channels: int = 1) -> None:
    lib = get_lib()
    ptr, n, _keep = to_c_float_array(samples)
    buf = AvfAudioBuffer(samples=ptr, n_samples=n, sample_rate=sample_rate, channels=channels, duration_s=0.0)
    check(lib.avf_audio_save_wav(str(path).encode("utf-8"), ctypes.byref(buf)))


class Resampler(NativeHandle):
    """Streaming PCM resampler. Call flush() at the end of a finite clip."""

    _free_fn_name = "avf_resampler_free"

    def __init__(
        self,
        in_sample_rate: int = 48000,
        out_sample_rate: int = 16000,
        in_channels: int = 1,
        out_channels: int = 1,
        quality: ResampleQuality = "linear",
    ) -> None:
        lib = get_lib()
        cfg = lib.avf_resampler_config_default()
        cfg.in_sample_rate = in_sample_rate
        cfg.out_sample_rate = out_sample_rate
        cfg.in_channels = in_channels
        cfg.out_channels = out_channels
        cfg.quality = 1 if quality == "sinc" else 0
        self._in_sr = in_sample_rate
        self._out_sr = out_sample_rate
        self._in_ch = in_channels
        self._out_ch = out_channels
        handle = ctypes.c_void_p()
        check(lib.avf_resampler_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    def reset(self) -> None:
        self._lib.avf_resampler_reset(self._handle)

    def process(self, samples: PcmInput) -> Float32Array:
        ptr, n, _keep = to_c_float_array(samples)
        frames, remainder = divmod(n, self._in_ch)
        if remainder:
            raise ValueError("PCM length must be a multiple of input channels")
        cap_frames = (frames * self._out_sr) // self._in_sr + 64
        out, out_ptr = empty_c_float_array(cap_frames * self._out_ch)
        written = ctypes.c_size_t(0)
        check(self._lib.avf_resampler_process(self._handle, ptr, frames, out_ptr, cap_frames, ctypes.byref(written)))
        return out[: int(written.value) * self._out_ch]

    def flush(self) -> Float32Array:
        """Return the last samples and reset the stream."""
        cap_frames = (16 * self._out_sr) // self._in_sr + 1
        out, out_ptr = empty_c_float_array(cap_frames * self._out_ch)
        written = ctypes.c_size_t(0)
        check(self._lib.avf_resampler_flush(self._handle, out_ptr, cap_frames, ctypes.byref(written)))
        return out[: int(written.value) * self._out_ch]

    __call__ = process


class AudioProcessor(NativeHandle):
    """WebRTC HPF + AEC3 + AGC2 (10 ms frame processor)."""

    _free_fn_name = "avf_audio_proc_free"

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        aec3: bool = True,
        agc2: bool = True,
        high_pass_filter: bool = True,
        stream_delay_ms: int = 0,
        agc2_fixed_gain_db: float = 0.0,
        agc2_headroom_db: float = 6.0,
        agc2_max_gain_db: float = 30.0,
        agc2_initial_gain_db: float = 8.0,
    ) -> None:
        lib = get_lib()
        cfg = lib.avf_audio_proc_config_default()
        cfg.sample_rate = sample_rate
        cfg.channels = channels
        cfg.enable_aec3 = aec3
        cfg.enable_agc2 = agc2
        cfg.enable_high_pass_filter = high_pass_filter
        cfg.stream_delay_ms = stream_delay_ms
        cfg.agc2_fixed_gain_db = agc2_fixed_gain_db
        cfg.agc2_headroom_db = agc2_headroom_db
        cfg.agc2_max_gain_db = agc2_max_gain_db
        cfg.agc2_initial_gain_db = agc2_initial_gain_db
        handle = ctypes.c_void_p()
        check(lib.avf_audio_proc_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)
        self._channels = channels

    def reset(self) -> None:
        check(self._lib.avf_audio_proc_reset(self._handle))

    def set_stream_delay_ms(self, delay_ms: int) -> None:
        check(self._lib.avf_audio_proc_set_stream_delay_ms(self._handle, delay_ms))

    def analyze_render(self, render_10ms: PcmInput) -> None:
        ptr, n, _keep = to_c_float_array(render_10ms)
        frames, remainder = divmod(n, self._channels)
        if remainder:
            raise ValueError("PCM length must be a multiple of audio processor channels")
        check(self._lib.avf_audio_proc_analyze_render(self._handle, ptr, frames))

    def process_capture(self, capture_10ms: PcmInput) -> Float32Array:
        ptr, n, _keep = to_c_float_array(capture_10ms)
        frames, remainder = divmod(n, self._channels)
        if remainder:
            raise ValueError("PCM length must be a multiple of audio processor channels")
        out, out_ptr = empty_c_float_array(n)
        check(self._lib.avf_audio_proc_process_capture(self._handle, ptr, frames, out_ptr))
        return out

    __call__ = process_capture


class Denoiser(NativeHandle):
    """GTCRN neural speech denoiser (16 kHz mono float32)."""

    _free_fn_name = "avf_denoiser_free"

    def __init__(
        self,
        model: str | Path = "auto",
        threads: int = 1,
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        lib = get_lib()
        path = registry.resolve("denoiser", model)
        cfg = lib.avf_denoiser_config_default()
        cfg.model_path = c_str(str(path))
        cfg.threads = threads
        handle = ctypes.c_void_p()
        check(lib.avf_denoiser_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    def reset(self) -> None:
        check(self._lib.avf_denoiser_reset(self._handle))

    def process_pcm(self, samples_16k: PcmInput) -> Float32Array:
        ptr, n, _keep = to_c_float_array(samples_16k)
        cap = n + 256
        out, out_ptr = empty_c_float_array(cap)
        written = ctypes.c_size_t(0)
        check(self._lib.avf_denoiser_process_pcm(self._handle, ptr, n, out_ptr, cap, ctypes.byref(written)))
        return out[: int(written.value)]

    def flush_pcm(self) -> Float32Array:
        """Return the remaining aligned PCM and reset the streaming state."""
        cap = 512
        out, out_ptr = empty_c_float_array(cap)
        written = ctypes.c_size_t()
        check(self._lib.avf_denoiser_flush_pcm(self._handle, out_ptr, cap, ctypes.byref(written)))
        return out[: written.value]

    def denoise_offline(self, samples_16k: PcmInput) -> AudioData:
        ptr, n, _keep = to_c_float_array(samples_16k)
        buf = AvfAudioBuffer()
        check(self._lib.avf_denoiser_denoise_offline(self._handle, ptr, n, ctypes.byref(buf)))
        return audio_from_c(buf)

    __call__ = process_pcm


class VAD(NativeHandle):
    """Silero neural Voice Activity Detector (16 kHz mono float32)."""

    _free_fn_name = "avf_vad_free"

    def __init__(
        self,
        model: str | Path = "auto",
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        max_speech_s: float = 30.0,
        speech_pad_ms: int = 30,
        threads: int = 2,
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        lib = get_lib()
        path = registry.resolve("vad", model)
        cfg = lib.avf_vad_config_default()
        cfg.model_path = c_str(str(path))
        cfg.threshold = threshold
        cfg.min_speech_ms = min_speech_ms
        cfg.min_silence_ms = min_silence_ms
        cfg.max_speech_s = max_speech_s
        cfg.speech_pad_ms = speech_pad_ms
        cfg.threads = threads
        handle = ctypes.c_void_p()
        check(lib.avf_vad_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    def reset(self) -> None:
        check(self._lib.avf_vad_reset(self._handle))

    def detect(self, samples_16k: PcmInput) -> bool:
        ptr, n, _keep = to_c_float_array(samples_16k)
        speech = ctypes.c_bool(False)
        check(self._lib.avf_vad_detect(self._handle, ptr, n, ctypes.byref(speech)))
        return bool(speech.value)

    __call__ = detect
