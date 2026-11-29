from __future__ import annotations

import ctypes
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._compat import (
    BARGE_IN_STRATEGY_MAP,
    DENOISE_MODE_MAP,
    DEVICE_TYPE_NAMES,
    STT_STREAM_MODE_MAP,
    c_str,
    from_c_float_pointer,
    parse_backend,
    to_c_float_array,
)
from ._models import ModelRegistry, ModelSpec
from ._native import (
    AUDIO_CAPTURE_CB,
    SESSION_ERROR_CB,
    SESSION_PARTIAL_CB,
    SESSION_SPEECH_CB,
    SESSION_UTTERANCE_CB,
    SESSION_VAD_CB,
    STT_STREAM_CB,
    TTS_CHUNK_CB,
    AvfAudioBuffer,
    AvfAudioDeviceInfo,
    AvfCapabilities,
    AvfDeviceInfo,
    AvfHardwareProfile,
    AvfSttResult,
    check,
    get_lib,
)

_DEFAULT_REGISTRY = ModelRegistry()


@dataclass(frozen=True)
class Capabilities:
    abi_version: str
    stt_enabled: bool
    tts_enabled: bool
    vad_enabled: bool
    gtcrn_enabled: bool
    aec3_enabled: bool
    agc2_enabled: bool
    audio_io_enabled: bool
    vulkan_enabled: bool
    cuda_enabled: bool
    metal_enabled: bool
    device_count: int


@dataclass(frozen=True)
class HardwareProfile:
    best_device: str
    vram_mb: int
    ram_mb: int
    cpu_cores: int
    vulkan_available: bool
    cuda_available: bool
    metal_available: bool


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    vulkan_index: int
    type: str
    name: str
    description: str
    free_memory_bytes: int
    total_memory_bytes: int


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    is_capture: bool
    is_playback: bool
    is_default: bool
    name: str


@dataclass(frozen=True)
class AudioData:
    samples: object
    sample_rate: int
    channels: int
    duration_s: float


@dataclass(frozen=True)
class SttSegment:
    t0_ms: int
    t1_ms: int
    text: str


@dataclass(frozen=True)
class SttResult:
    text: str
    language: str
    segments: list[SttSegment]


def capabilities() -> Capabilities:
    lib = get_lib()
    c = AvfCapabilities()
    c.struct_size = ctypes.sizeof(AvfCapabilities)
    check(lib.avf_get_capabilities(ctypes.byref(c)))
    ver = c.abi_version
    return Capabilities(
        abi_version=f"{(ver >> 16) & 0xFF}.{(ver >> 8) & 0xFF}.{ver & 0xFF}",
        stt_enabled=bool(c.stt_enabled),
        tts_enabled=bool(c.tts_enabled),
        vad_enabled=bool(c.vad_enabled),
        gtcrn_enabled=bool(c.gtcrn_enabled),
        aec3_enabled=bool(c.aec3_enabled),
        agc2_enabled=bool(c.agc2_enabled),
        audio_io_enabled=bool(c.audio_io_enabled),
        vulkan_enabled=bool(c.vulkan_enabled),
        cuda_enabled=bool(c.cuda_enabled),
        metal_enabled=bool(c.metal_enabled),
        device_count=int(c.device_count),
    )


def hardware_profile() -> HardwareProfile:
    lib = get_lib()
    p = AvfHardwareProfile()
    p.struct_size = ctypes.sizeof(AvfHardwareProfile)
    check(lib.avf_get_hardware_profile(ctypes.byref(p)))
    return HardwareProfile(
        best_device=DEVICE_TYPE_NAMES.get(p.best_device, "cpu"),
        vram_mb=int(p.vram_mb),
        ram_mb=int(p.ram_mb),
        cpu_cores=int(p.cpu_cores),
        vulkan_available=bool(p.vulkan_available),
        cuda_available=bool(p.cuda_available),
        metal_available=bool(p.metal_available),
    )


def recommend_model(kind: str, model: str = "auto", quant: str = "auto") -> ModelSpec:
    return _DEFAULT_REGISTRY.recommend(kind, model=model, quant=quant)


def list_devices() -> list[DeviceInfo]:
    lib = get_lib()
    n = ctypes.c_size_t(0)
    check(lib.avf_list_devices(None, 0, ctypes.byref(n)))
    if n.value == 0:
        return []
    arr = (AvfDeviceInfo * n.value)()
    check(lib.avf_list_devices(arr, n.value, ctypes.byref(n)))
    return [
        DeviceInfo(
            index=int(arr[i].index),
            vulkan_index=int(arr[i].vulkan_index),
            type=DEVICE_TYPE_NAMES.get(arr[i].type, "cpu"),
            name=arr[i].name.decode("utf-8", errors="replace"),
            description=arr[i].description.decode("utf-8", errors="replace"),
            free_memory_bytes=int(arr[i].free_memory_bytes),
            total_memory_bytes=int(arr[i].total_memory_bytes),
        )
        for i in range(n.value)
    ]


def list_audio_devices(capture: bool = True) -> list[AudioDeviceInfo]:
    lib = get_lib()
    n = ctypes.c_size_t(0)
    check(lib.avf_audio_list_devices(capture, None, 0, ctypes.byref(n)))
    if n.value == 0:
        return []
    arr = (AvfAudioDeviceInfo * n.value)()
    check(lib.avf_audio_list_devices(capture, arr, n.value, ctypes.byref(n)))
    return [
        AudioDeviceInfo(
            index=int(arr[i].index),
            is_capture=bool(arr[i].is_capture),
            is_playback=bool(arr[i].is_playback),
            is_default=bool(arr[i].is_default),
            name=arr[i].name.decode("utf-8", errors="replace"),
        )
        for i in range(n.value)
    ]


def _audio_from_c(buf: AvfAudioBuffer) -> AudioData:
    lib = get_lib()
    try:
        samples = from_c_float_pointer(buf.samples, int(buf.n_samples))
        return AudioData(
            samples=samples,
            sample_rate=int(buf.sample_rate),
            channels=int(buf.channels),
            duration_s=float(buf.duration_s),
        )
    finally:
        lib.avf_audio_buffer_free(ctypes.byref(buf))


def _stt_from_c(res: AvfSttResult) -> SttResult:
    lib = get_lib()
    try:
        segs = [
            SttSegment(
                t0_ms=int(res.segments[i].t0_ms),
                t1_ms=int(res.segments[i].t1_ms),
                text=res.segments[i].text.decode("utf-8", errors="replace") if res.segments[i].text else "",
            )
            for i in range(res.n_segments)
        ]
        return SttResult(
            text=res.text.decode("utf-8", errors="replace") if res.text else "",
            language=res.language.decode("utf-8", errors="replace"),
            segments=segs,
        )
    finally:
        lib.avf_stt_result_free(ctypes.byref(res))


def load_audio(path: str | Path, sample_rate: int = 16000, channels: int = 1) -> AudioData:
    lib = get_lib()
    buf = AvfAudioBuffer()
    check(lib.avf_audio_load_file(str(path).encode("utf-8"), sample_rate, channels, ctypes.byref(buf)))
    return _audio_from_c(buf)


def save_wav(path: str | Path, samples: Sequence[float] | object, sample_rate: int, channels: int = 1) -> None:
    lib = get_lib()
    ptr, n, _keep = to_c_float_array(samples)
    buf = AvfAudioBuffer(samples=ptr, n_samples=n, sample_rate=sample_rate, channels=channels, duration_s=0.0)
    check(lib.avf_audio_save_wav(str(path).encode("utf-8"), ctypes.byref(buf)))


class Resampler:
    def __init__(
        self,
        in_sample_rate: int = 48000,
        out_sample_rate: int = 16000,
        in_channels: int = 1,
        out_channels: int = 1,
        quality: str = "linear",
    ) -> None:
        self._lib = get_lib()
        cfg = self._lib.avf_resampler_config_default()
        cfg.in_sample_rate = in_sample_rate
        cfg.out_sample_rate = out_sample_rate
        cfg.in_channels = in_channels
        cfg.out_channels = out_channels
        cfg.quality = 1 if quality == "sinc" else 0
        self._in_sr = in_sample_rate
        self._out_sr = out_sample_rate
        self._out_ch = out_channels
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_resampler_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_resampler_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Resampler:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.avf_resampler_reset(self._handle)

    def process(self, samples: Sequence[float] | object) -> object:
        ptr, n, _keep = to_c_float_array(samples)
        in_frames = n
        cap_frames = int((in_frames * self._out_sr) // self._in_sr) + 64
        out_buf = (ctypes.c_float * (cap_frames * self._out_ch))()
        written = ctypes.c_size_t(0)
        check(self._lib.avf_resampler_process(self._handle, ptr, in_frames, out_buf, cap_frames, ctypes.byref(written)))
        return from_c_float_pointer(out_buf, int(written.value) * self._out_ch)


class AudioProcessor:
    """WebRTC HPF + AEC3 + AGC2 (10 ms frame processor)."""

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
        self._lib = get_lib()
        cfg = self._lib.avf_audio_proc_config_default()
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
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_audio_proc_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_audio_proc_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> AudioProcessor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.avf_audio_proc_reset(self._handle)

    def set_stream_delay_ms(self, delay_ms: int) -> None:
        check(self._lib.avf_audio_proc_set_stream_delay_ms(self._handle, delay_ms))

    def analyze_render(self, render_10ms: Sequence[float] | object) -> None:
        ptr, n, _keep = to_c_float_array(render_10ms)
        check(self._lib.avf_audio_proc_analyze_render(self._handle, ptr, n))

    def process_capture(self, capture_10ms: Sequence[float] | object) -> object:
        ptr, n, _keep = to_c_float_array(capture_10ms)
        out_buf = (ctypes.c_float * n)()
        check(self._lib.avf_audio_proc_process_capture(self._handle, ptr, n, out_buf))
        return from_c_float_pointer(out_buf, n)


class Denoiser:
    def __init__(
        self,
        model: str | Path = "auto",
        threads: int = 1,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        self._lib = get_lib()
        path = registry.resolve("denoiser", model)
        cfg = self._lib.avf_denoiser_config_default()
        cfg.model_path = c_str(str(path))
        cfg.threads = threads
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_denoiser_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_denoiser_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Denoiser:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.avf_denoiser_reset(self._handle)

    def process_pcm(self, samples_16k: Sequence[float] | object) -> object:
        ptr, n, _keep = to_c_float_array(samples_16k)
        cap = n + 256
        out_buf = (ctypes.c_float * cap)()
        written = ctypes.c_size_t(0)
        check(self._lib.avf_denoiser_process_pcm(self._handle, ptr, n, out_buf, cap, ctypes.byref(written)))
        return from_c_float_pointer(out_buf, int(written.value))

    def denoise_offline(self, samples_16k: Sequence[float] | object) -> AudioData:
        ptr, n, _keep = to_c_float_array(samples_16k)
        buf = AvfAudioBuffer()
        check(self._lib.avf_denoiser_denoise_offline(self._handle, ptr, n, ctypes.byref(buf)))
        return _audio_from_c(buf)


class VAD:
    def __init__(
        self,
        model: str | Path = "auto",
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        max_speech_s: float = 30.0,
        speech_pad_ms: int = 30,
        threads: int = 2,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        self._lib = get_lib()
        path = registry.resolve("vad", model)
        cfg = self._lib.avf_vad_config_default()
        cfg.model_path = c_str(str(path))
        cfg.threshold = threshold
        cfg.min_speech_ms = min_speech_ms
        cfg.min_silence_ms = min_silence_ms
        cfg.max_speech_s = max_speech_s
        cfg.speech_pad_ms = speech_pad_ms
        cfg.threads = threads
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_vad_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_vad_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> VAD:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.avf_vad_reset(self._handle)

    def detect(self, samples_16k: Sequence[float] | object) -> bool:
        ptr, n, _keep = to_c_float_array(samples_16k)
        speech = ctypes.c_bool(False)
        check(self._lib.avf_vad_detect(self._handle, ptr, n, ctypes.byref(speech)))
        return bool(speech.value)


@dataclass(frozen=True)
class WhisperOptions:
    translate: bool = False
    flash_attn: bool = True
    beam_size: int = 0
    initial_prompt: str | None = None
    no_timestamps: bool = False
    suppress_blank: bool = True


@dataclass(frozen=True)
class BalbalOptions:
    blank_bias: float = 0.0
    itn: bool = True


def _apply_stt_sub_options(
    cfg_stt: object,
    whisper: WhisperOptions | None,
    balbal: BalbalOptions | None,
) -> None:
    if whisper is not None:
        cfg_stt.whisper.translate = whisper.translate
        cfg_stt.whisper.flash_attn = whisper.flash_attn
        cfg_stt.whisper.beam_size = whisper.beam_size
        cfg_stt.whisper.initial_prompt = c_str(whisper.initial_prompt)
        cfg_stt.whisper.no_timestamps = whisper.no_timestamps
        cfg_stt.whisper.suppress_blank = whisper.suppress_blank
    if balbal is not None:
        cfg_stt.balbal.blank_bias = balbal.blank_bias
        cfg_stt.balbal.itn = balbal.itn


class STT:
    def __init__(
        self,
        model: str | Path = "auto",
        quant: str = "auto",
        language: str = "auto",
        backend: str | int = "auto",
        device_index: int = -1,
        threads: int = 0,
        temperature: float = 0.0,
        whisper: WhisperOptions | None = None,
        balbal: BalbalOptions | None = None,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        self._lib = get_lib()
        p = Path(model)
        path = p if p.is_file() else registry.resolve("stt", model, quant=quant)
        cfg = self._lib.avf_stt_config_default()
        cfg.model_path = c_str(str(path))
        cfg.language = c_str(language)
        cfg.backend = parse_backend(backend)
        cfg.device_index = device_index
        cfg.threads = threads
        cfg.temperature = temperature
        _apply_stt_sub_options(cfg, whisper, balbal)
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_stt_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_stt_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> STT:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def active_backend(self) -> str:
        val = self._lib.avf_stt_active_backend(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    @property
    def engine_name(self) -> str:
        val = self._lib.avf_stt_engine_name(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    def transcribe(self, audio: str | Path | Sequence[float] | object,
                   denoiser: Denoiser | None = None,
                   vad: VAD | None = None) -> SttResult:
        res = AvfSttResult()
        if isinstance(audio, (str, Path)):
            d_ptr = denoiser._handle if denoiser else None
            v_ptr = vad._handle if vad else None
            check(self._lib.avf_stt_transcribe_file(
                self._handle, str(audio).encode("utf-8"), d_ptr, v_ptr, ctypes.byref(res)))
        else:
            ptr, n, _keep = to_c_float_array(audio)
            check(self._lib.avf_stt_transcribe_pcm(self._handle, ptr, n, ctypes.byref(res)))
        return _stt_from_c(res)


class BalbalSTT(STT):
    """Deprecated compatibility alias; prefer unified STT()."""

    def __init__(
        self,
        model: str | Path = "balbal-v2-manas",
        quant: str = "q8_0",
        backend: str = "auto",
        device_index: int = -1,
        threads: int = 0,
        temperature: float = 1.0,
        blank_bias: float = 0.0,
        itn: bool = True,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        super().__init__(
            model=model,
            quant=quant,
            language="tr",
            backend=backend,
            device_index=device_index,
            threads=threads,
            temperature=temperature,
            balbal=BalbalOptions(blank_bias=blank_bias, itn=itn),
            registry=registry,
        )


class TTS:
    def __init__(
        self,
        model: str | Path = "auto",
        quant: str = "auto",
        voice: str | None = None,
        language: str = "en",
        steps: int = 0,
        speed: float = 0.0,
        seed: int = 42,
        backend: str | int = "auto",
        device_index: int = -1,
        threads: int = 0,
        stream_chunk_tokens: int = 80,
        stream_first_chunk_tokens: int = 45,
        stream_min_chunk_tokens: int = 30,
        stream_chunk_tolerance_pct: int = 20,
        prewarm: bool = True,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        self._lib = get_lib()
        path = registry.resolve("tts", model, quant=quant)
        cfg = self._lib.avf_tts_config_default()
        cfg.model_path = c_str(str(path))
        cfg.voice = c_str(voice)
        cfg.language = c_str(language)
        cfg.steps = steps
        cfg.speed = speed
        cfg.seed = seed
        cfg.backend = parse_backend(backend)
        cfg.device_index = device_index
        cfg.threads = threads
        cfg.stream_chunk_tokens = stream_chunk_tokens
        cfg.stream_first_chunk_tokens = stream_first_chunk_tokens
        cfg.stream_min_chunk_tokens = stream_min_chunk_tokens
        cfg.stream_chunk_tolerance_pct = stream_chunk_tolerance_pct
        cfg.prewarm = prewarm
        self._handle = ctypes.c_void_p()
        check(self._lib.avf_tts_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.avf_tts_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> TTS:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def active_backend(self) -> str:
        val = self._lib.avf_tts_active_backend(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    def synthesize(self, text: str) -> AudioData:
        buf = AvfAudioBuffer()
        check(self._lib.avf_tts_synthesize(self._handle, text.encode("utf-8"), ctypes.byref(buf)))
        return _audio_from_c(buf)

    def stream(self, text: str, max_queued_chunks: int = 1) -> Iterator[AudioData]:
        """Stream synthesized audio chunks as they are produced (real-time with backpressure)."""
        q: queue.Queue[AudioData | BaseException | None] = queue.Queue(maxsize=max(0, max_queued_chunks))
        stop_flag = threading.Event()

        @TTS_CHUNK_CB
        def _cb(ptr, n, sr, _idx, _last, _ud):
            if stop_flag.is_set():
                return
            item = AudioData(
                samples=np.array(from_c_float_pointer(ptr, int(n)), copy=True),
                sample_rate=int(sr),
                channels=1,
                duration_s=float(n) / float(sr) if sr > 0 else 0.0,
            )
            while not stop_flag.is_set():
                try:
                    q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

        def _worker() -> None:
            try:
                check(self._lib.avf_tts_synthesize_stream(self._handle, text.encode("utf-8"), _cb, None))
            except BaseException as exc:
                while not stop_flag.is_set():
                    try:
                        q.put(exc, timeout=0.05)
                        break
                    except queue.Full:
                        continue
            finally:
                while True:
                    try:
                        q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        if stop_flag.is_set():
                            try:
                                q.get_nowait()
                            except queue.Empty:
                                pass
                        continue

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_flag.set()
            if th.is_alive():
                self.cancel()
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                th.join(timeout=2.0)

    def cancel(self) -> None:
        self._lib.avf_tts_cancel(self._handle)


class VoiceSession:
    """Turnkey duplex voice assistant session (with zero-config auto defaults)."""

    def __init__(
        self,
        stt_model: str | Path | None = "auto",
        tts_model: str | Path | None = "auto",
        vad_model: str | Path | None = "auto",
        denoiser_model: str | Path | None = None,
        language: str = "auto",
        backend: str | int = "auto",
        stt_backend: str | int | None = None,
        tts_backend: str | int | None = None,
        device_index: int = -1,
        stt_device_index: int | None = None,
        tts_device_index: int | None = None,
        stt_threads: int = 0,
        stt_temperature: float = 0.0,
        whisper: WhisperOptions | None = None,
        balbal: BalbalOptions | None = None,
        vad_threshold: float = 0.5,
        stt_stream_mode: str = "none",
        step_ms: int = 0,
        max_window_ms: int = 15000,
        align_att_tail_frames: int = 20,
        denoise_mode: str = "off",
        high_pass_filter: bool | None = None,
        aec3: bool = True,
        agc2: bool = True,
        audio_io: bool = True,
        barge_in: bool = True,
        barge_in_strategy: str = "immediate",
        barge_in_min_speech_ms: int = 180,
        barge_in_vad_threshold: float = 0.75,
        end_silence_ms: int = 450,
        pre_roll_ms: int = 200,
        max_utterance_ms: int = 15000,
        configure: Callable[[object], None] | None = None,
        registry: ModelRegistry = _DEFAULT_REGISTRY,
    ) -> None:
        self._lib = get_lib()
        cfg = self._lib.avf_session_config_default()

        if stt_model is not None:
            sp = Path(stt_model)
            resolved_stt = sp if sp.is_file() else registry.resolve("stt", stt_model)
            cfg.stt.model_path = c_str(str(resolved_stt))
            cfg.stt.language = c_str(language)
            cfg.stt.backend = parse_backend(stt_backend if stt_backend is not None else backend)
            cfg.stt.device_index = stt_device_index if stt_device_index is not None else device_index
            cfg.stt.threads = stt_threads
            cfg.stt.temperature = stt_temperature
            _apply_stt_sub_options(cfg.stt, whisper, balbal)
            cfg.enable_stt = True
        else:
            cfg.enable_stt = False

        if tts_model is not None:
            tp = Path(tts_model)
            resolved_tts = tp if tp.is_file() else registry.resolve("tts", tts_model)
            cfg.tts.model_path = c_str(str(resolved_tts))
            cfg.tts.backend = parse_backend(tts_backend if tts_backend is not None else backend)
            cfg.tts.device_index = tts_device_index if tts_device_index is not None else device_index
            if language and language != "auto":
                cfg.tts.language = c_str(language)
            cfg.enable_tts = True
        else:
            cfg.enable_tts = False

        if vad_model is not None:
            vp = Path(vad_model)
            resolved_vad = vp if vp.is_file() else registry.resolve("vad", vad_model)
            cfg.vad.model_path = c_str(str(resolved_vad))
            cfg.vad.threshold = vad_threshold
            cfg.enable_vad = True
        else:
            cfg.enable_vad = False

        if denoiser_model is not None:
            dp = Path(denoiser_model)
            resolved_den = dp if dp.is_file() else registry.resolve("denoiser", denoiser_model)
            cfg.denoiser.model_path = c_str(str(resolved_den))
            cfg.enable_denoiser = True
        else:
            cfg.enable_denoiser = False

        eff_hpf = (aec3 or agc2) if high_pass_filter is None else bool(high_pass_filter)
        cfg.audio_proc.enable_high_pass_filter = eff_hpf
        cfg.audio_proc.enable_aec3 = aec3
        cfg.audio_proc.enable_agc2 = agc2
        cfg.enable_audio_proc = eff_hpf or aec3 or agc2
        cfg.enable_audio_io = audio_io
        cfg.enable_barge_in = barge_in
        cfg.barge_in_strategy = BARGE_IN_STRATEGY_MAP.get(barge_in_strategy.lower(), 0)
        cfg.barge_in_min_speech_ms = barge_in_min_speech_ms
        cfg.barge_in_vad_threshold = barge_in_vad_threshold
        cfg.stt_stream_mode = STT_STREAM_MODE_MAP.get(stt_stream_mode.lower(), 0)
        cfg.stt_stream.step_ms = step_ms
        cfg.stt_stream.max_window_ms = max_window_ms
        cfg.stt_stream.align_att_tail_frames = align_att_tail_frames
        cfg.denoise_mode = DENOISE_MODE_MAP.get(denoise_mode.lower(), 0)
        cfg.end_silence_ms = end_silence_ms
        cfg.pre_roll_ms = pre_roll_ms
        cfg.max_utterance_ms = max_utterance_ms
        if configure is not None:
            configure(cfg)

        self._utterances: queue.Queue[SttResult | None] = queue.Queue()
        self._speech_cb: Callable[[bool], None] | None = None
        self._partial_cb: Callable[[str, bool], None] | None = None
        self._utterance_cb: Callable[[SttResult], None] | None = None
        self._vad_cb: Callable[[float, bool], None] | None = None

        @SESSION_UTTERANCE_CB
        def _on_utt(res_ptr, _pcm, _n, _ud):
            if res_ptr:
                r = res_ptr.contents
                segs = [
                    SttSegment(
                        t0_ms=int(r.segments[i].t0_ms),
                        t1_ms=int(r.segments[i].t1_ms),
                        text=r.segments[i].text.decode("utf-8", errors="replace") if r.segments[i].text else "",
                    )
                    for i in range(r.n_segments)
                ]
                res = SttResult(
                    text=r.text.decode("utf-8", errors="replace") if r.text else "",
                    language=r.language.decode("utf-8", errors="replace"),
                    segments=segs,
                )
                self._utterances.put(res)
                if self._utterance_cb:
                    self._utterance_cb(res)

        @SESSION_PARTIAL_CB
        def _on_partial(confirmed_ptr, partial_ptr, is_final, _ud):
            if self._partial_cb:
                conf = confirmed_ptr.decode("utf-8", errors="replace") if confirmed_ptr else ""
                part = partial_ptr.decode("utf-8", errors="replace") if partial_ptr else ""
                joined = f"{conf} {part}".strip() if (conf and part) else (conf or part)
                self._partial_cb(joined, bool(is_final))

        @SESSION_SPEECH_CB
        def _on_speech(speaking, _ud):
            if self._speech_cb:
                self._speech_cb(bool(speaking))

        @SESSION_VAD_CB
        def _on_vad(prob, speaking, _ud):
            if self._vad_cb:
                self._vad_cb(float(prob), bool(speaking))

        @SESSION_ERROR_CB
        def _on_err(_st, _msg, _ud):
            pass

        self._cb_refs = (_on_utt, _on_partial, _on_speech, _on_vad, _on_err)
        cfg.on_utterance = ctypes.cast(_on_utt, ctypes.c_void_p)
        cfg.on_partial_transcript = ctypes.cast(_on_partial, ctypes.c_void_p)
        cfg.on_speech_state = ctypes.cast(_on_speech, ctypes.c_void_p)
        cfg.on_vad_prob = ctypes.cast(_on_vad, ctypes.c_void_p)
        cfg.on_error = ctypes.cast(_on_err, ctypes.c_void_p)

        self._handle = ctypes.c_void_p()
        check(self._lib.avf_session_create(ctypes.byref(cfg), ctypes.byref(self._handle)))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self.stop()
            self._lib.avf_session_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> VoiceSession:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def on_speech_state(self, callback: Callable[[bool], None] | None) -> None:
        self._speech_cb = callback

    def on_partial_transcript(self, callback: Callable[[str, bool], None] | None) -> None:
        self._partial_cb = callback

    def on_utterance(self, callback: Callable[[SttResult], None] | None) -> None:
        self._utterance_cb = callback

    def on_vad_prob(self, callback: Callable[[float, bool], None] | None) -> None:
        self._vad_cb = callback

    def start(self) -> None:
        check(self._lib.avf_session_start(self._handle))

    def stop(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            check(self._lib.avf_session_stop(self._handle))
            self._utterances.put(None)

    @property
    def is_running(self) -> bool:
        return bool(self._lib.avf_session_is_running(self._handle))

    def speak(self, text: str) -> None:
        check(self._lib.avf_session_speak_text(self._handle, text.encode("utf-8")))

    def interrupt(self) -> None:
        self._lib.avf_session_interrupt(self._handle)

    def push_capture_pcm(self, samples_16k: Sequence[float] | object) -> None:
        ptr, n, _keep = to_c_float_array(samples_16k)
        check(self._lib.avf_session_push_capture_pcm(self._handle, ptr, n))

    @property
    def last_vad_prob(self) -> float:
        if getattr(self, "_handle", None) and self._handle.value:
            return float(self._lib.avf_session_last_vad_prob(self._handle))
        return 0.0

    def listen(self) -> Iterator[SttResult]:
        while self.is_running:
            item = self._utterances.get()
            if item is None:
                break
            yield item
