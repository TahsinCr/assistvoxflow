"""Unified Speech-to-Text (Whisper & Balbal GGML engines)."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path

from ._marshal import NativeHandle, c_str, parse_backend, to_c_float_array
from ._native import AvfSttResult, check, get_lib
from .audio import VAD, Denoiser
from .models import DEFAULT_REGISTRY, ModelRegistry
from .types import BalbalOptions, SttResult, WhisperOptions, stt_from_c


def apply_stt_sub_options(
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
        cfg_stt.balbal.low_memory_idle = balbal.low_memory_idle


class STT(NativeHandle):
    """Unified Speech-to-Text engine (auto-routes Whisper .bin and Balbal .gguf)."""

    _free_fn_name = "avf_stt_free"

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
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        lib = get_lib()
        p = Path(model)
        path = p if p.is_file() else registry.resolve("stt", model, quant=quant)
        cfg = lib.avf_stt_config_default()
        cfg.model_path = c_str(str(path))
        cfg.language = c_str(language)
        cfg.backend = parse_backend(backend)
        cfg.device_index = device_index
        cfg.threads = threads
        cfg.temperature = temperature
        apply_stt_sub_options(cfg, whisper, balbal)
        handle = ctypes.c_void_p()
        check(lib.avf_stt_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    @property
    def active_backend(self) -> str:
        val = self._lib.avf_stt_active_backend(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    @property
    def engine_name(self) -> str:
        val = self._lib.avf_stt_engine_name(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    def set_options(
        self,
        *,
        language: str | None = None,
        temperature: float | None = None,
        translate: bool | None = None,
        beam_size: int | None = None,
        initial_prompt: str | None = None,
        no_timestamps: bool | None = None,
        suppress_blank: bool | None = None,
        balbal_blank_bias: float | None = None,
        balbal_itn: bool | None = None,
        balbal_low_memory_idle: bool | None = None,
        whisper: WhisperOptions | None = None,
        balbal: BalbalOptions | None = None,
    ) -> STT:
        """Update runtime-mutable STT inference options in-place without reloading weights."""
        opts = self._lib.avf_stt_runtime_options_default()
        keep_refs: list[bytes] = []
        if language is not None:
            b_lang = c_str(language)
            keep_refs.append(b_lang)
            opts.language = b_lang
        if temperature is not None:
            opts.temperature = float(temperature)
        if whisper is not None:
            opts.translate = 1 if whisper.translate else 0
            opts.beam_size = int(whisper.beam_size)
            b_wp = c_str(whisper.initial_prompt or "")
            keep_refs.append(b_wp)
            opts.initial_prompt = b_wp
            opts.no_timestamps = 1 if whisper.no_timestamps else 0
            opts.suppress_blank = 1 if whisper.suppress_blank else 0
        if balbal is not None:
            opts.balbal_blank_bias = float(balbal.blank_bias)
            opts.balbal_itn = 1 if balbal.itn else 0
            opts.balbal_low_memory_idle = 1 if balbal.low_memory_idle else 0
        if translate is not None:
            opts.translate = 1 if translate else 0
        if beam_size is not None:
            opts.beam_size = int(beam_size)
        if initial_prompt is not None:
            b_ip = c_str(initial_prompt)
            keep_refs.append(b_ip)
            opts.initial_prompt = b_ip
        if no_timestamps is not None:
            opts.no_timestamps = 1 if no_timestamps else 0
        if suppress_blank is not None:
            opts.suppress_blank = 1 if suppress_blank else 0
        if balbal_blank_bias is not None:
            opts.balbal_blank_bias = float(balbal_blank_bias)
        if balbal_itn is not None:
            opts.balbal_itn = 1 if balbal_itn else 0
        if balbal_low_memory_idle is not None:
            opts.balbal_low_memory_idle = 1 if balbal_low_memory_idle else 0
        check(self._lib.avf_stt_set_options(self._handle, ctypes.byref(opts)))
        return self

    def transcribe(
        self,
        audio: str | Path | Sequence[float] | object,
        denoiser: Denoiser | None = None,
        vad: VAD | None = None,
    ) -> SttResult:
        res = AvfSttResult()
        if isinstance(audio, (str, Path)):
            d_ptr = denoiser._handle if denoiser else None
            v_ptr = vad._handle if vad else None
            check(self._lib.avf_stt_transcribe_file(
                self._handle, str(audio).encode("utf-8"), d_ptr, v_ptr, ctypes.byref(res)))
        else:
            ptr, n, _keep = to_c_float_array(audio)
            check(self._lib.avf_stt_transcribe_pcm(self._handle, ptr, n, ctypes.byref(res)))
        return stt_from_c(res)

    __call__ = transcribe
