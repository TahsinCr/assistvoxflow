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
