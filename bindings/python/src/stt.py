"""Unified Speech-to-Text (Whisper & Balbal GGML engines)."""

from __future__ import annotations

import ctypes
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from weakref import WeakSet

from ._marshal import NativeHandle, STT_STREAM_MODE_MAP, c_str, parse_backend, parse_choice, to_c_float_array
from ._typing import BackendMode, PcmInput, StreamingSttMode
from ._native import SESSION_PARTIAL_CB, AvfSttConfig, AvfSttResult, check, get_lib
from .audio import VAD, Denoiser
from .models import DEFAULT_REGISTRY, ModelRegistry
from .types import BalbalOptions, BalbalRuntimeOptions, PartialTranscript, SttResult, WhisperOptions, WhisperRuntimeOptions, stt_from_c


def _apply_stt_sub_options(
    cfg_stt: AvfSttConfig,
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
        cfg_stt.balbal.turkish_prefix_search = balbal.turkish_prefix_search


class STT(NativeHandle):
    """Unified Speech-to-Text engine (auto-routes Whisper .bin and Balbal .gguf)."""

    _free_fn_name = "avf_stt_free"

    def __init__(
        self,
        model: str | Path = "auto",
        quant: str = "auto",
        language: str = "auto",
        backend: BackendMode = "auto",
        device_index: int = -1,
        threads: int = 0,
        temperature: float = 0.0,
        whisper: WhisperOptions | None = None,
        balbal: BalbalOptions | None = None,
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        self._lock = threading.RLock()
        self._streams: WeakSet[SttStream] = WeakSet()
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
        _apply_stt_sub_options(cfg, whisper, balbal)
        handle = ctypes.c_void_p()
        check(lib.avf_stt_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    @contextmanager
    def _operation(self) -> Iterator[None]:
        with self._lock:
            if self.closed:
                raise RuntimeError("STT model is closed")
            yield

    def close(self) -> None:
        with self._lock:
            for stream in list(self._streams):
                stream.close()
            super().close()

    @property
    def active_backend(self) -> str:
        with self._operation():
            val = self._lib.avf_stt_active_backend(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    @property
    def engine_name(self) -> str:
        with self._operation():
            val = self._lib.avf_stt_engine_name(self._handle)
        return val.decode("utf-8", errors="replace") if val else ""

    def set_options(
        self,
        *,
        language: str | None = None,
        temperature: float | None = None,
        whisper: WhisperRuntimeOptions | None = None,
        balbal: BalbalRuntimeOptions | None = None,
    ) -> STT:
        """Update supplied options in place. Use an empty string to clear a prompt."""
        opts = self._lib.avf_stt_runtime_options_default()
        if language is not None:
            opts.language = c_str(language)
        if temperature is not None:
            opts.temperature = temperature
        if whisper is not None:
            if whisper.translate is not None:
                opts.translate = int(whisper.translate)
            if whisper.beam_size is not None:
                opts.beam_size = whisper.beam_size
            if whisper.initial_prompt is not None:
                opts.initial_prompt = c_str(whisper.initial_prompt)
            if whisper.no_timestamps is not None:
                opts.no_timestamps = int(whisper.no_timestamps)
            if whisper.suppress_blank is not None:
                opts.suppress_blank = int(whisper.suppress_blank)
        if balbal is not None:
            if balbal.blank_bias is not None:
                opts.balbal_blank_bias = balbal.blank_bias
            if balbal.itn is not None:
                opts.balbal_itn = int(balbal.itn)
            if balbal.low_memory_idle is not None:
                opts.balbal_low_memory_idle = int(balbal.low_memory_idle)
        with self._operation():
            check(self._lib.avf_stt_set_options(self._handle, ctypes.byref(opts)))
        return self

    def stream(
        self,
        *,
        mode: StreamingSttMode = "auto",
        step_ms: int = 0,
        max_window_ms: int = 15000,
        timestamp_tail_frames: int = 20,
        adaptive_final_refinement: bool = False,
    ) -> SttStream:
        return SttStream(
            self, mode=mode, step_ms=step_ms, max_window_ms=max_window_ms,
            timestamp_tail_frames=timestamp_tail_frames,
            adaptive_final_refinement=adaptive_final_refinement,
        )

    def transcribe(
        self,
        audio: str | Path | PcmInput,
        denoiser: Denoiser | None = None,
        vad: VAD | None = None,
    ) -> SttResult:
        res = AvfSttResult()
        with self._operation():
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


class SttStream(NativeHandle):
    """Incremental decoding of mono 16 kHz PCM with an existing STT model."""

    _free_fn_name = "avf_stt_stream_free"

    def __init__(
        self,
        stt: STT,
        *,
        mode: StreamingSttMode = "auto",
        step_ms: int = 0,
        max_window_ms: int = 15000,
        timestamp_tail_frames: int = 20,
        adaptive_final_refinement: bool = False,
    ) -> None:
        if stt.closed:
            raise RuntimeError("STT model is closed")
        lib = stt._lib
        self._stt = stt
        pending: deque[tuple[bytes | None, bytes | None, bool]] = deque(maxlen=1)
        self._pending = pending

        @SESSION_PARTIAL_CB
        def on_transcript(confirmed: bytes | None, partial: bytes | None, is_final: bool, _data: int | None) -> None:
            pending.append((confirmed, partial, is_final))

        self._on_transcript = on_transcript
        cfg = lib.avf_stt_stream_config_default()
        cfg.mode = parse_choice(mode, STT_STREAM_MODE_MAP)
        cfg.step_ms = step_ms
        cfg.max_window_ms = max_window_ms
        cfg.timestamp_tail_frames = timestamp_tail_frames
        cfg.adaptive_final_refinement = adaptive_final_refinement
        cfg.on_transcript = ctypes.cast(on_transcript, ctypes.c_void_p)
        handle = ctypes.c_void_p()
        with stt._operation():
            check(lib.avf_stt_stream_create(stt._handle, ctypes.byref(cfg), ctypes.byref(handle)))
            super().__init__(lib, handle)
            stt._streams.add(self)

    def close(self) -> None:
        if self.closed:
            return
        with self._stt._lock:
            if not self.closed:
                super().close()
                self._stt._streams.discard(self)

    def _check_open(self) -> None:
        if self.closed or self._stt.closed:
            raise RuntimeError("STT stream or its model is closed")

    def push_pcm(self, samples: PcmInput) -> PartialTranscript | None:
        """Push a block and return the transcript update if decoding ran."""
        with self._stt._operation():
            self._check_open()
            self._pending.clear()
            ptr, n, _keep = to_c_float_array(samples)
            check(self._lib.avf_stt_stream_push_pcm(self._handle, ptr, n))
            if not self._pending:
                return None
            confirmed, partial, is_final = self._pending.pop()
            return PartialTranscript(
                (confirmed or b"").decode("utf-8", errors="replace"),
                (partial or b"").decode("utf-8", errors="replace"),
                is_final,
            )

    def flush(self) -> SttResult:
        """Finalize the utterance and reset the stream for another one."""
        with self._stt._operation():
            self._check_open()
            result = AvfSttResult()
            check(self._lib.avf_stt_stream_flush(self._handle, ctypes.byref(result)))
            self._pending.clear()
            return stt_from_c(result)

    def reset(self) -> None:
        with self._stt._operation():
            self._check_open()
            self._pending.clear()
            self._lib.avf_stt_stream_reset(self._handle)
