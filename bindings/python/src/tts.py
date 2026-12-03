"""Text-to-Speech synthesis and real-time chunked streaming (Supertonic 3 GGML)."""

from __future__ import annotations

import ctypes
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ._marshal import NativeHandle, c_str, from_c_float_pointer, parse_backend
from ._typing import BackendMode
from ._native import TTS_CHUNK_CB, AvfAudioBuffer, check, get_lib
from .models import DEFAULT_REGISTRY, ModelRegistry
from .types import AudioData, audio_from_c


class TTS(NativeHandle):
    """Text-to-Speech synthesis engine with streaming generator support."""

    _free_fn_name = "avf_tts_free"

    def __init__(
        self,
        model: str | Path = "auto",
        quant: str = "auto",
        voice: str | None = None,
        language: str = "en",
        steps: int = 0,
        speed: float = 0.0,
        seed: int = 42,
        backend: BackendMode = "auto",
        device_index: int = -1,
        threads: int = 0,
        stream_chunk_tokens: int = 80,
        stream_first_chunk_tokens: int = 45,
        stream_min_chunk_tokens: int = 30,
        stream_chunk_tolerance_pct: int = 30,
        stream_max_chunk_tokens: int = 240,
        stream_adaptive: bool = True,
        prewarm: bool = True,
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        self._lifecycle_lock = threading.Lock()
        self._active_calls = 0
        lib = get_lib()
        path = registry.resolve("tts", model, quant=quant)
        cfg = lib.avf_tts_config_default()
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
        cfg.stream_max_chunk_tokens = stream_max_chunk_tokens
        cfg.stream_adaptive = stream_adaptive
        cfg.prewarm = prewarm
        handle = ctypes.c_void_p()
        check(lib.avf_tts_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    @contextmanager
    def _native_call(self) -> Iterator[ctypes.c_void_p]:
        with self._lifecycle_lock:
            if self.closed:
                raise RuntimeError("TTS handle is closed")
            self._active_calls += 1
        try:
            yield self._handle
        finally:
            with self._lifecycle_lock:
                self._active_calls -= 1

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._active_calls:
                raise RuntimeError("Wait for active TTS calls to complete before closing")
            super().close()

    @property
    def active_backend(self) -> str:
        with self._native_call() as handle:
            val = self._lib.avf_tts_active_backend(handle)
        return val.decode("utf-8", errors="replace") if val else ""

    def set_options(
        self,
        *,
        voice: str | None = None,
        language: str | None = None,
        steps: int | None = None,
        speed: float | None = None,
        seed: int | None = None,
        stream_chunk_tokens: int | None = None,
        stream_first_chunk_tokens: int | None = None,
        stream_min_chunk_tokens: int | None = None,
        stream_chunk_tolerance_pct: int | None = None,
        stream_max_chunk_tokens: int | None = None,
        stream_adaptive: bool | None = None,
    ) -> TTS:
        """Update runtime-mutable synthesis and streaming options without reloading weights."""
        opts = self._lib.avf_tts_runtime_options_default()
        keep_refs: list[bytes] = []
        if voice is not None:
            b_voice = c_str(voice)
            keep_refs.append(b_voice)
            opts.voice = b_voice
        if language is not None:
            b_lang = c_str(language)
            keep_refs.append(b_lang)
            opts.language = b_lang
        if steps is not None:
            opts.steps = int(steps)
        if speed is not None:
            opts.speed = float(speed)
        if seed is not None:
            opts.seed = int(seed)
        if stream_chunk_tokens is not None:
            opts.stream_chunk_tokens = int(stream_chunk_tokens)
        if stream_first_chunk_tokens is not None:
            opts.stream_first_chunk_tokens = int(stream_first_chunk_tokens)
        if stream_min_chunk_tokens is not None:
            opts.stream_min_chunk_tokens = int(stream_min_chunk_tokens)
        if stream_chunk_tolerance_pct is not None:
            opts.stream_chunk_tolerance_pct = int(stream_chunk_tolerance_pct)
        if stream_max_chunk_tokens is not None:
            opts.stream_max_chunk_tokens = int(stream_max_chunk_tokens)
        if stream_adaptive is not None:
            opts.stream_adaptive = 1 if stream_adaptive else 0
        with self._native_call() as handle:
            check(self._lib.avf_tts_set_options(handle, ctypes.byref(opts)))
        return self

    def synthesize(self, text: str) -> AudioData:
        buf = AvfAudioBuffer()
        with self._native_call() as handle:
            check(self._lib.avf_tts_synthesize(handle, text.encode("utf-8"), ctypes.byref(buf)))
        return audio_from_c(buf)

    def stream(self, text: str, max_queued_chunks: int = 1) -> Iterator[AudioData]:
        """Yield synthesized audio chunks in real time with backpressure."""
        q: queue.Queue[AudioData | BaseException | None] = queue.Queue(maxsize=max(0, max_queued_chunks))
        stop_flag = threading.Event()

        @TTS_CHUNK_CB
        def _cb(ptr, n, sr, _idx, _last, _ud):
            if stop_flag.is_set():
                return
            item = AudioData(
                samples=from_c_float_pointer(ptr, int(n)),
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
                with self._native_call() as handle:
                    check(self._lib.avf_tts_synthesize_stream(handle, text.encode("utf-8"), _cb, None))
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
            # The native call owns the handle until it returns, even after a
            # cancellation request. The caller can close it as soon as this
            # generator's cleanup finishes.
            th.join()

    def cancel(self) -> None:
        with self._lifecycle_lock:
            if not self.closed:
                self._lib.avf_tts_cancel(self._handle)

    __call__ = synthesize
