"""Turnkey full-duplex voice assistant session."""

from __future__ import annotations

import asyncio
import ctypes
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ._marshal import (
    BARGE_IN_STRATEGY_MAP,
    DENOISE_MODE_MAP,
    STT_STREAM_MODE_MAP,
    NativeHandle,
    c_str,
    parse_backend,
    parse_choice,
    to_c_float_array,
)
from ._typing import BackendMode, BargeInStrategy, DenoiseMode, PcmInput, SttStreamMode
from ._native import (
    AssistVoxFlowError,
    AvfAudioStreamTelemetry,
    SESSION_ERROR_CB,
    SESSION_PARTIAL_CB,
    SESSION_SPEECH_CB,
    SESSION_UTTERANCE_CB,
    SESSION_VAD_CB,
    check,
    get_lib,
)
from .models import DEFAULT_REGISTRY, ModelRegistry
from .stt import _apply_stt_sub_options
from .types import BalbalOptions, PartialTranscript, SttResult, SttSegment, WhisperOptions


class _FinalTranscripts:
    """Bound accepted finals and keep completion outside the data queue."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._items: deque[SttResult] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._overflow = False
        self._stop_error: tuple[int, str] | None = None
        self._loop = loop
        self._event = asyncio.Event()
        self._wake_pending = False

    def _wake_loop(self) -> None:
        with self._condition:
            self._wake_pending = False
            self._event.set()

    def _notify(self) -> None:
        self._condition.notify_all()
        if self._loop is not None and not self._wake_pending:
            self._wake_pending = True
            try:
                self._loop.call_soon_threadsafe(self._wake_loop)
            except RuntimeError:
                self._wake_pending = False
                self._closed = True

    def push(self, item: SttResult) -> None:
        with self._condition:
            if self._closed:
                return
            if len(self._items) == 64:
                self._overflow = True
                self._closed = True
            else:
                self._items.append(item)
            self._notify()

    def finish(self, error: tuple[int, str] | None = None) -> None:
        with self._condition:
            if not self._closed:
                self._stop_error = error
                self._closed = True
                self._notify()

    def _ready(self) -> bool:
        return bool(self._items) or self._closed

    def _take(self) -> SttResult | None:
        if self._items:
            return self._items.popleft()
        if self._overflow:
            raise OverflowError("Session iterator cannot keep up with final transcripts")
        if self._stop_error is not None:
            raise AssistVoxFlowError(*self._stop_error)
        return None

    def take(self) -> SttResult | None:
        with self._condition:
            self._condition.wait_for(self._ready)
            return self._take()

    async def take_async(self) -> SttResult | None:
        while True:
            with self._condition:
                if self._ready():
                    return self._take()
                self._event.clear()
            await self._event.wait()


class VoiceSession(NativeHandle):
    """Turnkey duplex voice assistant session (with zero-config auto defaults)."""

    def __init__(
        self,
        stt_model: str | Path | None = "auto",
        tts_model: str | Path | None = "auto",
        vad_model: str | Path | None = "auto",
        denoiser_model: str | Path | None = None,
        language: str = "auto",
        backend: BackendMode = "auto",
        stt_backend: BackendMode | None = None,
        tts_backend: BackendMode | None = None,
        device_index: int = -1,
        stt_device_index: int | None = None,
        tts_device_index: int | None = None,
        stt_threads: int = 0,
        stt_temperature: float = 0.0,
        whisper: WhisperOptions | None = None,
        balbal: BalbalOptions | None = None,
        vad_threshold: float = 0.5,
        stt_stream_mode: SttStreamMode = "none",
        step_ms: int = 0,
        max_window_ms: int = 15000,
        timestamp_tail_frames: int = 20,
        adaptive_final_refinement: bool = False,
        denoise_mode: DenoiseMode = "off",
        high_pass_filter: bool | None = None,
        aec3: bool = True,
        agc2: bool = True,
        audio_io: bool = True,
        barge_in: bool = True,
        barge_in_strategy: BargeInStrategy = "immediate",
        barge_in_min_speech_ms: int = 180,
        barge_in_vad_threshold: float = 0.75,
        end_silence_ms: int = 450,
        pre_roll_ms: int = 200,
        max_utterance_ms: int = 15000,
        registry: ModelRegistry = DEFAULT_REGISTRY,
    ) -> None:
        lib = get_lib()
        cfg = lib.avf_session_config_default()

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

        if denoiser_model is not None and denoise_mode != "off":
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
        cfg.barge_in_strategy = parse_choice(barge_in_strategy, BARGE_IN_STRATEGY_MAP)
        cfg.barge_in_min_speech_ms = barge_in_min_speech_ms
        cfg.barge_in_vad_threshold = barge_in_vad_threshold
        cfg.stt_stream_mode = parse_choice(stt_stream_mode, STT_STREAM_MODE_MAP)
        cfg.stt_stream.step_ms = step_ms
        cfg.stt_stream.max_window_ms = max_window_ms
        cfg.stt_stream.timestamp_tail_frames = timestamp_tail_frames
        cfg.stt_stream.adaptive_final_refinement = adaptive_final_refinement
        cfg.denoise_mode = parse_choice(denoise_mode, DENOISE_MODE_MAP)
        cfg.end_silence_ms = end_silence_ms
        cfg.pre_roll_ms = pre_roll_ms
        cfg.max_utterance_ms = max_utterance_ms

        self._utterances = _FinalTranscripts()
        self._stopped = False
        self._async_lock = threading.Lock()
        self._lifecycle = threading.Condition()
        self._transition = threading.Lock()
        self._active_operations = 0
        self._closing = False
        self._callback_state = threading.local()
        self._async_queues: list[_FinalTranscripts] = []
        self._speech_cb: Callable[[bool], None] | None = None
        self._partial_cb: Callable[[PartialTranscript], None] | None = None
        self._utterance_cb: Callable[[SttResult], None] | None = None
        self._vad_cb: Callable[[float, bool], None] | None = None
        self._error_cb: Callable[[int, str], None] | None = None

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
                self._utterances.push(res)
                with self._async_lock:
                    for subscriber in self._async_queues:
                        subscriber.push(res)
                if self._utterance_cb:
                    with self._inside_callback():
                        self._utterance_cb(res)

        @SESSION_PARTIAL_CB
        def _on_partial(confirmed_ptr, partial_ptr, is_final, _ud):
            if self._partial_cb:
                conf = confirmed_ptr.decode("utf-8", errors="replace") if confirmed_ptr else ""
                part = partial_ptr.decode("utf-8", errors="replace") if partial_ptr else ""
                with self._inside_callback():
                    self._partial_cb(PartialTranscript(conf, part, bool(is_final)))

        @SESSION_SPEECH_CB
        def _on_speech(speaking, _ud):
            if self._speech_cb:
                with self._inside_callback():
                    self._speech_cb(bool(speaking))

        @SESSION_VAD_CB
        def _on_vad(prob, speaking, _ud):
            if self._vad_cb:
                with self._inside_callback():
                    self._vad_cb(float(prob), bool(speaking))

        @SESSION_ERROR_CB
        def _on_err(status, msg, _ud):
            if self._error_cb:
                with self._inside_callback():
                    self._error_cb(status, msg.decode("utf-8", errors="replace") if msg else "")

        self._cb_refs = (_on_utt, _on_partial, _on_speech, _on_vad, _on_err)
        cfg.on_utterance = ctypes.cast(_on_utt, ctypes.c_void_p)
        cfg.on_partial_transcript = ctypes.cast(_on_partial, ctypes.c_void_p)
        cfg.on_speech_state = ctypes.cast(_on_speech, ctypes.c_void_p)
        cfg.on_vad_prob = ctypes.cast(_on_vad, ctypes.c_void_p)
        cfg.on_error = ctypes.cast(_on_err, ctypes.c_void_p)

        handle = ctypes.c_void_p()
        check(lib.avf_session_create(ctypes.byref(cfg), ctypes.byref(handle)))
        super().__init__(lib, handle)

    @contextmanager
    def _inside_callback(self) -> Iterator[None]:
        previous = getattr(self._callback_state, "active", False)
        self._callback_state.active = True
        try:
            yield
        finally:
            self._callback_state.active = previous

    def _require_outside_callback(self) -> None:
        if getattr(self._callback_state, "active", False):
            raise RuntimeError("Cannot change the session lifecycle from its callback")

    @contextmanager
    def _operation(self) -> Iterator[None]:
        with self._lifecycle:
            if self._closing or self.closed:
                raise RuntimeError("Session is closing or closed")
            self._active_operations += 1
        try:
            yield
        finally:
            with self._lifecycle:
                self._active_operations -= 1
                if self._active_operations == 0:
                    self._lifecycle.notify_all()

    def close(self) -> None:
        """Interrupt active synthesis, wait for native operations, and close the session."""
        if self.closed:
            return
        self._require_outside_callback()
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._closing)
            if self.closed:
                return
            self._closing = True
            active = self._active_operations != 0

        error: tuple[int, str] | None = None
        try:
            stop_failure: AssistVoxFlowError | None = None
            if active:
                # Stop changes native state before cancelling TTS. Pending calls that
                # already hold a Python lease can then enter native code only to fail.
                with self._transition:
                    try:
                        check(self._lib.avf_session_stop(self._handle))
                    except AssistVoxFlowError as failure:
                        stop_failure = failure
            with self._lifecycle:
                self._lifecycle.wait_for(lambda: self._active_operations == 0)
            handle = ctypes.c_void_p(self._handle.value)
            try:
                check(self._lib.avf_session_destroy(ctypes.byref(handle)))
            finally:
                self._handle = handle
            if stop_failure is not None:
                raise stop_failure
        except AssistVoxFlowError as failure:
            error = (failure.status, str(failure))
            raise
        finally:
            try:
                if self.closed:
                    self._finish_transcripts(error)
            finally:
                with self._lifecycle:
                    self._closing = False
                    self._lifecycle.notify_all()

    def _finish_transcripts(self, error: tuple[int, str] | None) -> None:
        with self._async_lock:
            self._stopped = True
            self._utterances.finish(error)
            for subscriber in self._async_queues:
                subscriber.finish(error)

    def __enter__(self) -> VoiceSession:
        self.start()
        return self

    def on_speech_state(self, callback: Callable[[bool], None] | None) -> None:
        self._speech_cb = callback

    def on_partial_transcript(self, callback: Callable[[PartialTranscript], None] | None) -> None:
        self._partial_cb = callback

    def on_utterance(self, callback: Callable[[SttResult], None] | None) -> None:
        self._utterance_cb = callback

    def on_vad_prob(self, callback: Callable[[float, bool], None] | None) -> None:
        self._vad_cb = callback

    def on_error(self, callback: Callable[[int, str], None] | None) -> None:
        self._error_cb = callback

    def start(self) -> None:
        self._require_outside_callback()
        with self._transition, self._operation():
            previous_queue = self._utterances if self._stopped else None
            if previous_queue is not None:
                self._utterances = _FinalTranscripts()
                self._stopped = False
            try:
                check(self._lib.avf_session_start(self._handle))
            except Exception:
                if previous_queue is not None:
                    self._utterances = previous_queue
                    self._stopped = True
                raise

    def stop(self) -> None:
        if self.closed:
            return
        self._require_outside_callback()
        with self._transition, self._operation():
            error: tuple[int, str] | None = None
            try:
                check(self._lib.avf_session_stop(self._handle))
            except AssistVoxFlowError as failure:
                error = (failure.status, str(failure))
                raise
            finally:
                if error is None or not self._lib.avf_session_is_running(self._handle):
                    self._finish_transcripts(error)

    @property
    def is_running(self) -> bool:
        with self._lifecycle:
            return not self._closing and not self.closed and bool(self._lib.avf_session_is_running(self._handle))

    def speak(self, text: str) -> None:
        text_utf8 = text.encode("utf-8")
        with self._operation():
            check(self._lib.avf_session_speak_text(self._handle, text_utf8))

    def interrupt(self) -> None:
        with self._operation():
            self._lib.avf_session_interrupt(self._handle)

    def push_capture_pcm(self, samples_16k: PcmInput) -> None:
        ptr, n, _keep = to_c_float_array(samples_16k)
        with self._operation():
            check(self._lib.avf_session_push_capture_pcm(self._handle, ptr, n))

    def audio_telemetry(self) -> dict[str, int] | None:
        """Read audio-device counters. Headless sessions return None."""
        snapshot = AvfAudioStreamTelemetry()
        with self._lifecycle:
            if self._closing or self.closed or not self._lib.avf_session_get_audio_telemetry(self._handle, ctypes.byref(snapshot)):
                return None
            discarded = self._lib.avf_session_playback_frames_discarded(self._handle)
        counts = {field[0]: int(getattr(snapshot, field[0])) for field in snapshot._fields_}
        counts["playback_frames_discarded"] = int(discarded)
        return counts

    @property
    def last_vad_prob(self) -> float:
        with self._lifecycle:
            if self._closing or self.closed:
                return 0.0
            return float(self._lib.avf_session_last_vad_prob(self._handle))

    def listen(self) -> Iterator[SttResult]:
        utterances = self._utterances
        if not self.is_running and not self._stopped:
            return
        while True:
            item = utterances.take()
            if item is None:
                break
            yield item

    __iter__ = listen

    async def __aenter__(self) -> VoiceSession:
        await self.astart()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the native session without blocking the event loop."""
        await asyncio.to_thread(self.close)

    async def astart(self) -> None:
        await asyncio.to_thread(self.start)

    async def astop(self) -> None:
        await asyncio.to_thread(self.stop)

    async def aspeak(self, text: str) -> None:
        """Speak off the event loop. Cancel native synthesis with interrupt()."""
        await asyncio.to_thread(self.speak, text)

    async def apush_capture_pcm(self, samples_16k: PcmInput) -> None:
        await asyncio.to_thread(self.push_capture_pcm, samples_16k)

    async def alisten(self) -> AsyncIterator[SttResult]:
        """Async generator yielding finalized utterances without blocking the event loop."""
        sub = _FinalTranscripts(asyncio.get_running_loop())
        with self._async_lock:
            if self._stopped or not self.is_running:
                return
            self._async_queues.append(sub)
        try:
            while True:
                item = await sub.take_async()
                if item is None:
                    break
                yield item
        finally:
            with self._async_lock:
                if sub in self._async_queues:
                    self._async_queues.remove(sub)

    __aiter__ = alisten
