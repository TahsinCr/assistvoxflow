"""Immutable, slotted value types and C-to-Python result converters."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from ._marshal import from_c_float_pointer
from ._typing import DeviceType, Float32Array
from ._native import AvfAudioBuffer, AvfSttResult, get_lib


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    best_device: DeviceType
    vram_mb: int
    ram_mb: int
    cpu_cores: int
    vulkan_available: bool
    cuda_available: bool
    metal_available: bool


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    index: int
    vulkan_index: int
    type: DeviceType
    name: str
    description: str
    free_memory_bytes: int
    total_memory_bytes: int


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    index: int
    is_capture: bool
    is_playback: bool
    is_default: bool
    name: str
    is_loopback: bool = False


@dataclass(frozen=True, slots=True)
class AudioData:
    samples: Float32Array
    sample_rate: int
    channels: int
    duration_s: float


@dataclass(frozen=True, slots=True)
class SttSegment:
    t0_ms: int
    t1_ms: int
    text: str


@dataclass(frozen=True, slots=True)
class SttResult:
    text: str
    language: str
    segments: list[SttSegment]


@dataclass(frozen=True, slots=True)
class PartialTranscript:
    confirmed: str
    partial: str
    is_final: bool


@dataclass(frozen=True, slots=True)
class WhisperOptions:
    translate: bool = False
    flash_attn: bool = True
    beam_size: int = 0
    initial_prompt: str | None = None
    no_timestamps: bool = False
    suppress_blank: bool = True


@dataclass(frozen=True, slots=True)
class BalbalOptions:
    blank_bias: float = 0.0
    itn: bool = True
    low_memory_idle: bool = False
    turkish_prefix_search: bool = False



@dataclass(frozen=True, slots=True)
class WhisperRuntimeOptions:
    translate: bool | None = None
    beam_size: int | None = None
    initial_prompt: str | None = None
    no_timestamps: bool | None = None
    suppress_blank: bool | None = None


@dataclass(frozen=True, slots=True)
class BalbalRuntimeOptions:
    blank_bias: float | None = None
    itn: bool | None = None
    low_memory_idle: bool | None = None


def audio_from_c(buf: AvfAudioBuffer) -> AudioData:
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


def stt_from_c(res: AvfSttResult) -> SttResult:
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
