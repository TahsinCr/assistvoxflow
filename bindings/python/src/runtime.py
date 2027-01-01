"""Runtime capability queries, hardware profiling, and device enumeration."""

from __future__ import annotations

import ctypes

from ._marshal import DEVICE_TYPE_NAMES
from ._typing import ModelKind
from ._native import (
    AvfAudioDeviceInfo,
    AvfCapabilities,
    AvfDeviceInfo,
    AvfHardwareProfile,
    check,
    get_lib,
)
from .models import DEFAULT_REGISTRY, ModelSpec
from .types import AudioDeviceInfo, Capabilities, DeviceInfo, HardwareProfile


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


def recommend_model(kind: ModelKind, model: str = "auto", quant: str = "auto") -> ModelSpec:
    return DEFAULT_REGISTRY.recommend(kind, model=model, quant=quant)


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
        for i in range(min(n.value, len(arr)))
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
            is_loopback=bool(arr[i].is_loopback),
        )
        for i in range(min(n.value, len(arr)))
    ]
