from __future__ import annotations

import ctypes
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]

BACKEND_MAP: dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "gpu": 2,
    "vulkan": 3,
    "metal": 4,
    "cuda": 5,
    "opencl": 6,
    "npu": 7,
}

DEVICE_TYPE_NAMES: dict[int, str] = {
    0: "cpu",
    1: "igpu",
    2: "gpu",
    3: "npu",
}

STT_STREAM_MODE_MAP: dict[str, int] = {
    "none": 0,
    "auto": 1,
    "local_agreement": 2,
    "align_att": 3,
}

DENOISE_MODE_MAP: dict[str, int] = {
    "off": 0,
    "vad_only": 1,
    "stt_only": 2,
    "full": 3,
}

BARGE_IN_STRATEGY_MAP: dict[str, int] = {
    "immediate": 0,
    "sustained": 1,
    "high_threshold": 2,
    "stt_confirmed": 3,
}


def parse_backend(backend: str | int) -> int:
    if isinstance(backend, int):
        return backend
    key = backend.strip().lower()
    if key not in BACKEND_MAP:
        raise ValueError(f"Unsupported backend '{backend}'. Choose from: {list(BACKEND_MAP)}")
    return BACKEND_MAP[key]


def to_c_float_array(
    samples: Float32Array | Sequence[float] | object,
) -> tuple[ctypes.POINTER(ctypes.c_float), int, Float32Array]:
    """Zero-copy for contiguous float32 NumPy arrays; fast contiguous conversion otherwise."""
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.size), arr


def from_c_float_pointer(ptr: ctypes.POINTER(ctypes.c_float), count: int) -> Float32Array:
    """Copies C float32 buffer into a contiguous NumPy float32 ndarray in one memcpy."""
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.ctypeslib.as_array(ptr, shape=(count,)).copy()


def c_str(val: str | None) -> bytes | None:
    return val.encode("utf-8") if val is not None else None
