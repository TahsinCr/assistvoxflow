"""Low-level NumPy/ctypes marshalling, enum maps, and native handle lifecycle."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, TypeAlias, TypeVar, overload

import numpy as np
from ._typing import DeviceType, Float32Array, PcmInput

if TYPE_CHECKING:
    from ctypes import _Pointer

    FloatPointer: TypeAlias = _Pointer[ctypes.c_float]
else:
    FloatPointer = ctypes.POINTER(ctypes.c_float)
_C_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_NativeHandleT = TypeVar("_NativeHandleT", bound="NativeHandle")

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

DEVICE_TYPE_NAMES: dict[int, DeviceType] = {
    0: "cpu",
    1: "igpu",
    2: "gpu",
    3: "npu",
}

STT_STREAM_MODE_MAP: dict[str, int] = {
    "none": 0,
    "auto": 1,
    "local_agreement": 2,
    "token_timestamps": 3,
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


def parse_choice(value: str, choices: dict[str, int]) -> int:
    try:
        return choices[value.strip().lower()]
    except KeyError:
        raise ValueError(f"Unsupported value {value!r}. Choose from: {', '.join(choices)}") from None


def parse_backend(backend: str) -> int:
    return parse_choice(backend, BACKEND_MAP)


def to_c_float_array(
    samples: PcmInput,
) -> tuple[FloatPointer, int, Float32Array]:
    """Zero-copy for contiguous float32 NumPy arrays; fast contiguous conversion otherwise."""
    arr = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    return arr.ctypes.data_as(_C_FLOAT_PTR), int(arr.size), arr


def empty_c_float_array(length: int) -> tuple[Float32Array, FloatPointer]:
    """Allocate a NumPy float32 output buffer directly for C to write into (zero extra copy)."""
    arr = np.empty(max(0, length), dtype=np.float32)
    return arr, arr.ctypes.data_as(_C_FLOAT_PTR)


def from_c_float_pointer(ptr: FloatPointer, count: int) -> Float32Array:
    """Copy a C-owned float32 buffer into a contiguous NumPy float32 ndarray in one memcpy."""
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.ctypeslib.as_array(ptr, shape=(count,)).copy()


@overload
def c_str(val: str) -> bytes: ...


@overload
def c_str(val: None) -> None: ...


def c_str(val: str | None) -> bytes | None:
    return val.encode("utf-8") if val is not None else None


class NativeHandle:
    """Base mixin for deterministic C handle cleanup and context-manager support."""

    _free_fn_name: str = ""

    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p) -> None:
        self._lib = lib
        self._handle = handle

    @property
    def closed(self) -> bool:
        return not (getattr(self, "_handle", None) and self._handle.value)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle and handle.value:
            self._handle = ctypes.c_void_p()
            getattr(self._lib, self._free_fn_name)(handle)

    def __del__(self) -> None:
        self.close()

    def __enter__(self: _NativeHandleT) -> _NativeHandleT:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
