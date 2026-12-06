"""Shared type contracts for the typed Python API."""

from collections.abc import Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

BackendMode: TypeAlias = Literal["auto", "cpu", "gpu", "vulkan", "metal", "cuda", "opencl", "npu"]
DeviceType: TypeAlias = Literal["cpu", "igpu", "gpu", "npu"]
ModelKind: TypeAlias = Literal["stt", "tts", "vad", "denoiser"]
ResampleQuality: TypeAlias = Literal["linear", "sinc"]
SttStreamMode: TypeAlias = Literal["none", "auto", "local_agreement", "token_timestamps"]
StreamingSttMode: TypeAlias = Literal["auto", "local_agreement", "token_timestamps"]
DenoiseMode: TypeAlias = Literal["off", "vad_only", "stt_only", "full"]
BargeInStrategy: TypeAlias = Literal["immediate", "sustained", "high_threshold", "stt_confirmed"]
Float32Array: TypeAlias = NDArray[np.float32]
PcmInput: TypeAlias = NDArray[np.floating[Any]] | Sequence[float] | Sequence[Sequence[float]] | memoryview
