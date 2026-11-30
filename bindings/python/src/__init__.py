"""AssistVoxFlow Python SDK (Python 3.10+ over pure C99 runtime)."""

from ._native import AssistVoxFlowError
from ._version import __version__
from ._typing import (
    BackendMode, BargeInStrategy, DenoiseMode, DeviceType, Float32Array,
    ModelKind, PcmInput, ResampleQuality, SttStreamMode, StreamingSttMode,
)
from .audio import VAD, AudioProcessor, Denoiser, Resampler, load_audio, save_wav
from .models import DEFAULT_CATALOG, DEFAULT_REGISTRY, ModelRegistry, ModelSpec
from .runtime import (
    capabilities,
    hardware_profile,
    list_audio_devices,
    list_devices,
    recommend_model,
)
from .session import VoiceSession
from .stt import STT, SttStream
from .tts import TTS
from .types import (
    AudioData,
    AudioDeviceInfo,
    BalbalOptions,
    BalbalRuntimeOptions,
    Capabilities,
    DeviceInfo,
    HardwareProfile,
    PartialTranscript,
    SttResult,
    SttSegment,
    WhisperOptions,
    WhisperRuntimeOptions,
)



__all__ = [
    "AssistVoxFlowError",
    "AudioData",
    "AudioDeviceInfo",
    "AudioProcessor",
    "BackendMode",
    "BalbalOptions",
    "BalbalRuntimeOptions",
    "BargeInStrategy",
    "Capabilities",
    "DEFAULT_CATALOG",
    "DEFAULT_REGISTRY",
    "Denoiser",
    "DenoiseMode",
    "DeviceInfo",
    "DeviceType",
    "Float32Array",
    "HardwareProfile",
    "ModelKind",
    "ModelRegistry",
    "ModelSpec",
    "PartialTranscript",
    "PcmInput",
    "Resampler",
    "ResampleQuality",
    "STT",
    "SttResult",
    "SttSegment",
    "SttStream",
    "SttStreamMode",
    "StreamingSttMode",
    "TTS",
    "VAD",
    "VoiceSession",
    "WhisperOptions",
    "WhisperRuntimeOptions",
    "__version__",
    "capabilities",
    "hardware_profile",
    "list_audio_devices",
    "list_devices",
    "load_audio",
    "recommend_model",
    "save_wav",
]
