"""AssistVoxFlow Python SDK (Python 3.10+ over pure C99 runtime)."""

from ._native import AssistVoxFlowError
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
from .stt import STT
from .tts import TTS
from .types import (
    AudioData,
    AudioDeviceInfo,
    BalbalOptions,
    Capabilities,
    DeviceInfo,
    HardwareProfile,
    SttResult,
    SttSegment,
    WhisperOptions,
)

__version__ = "0.1.0"

__all__ = [
    "AssistVoxFlowError",
    "AudioData",
    "AudioDeviceInfo",
    "AudioProcessor",
    "BalbalOptions",
    "Capabilities",
    "DEFAULT_CATALOG",
    "DEFAULT_REGISTRY",
    "Denoiser",
    "DeviceInfo",
    "HardwareProfile",
    "ModelRegistry",
    "ModelSpec",
    "Resampler",
    "STT",
    "SttResult",
    "SttSegment",
    "TTS",
    "VAD",
    "VoiceSession",
    "WhisperOptions",
    "__version__",
    "capabilities",
    "hardware_profile",
    "list_audio_devices",
    "list_devices",
    "load_audio",
    "recommend_model",
    "save_wav",
]
