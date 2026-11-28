"""AssistVoxFlow Python bindings (Python 3.10+ over pure C99 runtime)."""

from ._models import DEFAULT_CATALOG, ModelRegistry, ModelSpec
from ._native import AssistVoxFlowError
from .api import (
    STT,
    TTS,
    VAD,
    AudioData,
    AudioDeviceInfo,
    AudioProcessor,
    BalbalSTT,
    Capabilities,
    Denoiser,
    DeviceInfo,
    Resampler,
    SttResult,
    SttSegment,
    VoiceSession,
    capabilities,
    list_audio_devices,
    list_devices,
    load_audio,
    save_wav,
)

__version__ = "0.1.0"

__all__ = [
    "AssistVoxFlowError",
    "AudioData",
    "AudioDeviceInfo",
    "AudioProcessor",
    "BalbalSTT",
    "Capabilities",
    "DEFAULT_CATALOG",
    "Denoiser",
    "DeviceInfo",
    "ModelRegistry",
    "ModelSpec",
    "Resampler",
    "STT",
    "SttResult",
    "SttSegment",
    "TTS",
    "VAD",
    "VoiceSession",
    "__version__",
    "capabilities",
    "list_audio_devices",
    "list_devices",
    "load_audio",
    "save_wav",
]
