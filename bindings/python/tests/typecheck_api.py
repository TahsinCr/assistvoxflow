"""Static consumer checks against the installed PEP 561 package."""

from pathlib import Path

from typing_extensions import assert_type

from assistvoxflow import (
    STT,
    BalbalRuntimeOptions,
    ModelRegistry,
    PartialTranscript,
    Resampler,
    SttResult,
    SttStream,
    VoiceSession,
    __version__,
)


def check_types(model: Path, session: VoiceSession) -> None:
    assert_type(__version__.startswith("1."), bool)
    with STT(model, backend="cpu") as stt:
        assert_type(stt, STT)
        assert_type(stt.set_options(balbal=BalbalRuntimeOptions(itn=False)), STT)
        assert_type(stt.transcribe([0.0] * 1600), SttResult)
        with stt.stream(mode="local_agreement") as stream:
            assert_type(stream, SttStream)
            assert_type(stream.push_pcm([0.0] * 1600), PartialTranscript | None)
            assert_type(stream.flush(), SttResult)
    with Resampler(quality="sinc") as resampler:
        assert_type(resampler, Resampler)
    assert_type(ModelRegistry().resolve("stt", model, download=False), Path)
    session.on_partial_transcript(handle_partial)


def handle_partial(event: PartialTranscript) -> None:
    assert_type(event.is_final, bool)
