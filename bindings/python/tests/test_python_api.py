from __future__ import annotations

import asyncio
import ctypes
import hashlib
import importlib.util
import math
import sys
import threading
from tempfile import TemporaryDirectory
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_PKG_SRC = ROOT / "bindings" / "python" / "src"
_SPEC = importlib.util.spec_from_file_location(
    "assistvoxflow", _PKG_SRC / "__init__.py", submodule_search_locations=[str(_PKG_SRC)]
)
assert _SPEC and _SPEC.loader
avf = importlib.util.module_from_spec(_SPEC)
sys.modules["assistvoxflow"] = avf
_SPEC.loader.exec_module(avf)


def verify_cached_models() -> None:
    from unittest.mock import patch

    with TemporaryDirectory() as directory:
        registry = avf.ModelRegistry(directory)
        filename = "integrity.bin"
        payload = b"valid"
        registry.register(avf.ModelSpec(
            kind="stt", name="integrity", quant="f32", filename=filename, url="",
            sha256=hashlib.sha256(payload).hexdigest(),
        ))
        target = Path(directory) / filename
        target.write_bytes(payload)
        # Make same-size rewrites invisible to filesystem metadata on every OS.
        with patch("assistvoxflow.models._fingerprint", return_value=(0, 0, 5, 0, 0)):
            for _ in range(2):
                assert registry.resolve("stt", "integrity", "f32", download=False) == target
            target.write_bytes(b"other")
            try:
                registry.resolve("stt", "integrity", "f32", download=False)
            except RuntimeError as error:
                assert "SHA-256 mismatch" in str(error)
            else:
                raise AssertionError("Modified model passed cache verification")
        assert registry.resolve("stt", target, download=False) == target


async def verify_terminal_stop_error() -> None:
    from assistvoxflow.session import _FinalTranscripts

    queue = _FinalTranscripts(asyncio.get_running_loop())
    waiter = asyncio.create_task(queue.take_async())
    await asyncio.sleep(0)
    await asyncio.to_thread(queue.finish, (4, "Capture drain failed"))
    try:
        await asyncio.wait_for(waiter, timeout=2)
    except avf.AssistVoxFlowError as error:
        assert error.status == 4 and str(error) == "Capture drain failed"
    else:
        raise AssertionError("Pending iterator did not receive the stop error")


async def verify_cancelled_speech_close() -> None:
    session = avf.VoiceSession(stt_model=None, tts_model=None, vad_model=None, audio_io=False, aec3=False, agc2=False)
    session.start()
    original = session._lib
    entered = threading.Event()
    released = threading.Event()
    settled = threading.Event()

    class TestLibrary:
        def avf_session_speak_text(self, _handle, _text):
            entered.set()
            assert released.wait(5)
            assert not original.avf_session_is_running(_handle)
            settled.set()
            return 0

        def avf_session_stop(self, handle):
            status = original.avf_session_stop(handle)
            released.set()
            return status

        def avf_session_destroy(self, handle):
            assert settled.is_set()
            return original.avf_session_destroy(handle)

    session._lib = TestLibrary()
    speaking = asyncio.create_task(session.aspeak("cancelled caller"))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        speaking.cancel()
        try:
            await speaking
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("Speak task was not cancelled")
        assert not settled.is_set()
        await asyncio.wait_for(session.aclose(), 5)
        assert session.closed
    finally:
        released.set()
        await session.aclose()


def verify_abi() -> None:
    from assistvoxflow import _native

    device = _native.AvfAudioDeviceInfo
    assert ctypes.sizeof(device * 2) == 528 and ctypes.alignment(device) == 4
    assert device.is_loopback.offset == 7 and device.name.offset == 8
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_native.AvfSessionConfig) == 536
        assert _native.AvfSessionConfig.on_stream_event.offset == 528

    class Legacy:
        avf_abi_version = ctypes.CFUNCTYPE(ctypes.c_uint32)(lambda: 0x010501)

    for incompatible in (Legacy(), object()):
        try:
            _native._bind_all(incompatible)  # type: ignore[arg-type]
        except RuntimeError as error:
            assert "ABI" in str(error)
        else:
            raise AssertionError("Accepted incompatible runtime")


def main() -> None:
    verify_abi()
    verify_cached_models()
    asyncio.run(verify_terminal_stop_error())
    asyncio.run(verify_cancelled_speech_close())
    caps = avf.capabilities()
    assert caps.abi_version == "2.0.0"
    assert caps.stt_enabled and caps.tts_enabled and caps.vad_enabled
    assert caps.gtcrn_enabled and caps.aec3_enabled and caps.agc2_enabled
    assert caps.audio_io_enabled

    devs = avf.list_devices()
    assert len(devs) >= 1
    print(f"Python list_devices: {[(d.type, d.name) for d in devs]}")

    cap_audio = avf.list_audio_devices(capture=True)
    pb_audio = avf.list_audio_devices(capture=False)
    print(f"Python audio devices: capture={len(cap_audio)} playback={len(pb_audio)}")

    # Auto model recommendation based on detected hardware
    reg = avf.ModelRegistry()
    stt_spec = reg.recommend("stt", model="auto")
    tts_spec = reg.recommend("tts", model="auto")
    vad_spec = reg.recommend("vad", model="auto")
    print(f"Auto-selected models: stt={stt_spec.filename}, tts={tts_spec.filename}, vad={vad_spec.filename}")
    assert stt_spec in reg.list_models("stt")
    assert tts_spec in reg.list_models("tts")
    assert reg.recommend("stt", "balbal-v2", "f32").filename == "balbal-v2-f32.gguf"

    assert reg.recommend("stt", "auto", "f16").quant == "f16"
    try:
        reg.recommend("vad", "auto", "f16")
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported requested quant must fail")

    # Resampler 48k -> 16k
    with avf.Resampler(48000, 16000) as r:
        in_48k = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 48000.0) for i in range(4800)]
        out_16k = r.process(in_48k)
        assert 1550 <= len(out_16k) <= 1700, f"Unexpected resampled len: {len(out_16k)}"

    # AudioProcessor (AEC3 + AGC2 + HPF)
    with avf.AudioProcessor(sample_rate=16000, channels=1, aec3=True, agc2=True) as ap:
        frame = [0.01 * math.sin(2.0 * math.pi * 300.0 * i / 16000.0) for i in range(160)]
        ap.analyze_render(frame)
        cleaned = ap.process_capture(frame)
        assert len(cleaned) == 160

    # Silero VAD (using local test model)
    silero_path = ROOT / "tests" / "fixtures" / "for-tests-silero-v6.2.0-ggml.bin"
    with avf.VAD(model=silero_path, threshold=0.5) as vad:
        speech = [
            0.5 * math.sin(2.0 * math.pi * 200.0 * i / 16000.0)
            + 0.25 * math.sin(2.0 * math.pi * 450.0 * i / 16000.0)
            for i in range(1600)
        ]
        assert vad.detect(speech) is True

    # VoiceSession (headless capture injection + VAD events)
    events: list[bool] = []
    with avf.VoiceSession(
        stt_model=None,
        tts_model=None,
        vad_model=silero_path,
        audio_io=False,
        end_silence_ms=250,
    ) as session:
        session.on_speech_state(lambda speaking: events.append(speaking))
        for f in range(80):
            speech_chunk = [
                (0.4 + 0.4 * math.sin(2.0 * math.pi * 4.0 * ((f * 160 + i) / 16000.0)))
                * (
                    0.45 * math.sin(2.0 * math.pi * 150.0 * ((f * 160 + i) / 16000.0))
                    + 0.30 * math.sin(2.0 * math.pi * 300.0 * ((f * 160 + i) / 16000.0))
                    + 0.20 * math.sin(2.0 * math.pi * 600.0 * ((f * 160 + i) / 16000.0))
                    + 0.10 * math.sin(2.0 * math.pi * 1200.0 * ((f * 160 + i) / 16000.0))
                )
                for i in range(160)
            ]
            session.push_capture_pcm(speech_chunk)
        silence = [0.0] * 160
        for _ in range(50):
            session.push_capture_pcm(silence)

    assert True in events and False in events, f"Expected speech start/end events, got {events}"
    print(f"Python VoiceSession VAD events: {events}")

    # Hardware profile + unified STT error handling checks
    hw = avf.hardware_profile()
    assert hw.ram_mb > 0 and hw.cpu_cores >= 1
    assert avf.recommend_model("stt", "auto").filename
    try:
        avf.STT("/tmp/nonexistent_balbal_model.gguf")
        raise AssertionError("Expected error for missing Balbal model")
    except (avf.AssistVoxFlowError, ValueError, FileNotFoundError):
        pass

    balbal_model = ROOT / "data" / "models" / "balbal-v2-manas-q8_0.gguf"
    if balbal_model.is_file():
        with avf.STT(balbal_model, backend="cpu", language="tr") as stt:
            with stt.stream(mode="local_agreement", step_ms=100) as stream:
                assert stream.push_pcm([0.0] * 4800) == avf.PartialTranscript("", "", False)
                assert stream.flush().language == "tr"
                stream.reset()
                stt.close()
                try:
                    stream.flush()
                except RuntimeError as error:
                    assert "closed" in str(error)
                else:
                    raise AssertionError("A stream accepted a closed model")

    print("Python 3.10+ C99 bindings + ModelRegistry tests PASSED.")


if __name__ == "__main__":
    main()
