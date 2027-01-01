#!/usr/bin/env python3
"""AssistVoxFlow pure End-to-End functional verification suite (Python + Node.js + CLI)."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_PKG_SRC = ROOT / "bindings" / "python" / "src"
_SPEC = importlib.util.spec_from_file_location(
    "assistvoxflow", _PKG_SRC / "__init__.py", submodule_search_locations=[str(_PKG_SRC)]
)
assert _SPEC and _SPEC.loader
avf = importlib.util.module_from_spec(_SPEC)
sys.modules["assistvoxflow"] = avf
_SPEC.loader.exec_module(avf)

MODELS_DIR = ROOT / "data" / "models"
AUDIO_DIR = ROOT / "data" / "audio"

EN_TEXT = "AssistVoxFlow is an offline real time voice runtime with hardware acceleration."


def test_python_pipeline() -> None:
    reg = avf.ModelRegistry()
    resolved_stt = reg.resolve("stt", "auto")
    print(f"[E2E] ModelRegistry auto_stt={resolved_stt.name}", flush=True)

    # 1. TTS (batch + streaming) -> resample 44.1 kHz -> 16 kHz
    with avf.TTS(model="auto", language="en", voice="F1", steps=5, prewarm=False) as tts:
        res_batch = tts.synthesize(EN_TEXT)
        assert res_batch.samples.size > 0 and res_batch.sample_rate > 0
        chunks = list(tts.stream(EN_TEXT))
        assert len(chunks) >= 1 and sum(c.samples.size for c in chunks) > 0
        with avf.Resampler(res_batch.sample_rate, 16000, 1, 1, quality="sinc") as rs:
            pcm_16k = np.concatenate((rs.process(res_batch.samples), rs.flush()))
    print(f"[PASS] TTS batch+stream ({len(chunks)} chunks)", flush=True)

    # 2. STT round-trip
    with avf.STT(model="auto", language="en") as stt:
        stt_res = stt.transcribe(pcm_16k)
        assert "assist" in stt_res.text.lower() or len(stt_res.text.strip()) > 10, f"Unexpected STT: {stt_res.text!r}"
    print(f"[PASS] STT ({stt.engine_name if not stt.closed else 'ok'}): {stt_res.text!r}", flush=True)

    # 3. VAD
    with avf.VAD() as vad:
        n_frames = pcm_16k.size // 512
        speech = sum(1 for i in range(n_frames) if vad.detect(pcm_16k[i * 512 : (i + 1) * 512]))
        assert speech > 0, "Expected speech frames in TTS audio"
    print(f"[PASS] VAD ({speech}/{n_frames} speech frames)", flush=True)

    # 4. AudioProcessor (AEC3 + AGC2) & Denoiser
    with avf.AudioProcessor(16000, 1, aec3=True, agc2=True) as ap:
        out = ap.process_capture(pcm_16k[:160])
        assert out.size == 160
    print("[PASS] AudioProcessor (AEC3+AGC2)", flush=True)

    with avf.Denoiser() as den:
        d_out = den.denoise_offline(pcm_16k)
        assert d_out.samples.size > 0
    print("[PASS] Denoiser (GTCRN)", flush=True)

    # 5. VoiceSession (headless VAD + STT utterance)
    utts: list[str] = []
    errors: list[tuple[int, str]] = []
    with avf.VoiceSession(
        stt_model="auto",
        tts_model=None,
        vad_model="auto",
        audio_io=False,
        aec3=False,
        agc2=False,
        end_silence_ms=250,
    ) as sess:
        sess.on_utterance(lambda r: utts.append(r.text))
        sess.on_error(lambda status, message: errors.append((status, message)))
        for off in range(0, pcm_16k.size, 160):
            chunk = pcm_16k[off : off + 160]
            if chunk.size == 160:
                sess.push_capture_pcm(chunk)
            time.sleep(0.002)
        sess.push_capture_pcm(np.zeros(9600, dtype=np.float32))
    # Closing drains the native STT queue before checking its results.
    assert not errors, f"VoiceSession errors: {errors}"
    assert utts, "VoiceSession did not emit utterance"
    print(f"[PASS] VoiceSession: {utts[0]!r}", flush=True)


def run_subproc(cmd: list[str], label: str) -> None:
    env = os.environ.copy()
    env.pop("VK_LOADER_DRIVERS_DISABLE", None)
    env["ASSISTVOXFLOW_LIB"] = str(ROOT / "build" / "libassistvoxflow.so")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    print(f"[PASS] {label}", flush=True)


def main() -> int:
    os.environ.setdefault("ASSISTVOXFLOW_CACHE_DIR", str(MODELS_DIR.parent))
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    test_python_pipeline()
    run_subproc(["node", str(ROOT / "tools" / "e2e" / "run_e2e.mjs")], "Node.js E2E")
    run_subproc(["bash", str(ROOT / "tools" / "e2e" / "run_cli_e2e.sh")], "Native CLI E2E")
    print("[E2E] ALL PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
