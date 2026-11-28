#!/usr/bin/env python3
"""AssistVoxFlow Engineering Workbench — FastAPI + WebSocket backend."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import io
import json
import os
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python" / "src"))

if "ASSISTVOXFLOW_LIB" not in os.environ:
    lib_candidate = ROOT / "build" / "libassistvoxflow.so"
    if lib_candidate.is_file():
        os.environ["ASSISTVOXFLOW_LIB"] = str(lib_candidate)

import assistvoxflow as avf  # noqa: E402
from assistvoxflow._compat import c_str  # noqa: E402

MODELS_DIR = ROOT / "data" / "models"
WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"

app = FastAPI(title="AssistVoxFlow Workbench API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _decode_wav_16k(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(frames, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        with avf.Resampler(in_sample_rate=sr, out_sample_rate=16000, in_channels=1, out_channels=1, quality="sinc") as r:
            pcm = np.asarray(r.process(pcm), dtype=np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32), sr


def _list_local_models() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"stt": [], "tts": [], "vad": [], "denoiser": []}
    if not MODELS_DIR.is_dir():
        return grouped
    for p in sorted(MODELS_DIR.iterdir()):
        if not p.is_file() or p.suffix not in (".bin", ".gguf", ".safetensors"):
            continue
        name = p.name.lower()
        size_mb = round(p.stat().st_size / (1024 * 1024), 2)
        item = {"filename": p.name, "path": str(p), "size_mb": size_mb}
        if "silero" in name or "vad" in name:
            grouped["vad"].append(item)
        elif "supertonic" in name or p.suffix == ".gguf":
            grouped["tts"].append(item)
        elif "gtcrn" in name or p.suffix == ".safetensors":
            grouped["denoiser"].append(item)
        else:
            grouped["stt"].append(item)
    return grouped


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    caps = avf.capabilities()
    devices = [
        {
            "index": d.index,
            "type": d.type,
            "name": d.name,
            "description": d.description,
            "vram_mb": round(d.total_memory_bytes / (1024 * 1024), 1),
        }
        for d in avf.list_devices()
    ]
    return {
        "capabilities": {
            "stt": caps.stt_enabled,
            "tts": caps.tts_enabled,
            "vad": caps.vad_enabled,
            "gtcrn": caps.gtcrn_enabled,
            "aec3": caps.aec3_enabled,
            "agc2": caps.agc2_enabled,
            "audio_io": caps.audio_io_enabled,
            "vulkan": caps.vulkan_enabled,
            "cuda": caps.cuda_enabled,
            "metal": caps.metal_enabled,
        },
        "compute_devices": devices,
        "audio_devices": {
            "capture": [{"index": a.index, "name": a.name, "is_default": a.is_default} for a in avf.list_audio_devices(True)],
            "playback": [{"index": a.index, "name": a.name, "is_default": a.is_default} for a in avf.list_audio_devices(False)],
        },
        "models": _list_local_models(),
        "options": {
            "backends": ["auto", "vulkan", "gpu", "cpu"],
            "stt_stream_modes": ["none", "auto", "local_agreement", "align_att"],
            "denoise_modes": ["off", "vad_only", "stt_only", "full"],
            "barge_in_strategies": ["immediate", "sustained", "high_threshold", "stt_confirmed"],
            "tts_voices": ["", "F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"],
            "languages": ["auto", "tr", "en", "de", "fr", "es", "ja", "ko"],
        },
    }


@app.post("/api/tts")
def api_tts(payload: dict[str, Any]) -> dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")
    model = str(payload.get("model") or "auto")
    if (MODELS_DIR / model).is_file():
        model = str(MODELS_DIR / model)
    language = str(payload.get("language") or "en")
    voice = str(payload.get("voice") or "").strip() or None
    steps = int(payload.get("steps") or 0)
    speed = float(payload.get("speed") or 0.0)
    seed = int(payload.get("seed") if payload.get("seed") is not None else 42)
    stream_chunk_tokens = int(payload.get("stream_chunk_tokens") if payload.get("stream_chunk_tokens") is not None else 300)
    prewarm = bool(payload.get("prewarm", True))
    backend = str(payload.get("backend") or "auto")
    device_index = int(payload.get("device_index") if payload.get("device_index") is not None else -1)
    threads = int(payload.get("threads") or 0)
    streaming_mode = bool(payload.get("streaming_mode", False))

    with avf.TTS(
        model=model,
        voice=voice,
        language=language,
        steps=steps,
        speed=speed,
        seed=seed,
        backend=backend,
        device_index=device_index,
        threads=threads,
        stream_chunk_tokens=stream_chunk_tokens,
        prewarm=prewarm,
    ) as tts:
        t0 = time.perf_counter()
        ttfa_ms = None
        chunks_count = 0
        if streaming_mode:
            parts: list[np.ndarray] = []
            sr = 44100
            for ch in tts.stream(text):
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                sr = ch.sample_rate
                parts.append(np.asarray(ch.samples, dtype=np.float32))
                chunks_count += 1
            samples = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        else:
            buf = tts.synthesize(text)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            samples = np.asarray(buf.samples, dtype=np.float32)
            sr = buf.sample_rate
            chunks_count = 1
            ttfa_ms = wall_ms

        audio_sec = len(samples) / float(max(1, sr))
        rtf = (wall_ms / 1000.0) / max(audio_sec, 1e-6)
        wav_b64 = base64.b64encode(_encode_wav_bytes(samples, sr)).decode("ascii")
        return {
            "active_backend": tts.active_backend,
            "sample_rate": sr,
            "audio_sec": round(audio_sec, 3),
            "wall_ms": round(wall_ms, 2),
            "ttfa_ms": round(ttfa_ms, 2) if ttfa_ms is not None else None,
            "rtf": round(rtf, 4),
            "chunks": chunks_count,
            "wav_base64": wav_b64,
        }


@app.post("/api/stt")
async def api_stt(
    file: UploadFile = File(...),
    model: str = Form("auto"),
    language: str = Form("auto"),
    backend: str = Form("auto"),
    device_index: int = Form(-1),
    threads: int = Form(0),
    beam_size: int = Form(0),
    temperature: float = Form(0.0),
    initial_prompt: str = Form(""),
    flash_attn: bool = Form(True),
    translate: bool = Form(False),
    no_timestamps: bool = Form(False),
    suppress_blank: bool = Form(True),
    use_vad: bool = Form(False),
    vad_threshold: float = Form(0.5),
    denoise: bool = Form(False),
) -> dict[str, Any]:
    raw = await file.read()
    pcm, orig_sr = _decode_wav_16k(raw)
    audio_sec = len(pcm) / 16000.0

    if (MODELS_DIR / model).is_file():
        model = str(MODELS_DIR / model)

    den_obj = None
    vad_obj = None
    try:
        if denoise:
            den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
            if den_path.is_file():
                den_obj = avf.Denoiser(den_path)
                pcm = np.asarray(den_obj.denoise_offline(pcm).samples, dtype=np.float32)

        if use_vad:
            vad_path = MODELS_DIR / "ggml-silero-v6.2.0.bin"
            if vad_path.is_file():
                vad_obj = avf.VAD(vad_path, threshold=vad_threshold)

        with avf.STT(
            model=model,
            language=language,
            backend=backend,
            device_index=device_index,
            threads=threads,
            beam_size=beam_size,
            temperature=temperature,
            initial_prompt=initial_prompt or None,
            flash_attn=flash_attn,
            translate=translate,
            no_timestamps=no_timestamps,
            suppress_blank=suppress_blank,
        ) as stt:
            t0 = time.perf_counter()
            res = stt.transcribe(pcm)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            vad_speech = vad_obj.detect(pcm) if vad_obj is not None else None
            return {
                "active_backend": stt.active_backend,
                "orig_sample_rate": orig_sr,
                "audio_sec": round(audio_sec, 3),
                "wall_ms": round(wall_ms, 2),
                "rtf": round((wall_ms / 1000.0) / max(audio_sec, 1e-6), 4),
                "detected_language": res.language,
                "text": res.text.strip(),
                "vad_speech": vad_speech,
                "segments": [{"t0_ms": s.t0_ms, "t1_ms": s.t1_ms, "text": s.text} for s in res.segments],
            }
    finally:
        if den_obj is not None:
            den_obj.close()
        if vad_obj is not None:
            vad_obj.close()


@app.post("/api/denoise")
async def api_denoise(
    file: UploadFile = File(...),
    add_noise_level: float = Form(0.0),
) -> dict[str, Any]:
    raw = await file.read()
    pcm, _ = _decode_wav_16k(raw)
    if add_noise_level > 0.0:
        rng = np.random.default_rng(7)
        rms = float(np.sqrt(np.mean(pcm ** 2))) + 1e-6
        pcm = np.clip(pcm + rng.normal(0.0, rms * add_noise_level, size=pcm.shape).astype(np.float32), -1.0, 1.0)

    den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
    if not den_path.is_file():
        raise HTTPException(status_code=404, detail="gtcrn_streaming.safetensors not found in data/models/")

    with avf.Denoiser(den_path) as den:
        t0 = time.perf_counter()
        out = np.asarray(den.denoise_offline(pcm).samples, dtype=np.float32)
        wall_ms = (time.perf_counter() - t0) * 1000.0
    audio_sec = len(pcm) / 16000.0
    return {
        "audio_sec": round(audio_sec, 3),
        "wall_ms": round(wall_ms, 2),
        "rtf": round((wall_ms / 1000.0) / max(audio_sec, 1e-6), 4),
        "input_wav_base64": base64.b64encode(_encode_wav_bytes(pcm, 16000)).decode("ascii"),
        "denoised_wav_base64": base64.b64encode(_encode_wav_bytes(out, 16000)).decode("ascii"),
    }


@app.post("/api/barge-in-benchmark")
def api_barge_in_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic A/B comparison across all 4 barge-in strategies."""
    strategies = payload.get("strategies") or ["immediate", "sustained", "high_threshold", "stt_confirmed"]
    min_speech_ms = int(payload.get("barge_in_min_speech_ms") or 180)
    hi_thr = float(payload.get("barge_in_vad_threshold") or 0.75)
    vad_thr = float(payload.get("vad_threshold") or 0.5)

    tts_path = MODELS_DIR / "supertonic-3-q8_0.gguf"
    vad_path = MODELS_DIR / "ggml-silero-v6.2.0.bin"
    stt_path = MODELS_DIR / "ggml-large-v3-turbo-q5_0.bin"
    if not (tts_path.is_file() and vad_path.is_file() and stt_path.is_file()):
        raise HTTPException(status_code=400, detail="Required models not found in data/models/")

    # Synthesize a real spoken interruption clip ("Stop talking now please.")
    with avf.TTS(tts_path, language="en", backend="auto") as tts:
        inter_buf = tts.synthesize("Stop talking now please.")
        inter_pcm = np.asarray(inter_buf.samples, dtype=np.float32)
        if inter_buf.sample_rate != 16000:
            with avf.Resampler(inter_buf.sample_rate, 16000, 1, 1, "sinc") as r:
                inter_pcm = np.asarray(r.process(inter_pcm), dtype=np.float32)

    # Short 64 ms synthetic cough/click blip (should NOT trigger sustained/stt_confirmed)
    t_blip = np.arange(1024, dtype=np.float32) / 16000.0
    blip_pcm = (0.35 * np.sin(2 * np.pi * 180 * t_blip) * np.exp(-t_blip * 25.0)).astype(np.float32)
    silence = np.zeros(160 * 50, dtype=np.float32)

    rows = []
    for strat in strategies:
        events: list[bool] = []
        utts: list[str] = []
        with avf.VoiceSession(
            stt_model=stt_path,
            tts_model=tts_path,
            vad_model=vad_path,
            language="en",
            backend="auto",
            stt_stream_mode="auto",
            aec3=True,
            agc2=True,
            audio_io=False,
            barge_in=True,
            barge_in_strategy=strat,
            barge_in_min_speech_ms=min_speech_ms,
            barge_in_vad_threshold=hi_thr,
            end_silence_ms=300,
            configure=lambda c: setattr(c.vad, "threshold", vad_thr),
        ) as sess:
            sess.on_speech_state(lambda s: events.append(s))
            sess.on_utterance(lambda u: utts.append(u.text.strip()))
            sess.start()

            speak_ms = [0.0]
            done = threading.Event()

            def _spk() -> None:
                t0 = time.perf_counter()
                try:
                    sess.speak("Hello, this is a long continuous AssistVoxFlow speech stream used to measure interruption latency across strategies.")
                finally:
                    speak_ms[0] = (time.perf_counter() - t0) * 1000.0
                    done.set()

            th = threading.Thread(target=_spk, daemon=True)
            th.start()
            time.sleep(0.12)

            # 1) Feed brief 64 ms blip
            for off in range(0, len(blip_pcm) - 159, 160):
                sess.push_capture_pcm(blip_pcm[off : off + 160])
            blip_interrupted = done.is_set()

            # 2) Feed real speech interruption
            t_inter = time.perf_counter()
            pcm_full = np.concatenate([inter_pcm, silence])
            for off in range(0, len(pcm_full) - 159, 160):
                sess.push_capture_pcm(pcm_full[off : off + 160])
                if not done.is_set():
                    time.sleep(0.002)
            th.join(timeout=8.0)
            interrupt_ms = round((time.perf_counter() - t_inter) * 1000.0, 2) if done.is_set() else None

        rows.append({
            "strategy": strat,
            "blip_triggered_interrupt": blip_interrupted,
            "tts_return_ms": round(speak_ms[0], 2),
            "total_eval_ms": interrupt_ms,
            "speech_events": events,
            "captured_utterance": utts[0] if utts else "",
        })
    return {"strategies": rows}


def _call_optional_llm(url: str, user_text: str) -> str:
    body = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are a concise voice assistant. Reply in 1-2 short sentences."},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": 120,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _resolve_model(kind: str, val: str | None) -> Path | None:
    if not val or val == "none":
        return None
    if val == "auto":
        return avf.ModelRegistry(MODELS_DIR).resolve(kind, "auto", download=False)
    p = MODELS_DIR / val
    return p if p.is_file() else Path(val)


@app.websocket("/ws/duplex")
async def ws_duplex(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    session: avf.VoiceSession | None = None
    speaking_lock = threading.Lock()
    tts_active = False

    def send_evt(payload: dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(ws.send_text(json.dumps(payload)), loop)

    def _speak_async(text: str) -> None:
        nonlocal tts_active
        if session is None or not text.strip():
            return
        with speaking_lock:
            tts_active = True
            t0 = time.perf_counter()
            send_evt({"type": "tts_start", "text": text})
            try:
                session.speak(text)
            except Exception as exc:
                send_evt({"type": "error", "message": f"TTS error: {exc}"})
            finally:
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                tts_active = False
                send_evt({"type": "tts_end", "wall_ms": dur})

    try:
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                if session is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.float32)
                    session.push_capture_pcm(pcm)
                continue

            if "text" not in msg or msg["text"] is None:
                continue
            data = json.loads(msg["text"])
            cmd = data.get("cmd")

            if cmd == "start":
                if session is not None:
                    session.close()
                    session = None

                cfg_d = data.get("config") or {}
                duplex_mode = str(cfg_d.get("duplex_mode") or "echo")  # echo | simultaneous | stt_only | llm
                llm_url = str(cfg_d.get("llm_url") or "").strip()
                audio_io = bool(cfg_d.get("audio_io", True))

                stt_path = _resolve_model("stt", cfg_d.get("stt_model", "auto"))
                tts_path = _resolve_model("tts", cfg_d.get("tts_model", "auto")) if duplex_mode != "stt_only" else None
                vad_path = _resolve_model("vad", cfg_d.get("vad_model", "auto"))
                den_mode = str(cfg_d.get("denoise_mode") or "off")
                den_path = _resolve_model("denoiser", cfg_d.get("denoiser_model", "auto")) if den_mode != "off" else None

                def _apply_expert(c: Any) -> None:
                    c.stt.beam_size = int(cfg_d.get("beam_size") or 0)
                    c.stt.temperature = float(cfg_d.get("temperature") or 0.0)
                    c.stt.flash_attn = bool(cfg_d.get("flash_attn", True))
                    c.stt.no_timestamps = bool(cfg_d.get("no_timestamps", False))
                    c.stt.suppress_blank = bool(cfg_d.get("suppress_blank", True))
                    c.stt.translate = bool(cfg_d.get("translate", False))
                    prompt = str(cfg_d.get("initial_prompt") or "").strip()
                    if prompt:
                        c.stt.initial_prompt = c_str(prompt)

                    c.stt_stream.step_ms = int(cfg_d.get("step_ms") or 0)
                    c.stt_stream.align_att_tail_frames = int(cfg_d.get("align_att_tail_frames") or 0)

                    c.tts.steps = int(cfg_d.get("tts_steps") or 0)
                    c.tts.speed = float(cfg_d.get("tts_speed") or 0.0)
                    c.tts.seed = int(cfg_d.get("tts_seed") if cfg_d.get("tts_seed") is not None else 42)
                    c.tts.stream_chunk_tokens = int(cfg_d.get("stream_chunk_tokens") if cfg_d.get("stream_chunk_tokens") is not None else 300)
                    c.tts.prewarm = bool(cfg_d.get("prewarm", True))
                    c.tts.language = c_str(str(cfg_d.get("tts_language") or cfg_d.get("language") or "en"))
                    voice = str(cfg_d.get("tts_voice") or "").strip()
                    if voice:
                        c.tts.voice = c_str(voice)

                    c.vad.threshold = float(cfg_d.get("vad_threshold") or 0.5)
                    c.vad.min_speech_ms = int(cfg_d.get("min_speech_ms") or 250)
                    c.vad.min_silence_ms = int(cfg_d.get("min_silence_ms") or 100)
                    c.vad.speech_pad_ms = int(cfg_d.get("speech_pad_ms") or 30)

                    c.audio_proc.enable_high_pass_filter = bool(cfg_d.get("high_pass_filter", True))
                    c.audio_proc.stream_delay_ms = int(cfg_d.get("stream_delay_ms") or 0)
                    c.audio_proc.agc2_fixed_gain_db = float(cfg_d.get("agc2_fixed_gain_db") or 0.0)
                    c.audio_proc.agc2_headroom_db = float(cfg_d.get("agc2_headroom_db") or 6.0)
                    c.audio_proc.agc2_max_gain_db = float(cfg_d.get("agc2_max_gain_db") or 30.0)
                    c.pre_roll_ms = int(cfg_d.get("pre_roll_ms") or 200)

                session = avf.VoiceSession(
                    stt_model=stt_path,
                    tts_model=tts_path,
                    vad_model=vad_path,
                    denoiser_model=den_path,
                    language=str(cfg_d.get("language") or "auto"),
                    backend=str(cfg_d.get("backend") or "auto"),
                    stt_stream_mode=str(cfg_d.get("stt_stream_mode") or "auto"),
                    denoise_mode=den_mode,
                    aec3=bool(cfg_d.get("aec3", True)),
                    agc2=bool(cfg_d.get("agc2", True)),
                    audio_io=audio_io,
                    barge_in=bool(cfg_d.get("barge_in", True)),
                    barge_in_strategy=str(cfg_d.get("barge_in_strategy") or "immediate"),
                    barge_in_min_speech_ms=int(cfg_d.get("barge_in_min_speech_ms") or 180),
                    barge_in_vad_threshold=float(cfg_d.get("barge_in_vad_threshold") or 0.75),
                    end_silence_ms=int(cfg_d.get("end_silence_ms") or 450),
                    configure=_apply_expert,
                )

                def _on_speech(spk: bool) -> None:
                    send_evt({"type": "speech_state", "speaking": spk, "tts_active": tts_active})

                def _on_partial(txt: str, is_fin: bool) -> None:
                    send_evt({"type": "partial", "text": txt, "is_final": is_fin})

                def _on_utt(res: avf.SttResult) -> None:
                    text = res.text.strip()
                    send_evt({"type": "utterance", "text": text, "language": res.language})
                    if not text:
                        return
                    if duplex_mode == "echo":
                        threading.Thread(target=_speak_async, args=(text,), daemon=True).start()
                    elif duplex_mode == "llm" and llm_url:
                        def _llm_and_speak() -> None:
                            try:
                                reply = _call_optional_llm(llm_url, text)
                                send_evt({"type": "llm_reply", "text": reply})
                                _speak_async(reply)
                            except Exception as exc:
                                send_evt({"type": "error", "message": f"LLM error: {exc}"})
                        threading.Thread(target=_llm_and_speak, daemon=True).start()

                session.on_speech_state(_on_speech)
                session.on_partial_transcript(_on_partial)
                session.on_utterance(_on_utt)
                session.start()
                send_evt({"type": "status", "state": "running", "duplex_mode": duplex_mode, "audio_io": audio_io})

            elif cmd == "speak" and session is not None:
                threading.Thread(target=_speak_async, args=(str(data.get("text") or ""),), daemon=True).start()

            elif cmd == "interrupt" and session is not None:
                session.interrupt()
                send_evt({"type": "barge_in", "source": "manual"})

            elif cmd == "stop":
                if session is not None:
                    session.close()
                    session = None
                send_evt({"type": "status", "state": "stopped"})

    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            session.close()


if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = WEB_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
