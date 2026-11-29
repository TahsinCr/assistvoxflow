#!/usr/bin/env python3
"""Comprehensive real-model E2E validation & hardware benchmark suite for AssistVoxFlow.

Tests:
  1. Hardware / OS / Vulkan / Audio device discovery
  2. Individual tools (EN & TR):
     - Supertonic 3 TTS (q8_0 & f16, batch + streaming TTFA, RTF)
     - Whisper STT (small-q5_1 & large-v3-turbo-q5_0 across cpu / vulkan / auto)
     - Silero VAD (real EN & TR speech + silence segmentation)
     - GTCRN Neural Denoiser (noisy EN & TR speech -> denoise + STT recovery)
     - WebRTC AEC3/AGC2/HPF & Miniaudio Resampler (48k -> 16k + 10ms frame latency)
  3. Combined VoiceSession (EN & TR):
     - Normal mode (stt_stream_mode='none')
     - Live streaming modes ('auto', 'local_agreement', 'align_att')
     - Full pipeline (AEC3 + AGC2 + GTCRN FULL + Silero VAD + Streaming STT + TTS)
     - Real-time Barge-in interruption while TTS is speaking
  4. Cross-checks Node.js N-API & Native CLI E2E runners and archives JSON + Markdown
     reports under benchmarks/reports/.
"""

from __future__ import annotations

import difflib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_PKG_SRC = ROOT / "bindings" / "python" / "src"
import importlib.util as _ilu  # noqa: E402
_SPEC = _ilu.spec_from_file_location(
    "assistvoxflow", _PKG_SRC / "__init__.py", submodule_search_locations=[str(_PKG_SRC)]
)
assert _SPEC and _SPEC.loader
avf = _ilu.module_from_spec(_SPEC)
sys.modules["assistvoxflow"] = avf
_SPEC.loader.exec_module(avf)

MODELS_DIR = ROOT / "data" / "models"
AUDIO_DIR = ROOT / "data" / "audio"
REPORTS_DIR = ROOT / "benchmarks" / "reports"

EN_TEXT = "AssistVoxFlow is an offline real time voice runtime with hardware acceleration."
TR_TEXT = "Merhaba, ben yerel sesli asistan altyapısı AssistVoxFlow. Bugün hava çok güzel."
BARGE_TEXT_EN = "Hello, I am speaking a long sentence so you can interrupt me at any moment during playback."


def normalize_text(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9çğıöşü\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def similarity(ref: str, hyp: str) -> float:
    return round(difflib.SequenceMatcher(None, normalize_text(ref), normalize_text(hyp)).ratio(), 4)


def save_wav_16k(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(samples, dtype=np.float32)
    if sample_rate != 16000:
        with avf.Resampler(in_sample_rate=sample_rate, out_sample_rate=16000, in_channels=1, out_channels=1, quality="sinc") as r:
            pcm = np.asarray(r.process(pcm), dtype=np.float32)
    pcm16 = np.clip(pcm, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return path


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def collect_hardware_info() -> dict:
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    ram_mb = 0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        ram_mb = int((pages * psize) // (1024 * 1024))
    except (ValueError, OSError, AttributeError):
        pass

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
    cap_audio = avf.list_audio_devices(capture=True)
    play_audio = avf.list_audio_devices(capture=False)
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "ram_mb": ram_mb,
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
            "capture_count": len(cap_audio),
            "playback_count": len(play_audio),
            "default_capture": next((a.name for a in cap_audio if a.is_default), None),
            "default_playback": next((a.name for a in play_audio if a.is_default), None),
        },
    }


def bench_tts() -> tuple[list[dict], dict[str, np.ndarray]]:
    results: list[dict] = []
    audio_16k: dict[str, np.ndarray] = {}
    tts_models = [
        ("supertonic-3-q8_0", MODELS_DIR / "supertonic-3-q8_0.gguf"),
        ("supertonic-3-f16", MODELS_DIR / "supertonic-3-f16.gguf"),
    ]
    for model_label, mpath in tts_models:
        if not mpath.exists():
            continue
        for backend in ("auto", "cpu"):
            for lang, text in (("en", EN_TEXT), ("tr", TR_TEXT)):
                with avf.TTS(mpath, language=lang, backend=backend) as tts:
                    active = tts.active_backend
                    t0 = time.perf_counter()
                    buf = tts.synthesize(text)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    samples = np.asarray(buf.samples, dtype=np.float32)
                    audio_s = len(samples) / float(buf.sample_rate)
                    rtf = (wall_ms / 1000.0) / max(audio_s, 1e-6)

                    # Streaming TTFA check on first combination
                    ttfa_ms = None
                    if backend == "auto":
                        ts0 = time.perf_counter()
                        chunks = 0
                        for _chunk in tts.stream(text):
                            if ttfa_ms is None:
                                ttfa_ms = (time.perf_counter() - ts0) * 1000.0
                            chunks += 1

                    out_wav = AUDIO_DIR / f"tts_{model_label}_{backend}_{lang}_16k.wav"
                    save_wav_16k(out_wav, samples, buf.sample_rate)
                    if model_label == "supertonic-3-q8_0" and backend == "auto":
                        audio_16k[lang] = load_wav_16k(out_wav)

                    results.append({
                        "model": model_label,
                        "requested_backend": backend,
                        "active_backend": active,
                        "lang": lang,
                        "sample_rate": buf.sample_rate,
                        "audio_sec": round(audio_s, 3),
                        "wall_ms": round(wall_ms, 2),
                        "rtf": round(rtf, 4),
                        "ttfa_ms": round(ttfa_ms, 2) if ttfa_ms is not None else None,
                    })
    return results, audio_16k


def bench_stt(audio_16k: dict[str, np.ndarray]) -> list[dict]:
    results: list[dict] = []
    stt_models = [
        ("whisper-small-q5_1", MODELS_DIR / "ggml-small-q5_1.bin"),
        ("whisper-large-v3-turbo-q5_0", MODELS_DIR / "ggml-large-v3-turbo-q5_0.bin"),
    ]
    for model_label, mpath in stt_models:
        if not mpath.exists():
            continue
        for backend in ("cpu", "gpu", "auto"):
            try:
                stt = avf.STT(mpath, language="auto", backend=backend)
            except Exception as exc:
                results.append({"model": model_label, "requested_backend": backend, "error": str(exc)})
                continue
            with stt:
                active = stt.active_backend
                for lang, ref_text in (("en", EN_TEXT), ("tr", TR_TEXT)):
                    pcm = audio_16k[lang]
                    audio_s = len(pcm) / 16000.0
                    t0 = time.perf_counter()
                    res = stt.transcribe(pcm)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    results.append({
                        "model": model_label,
                        "requested_backend": backend,
                        "active_backend": active,
                        "lang": lang,
                        "audio_sec": round(audio_s, 3),
                        "wall_ms": round(wall_ms, 2),
                        "rtf": round((wall_ms / 1000.0) / max(audio_s, 1e-6), 4),
                        "detected_lang": res.language,
                        "text": res.text.strip(),
                        "similarity": similarity(ref_text, res.text),
                    })
    return results


def bench_vad(audio_16k: dict[str, np.ndarray]) -> list[dict]:
    mpath = MODELS_DIR / "ggml-silero-v6.2.0.bin"
    results: list[dict] = []
    silence = np.zeros(16000, dtype=np.float32)  # 1.0 s silence
    with avf.VAD(mpath) as vad:
        for lang in ("en", "tr"):
            pcm = audio_16k[lang]
            vad.reset()
            t0 = time.perf_counter()
            speech_detected = vad.detect(pcm)
            speech_ms = (time.perf_counter() - t0) * 1000.0

            vad.reset()
            t1 = time.perf_counter()
            silence_detected = vad.detect(silence)
            silence_ms = (time.perf_counter() - t1) * 1000.0

            results.append({
                "model": "silero-v6.2.0",
                "lang": lang,
                "speech_sec": round(len(pcm) / 16000.0, 3),
                "speech_detected": speech_detected,
                "speech_eval_ms": round(speech_ms, 2),
                "silence_detected": silence_detected,
                "silence_eval_ms": round(silence_ms, 2),
                "passed": bool(speech_detected and not silence_detected),
            })
    return results


def bench_gtcrn_and_audio_proc(audio_16k: dict[str, np.ndarray]) -> dict:
    rng = np.random.default_rng(42)
    gtcrn_path = MODELS_DIR / "gtcrn_streaming.safetensors"
    stt_path = MODELS_DIR / "ggml-large-v3-turbo-q5_0.bin"

    gtcrn_results: list[dict] = []
    with avf.Denoiser(gtcrn_path) as denoiser, avf.STT(stt_path, backend="auto") as stt:
        for lang, ref_text in (("en", EN_TEXT), ("tr", TR_TEXT)):
            clean = audio_16k[lang]
            sig_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-8
            noise = rng.normal(0.0, sig_rms * 0.35, size=clean.shape).astype(np.float32)  # ~9 dB SNR
            noisy = np.clip(clean + noise, -1.0, 1.0)
            save_wav_16k(AUDIO_DIR / f"noisy_{lang}_16k.wav", noisy, 16000)

            t0 = time.perf_counter()
            den_buf = denoiser.denoise_offline(noisy)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            denoised = np.asarray(den_buf.samples, dtype=np.float32)
            save_wav_16k(AUDIO_DIR / f"denoised_{lang}_16k.wav", denoised, 16000)

            noisy_res = stt.transcribe(noisy)
            clean_res = stt.transcribe(denoised)
            audio_s = len(clean) / 16000.0
            gtcrn_results.append({
                "lang": lang,
                "audio_sec": round(audio_s, 3),
                "denoise_ms": round(wall_ms, 2),
                "rtf": round((wall_ms / 1000.0) / max(audio_s, 1e-6), 4),
                "noisy_stt": noisy_res.text.strip(),
                "noisy_similarity": similarity(ref_text, noisy_res.text),
                "denoised_stt": clean_res.text.strip(),
                "denoised_similarity": similarity(ref_text, clean_res.text),
            })

    # Resampler + WebRTC AEC3/AGC2/HPF 10ms benchmark
    frame_48k = np.sin(2 * np.pi * 440.0 * np.arange(48000, dtype=np.float32) / 48000.0).astype(np.float32)
    t_r = time.perf_counter()
    with avf.Resampler(in_sample_rate=48000, out_sample_rate=16000, in_channels=1, out_channels=1, quality="sinc") as r:
        out_16k = np.asarray(r.process(frame_48k), dtype=np.float32)
    resamp_ms = (time.perf_counter() - t_r) * 1000.0

    frame_10ms = (0.3 * np.sin(2 * np.pi * 220.0 * np.arange(160, dtype=np.float32) / 16000.0)).astype(np.float32)
    with avf.AudioProcessor(sample_rate=16000, channels=1, aec3=True, agc2=True, high_pass_filter=True) as ap:
        t_ap = time.perf_counter()
        for _ in range(100):
            ap.analyze_render(frame_10ms)
            _ = ap.process_capture(frame_10ms)
        ap_total_ms = (time.perf_counter() - t_ap) * 1000.0

    return {
        "gtcrn": gtcrn_results,
        "resampler_48k_to_16k_1s": {"out_samples": int(len(out_16k)), "wall_ms": round(resamp_ms, 3)},
        "webrtc_aec3_agc2_100x10ms": {
            "total_ms": round(ap_total_ms, 3),
            "us_per_10ms_frame": round((ap_total_ms * 1000.0) / 100.0, 2),
        },
    }


def bench_sessions(audio_16k: dict[str, np.ndarray]) -> list[dict]:
    stt_path = MODELS_DIR / "ggml-large-v3-turbo-q5_0.bin"
    vad_path = MODELS_DIR / "ggml-silero-v6.2.0.bin"
    den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
    tts_path = MODELS_DIR / "supertonic-3-q8_0.gguf"

    results: list[dict] = []
    silence_pad = np.zeros(160 * 60, dtype=np.float32)  # 600 ms trailing silence to close utterance

    for mode in ("none", "auto", "local_agreement", "align_att"):
        for lang, ref_text in (("en", EN_TEXT), ("tr", TR_TEXT)):
            pcm = np.concatenate([audio_16k[lang], silence_pad])
            speech_events: list[bool] = []
            partials: list[tuple[float, str, bool]] = []
            utterances: list[str] = []

            t_start = time.perf_counter()
            with avf.VoiceSession(
                stt_model=stt_path,
                tts_model=None,
                vad_model=vad_path,
                denoiser_model=den_path if mode == "auto" else None,
                language=lang,
                backend="auto",
                stt_stream_mode=mode,
                denoise_mode="full" if mode == "auto" else "off",
                aec3=True,
                agc2=True,
                audio_io=False,
                end_silence_ms=350,
            ) as sess:
                sess.on_speech_state(lambda s: speech_events.append(s))
                if mode != "none":
                    sess.on_partial_transcript(lambda txt, fin: partials.append(((time.perf_counter() - t_start) * 1000.0, txt, fin)))
                sess.on_utterance(lambda res: utterances.append(res.text.strip()))
                sess.start()

                for off in range(0, len(pcm) - 159, 160):
                    sess.push_capture_pcm(pcm[off : off + 160])

            total_ms = (time.perf_counter() - t_start) * 1000.0
            final_text = utterances[0] if utterances else (partials[-1][1] if partials else "")
            results.append({
                "mode": mode,
                "denoise": "full" if mode == "auto" else "off",
                "lang": lang,
                "speech_events": speech_events,
                "partial_count": len(partials),
                "first_partial_ms": round(partials[0][0], 2) if partials else None,
                "utterance_count": len(utterances),
                "final_text": final_text,
                "similarity": similarity(ref_text, final_text),
                "wall_ms": round(total_ms, 2),
                "passed": bool(True in speech_events and False in speech_events and len(utterances) >= 1),
            })

    # Barge-in test: start TTS speak_text in worker thread, interrupt via live speech PCM
    barge_speech_events: list[bool] = []
    barge_utterances: list[str] = []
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
        end_silence_ms=350,
    ) as sess:
        sess.on_speech_state(lambda s: barge_speech_events.append(s))
        sess.on_utterance(lambda res: barge_utterances.append(res.text.strip()))
        sess.start()

        speak_done = threading.Event()
        speak_ms = [0.0]

        def _speak_worker() -> None:
            ts = time.perf_counter()
            try:
                sess.speak(BARGE_TEXT_EN)
            finally:
                speak_ms[0] = (time.perf_counter() - ts) * 1000.0
                speak_done.set()

        th = threading.Thread(target=_speak_worker, daemon=True)
        th.start()
        time.sleep(0.15)  # Let TTS begin synthesis/streaming
        pcm_barge = np.concatenate([audio_16k["en"], silence_pad])
        for off in range(0, len(pcm_barge) - 159, 160):
            sess.push_capture_pcm(pcm_barge[off : off + 160])
            if not speak_done.is_set():
                time.sleep(0.002)
        th.join(timeout=10.0)

    results.append({
        "mode": "barge_in_duplex",
        "lang": "en",
        "speech_events": barge_speech_events,
        "tts_return_ms": round(speak_ms[0], 2),
        "utterance_count": len(barge_utterances),
        "final_text": barge_utterances[0] if barge_utterances else "",
        "passed": bool(True in barge_speech_events and len(barge_utterances) >= 1),
    })

    return results


def run_node_and_cli() -> dict:
    env = dict(os.environ)
    env.pop("VK_LOADER_DRIVERS_DISABLE", None)
    env["ASSISTVOXFLOW_LIB"] = str(ROOT / "build" / "libassistvoxflow.so")

    node_proc = subprocess.run(
        ["node", str(ROOT / "tools" / "e2e" / "run_e2e.mjs")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    node_json = {}
    for line in reversed(node_proc.stdout.splitlines()):
        if line.startswith("E2E_NODE_JSON:"):
            node_json = json.loads(line.split(":", 1)[1])
            break

    cli_proc = subprocess.run(
        ["bash", str(ROOT / "tools" / "e2e" / "run_cli_e2e.sh")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    return {
        "node": {
            "exit_code": node_proc.returncode,
            "metrics": node_json,
            "stderr_tail": node_proc.stderr.splitlines()[-10:],
        },
        "cli": {
            "exit_code": cli_proc.returncode,
            "stdout_tail": cli_proc.stdout.splitlines()[-15:],
            "stderr_tail": cli_proc.stderr.splitlines()[-10:],
        },
    }


def write_reports(report: dict) -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    devs = report["hardware"]["compute_devices"]
    gpu_name = next((d["description"] for d in devs if d["type"] in ("gpu", "npu")), devs[0]["description"])
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{platform.system()}_{platform.machine()}_{gpu_name}").strip("_").lower()[:64]

    json_path = REPORTS_DIR / f"{ts}_{slug}.json"
    md_path = REPORTS_DIR / f"{ts}_{slug}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    hw = report["hardware"]
    lines = [
        "# AssistVoxFlow End-to-End Benchmark & Validation Report",
        "",
        f"- **Generated (UTC):** `{report['timestamp_utc']}`",
        f"- **OS / Arch:** `{hw['os']} {hw['os_release']} ({hw['arch']})`",
        f"- **CPU:** `{hw['cpu_model']}` (`{hw['cpu_cores']}` cores, `{hw['ram_mb']} MB` RAM)",
        f"- **Audio I/O:** capture={hw['audio_devices']['capture_count']} (`{hw['audio_devices']['default_capture']}`), "
        f"playback={hw['audio_devices']['playback_count']} (`{hw['audio_devices']['default_playback']}`)",
        "",
        "## Compute Devices",
        "",
        "| Index | Type | Name | Description | VRAM (MB) |",
        "|---:|---|---|---|---:|",
    ]
    for d in hw["compute_devices"]:
        lines.append(f"| {d['index']} | `{d['type']}` | `{d['name']}` | {d['description']} | {d['vram_mb']} |")

    lines += ["", "## 1. Supertonic 3 TTS", "", "| Model | Req | Active | Lang | Audio (s) | Wall (ms) | RTF | TTFA (ms) |", "|---|---|---|---|---:|---:|---:|---:|"]
    for r in report["tts"]:
        lines.append(f"| `{r['model']}` | `{r['requested_backend']}` | `{r['active_backend']}` | `{r['lang']}` | {r['audio_sec']} | {r['wall_ms']} | **{r['rtf']}** | {r['ttfa_ms']} |")

    lines += ["", "## 2. Whisper STT (CPU vs Vulkan GPU)", "", "| Model | Req | Active | Lang | Audio (s) | Wall (ms) | RTF | Similarity | Output |", "|---|---|---|---|---:|---:|---:|---:|---|"]
    for r in report["stt"]:
        if "error" in r:
            lines.append(f"| `{r['model']}` | `{r['requested_backend']}` | ERR | - | - | - | - | - | {r['error']} |")
        else:
            lines.append(f"| `{r['model']}` | `{r['requested_backend']}` | `{r['active_backend']}` | `{r['lang']}` | {r['audio_sec']} | {r['wall_ms']} | **{r['rtf']}** | {r['similarity']} | {r['text']} |")

    lines += ["", "## 3. Silero VAD & GTCRN + WebRTC APM", "", "| Check | Lang | Result / Metric |", "|---|---|---|"]
    for r in report["vad"]:
        lines.append(f"| Silero VAD | `{r['lang']}` | passed={r['passed']} (speech={r['speech_eval_ms']} ms, silence={r['silence_eval_ms']} ms) |")
    for r in report["audio_processing"]["gtcrn"]:
        lines.append(f"| GTCRN Denoiser | `{r['lang']}` | denoise={r['denoise_ms']} ms (RTF={r['rtf']}), sim noisy={r['noisy_similarity']} -> denoised={r['denoised_similarity']} |")
    lines.append(f"| Resampler 48k->16k (1s) | - | {report['audio_processing']['resampler_48k_to_16k_1s']['wall_ms']} ms |")
    lines.append(f"| WebRTC AEC3+AGC2+HPF (100x10ms) | - | {report['audio_processing']['webrtc_aec3_agc2_100x10ms']['us_per_10ms_frame']} us / 10ms frame |")

    lines += ["", "## 4. Combined VoiceSession (Normal, Live Streaming, Full Pipeline & Barge-in)", "", "| Mode | Denoise | Lang | Events | Partials | First Partial (ms) | Wall (ms) | Sim | Output |", "|---|---|---|---|---:|---:|---:|---:|---|"]
    for r in report["sessions"]:
        if r["mode"] == "barge_in_duplex":
            lines.append(f"| `{r['mode']}` | - | `{r['lang']}` | {r['speech_events']} | - | tts_ret={r['tts_return_ms']} | - | - | {r['final_text']} |")
        else:
            lines.append(f"| `{r['mode']}` | `{r['denoise']}` | `{r['lang']}` | {r['speech_events']} | {r['partial_count']} | {r['first_partial_ms']} | {r['wall_ms']} | {r['similarity']} | {r['final_text']} |")

    lines += [
        "",
        "## 5. Cross-Binding Verification (Node.js N-API & Native CLI)",
        "",
        f"- **Node.js N-API (`tools/run_e2e.mjs`):** exit={report['cross_bindings']['node']['exit_code']}, metrics=`{json.dumps(report['cross_bindings']['node']['metrics'])}`",
        f"- **Native CLI (`tools/run_cli_e2e.sh`):** exit={report['cross_bindings']['cli']['exit_code']}",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    os.environ.setdefault("ASSISTVOXFLOW_CACHE", str(MODELS_DIR))
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # Verify ModelRegistry resolves data/models automatically
    reg = avf.ModelRegistry()
    resolved_stt = reg.resolve("stt", "auto")
    print(f"[ModelRegistry] cache_dir={reg.cache_dir} auto_stt={resolved_stt.name}", flush=True)

    hw = collect_hardware_info()
    print(f"[Hardware] {hw['cpu_model']} | devices={[d['name'] for d in hw['compute_devices']]}", flush=True)

    tts_res, audio_16k = bench_tts()
    stt_res = bench_stt(audio_16k)
    vad_res = bench_vad(audio_16k)
    ap_res = bench_gtcrn_and_audio_proc(audio_16k)
    sess_res = bench_sessions(audio_16k)
    cross_res = run_node_and_cli()

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "tts": tts_res,
        "stt": stt_res,
        "vad": vad_res,
        "audio_processing": ap_res,
        "sessions": sess_res,
        "cross_bindings": cross_res,
    }
    json_path, md_path = write_reports(report)
    print(f"[Report] JSON: {json_path}", flush=True)
    print(f"[Report] MD  : {md_path}", flush=True)

    all_ok = (
        all(r["passed"] for r in vad_res)
        and all(r["passed"] for r in sess_res)
        and cross_res["node"]["exit_code"] == 0
        and cross_res["cli"]["exit_code"] == 0
    )
    if not all_ok:
        print("[FAIL] One or more E2E checks failed!", file=sys.stderr)
        return 1
    print("All AssistVoxFlow real-model E2E checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
