#!/usr/bin/env python3
"""AssistVoxFlow Engineering Workbench — FastAPI + WebSocket backend.

Features:
  - Persistent ModelManager (explicit Load / Unload per engine + active-instance reuse)
  - Full manifests/models.catalog.json listing, download, and deletion under data/models/
  - Live streaming TTS over WebSocket (/ws/tts-live) yielding float32 PCM chunks in real time
  - Live & Normal STT, GTCRN Denoiser, Silero VAD, and Full-Duplex + Barge-in (/ws/duplex)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
CATALOG_PATH = ROOT / "manifests" / "models.catalog.json"
CONVERTER_SCRIPT = ROOT / "tools" / "models" / "convert-supertonic2-to-gguf.py"
VENV_PYTHON = ROOT / "data" / ".venv" / "bin" / "python3"
WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"

app = FastAPI(title="AssistVoxFlow Workbench API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
_GPU_CACHE: dict[str, Any] = {"t": 0.0, "gpus": [], "proc_vram_mb": None}
_CPU_SAMPLE: dict[str, Any] = {"t": None, "proc": None, "sys_total": None, "sys_idle": None}
_CPU_SAMPLE_LOCK = threading.Lock()


def _read_proc_status() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def _proc_rss_mb() -> float:
    v = _read_proc_status().get("VmRSS", "0 kB").split()
    try:
        return round(int(v[0]) / 1024.0, 1)
    except (ValueError, IndexError):
        return 0.0


def _proc_cpu_seconds() -> float:
    try:
        raw = Path("/proc/self/stat").read_text()
        fields = raw[raw.rfind(")") + 2 :].split()
        return (int(fields[11]) + int(fields[12])) / float(_CLK_TCK)
    except (OSError, ValueError, IndexError):
        return 0.0


def _sys_cpu_times() -> tuple[float, float]:
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        vals = [float(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)
        return sum(vals), idle
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0


def _sys_meminfo_mb() -> tuple[float, float]:
    info: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.strip().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0
    total = info.get("MemTotal", 0) / 1024.0
    avail = info.get("MemAvailable", 0) / 1024.0
    return round(total - avail, 1), round(total, 1)


def _query_gpus(max_age_s: float = 1.0) -> tuple[list[dict[str, Any]], float | None]:
    now = time.monotonic()
    if now - float(_GPU_CACHE["t"]) < max_age_s:
        return _GPU_CACHE["gpus"], _GPU_CACHE["proc_vram_mb"]
    gpus: list[dict[str, Any]] = []
    proc_vram: float | None = None
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=2.0,
        )
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 7:
                continue

            def _f(s: str) -> float | None:
                try:
                    return float(s)
                except ValueError:
                    return None

            gpus.append({
                "index": int(p[0]), "name": p[1],
                "mem_used_mb": _f(p[2]), "mem_total_mb": _f(p[3]),
                "util_pct": _f(p[4]), "temp_c": _f(p[5]), "power_w": _f(p[6]),
            })
        r2 = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0,
        )
        pid = os.getpid()
        for line in r2.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 2 and p[0].isdigit() and int(p[0]) == pid:
                proc_vram = (proc_vram or 0.0) + float(p[1])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    _GPU_CACHE.update({"t": now, "gpus": gpus, "proc_vram_mb": proc_vram})
    return gpus, proc_vram


def _gpu_mem_used_total_mb() -> float:
    gpus, _ = _query_gpus(max_age_s=0.0)
    return float(sum((g.get("mem_used_mb") or 0.0) for g in gpus))


def _mem_snapshot() -> tuple[float, float]:
    return _proc_rss_mb(), _gpu_mem_used_total_mb()


def _mem_delta(before: tuple[float, float], after: tuple[float, float]) -> dict[str, float]:
    return {
        "ram_mb": round(max(0.0, after[0] - before[0]), 1),
        "vram_mb": round(max(0.0, after[1] - before[1]), 1),
    }


def _threads_info(requested: int) -> dict[str, Any]:
    return {"threads": int(requested), "threads_effective": int(requested) if requested > 0 else (os.cpu_count() or 1)}


def _is_qwen_stt(path: Path | None) -> bool:
    return bool(path and path.name.lower().startswith("qwen3-asr") and path.suffix.lower() == ".gguf")


def _is_balbal_stt(path: Path | None) -> bool:
    return bool(path and path.is_dir() and (path / "onnx" / "model-plain.onnx").is_file() and (path / "model.json").is_file())


def _dir_size_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024), 2)


class _GreedyBalbalDecoder:
    """Zero-build CTC greedy + SentencePiece decoder matching balbal's KenLMDecoder interface."""

    def __init__(self, sp_model_path: Path, settings: dict[str, Any]) -> None:
        import sentencepiece as spm  # type: ignore

        self.sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
        self.vocab_size = self.sp.vocab_size()
        self.blank_id = self.vocab_size
        self.settings = dict(settings)

    def decode_words(self, log_probs: np.ndarray, hotwords: Any = None, offset_seconds: float = 0.0) -> dict[str, Any]:
        from decoder import prepare  # type: ignore
        from word_timing import token_spans, words_from_spans  # type: ignore

        a = np.asarray(log_probs)
        if a.ndim != 2 or a.shape[1] != self.vocab_size + 1 or not a.shape[0]:
            return {"text": "", "words": []}
        a, kept = prepare(a, self.settings)
        path = np.argmax(a, axis=1).tolist()
        spans = [(t, int(kept[f0]), int(kept[f1])) for t, f0, f1 in token_spans(path, self.vocab_size)]
        return {
            "text": self.sp.decode([t for t, _, _ in spans]),
            "words": words_from_spans(spans, self.sp, offset_seconds),
        }


class BalbalAsrEngine:
    """Minimal ONNX CPU wrapper around third_party/balbal (no C++ core changes)."""

    def __init__(self, model: Path, threads: int = 0) -> None:
        self.model_path = Path(model)
        balbal_root = ROOT / "third_party" / "balbal"
        balbal_inf = balbal_root / "inference"
        for p_str in (str(balbal_root), str(balbal_inf)):
            if p_str not in sys.path:
                sys.path.insert(0, p_str)

        import balbal.lang as balbal_lang  # type: ignore
        import balbal.models as balbal_models  # type: ignore
        import runtime as balbal_runtime  # type: ignore

        self.threads = int(threads) if int(threads or 0) > 0 else min(8, os.cpu_count() or 4)
        self.active_backend = f"ONNX CPU ({self.threads}T)"
        self._req_lock = threading.Lock()

        eng = object.__new__(balbal_runtime.Engine)
        eng.model_dir = self.model_path
        eng.runtime = "onnx"
        eng.info = balbal_models.describe(self.model_path, None)
        eng.model = eng.info["model"]
        eng.name = eng.info["name"]
        eng.languages = eng.info["languages"]
        eng.language = balbal_lang.get(eng.languages[0])
        eng.itn = balbal_lang.itn_functions(eng.info["itn"])
        eng.threads = self.threads
        eng.settings = dict(balbal_models.decoder_config(eng.model, self.model_path))
        graph = self.model_path / "onnx" / "model-plain.onnx"
        eng.session = balbal_runtime.ort_session(graph, self.threads, custom_ops=False)
        eng.decoder = _GreedyBalbalDecoder(self.model_path / "tokenizer" / "tokenizer.model", eng.settings)
        eng.forward(np.zeros(16000, np.float32))
        self._engine = eng

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        itn: bool = True,
        temperature: float | None = None,
        blank_bias: float | None = None,
    ) -> tuple[str, str]:
        if pcm_16k.size == 0 or self._engine is None:
            return "", "tr"
        with self._req_lock:
            if temperature is not None and float(temperature) > 0:
                self._engine.decoder.settings["temperature"] = float(temperature)
            if blank_bias is not None:
                self._engine.decoder.settings["blank_bias"] = float(blank_bias)
            out = self._engine.transcribe(pcm_16k, itn=bool(itn))
        lang = self._engine.languages[0] if self._engine.languages else "tr"
        return str(out.get("text") or "").strip(), lang

    def close(self) -> None:
        self._engine = None


class QwenAsrEngine:
    """Persistent llama-server wrapper for ggml-org/Qwen3-ASR-{0.6B,1.7B}-GGUF."""

    def __init__(
        self,
        model: Path,
        backend: str = "auto",
        threads: int = 0,
        ctx_size: int = 4096,
        port: int = 8766,
    ) -> None:
        self.model_path = Path(model)
        self.mmproj_path = self.model_path.parent / f"mmproj-{self.model_path.name}"
        if not self.mmproj_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Missing companion mmproj file: {self.mmproj_path.name}. Re-download the model from Models tab.",
            )
        bin_path = ROOT / "data" / "bin" / "llama-server"
        if not bin_path.is_file():
            raise HTTPException(status_code=500, detail="data/bin/llama-server not found")
        self.bin_path = bin_path
        self.port = port
        self.ctx_size = max(1024, int(ctx_size or 4096))
        self.threads = int(threads) if int(threads or 0) > 0 else min(8, os.cpu_count() or 4)
        use_gpu = backend.lower() in ("auto", "vulkan", "gpu")
        self.ngl = 999 if use_gpu else 0
        self.active_backend = "Vulkan (llama-server)" if use_gpu else f"CPU ({self.threads}T llama-server)"
        self.proc: subprocess.Popen[bytes] | None = None
        self._req_lock = threading.Lock()
        self.start()

    def start(self) -> None:
        env = os.environ.copy()
        env.pop("VK_LOADER_DRIVERS_DISABLE", None)
        bin_dir = str(self.bin_path.parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        cmd = [
            str(self.bin_path),
            "-m", str(self.model_path),
            "--mmproj", str(self.mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.ngl),
            "-t", str(self.threads),
            "--no-webui",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else "")[-800:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {err}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1.0) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.2)
        self.close()
        raise RuntimeError("Timed out waiting for Qwen3-ASR llama-server to become ready")

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        language: str = "auto",
        context: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[str, str]:
        if pcm_16k.size == 0:
            return "", language
        wav_b64 = base64.b64encode(_encode_wav_bytes(pcm_16k, 16000)).decode("ascii")
        prompt_parts = ["Transcribe the audio."]
        if language and language != "auto":
            lang_names = {"tr": "Turkish", "en": "English", "de": "German", "fr": "French", "es": "Spanish", "ja": "Japanese", "ko": "Korean"}
            prompt_parts.append(f"Language: {lang_names.get(language, language)}.")
        if context.strip():
            prompt_parts.append(f"Context: {context.strip()}.")
        body = json.dumps({
            "model": self.model_path.name,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": " ".join(prompt_parts)},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                ],
            }],
            "max_tokens": max(16, int(max_tokens or 256)),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with self._req_lock:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read().decode("utf-8"))
        msg = resp["choices"][0]["message"]
        txt = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        # Strip any residual <think>...</think> or "language X\n" header
        if "</think>" in txt:
            txt = txt.split("</think>", 1)[-1].strip()
        detected = language if language != "auto" else "auto"
        for src in (reasoning, txt):
            if src.lower().startswith("language "):
                first_line, _, rest = src.partition("\n")
                detected = first_line[9:].strip().lower() or detected
                if src is txt:
                    txt = rest.strip()
        return txt, detected

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


class ModelManager:
    """Thread-safe persistent model holder for explicit Load / Unload lifecycle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stt: avf.STT | None = None
        self.tts: avf.TTS | None = None
        self.vad: avf.VAD | None = None
        self.denoiser: avf.Denoiser | None = None
        self.meta: dict[str, dict[str, Any] | None] = {
            "stt": None,
            "tts": None,
            "vad": None,
            "denoiser": None,
        }
        self._usage: dict[str, dict[str, Any]] = {k: self._new_usage() for k in ("stt", "tts", "vad", "denoiser")}

    @staticmethod
    def _new_usage() -> dict[str, Any]:
        return {"calls": 0, "busy_ms_total": 0.0, "last_ms": None, "last_used": None, "window": deque()}

    def record_use(self, kind: str, busy_ms: float) -> None:
        now = time.monotonic()
        with self._lock:
            u = self._usage.get(kind)
            if u is None:
                return
            u["calls"] += 1
            u["busy_ms_total"] += float(busy_ms)
            u["last_ms"] = round(float(busy_ms), 2)
            u["last_used"] = time.time()
            u["window"].append((now, float(busy_ms)))

    def usage(self, window_s: float = 10.0) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for k, u in self._usage.items():
                win: deque = u["window"]
                while win and now - win[0][0] > window_s:
                    win.popleft()
                busy = sum(ms for _, ms in win)
                out[k] = {
                    "calls": u["calls"],
                    "busy_ms_total": round(u["busy_ms_total"], 1),
                    "last_ms": u["last_ms"],
                    "last_used": u["last_used"],
                    "duty_pct": round(min(100.0, busy / (window_s * 10.0)), 1),
                }
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {k: v for k, v in self.meta.items()}

    def unload(self, kind: str) -> dict[str, Any]:
        with self._lock:
            obj = getattr(self, kind, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, kind, None)
            self.meta[kind] = None
            self._usage[kind] = self._new_usage()
            return {"kind": kind, "loaded": False}

    def load_stt(self, cfg: dict[str, Any]) -> dict[str, Any]:
        model = str(cfg.get("model") or "auto")
        path = _resolve_model("stt", model)
        if path is None or not (path.is_file() or _is_balbal_stt(path)):
            raise HTTPException(status_code=404, detail=f"STT model not found: {model}")
        snap0 = _mem_snapshot()
        t0 = time.perf_counter()
        if _is_balbal_stt(path):
            with self._lock:
                if self.stt is not None:
                    self.stt.close()
                    self.stt = None
            inst_b = BalbalAsrEngine(model=path, threads=int(cfg.get("threads") or 0))
            load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            mem = _mem_delta(snap0, _mem_snapshot())
            with self._lock:
                self.stt = inst_b
                self.meta["stt"] = {
                    "filename": path.name,
                    "engine": "balbal-onnx",
                    "active_backend": inst_b.active_backend,
                    "load_ms": load_ms,
                    "size_mb": _dir_size_mb(path),
                    "language": "tr",
                    **mem,
                    **_threads_info(int(cfg.get("threads") or 0)),
                    "loaded_at": time.time(),
                    "load_cfg": dict(cfg),
                }
                return dict(self.meta["stt"] or {})
        if _is_qwen_stt(path):
            with self._lock:
                if self.stt is not None:
                    self.stt.close()
                    self.stt = None
            inst: Any = QwenAsrEngine(
                model=path,
                backend=str(cfg.get("backend") or "auto"),
                threads=int(cfg.get("threads") or 0),
                ctx_size=int(cfg.get("qwen_ctx_size") or 4096),
            )
            load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            mem = _mem_delta(snap0, _mem_snapshot())
            with self._lock:
                self.stt = inst
                self.meta["stt"] = {
                    "filename": path.name,
                    "engine": "qwen3-asr",
                    "active_backend": inst.active_backend,
                    "load_ms": load_ms,
                    "size_mb": round((path.stat().st_size + inst.mmproj_path.stat().st_size) / (1024 * 1024), 2),
                    "language": str(cfg.get("language") or "auto"),
                    **mem,
                    **_threads_info(int(cfg.get("threads") or 0)),
                    "loaded_at": time.time(),
                    "load_cfg": dict(cfg),
                }
                return dict(self.meta["stt"] or {})
        inst = avf.STT(
            model=path,
            language=str(cfg.get("language") or "auto"),
            backend=str(cfg.get("backend") or "auto"),
            device_index=int(cfg.get("device_index") if cfg.get("device_index") is not None else -1),
            threads=int(cfg.get("threads") or 0),
            beam_size=int(cfg.get("beam_size") or 0),
            temperature=float(cfg.get("temperature") or 0.0),
            initial_prompt=str(cfg.get("initial_prompt") or "") or None,
            flash_attn=bool(cfg.get("flash_attn", True)),
            translate=bool(cfg.get("translate", False)),
            no_timestamps=bool(cfg.get("no_timestamps", False)),
            suppress_blank=bool(cfg.get("suppress_blank", True)),
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem = _mem_delta(snap0, _mem_snapshot())
        with self._lock:
            if self.stt is not None:
                self.stt.close()
            self.stt = inst
            self.meta["stt"] = {
                "filename": path.name,
                "active_backend": inst.active_backend,
                "load_ms": load_ms,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "language": str(cfg.get("language") or "auto"),
                "beam_size": int(cfg.get("beam_size") or 0),
                **mem,
                **_threads_info(int(cfg.get("threads") or 0)),
                "loaded_at": time.time(),
                "load_cfg": dict(cfg),
            }
            return dict(self.meta["stt"] or {})

    def load_tts(self, cfg: dict[str, Any]) -> dict[str, Any]:
        model = str(cfg.get("model") or "auto")
        path = _resolve_model("tts", model)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"TTS model not found: {model}")
        snap0 = _mem_snapshot()
        t0 = time.perf_counter()
        stream_chunk_tokens = int(cfg.get("stream_chunk_tokens") if cfg.get("stream_chunk_tokens") is not None else 80)
        stream_first_chunk_tokens = int(cfg.get("stream_first_chunk_tokens") if cfg.get("stream_first_chunk_tokens") is not None else 45)
        stream_min_chunk_tokens = int(cfg.get("stream_min_chunk_tokens") if cfg.get("stream_min_chunk_tokens") is not None else 30)
        stream_chunk_tolerance_pct = int(cfg.get("stream_chunk_tolerance_pct") if cfg.get("stream_chunk_tolerance_pct") is not None else 20)
        inst = avf.TTS(
            model=path,
            voice=str(cfg.get("voice") or "").strip() or None,
            language=str(cfg.get("language") or "tr"),
            steps=int(cfg.get("steps") or 0),
            speed=float(cfg.get("speed") or 0.0),
            seed=int(cfg.get("seed") if cfg.get("seed") is not None else 42),
            backend=str(cfg.get("backend") or "auto"),
            device_index=int(cfg.get("device_index") if cfg.get("device_index") is not None else -1),
            threads=int(cfg.get("threads") or 0),
            stream_chunk_tokens=stream_chunk_tokens,
            stream_first_chunk_tokens=stream_first_chunk_tokens,
            stream_min_chunk_tokens=stream_min_chunk_tokens,
            stream_chunk_tolerance_pct=stream_chunk_tolerance_pct,
            prewarm=bool(cfg.get("prewarm", True)),
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem = _mem_delta(snap0, _mem_snapshot())
        with self._lock:
            if self.tts is not None:
                self.tts.close()
            self.tts = inst
            self.meta["tts"] = {
                "filename": path.name,
                "active_backend": inst.active_backend,
                "load_ms": load_ms,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "language": str(cfg.get("language") or "tr"),
                "steps": int(cfg.get("steps") or 0),
                "speed": float(cfg.get("speed") or 0.0),
                "voice": str(cfg.get("voice") or "") or "default",
                "stream_chunk_tokens": stream_chunk_tokens,
                "stream_first_chunk_tokens": stream_first_chunk_tokens,
                "stream_min_chunk_tokens": stream_min_chunk_tokens,
                "stream_chunk_tolerance_pct": stream_chunk_tolerance_pct,
                **mem,
                **_threads_info(int(cfg.get("threads") or 0)),
                "loaded_at": time.time(),
                "load_cfg": dict(cfg),
            }
            return dict(self.meta["tts"] or {})

    def load_vad(self, cfg: dict[str, Any]) -> dict[str, Any]:
        model = str(cfg.get("model") or "auto")
        path = _resolve_model("vad", model)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"VAD model not found: {model}")
        snap0 = _mem_snapshot()
        t0 = time.perf_counter()
        inst = avf.VAD(
            model=path,
            threshold=float(cfg.get("threshold") or 0.5),
            min_speech_ms=int(cfg.get("min_speech_ms") or 250),
            min_silence_ms=int(cfg.get("min_silence_ms") or 100),
            speech_pad_ms=int(cfg.get("speech_pad_ms") or 30),
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem = _mem_delta(snap0, _mem_snapshot())
        with self._lock:
            if self.vad is not None:
                self.vad.close()
            self.vad = inst
            self.meta["vad"] = {
                "filename": path.name,
                "active_backend": "cpu",
                "load_ms": load_ms,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                **mem,
                **_threads_info(1),
                "loaded_at": time.time(),
                "load_cfg": dict(cfg),
            }
            return dict(self.meta["vad"] or {})

    def load_denoiser(self, cfg: dict[str, Any]) -> dict[str, Any]:
        model = str(cfg.get("model") or "auto")
        path = _resolve_model("denoiser", model)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"Denoiser model not found: {model}")
        snap0 = _mem_snapshot()
        den_threads = int(cfg.get("threads") or 1)
        t0 = time.perf_counter()
        inst = avf.Denoiser(model=path, threads=den_threads)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem = _mem_delta(snap0, _mem_snapshot())
        with self._lock:
            if self.denoiser is not None:
                self.denoiser.close()
            self.denoiser = inst
            self.meta["denoiser"] = {
                "filename": path.name,
                "active_backend": "cpu",
                "load_ms": load_ms,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                **mem,
                **_threads_info(den_threads),
                "loaded_at": time.time(),
                "load_cfg": dict(cfg),
            }
            return dict(self.meta["denoiser"] or {})


MANAGER = ModelManager()
DOWNLOAD_STATE: dict[str, dict[str, Any]] = {}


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


def _resolve_model(kind: str, val: str | None) -> Path | None:
    if not val or val == "none":
        return None
    if val == "auto":
        return avf.ModelRegistry(MODELS_DIR).resolve(kind, "auto", download=False)
    p = MODELS_DIR / val
    return p if (p.is_file() or p.is_dir()) else Path(val)


def _catalog_with_status() -> list[dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["models"]
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in raw:
        fn = m["filename"]
        seen.add(fn)
        p = MODELS_DIR / fn
        dl_st = DOWNLOAD_STATE.get(fn)
        if m.get("extra_files"):
            downloaded = p.is_dir() and all(
                (p / ef["relpath"]).is_file() and (p / ef["relpath"]).stat().st_size > 0
                for ef in m["extra_files"]
            )
            size_mb = _dir_size_mb(p) if p.is_dir() else None
        else:
            downloaded = p.is_file() and p.stat().st_size > 0
            size_mb = round(p.stat().st_size / (1024 * 1024), 2) if p.is_file() else None
        items.append({
            **m,
            "downloaded": downloaded,
            "size_mb": size_mb,
            "download_state": dl_st,
        })
    if MODELS_DIR.is_dir():
        for p in sorted(MODELS_DIR.iterdir()):
            if p.is_file() and p.suffix in (".bin", ".gguf", ".safetensors") and p.name not in seen and not p.name.startswith("mmproj-"):
                items.append({
                    "kind": "stt" if p.suffix == ".bin" else ("tts" if p.suffix == ".gguf" else "denoiser"),
                    "name": p.stem,
                    "quant": "custom",
                    "filename": p.name,
                    "url": None,
                    "min_vram_mb": 0,
                    "min_ram_mb": 0,
                    "downloaded": True,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "download_state": None,
                })
    return items


def _list_local_models() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"stt": [], "tts": [], "vad": [], "denoiser": []}
    for it in _catalog_with_status():
        if it["downloaded"] and it["kind"] in grouped:
            grouped[it["kind"]].append({
                "filename": it["filename"],
                "path": str(MODELS_DIR / it["filename"]),
                "size_mb": it["size_mb"],
            })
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
        "catalog": _catalog_with_status(),
        "loaded_models": MANAGER.status(),
        "options": {
            "backends": ["auto", "vulkan", "gpu", "cpu"],
            "stt_stream_modes": ["none", "auto", "local_agreement", "align_att"],
            "denoise_modes": ["off", "vad_only", "stt_only", "full"],
            "barge_in_strategies": ["immediate", "sustained", "high_threshold", "stt_confirmed"],
            "tts_voices": ["", "F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"],
            "languages": ["auto", "tr", "en", "de", "fr", "es", "ja", "ko"],
        },
    }


@app.get("/api/models/catalog")
def api_models_catalog() -> dict[str, Any]:
    return {
        "catalog": _catalog_with_status(),
        "loaded": MANAGER.status(),
    }


@app.post("/api/models/load")
def api_models_load(payload: dict[str, Any]) -> dict[str, Any]:
    kind = str(payload.get("kind") or "").lower()
    if kind == "stt":
        meta = MANAGER.load_stt(payload)
    elif kind == "tts":
        meta = MANAGER.load_tts(payload)
    elif kind == "vad":
        meta = MANAGER.load_vad(payload)
    elif kind == "denoiser":
        meta = MANAGER.load_denoiser(payload)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown model kind: {kind}")
    return {"kind": kind, "loaded": True, "meta": meta, "all_loaded": MANAGER.status()}


@app.post("/api/models/unload")
def api_models_unload(payload: dict[str, Any]) -> dict[str, Any]:
    kind = str(payload.get("kind") or "").lower()
    if kind not in ("stt", "tts", "vad", "denoiser"):
        raise HTTPException(status_code=400, detail=f"Unknown model kind: {kind}")
    res = MANAGER.unload(kind)
    return {**res, "all_loaded": MANAGER.status()}


@app.post("/api/models/reload")
def api_models_reload(payload: dict[str, Any]) -> dict[str, Any]:
    """Reload a resident model with the exact config it was originally loaded with."""
    kind = str(payload.get("kind") or "").lower()
    if kind not in ("stt", "tts", "vad", "denoiser"):
        raise HTTPException(status_code=400, detail=f"Unknown model kind: {kind}")
    meta = MANAGER.status().get(kind)
    if not meta or not meta.get("load_cfg"):
        raise HTTPException(status_code=409, detail=f"{kind.upper()} is not loaded; nothing to reload")
    cfg = dict(meta["load_cfg"])
    loader = {"stt": MANAGER.load_stt, "tts": MANAGER.load_tts, "vad": MANAGER.load_vad, "denoiser": MANAGER.load_denoiser}[kind]
    new_meta = loader(cfg)
    return {"kind": kind, "loaded": True, "meta": new_meta, "all_loaded": MANAGER.status()}


@app.get("/api/system/usage")
def api_system_usage() -> dict[str, Any]:
    """Live process / system / GPU resource usage plus per-model resident footprint."""
    now = time.monotonic()
    proc_cpu = _proc_cpu_seconds()
    sys_total, sys_idle = _sys_cpu_times()
    with _CPU_SAMPLE_LOCK:
        prev = dict(_CPU_SAMPLE)
        _CPU_SAMPLE.update({"t": now, "proc": proc_cpu, "sys_total": sys_total, "sys_idle": sys_idle})
    ncpu = os.cpu_count() or 1
    proc_cpu_pct = None
    sys_cpu_pct = None
    if prev["t"] is not None and now > prev["t"]:
        dt = now - prev["t"]
        proc_cpu_pct = round(max(0.0, (proc_cpu - prev["proc"]) / dt * 100.0), 1)
        d_total = sys_total - prev["sys_total"]
        if d_total > 0:
            sys_cpu_pct = round(max(0.0, 100.0 * (1.0 - (sys_idle - prev["sys_idle"]) / d_total)), 1)
    status = _read_proc_status()
    ram_used, ram_total = _sys_meminfo_mb()
    gpus, proc_vram = _query_gpus()
    try:
        load_avg = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load_avg = None
    loaded = MANAGER.status()
    usage = MANAGER.usage()
    models: dict[str, Any] = {}
    for kind in ("stt", "tts", "vad", "denoiser"):
        m = loaded.get(kind)
        models[kind] = None if m is None else {
            **{k: v for k, v in m.items() if k != "load_cfg"},
            "usage": usage.get(kind),
            "uptime_s": round(time.time() - float(m.get("loaded_at") or time.time()), 1),
        }
    return {
        "process": {
            "pid": os.getpid(),
            "rss_mb": _proc_rss_mb(),
            "cpu_pct": proc_cpu_pct,
            "cpu_pct_norm": round(proc_cpu_pct / ncpu, 1) if proc_cpu_pct is not None else None,
            "threads": int(status.get("Threads", "0") or 0),
            "vram_mb": proc_vram,
        },
        "system": {
            "cpu_count": ncpu,
            "cpu_pct": sys_cpu_pct,
            "ram_used_mb": ram_used,
            "ram_total_mb": ram_total,
            "load_avg": load_avg,
        },
        "gpus": gpus,
        "models": models,
    }


@app.post("/api/models/download")
def api_models_download(payload: dict[str, Any]) -> dict[str, Any]:
    filename = str(payload.get("filename") or "").strip()
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["models"]
    spec = next((m for m in catalog if m["filename"] == filename), None)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Model not in catalog: {filename}")

    dest = MODELS_DIR / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return {"filename": filename, "status": "already_exists", "size_mb": round(dest.stat().st_size / (1024 * 1024), 2)}

    if DOWNLOAD_STATE.get(filename, {}).get("status") == "downloading":
        return {"filename": filename, "status": "downloading"}

    DOWNLOAD_STATE[filename] = {"status": "downloading", "pct": 0, "error": None}

    def _worker() -> None:
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            if filename.startswith(("supertonic-3-", "supertonic-2-")) and filename.endswith(".gguf"):
                arch = "supertonic3" if filename.startswith("supertonic-3-") else "supertonic2"
                repo_id = "Supertone/supertonic-3" if arch == "supertonic3" else "Supertone/supertonic-2"
                raw_dir = ROOT / "data" / (f"{arch}_raw")
                ftype = "f32" if "f32" in filename else ("f16" if "f16" in filename else "q8_0")
                py = str(VENV_PYTHON if VENV_PYTHON.is_file() else sys.executable)
                DOWNLOAD_STATE[filename] = {"status": "downloading", "pct": 25, "error": None}
                proc = subprocess.run(
                    [
                        py,
                        str(CONVERTER_SCRIPT),
                        "--arch", arch,
                        "--repo-id", repo_id,
                        "--download-dir", str(raw_dir),
                        "--out", str(dest),
                        "--ftype", ftype,
                        "--validate",
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr or proc.stdout or "Supertonic conversion failed")
            elif spec["url"].startswith("hf-whisper://"):
                repo_id = spec["url"][len("hf-whisper://"):].strip("/")
                ftype = "q8_0" if "q8_0" in filename else ("f16" if "-f16" in filename else "f32")
                py = str(VENV_PYTHON if VENV_PYTHON.is_file() else sys.executable)
                wh_script = Path(__file__).resolve().parent / "convert_hf_whisper.py"
                raw_dir = MODELS_DIR / ".hf_cache"
                raw_dir.mkdir(parents=True, exist_ok=True)
                DOWNLOAD_STATE[filename] = {"status": "downloading", "pct": 30, "error": None}
                proc = subprocess.run(
                    [py, str(wh_script), "--repo-id", repo_id, "--out", str(dest), "--ftype", ftype, "--cache-dir", str(raw_dir)],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr or proc.stdout or "Whisper HF conversion failed")
            else:
                def _dl_file(url: str, target: Path, base_pct: int, span_pct: int) -> None:
                    tmp = target.with_suffix(target.suffix + ".part")
                    req = urllib.request.Request(url, headers={"User-Agent": "AssistVoxFlow-Workbench/0.2"})
                    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
                        total = int(resp.headers.get("Content-Length") or 0)
                        done = 0
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                pct = base_pct + int((done * span_pct) / total)
                                DOWNLOAD_STATE[filename] = {"status": "downloading", "pct": min(99, pct), "error": None}
                    tmp.replace(target)

                if spec.get("extra_files"):
                    extra = spec["extra_files"]
                    n_files = len(extra)
                    for idx, ef in enumerate(extra):
                        target = dest / ef["relpath"]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        base_pct = int(idx * 100 / n_files)
                        span_pct = max(1, int(100 / n_files))
                        if not target.is_file() or target.stat().st_size == 0:
                            _dl_file(ef["url"], target, base_pct, span_pct)
                elif spec.get("mmproj_url") and spec.get("mmproj_filename"):
                    _dl_file(spec["url"], dest, 0, 75)
                    mm_dest = MODELS_DIR / spec["mmproj_filename"]
                    if not mm_dest.is_file() or mm_dest.stat().st_size == 0:
                        _dl_file(spec["mmproj_url"], mm_dest, 75, 25)
                else:
                    _dl_file(spec["url"], dest, 0, 100)
            DOWNLOAD_STATE[filename] = {"status": "done", "pct": 100, "error": None}
        except Exception as exc:
            DOWNLOAD_STATE[filename] = {"status": "error", "pct": 0, "error": str(exc)}

    threading.Thread(target=_worker, daemon=True).start()
    return {"filename": filename, "status": "started"}


@app.post("/api/models/delete")
def api_models_delete(payload: dict[str, Any]) -> dict[str, Any]:
    filename = str(payload.get("filename") or "").strip()
    p = (MODELS_DIR / filename).resolve()
    if p.parent != MODELS_DIR.resolve() or not (p.is_file() or p.is_dir()):
        raise HTTPException(status_code=404, detail=f"Local model file not found: {filename}")
    for kind in ("stt", "tts", "vad", "denoiser"):
        meta = MANAGER.meta.get(kind)
        if meta and meta.get("filename") == filename:
            MANAGER.unload(kind)
    if p.is_dir():
        shutil.rmtree(p)
    else:
        p.unlink()
    DOWNLOAD_STATE.pop(filename, None)
    return {"filename": filename, "deleted": True}


@app.post("/api/tts")
def api_tts(payload: dict[str, Any]) -> dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty")

    # Prefer loaded persistent TTS unless user explicitly forces another model or cold run
    use_loaded = bool(payload.get("use_loaded", True))
    temp_tts: avf.TTS | None = None
    load_ms = 0.0

    with MANAGER._lock:
        tts_inst = MANAGER.tts if (use_loaded and MANAGER.tts is not None) else None

    if tts_inst is None:
        model = str(payload.get("model") or "auto")
        path = _resolve_model("tts", model)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"TTS model not found: {model}")
        t_ld = time.perf_counter()
        temp_tts = avf.TTS(
            model=path,
            voice=str(payload.get("voice") or "").strip() or None,
            language=str(payload.get("language") or "tr"),
            steps=int(payload.get("steps") or 0),
            speed=float(payload.get("speed") or 0.0),
            seed=int(payload.get("seed") if payload.get("seed") is not None else 42),
            backend=str(payload.get("backend") or "auto"),
            device_index=int(payload.get("device_index") if payload.get("device_index") is not None else -1),
            threads=int(payload.get("threads") or 0),
            stream_chunk_tokens=int(payload.get("stream_chunk_tokens") if payload.get("stream_chunk_tokens") is not None else 80),
            stream_first_chunk_tokens=int(payload.get("stream_first_chunk_tokens") if payload.get("stream_first_chunk_tokens") is not None else 45),
            stream_min_chunk_tokens=int(payload.get("stream_min_chunk_tokens") if payload.get("stream_min_chunk_tokens") is not None else 30),
            stream_chunk_tolerance_pct=int(payload.get("stream_chunk_tolerance_pct") if payload.get("stream_chunk_tolerance_pct") is not None else 20),
            prewarm=bool(payload.get("prewarm", True)),
        )
        load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
        tts_inst = temp_tts

    try:
        t0 = time.perf_counter()
        ttfa_ms = None
        chunks_count = 0
        if bool(payload.get("streaming_mode", False)):
            parts: list[np.ndarray] = []
            sr = 44100
            for ch in tts_inst.stream(text):
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                sr = ch.sample_rate
                parts.append(np.asarray(ch.samples, dtype=np.float32))
                chunks_count += 1
            samples = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        else:
            buf = tts_inst.synthesize(text)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            samples = np.asarray(buf.samples, dtype=np.float32)
            sr = buf.sample_rate
            chunks_count = 1
            ttfa_ms = wall_ms

        if temp_tts is None:
            MANAGER.record_use("tts", wall_ms)
        audio_sec = len(samples) / float(max(1, sr))
        rtf = (wall_ms / 1000.0) / max(audio_sec, 1e-6)
        wav_b64 = base64.b64encode(_encode_wav_bytes(samples, sr)).decode("ascii")
        return {
            "active_backend": tts_inst.active_backend,
            "used_preloaded": temp_tts is None,
            "load_ms": load_ms,
            "sample_rate": sr,
            "audio_sec": round(audio_sec, 3),
            "wall_ms": round(wall_ms, 2),
            "ttfa_ms": round(ttfa_ms, 2) if ttfa_ms is not None else None,
            "rtf": round(rtf, 4),
            "chunks": chunks_count,
            "wav_base64": wav_b64,
        }
    finally:
        if temp_tts is not None:
            temp_tts.close()


def _trim_chunk_tail(
    arr: np.ndarray,
    sample_rate: int,
    threshold_db: float = -42.0,
    keep_ms: int = 40,
) -> tuple[np.ndarray, float]:
    """Trim trailing low-level noise/silence from a TTS chunk with a smooth 15 ms fade-out."""
    if threshold_db >= 0.0 or arr.size == 0 or sample_rate <= 0:
        return arr, 0.0
    amp_thresh = float(10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(np.abs(arr) >= amp_thresh)
    if active.size == 0:
        return arr, 0.0
    last_active = int(active[-1])
    keep_samples = int(sample_rate * max(0, keep_ms) / 1000.0)
    cut_idx = min(arr.size, last_active + 1 + keep_samples)
    trimmed_ms = round((arr.size - cut_idx) * 1000.0 / float(sample_rate), 1)
    if cut_idx >= arr.size:
        return arr, 0.0
    out = np.ascontiguousarray(arr[:cut_idx], dtype=np.float32).copy()
    fade_len = min(out.size, int(sample_rate * 0.015))
    if fade_len > 1:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return out, trimmed_ms


@app.websocket("/ws/tts-live")
async def ws_tts_live(ws: WebSocket) -> None:
    """Real-time chunked TTS streaming with optional Just-in-Time backpressure pacing & instant cancel."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    stop_evt = threading.Event()
    active_tts_ref: list[avf.TTS | None] = [None]
    stream_task: asyncio.Task[None] | None = None

    try:
        while True:
            raw_msg = await ws.receive_text()
            data = json.loads(raw_msg)
            cmd = data.get("cmd")

            if cmd == "stop":
                stop_evt.set()
                inst = active_tts_ref[0]
                if inst is not None:
                    try:
                        inst.cancel()
                    except Exception:
                        pass
                continue

            if cmd != "speak":
                continue
            text = str(data.get("text") or "").strip()
            if not text:
                continue

            if stream_task is not None and not stream_task.done():
                stop_evt.set()
                inst = active_tts_ref[0]
                if inst is not None:
                    try:
                        inst.cancel()
                    except Exception:
                        pass
                try:
                    await stream_task
                except Exception:
                    pass

            stop_evt.clear()
            pace_mode = str(data.get("pace_mode") or "just_in_time")
            trim_tail_db = float(data.get("trim_tail_db") if data.get("trim_tail_db") is not None else -42.0)
            trim_keep_ms = int(data.get("trim_keep_ms") if data.get("trim_keep_ms") is not None else 40)
            jit_lookahead_sec = max(0.0, min(10.0, float(data.get("jit_lookahead_sec") if data.get("jit_lookahead_sec") is not None else 2.0)))

            def _run_stream() -> None:
                temp_tts: avf.TTS | None = None
                load_ms = 0.0
                with MANAGER._lock:
                    tts_inst = MANAGER.tts if (bool(data.get("use_loaded", True)) and MANAGER.tts is not None) else None
                try:
                    if tts_inst is None:
                        model = str(data.get("model") or "auto")
                        path = _resolve_model("tts", model)
                        if path is None or not path.is_file():
                            raise FileNotFoundError(f"TTS model not found: {model}")
                        t_ld = time.perf_counter()
                        temp_tts = avf.TTS(
                            model=path,
                            voice=str(data.get("voice") or "").strip() or None,
                            language=str(data.get("language") or "tr"),
                            steps=int(data.get("steps") or 0),
                            speed=float(data.get("speed") or 0.0),
                            seed=int(data.get("seed") if data.get("seed") is not None else 42),
                            backend=str(data.get("backend") or "auto"),
                            device_index=int(data.get("device_index") if data.get("device_index") is not None else -1),
                            threads=int(data.get("threads") or 0),
                            stream_chunk_tokens=int(data.get("stream_chunk_tokens") if data.get("stream_chunk_tokens") is not None else 80),
                            stream_first_chunk_tokens=int(data.get("stream_first_chunk_tokens") if data.get("stream_first_chunk_tokens") is not None else 45),
                            stream_min_chunk_tokens=int(data.get("stream_min_chunk_tokens") if data.get("stream_min_chunk_tokens") is not None else 30),
                            stream_chunk_tolerance_pct=int(data.get("stream_chunk_tolerance_pct") if data.get("stream_chunk_tolerance_pct") is not None else 20),
                            prewarm=bool(data.get("prewarm", True)),
                        )
                        load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
                        tts_inst = temp_tts

                    active_tts_ref[0] = tts_inst
                    t0 = time.perf_counter()
                    last_chunk_t = t0
                    play_t0: float | None = None
                    audio_sent_sec = 0.0
                    ttfa_ms = None
                    total_samples = 0
                    sr = 44100
                    idx = 0
                    for ch in tts_inst.stream(text):
                        if stop_evt.is_set():
                            break
                        now = time.perf_counter()
                        now_ms = (now - t0) * 1000.0
                        chunk_wall_ms = (now - last_chunk_t) * 1000.0
                        if ttfa_ms is None:
                            ttfa_ms = now_ms
                        sr = ch.sample_rate
                        arr = np.ascontiguousarray(ch.samples, dtype=np.float32)
                        arr, trimmed_ms = _trim_chunk_tail(arr, sr, threshold_db=trim_tail_db, keep_ms=trim_keep_ms)
                        total_samples += len(arr)
                        chunk_sec = len(arr) / float(max(1, sr))
                        chunk_rtf = (chunk_wall_ms / 1000.0) / max(chunk_sec, 1e-6)
                        if temp_tts is None:
                            MANAGER.record_use("tts", chunk_wall_ms)
                        if play_t0 is None:
                            play_t0 = time.perf_counter()
                        audio_sent_sec += chunk_sec
                        elapsed_play = time.perf_counter() - play_t0
                        buffered_ahead = max(0.0, audio_sent_sec - elapsed_play)
                        asyncio.run_coroutine_threadsafe(
                            ws.send_text(json.dumps({
                                "type": "chunk_meta",
                                "index": idx,
                                "sample_rate": sr,
                                "n_samples": len(arr),
                                "audio_sec": round(chunk_sec, 3),
                                "elapsed_ms": round(now_ms, 2),
                                "chunk_wall_ms": round(chunk_wall_ms, 2),
                                "chunk_rtf": round(chunk_rtf, 4),
                                "trimmed_ms": trimmed_ms,
                                "buffered_ahead_sec": round(buffered_ahead, 2),
                                "pace_mode": pace_mode,
                            })),
                            loop,
                        ).result(timeout=5)
                        asyncio.run_coroutine_threadsafe(
                            ws.send_bytes(arr.tobytes()),
                            loop,
                        ).result(timeout=5)
                        idx += 1
                        if pace_mode == "just_in_time" and jit_lookahead_sec > 0.0:
                            sleep_s = buffered_ahead - jit_lookahead_sec
                            if sleep_s > 0.02 and stop_evt.wait(sleep_s):
                                break
                        last_chunk_t = time.perf_counter()

                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    audio_sec = total_samples / float(max(1, sr))
                    asyncio.run_coroutine_threadsafe(
                        ws.send_text(json.dumps({
                            "type": "done",
                            "active_backend": tts_inst.active_backend,
                            "used_preloaded": temp_tts is None,
                            "load_ms": load_ms,
                            "chunks": idx,
                            "sample_rate": sr,
                            "audio_sec": round(audio_sec, 3),
                            "ttfa_ms": round(ttfa_ms, 2) if ttfa_ms is not None else None,
                            "wall_ms": round(wall_ms, 2),
                            "rtf": round((wall_ms / 1000.0) / max(audio_sec, 1e-6), 4),
                            "pace_mode": pace_mode,
                            "cancelled": stop_evt.is_set(),
                        })),
                        loop,
                    ).result(timeout=5)
                except Exception as exc:
                    asyncio.run_coroutine_threadsafe(
                        ws.send_text(json.dumps({"type": "error", "message": str(exc)})),
                        loop,
                    )
                finally:
                    active_tts_ref[0] = None
                    if temp_tts is not None:
                        temp_tts.close()

            stream_task = asyncio.create_task(asyncio.to_thread(_run_stream))
    except WebSocketDisconnect:
        stop_evt.set()
        inst = active_tts_ref[0]
        if inst is not None:
            try:
                inst.cancel()
            except Exception:
                pass
    finally:
        stop_evt.set()
        if stream_task is not None and not stream_task.done():
            try:
                await stream_task
            except Exception:
                pass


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
    use_hpf: bool = Form(False),
    use_agc2: bool = Form(False),
    agc2_fixed_gain_db: float = Form(0.0),
    agc2_headroom_db: float = Form(6.0),
    agc2_max_gain_db: float = Form(30.0),
    qwen_context: str = Form(""),
    qwen_max_tokens: int = Form(256),
    qwen_top_p: float = Form(0.95),
    qwen_ctx_size: int = Form(4096),
    balbal_itn: bool = Form(True),
    balbal_temperature: float = Form(1.0),
    balbal_blank_bias: float = Form(0.0),
    use_loaded: bool = Form(True),
) -> dict[str, Any]:
    raw = await file.read()
    pcm, orig_sr = _decode_wav_16k(raw)
    audio_sec = len(pcm) / 16000.0

    temp_stt: avf.STT | None = None
    temp_den: avf.Denoiser | None = None
    temp_vad: avf.VAD | None = None
    load_ms = 0.0

    try:
        if use_hpf or use_agc2:
            ap = avf.AudioProcessor(
                sample_rate=16000,
                channels=1,
                aec3=False,
                agc2=use_agc2,
                high_pass_filter=use_hpf,
                agc2_fixed_gain_db=agc2_fixed_gain_db,
                agc2_headroom_db=agc2_headroom_db,
                agc2_max_gain_db=agc2_max_gain_db,
            )
            try:
                frames: list[np.ndarray] = []
                for off in range(0, len(pcm), 160):
                    chunk = pcm[off : off + 160]
                    if len(chunk) < 160:
                        padded = np.zeros(160, dtype=np.float32)
                        padded[: len(chunk)] = chunk
                        proc = np.asarray(ap.process_capture(padded), dtype=np.float32)[: len(chunk)]
                    else:
                        proc = np.asarray(ap.process_capture(chunk), dtype=np.float32)
                    frames.append(proc)
                pcm = np.concatenate(frames) if frames else pcm
            finally:
                ap.close()

        if denoise:
            with MANAGER._lock:
                den_inst = MANAGER.denoiser if (use_loaded and MANAGER.denoiser is not None) else None
            if den_inst is None:
                den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
                if den_path.is_file():
                    temp_den = avf.Denoiser(den_path)
                    den_inst = temp_den
            if den_inst is not None:
                pcm = np.asarray(den_inst.denoise_offline(pcm).samples, dtype=np.float32)

        vad_speech = None
        if use_vad:
            with MANAGER._lock:
                vad_inst = MANAGER.vad if (use_loaded and MANAGER.vad is not None) else None
            if vad_inst is None:
                vad_path = MODELS_DIR / "ggml-silero-v6.2.0.bin"
                if vad_path.is_file():
                    temp_vad = avf.VAD(vad_path, threshold=vad_threshold)
                    vad_inst = temp_vad
            if vad_inst is not None:
                vad_inst.reset()
                vad_speech = vad_inst.detect(pcm)

        with MANAGER._lock:
            stt_inst = MANAGER.stt if (use_loaded and MANAGER.stt is not None) else None
        if stt_inst is None:
            path = _resolve_model("stt", model)
            if path is None or not (path.is_file() or _is_balbal_stt(path)):
                raise HTTPException(status_code=404, detail=f"STT model not found: {model}")
            t_ld = time.perf_counter()
            if _is_balbal_stt(path):
                temp_stt = BalbalAsrEngine(model=path, threads=threads)
            elif _is_qwen_stt(path):
                temp_stt = QwenAsrEngine(model=path, backend=backend, threads=threads, ctx_size=qwen_ctx_size)
            else:
                temp_stt = avf.STT(
                    model=path,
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
                )
            load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
            stt_inst = temp_stt

        t0 = time.perf_counter()
        if isinstance(stt_inst, BalbalAsrEngine):
            text_out, det_lang = stt_inst.transcribe(
                pcm,
                itn=balbal_itn,
                temperature=balbal_temperature,
                blank_bias=balbal_blank_bias,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            segs_out: list[dict[str, Any]] = []
        elif isinstance(stt_inst, QwenAsrEngine):
            text_out, det_lang = stt_inst.transcribe(
                pcm,
                language=language,
                context=qwen_context,
                max_tokens=qwen_max_tokens,
                temperature=temperature,
                top_p=qwen_top_p,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            segs_out = []
        else:
            res = stt_inst.transcribe(pcm)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            text_out = res.text.strip()
            det_lang = res.language
            segs_out = [{"t0_ms": s.t0_ms, "t1_ms": s.t1_ms, "text": s.text} for s in res.segments]

        if temp_stt is None:
            MANAGER.record_use("stt", wall_ms)
        return {
            "active_backend": stt_inst.active_backend,
            "used_preloaded": temp_stt is None,
            "load_ms": load_ms,
            "orig_sample_rate": orig_sr,
            "audio_sec": round(audio_sec, 3),
            "wall_ms": round(wall_ms, 2),
            "rtf": round((wall_ms / 1000.0) / max(audio_sec, 1e-6), 4),
            "detected_language": det_lang,
            "text": text_out,
            "vad_speech": vad_speech,
            "segments": segs_out,
        }
    finally:
        if temp_stt is not None:
            temp_stt.close()
        if temp_den is not None:
            temp_den.close()
        if temp_vad is not None:
            temp_vad.close()


@app.post("/api/denoise")
async def api_denoise(
    file: UploadFile = File(...),
    add_noise_level: float = Form(0.0),
    use_loaded: bool = Form(True),
) -> dict[str, Any]:
    raw = await file.read()
    pcm, _ = _decode_wav_16k(raw)
    if add_noise_level > 0.0:
        rng = np.random.default_rng(7)
        rms = float(np.sqrt(np.mean(pcm ** 2))) + 1e-6
        pcm = np.clip(pcm + rng.normal(0.0, rms * add_noise_level, size=pcm.shape).astype(np.float32), -1.0, 1.0)

    temp_den: avf.Denoiser | None = None
    with MANAGER._lock:
        den_inst = MANAGER.denoiser if (use_loaded and MANAGER.denoiser is not None) else None
    if den_inst is None:
        den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
        if not den_path.is_file():
            raise HTTPException(status_code=404, detail="gtcrn_streaming.safetensors not found in data/models/")
        temp_den = avf.Denoiser(den_path)
        den_inst = temp_den

    try:
        t0 = time.perf_counter()
        out = np.asarray(den_inst.denoise_offline(pcm).samples, dtype=np.float32)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if temp_den is None:
            MANAGER.record_use("denoiser", wall_ms)
    finally:
        if temp_den is not None:
            temp_den.close()

    audio_sec = len(pcm) / 16000.0
    return {
        "used_preloaded": temp_den is None,
        "audio_sec": round(audio_sec, 3),
        "wall_ms": round(wall_ms, 2),
        "rtf": round((wall_ms / 1000.0) / max(audio_sec, 1e-6), 4),
        "input_wav_base64": base64.b64encode(_encode_wav_bytes(pcm, 16000)).decode("ascii"),
        "denoised_wav_base64": base64.b64encode(_encode_wav_bytes(out, 16000)).decode("ascii"),
    }


def _dbfs(arr: np.ndarray) -> tuple[float, float]:
    if arr.size == 0:
        return -96.0, -96.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    rms_db = round(20.0 * float(np.log10(max(rms, 1e-5))), 1)
    peak_db = round(20.0 * float(np.log10(max(peak, 1e-5))), 1)
    return rms_db, peak_db


def _wer_cer(ref: str, hyp: str) -> dict[str, Any]:
    """Compute normalized WER/CER plus substitution/deletion/insertion counts."""
    import re

    def _norm(s: str) -> str:
        s = s.replace("İ", "i").replace("I", "ı").lower()
        s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
        return " ".join(s.split())

    def _edit_ops(a: list[str], b: list[str]) -> tuple[int, int, int, int]:
        n, m = len(a), len(b)
        dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = (i, 0, i, 0)
        for j in range(1, m + 1):
            dp[0][j] = (j, 0, 0, j)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    sub = dp[i - 1][j - 1]
                    dlt = dp[i - 1][j]
                    ins = dp[i][j - 1]
                    c_sub = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
                    c_del = (dlt[0] + 1, dlt[1], dlt[2] + 1, dlt[3])
                    c_ins = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
                    dp[i][j] = min(c_sub, c_del, c_ins, key=lambda x: x[0])
        return dp[n][m]

    rn, hn = _norm(ref), _norm(hyp)
    rw, hw = rn.split(), hn.split()
    w_dist, subs, dels, ins = _edit_ops(rw, hw)
    c_dist, _, _, _ = _edit_ops(list(rn.replace(" ", "")), list(hn.replace(" ", "")))
    rc_len = max(1, len(rn.replace(" ", "")))
    rw_len = max(1, len(rw))
    return {
        "wer_pct": round((w_dist / rw_len) * 100.0, 2) if rw else 0.0,
        "cer_pct": round((c_dist / rc_len) * 100.0, 2) if rn else 0.0,
        "subs": subs,
        "dels": dels,
        "ins": ins,
        "ref_words": len(rw),
        "hyp_words": len(hw),
    }


@app.post("/api/audio-lab")
async def api_audio_lab(
    file: UploadFile = File(...),
    ref_file: UploadFile | None = File(None),
    use_hpf: bool = Form(True),
    use_aec3: bool = Form(False),
    use_agc2: bool = Form(True),
    use_gtcrn: bool = Form(True),
    use_vad: bool = Form(True),
    vad_threshold: float = Form(0.5),
    stream_delay_ms: int = Form(0),
    agc2_fixed_gain_db: float = Form(0.0),
    agc2_headroom_db: float = Form(6.0),
    agc2_max_gain_db: float = Form(30.0),
    run_stt: bool = Form(False),
    compare_raw_stt: bool = Form(True),
    reference_text: str = Form(""),
    stt_model: str = Form("auto"),
    language: str = Form("tr"),
    backend: str = Form("auto"),
    qwen_context: str = Form(""),
    qwen_max_tokens: int = Form(256),
    qwen_top_p: float = Form(0.95),
    qwen_ctx_size: int = Form(4096),
    balbal_itn: bool = Form(True),
    balbal_temperature: float = Form(1.0),
    balbal_blank_bias: float = Form(0.0),
) -> dict[str, Any]:
    raw = await file.read()
    pcm_in, _ = _decode_wav_16k(raw)
    ref_pcm: np.ndarray | None = None
    if ref_file is not None:
        ref_raw = await ref_file.read()
        if ref_raw:
            ref_pcm, _ = _decode_wav_16k(ref_raw)
    in_rms_db, in_peak_db = _dbfs(pcm_in)
    pcm_out = np.ascontiguousarray(pcm_in, dtype=np.float32).copy()

    applied: list[str] = []
    temp_den: avf.Denoiser | None = None
    temp_vad: avf.VAD | None = None
    temp_stt: avf.STT | None = None

    t0 = time.perf_counter()
    try:
        if use_hpf or use_agc2 or use_aec3:
            ap = avf.AudioProcessor(
                sample_rate=16000,
                channels=1,
                aec3=use_aec3,
                agc2=use_agc2,
                high_pass_filter=use_hpf,
                stream_delay_ms=stream_delay_ms,
                agc2_fixed_gain_db=agc2_fixed_gain_db,
                agc2_headroom_db=agc2_headroom_db,
                agc2_max_gain_db=agc2_max_gain_db,
            )
            try:
                frames: list[np.ndarray] = []
                n = len(pcm_out)
                zero_ref = np.zeros(160, dtype=np.float32)
                for off in range(0, n, 160):
                    if use_aec3:
                        if ref_pcm is not None and off < len(ref_pcm):
                            r_chunk = ref_pcm[off : off + 160]
                            if len(r_chunk) < 160:
                                r_pad = np.zeros(160, dtype=np.float32)
                                r_pad[: len(r_chunk)] = r_chunk
                                ap.analyze_render(r_pad)
                            else:
                                ap.analyze_render(r_chunk)
                        else:
                            ap.analyze_render(zero_ref)
                    chunk = pcm_out[off : off + 160]
                    if len(chunk) < 160:
                        padded = np.zeros(160, dtype=np.float32)
                        padded[: len(chunk)] = chunk
                        proc = np.asarray(ap.process_capture(padded), dtype=np.float32)[: len(chunk)]
                    else:
                        proc = np.asarray(ap.process_capture(chunk), dtype=np.float32)
                    frames.append(proc)
                pcm_out = np.concatenate(frames) if frames else pcm_out
            finally:
                ap.close()
            if use_hpf:
                applied.append("HPF")
            if use_aec3:
                applied.append("AEC3")
            if use_agc2:
                applied.append("AGC2")

        if use_gtcrn:
            with MANAGER._lock:
                den_inst = MANAGER.denoiser
            if den_inst is None:
                den_path = MODELS_DIR / "gtcrn_streaming.safetensors"
                if not den_path.is_file():
                    raise HTTPException(status_code=404, detail="gtcrn_streaming.safetensors not found in data/models/")
                temp_den = avf.Denoiser(den_path)
                den_inst = temp_den
            t_den = time.perf_counter()
            pcm_out = np.asarray(den_inst.denoise_offline(pcm_out).samples, dtype=np.float32)
            if temp_den is None:
                MANAGER.record_use("denoiser", (time.perf_counter() - t_den) * 1000.0)
            applied.append("GTCRN")

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_rms_db, out_peak_db = _dbfs(pcm_out)

        vad_speech = None
        if use_vad:
            with MANAGER._lock:
                vad_inst = MANAGER.vad
            if vad_inst is None:
                vad_path = MODELS_DIR / "ggml-silero-v6.2.0.bin"
                if vad_path.is_file():
                    temp_vad = avf.VAD(vad_path, threshold=vad_threshold)
                    vad_inst = temp_vad
            if vad_inst is not None:
                vad_inst.reset()
                vad_speech = vad_inst.detect(pcm_out)

        stt_text = None
        stt_lang = None
        stt_metrics = None
        raw_stt_text = None
        raw_stt_lang = None
        raw_stt_metrics = None
        if run_stt:
            with MANAGER._lock:
                stt_inst = MANAGER.stt
            if stt_inst is None:
                stt_path = _resolve_model("stt", stt_model)
                if stt_path is None or not (stt_path.is_file() or _is_balbal_stt(stt_path)):
                    raise HTTPException(status_code=404, detail=f"STT model not found: {stt_model}")
                if _is_balbal_stt(stt_path):
                    temp_stt = BalbalAsrEngine(model=stt_path)
                elif _is_qwen_stt(stt_path):
                    temp_stt = QwenAsrEngine(model=stt_path, backend=backend, ctx_size=qwen_ctx_size)
                else:
                    temp_stt = avf.STT(model=stt_path, language=language, backend=backend)
                stt_inst = temp_stt

            def _exec_stt(samples: np.ndarray) -> tuple[str, str]:
                if isinstance(stt_inst, BalbalAsrEngine):
                    return stt_inst.transcribe(samples, itn=balbal_itn, temperature=balbal_temperature, blank_bias=balbal_blank_bias)
                if isinstance(stt_inst, QwenAsrEngine):
                    return stt_inst.transcribe(samples, language=language, context=qwen_context, max_tokens=qwen_max_tokens, top_p=qwen_top_p)
                r = stt_inst.transcribe(samples)
                return r.text.strip(), r.language

            t_stt = time.perf_counter()
            stt_text, stt_lang = _exec_stt(pcm_out)
            if temp_stt is None:
                MANAGER.record_use("stt", (time.perf_counter() - t_stt) * 1000.0)
            if reference_text.strip():
                stt_metrics = _wer_cer(reference_text, stt_text)
            if compare_raw_stt and applied:
                raw_stt_text, raw_stt_lang = _exec_stt(pcm_in)
                if reference_text.strip():
                    raw_stt_metrics = _wer_cer(reference_text, raw_stt_text)

        return {
            "audio_sec": round(len(pcm_in) / 16000.0, 3),
            "wall_ms": wall_ms,
            "applied": applied,
            "in_rms_db": in_rms_db,
            "in_peak_db": in_peak_db,
            "out_rms_db": out_rms_db,
            "out_peak_db": out_peak_db,
            "vad_speech": vad_speech,
            "stt_text": stt_text,
            "stt_lang": stt_lang,
            "stt_metrics": stt_metrics,
            "raw_stt_text": raw_stt_text,
            "raw_stt_lang": raw_stt_lang,
            "raw_stt_metrics": raw_stt_metrics,
            "input_wav_base64": base64.b64encode(_encode_wav_bytes(pcm_in, 16000)).decode("ascii"),
            "output_wav_base64": base64.b64encode(_encode_wav_bytes(pcm_out, 16000)).decode("ascii"),
        }
    finally:
        if temp_den is not None:
            temp_den.close()
        if temp_vad is not None:
            temp_vad.close()
        if temp_stt is not None:
            temp_stt.close()


@app.post("/api/audio-lab-bench")
async def api_audio_lab_bench(
    file: UploadFile = File(...),
    models_json: str = Form("[]"),
    presets_json: str = Form('["RAW","HPF+AGC2+GTCRN"]'),
    modes_json: str = Form('["Normal","Live"]'),
    reference_text: str = Form(""),
    language: str = Form("tr"),
    backend: str = Form("auto"),
    stt_stream_mode: str = Form("auto"),
    step_ms: int = Form(0),
    end_silence_ms: int = Form(800),
    pre_roll_ms: int = Form(350),
    vad_threshold: float = Form(0.5),
    agc2_fixed_gain_db: float = Form(0.0),
    agc2_headroom_db: float = Form(6.0),
    agc2_max_gain_db: float = Form(30.0),
    qwen_context: str = Form(""),
    qwen_max_tokens: int = Form(256),
    qwen_top_p: float = Form(0.95),
    qwen_ctx_size: int = Form(4096),
    balbal_itn: bool = Form(True),
    balbal_temperature: float = Form(1.0),
    balbal_blank_bias: float = Form(0.0),
) -> dict[str, Any]:
    """Run sequential multi-model x multi-DSP x Normal/Live benchmark on one WAV and rank by WER/accuracy."""
    raw = await file.read()
    pcm_in, _ = _decode_wav_16k(raw)
    audio_sec = round(len(pcm_in) / 16000.0, 3)
    in_rms_db, in_peak_db = _dbfs(pcm_in)

    selected_models: list[str] = [str(x) for x in json.loads(models_json or "[]") if str(x).strip()]
    if not selected_models:
        selected_models = ["auto"]
    selected_presets: list[str] = [str(x) for x in json.loads(presets_json or "[]") if str(x).strip()]
    if not selected_presets:
        selected_presets = ["RAW"]
    selected_modes: list[str] = [str(x) for x in json.loads(modes_json or "[]") if str(x).strip()]
    if not selected_modes:
        selected_modes = ["Normal"]

    temp_den: avf.Denoiser | None = None
    temp_vad: avf.VAD | None = None
    try:
        with MANAGER._lock:
            den_inst = MANAGER.denoiser
            vad_inst = MANAGER.vad
        if den_inst is None and any("GTCRN" in p.upper() for p in selected_presets):
            dp = MODELS_DIR / "gtcrn_streaming.safetensors"
            if dp.is_file():
                temp_den = avf.Denoiser(dp)
                den_inst = temp_den
        if vad_inst is None:
            vp = MODELS_DIR / "ggml-silero-v6.2.0.bin"
            if vp.is_file():
                temp_vad = avf.VAD(vp, threshold=vad_threshold)
                vad_inst = temp_vad

        preset_audio: dict[str, np.ndarray] = {}
        preset_stats: list[dict[str, Any]] = []
        for p_name in selected_presets:
            tokens = {t.strip().upper() for t in p_name.split("+") if t.strip()}
            u_hpf = "HPF" in tokens
            u_agc2 = "AGC2" in tokens
            u_gtcrn = "GTCRN" in tokens
            t_d = time.perf_counter()
            pcm_p = np.ascontiguousarray(pcm_in, dtype=np.float32).copy()
            if u_hpf or u_agc2:
                ap = avf.AudioProcessor(
                    sample_rate=16000,
                    channels=1,
                    aec3=False,
                    agc2=u_agc2,
                    high_pass_filter=u_hpf,
                    agc2_fixed_gain_db=agc2_fixed_gain_db,
                    agc2_headroom_db=agc2_headroom_db,
                    agc2_max_gain_db=agc2_max_gain_db,
                )
                try:
                    frames = []
                    for off in range(0, len(pcm_p), 160):
                        ch = pcm_p[off : off + 160]
                        if len(ch) < 160:
                            pad = np.zeros(160, dtype=np.float32)
                            pad[: len(ch)] = ch
                            frames.append(np.asarray(ap.process_capture(pad), dtype=np.float32)[: len(ch)])
                        else:
                            frames.append(np.asarray(ap.process_capture(ch), dtype=np.float32))
                    pcm_p = np.concatenate(frames) if frames else pcm_p
                finally:
                    ap.close()
            if u_gtcrn and den_inst is not None:
                pcm_p = np.asarray(den_inst.denoise_offline(pcm_p).samples, dtype=np.float32)
            dsp_ms = round((time.perf_counter() - t_d) * 1000.0, 2)
            o_rms, o_peak = _dbfs(pcm_p)
            v_spk = None
            if vad_inst is not None:
                vad_inst.reset()
                v_spk = vad_inst.detect(pcm_p)
            preset_audio[p_name] = pcm_p
            preset_stats.append({
                "preset": p_name,
                "dsp_ms": dsp_ms,
                "out_rms_db": o_rms,
                "out_peak_db": o_peak,
                "vad_speech": v_spk,
            })

        results: list[dict[str, Any]] = []
        has_ref = bool(reference_text.strip())
        vad_path = _resolve_model("vad", "auto")
        run_normal = any(m.lower() == "normal" for m in selected_modes)
        run_live = any(m.lower() == "live" for m in selected_modes)

        def _append_row(
            model_name: str,
            preset_name: str,
            mode_label: str,
            act_be: str,
            load_ms: float,
            stt_ms: float,
            det_lang: str,
            txt: str,
            partials: int = 0,
        ) -> None:
            rtf = round((stt_ms / 1000.0) / max(audio_sec, 1e-6), 4)
            row: dict[str, Any] = {
                "model": model_name,
                "preset": preset_name,
                "mode": mode_label,
                "active_backend": act_be,
                "load_ms": load_ms,
                "stt_ms": stt_ms,
                "rtf": rtf,
                "lang": det_lang,
                "text": txt,
                "partials": partials,
                "error": None,
            }
            if has_ref:
                m_wer = _wer_cer(reference_text, txt)
                row.update({
                    **m_wer,
                    "accuracy_pct": round(max(0.0, 100.0 - m_wer["wer_pct"]), 2),
                })
            results.append(row)

        for m_name in selected_models:
            stt_path = _resolve_model("stt", m_name)
            if stt_path is None or not (stt_path.is_file() or _is_balbal_stt(stt_path)):
                results.append({"model": m_name, "preset": "-", "mode": "-", "error": f"Model not found: {m_name}"})
                continue

            if run_normal:
                t_ld = time.perf_counter()
                temp_stt: Any = None
                try:
                    if _is_balbal_stt(stt_path):
                        temp_stt = BalbalAsrEngine(model=stt_path)
                    elif _is_qwen_stt(stt_path):
                        temp_stt = QwenAsrEngine(model=stt_path, backend=backend, ctx_size=qwen_ctx_size)
                    else:
                        temp_stt = avf.STT(model=stt_path, language=language, backend=backend)
                    load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
                    act_be = getattr(temp_stt, "active_backend", "unknown")

                    for p_name in selected_presets:
                        samples = preset_audio[p_name]
                        t_s = time.perf_counter()
                        if isinstance(temp_stt, BalbalAsrEngine):
                            txt, det_lang = temp_stt.transcribe(samples, itn=balbal_itn, temperature=balbal_temperature, blank_bias=balbal_blank_bias)
                        elif isinstance(temp_stt, QwenAsrEngine):
                            txt, det_lang = temp_stt.transcribe(samples, language=language, context=qwen_context, max_tokens=qwen_max_tokens, top_p=qwen_top_p)
                        else:
                            r = temp_stt.transcribe(samples)
                            txt, det_lang = r.text.strip(), r.language
                        stt_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                        _append_row(stt_path.name, p_name, "Normal", act_be, load_ms, stt_ms, det_lang, txt)
                except Exception as exc:
                    results.append({"model": m_name, "preset": "-", "mode": "Normal", "error": str(exc)})
                finally:
                    if temp_stt is not None:
                        temp_stt.close()

            if run_live:
                for p_name in selected_presets:
                    live_sess: Any = None
                    try:
                        t_ld = time.perf_counter()
                        utts: list[str] = []
                        langs: list[str] = []
                        part_cnt = [0]
                        if _is_balbal_stt(stt_path) or _is_qwen_stt(stt_path):
                            live_sess = _BufferedLiveSttSession(
                                stt_path,
                                vad_path,
                                None,
                                {
                                    "language": language,
                                    "backend": backend,
                                    "denoise_mode": "off",
                                    "agc2": False,
                                    "high_pass_filter": False,
                                    "vad_threshold": vad_threshold,
                                    "step_ms": step_ms,
                                    "end_silence_ms": end_silence_ms,
                                    "pre_roll_ms": pre_roll_ms,
                                    "qwen_context": qwen_context,
                                    "qwen_max_tokens": qwen_max_tokens,
                                    "qwen_top_p": qwen_top_p,
                                    "qwen_ctx_size": qwen_ctx_size,
                                    "balbal_itn": balbal_itn,
                                    "balbal_temperature": balbal_temperature,
                                    "balbal_blank_bias": balbal_blank_bias,
                                },
                            )
                            act_be = getattr(live_sess.engine, "active_backend", "unknown")
                        else:
                            def _cfg_live(c: Any) -> None:
                                c.stt_stream.step_ms = int(step_ms or 0)
                                c.vad.threshold = float(vad_threshold or 0.5)
                                c.pre_roll_ms = int(pre_roll_ms or 200)

                            live_sess = avf.VoiceSession(
                                stt_model=stt_path,
                                tts_model=None,
                                vad_model=vad_path,
                                denoiser_model=None,
                                language=language,
                                backend=backend,
                                stt_stream_mode=stt_stream_mode,
                                denoise_mode="off",
                                aec3=False,
                                agc2=False,
                                audio_io=False,
                                end_silence_ms=end_silence_ms,
                                configure=_cfg_live,
                            )
                            act_be = f"{backend} ({stt_stream_mode})"
                        load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
                        live_sess.on_partial_transcript(lambda _t, _f: part_cnt.__setitem__(0, part_cnt[0] + 1))
                        live_sess.on_utterance(lambda r: (utts.append(r.text.strip()), langs.append(r.language)))
                        live_sess.start()

                        samples = preset_audio[p_name]
                        tail_pad = np.zeros(int((end_silence_ms + 300) * 16), dtype=np.float32)
                        stream_pcm = np.concatenate([samples, tail_pad])
                        t_s = time.perf_counter()
                        for off in range(0, len(stream_pcm), 512):
                            ch = stream_pcm[off : off + 512]
                            if len(ch) < 512:
                                pad = np.zeros(512, dtype=np.float32)
                                pad[: len(ch)] = ch
                                ch = pad
                            live_sess.push_capture_pcm(ch)
                        stt_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                        txt = " ".join(u for u in utts if u).strip()
                        det_lang = langs[0] if langs else language
                        _append_row(stt_path.name, p_name, "Live", act_be, load_ms, stt_ms, det_lang, txt, partials=part_cnt[0])
                    except Exception as exc:
                        results.append({"model": m_name, "preset": p_name, "mode": "Live", "error": str(exc)})
                    finally:
                        if live_sess is not None:
                            live_sess.close()

        results.sort(key=lambda r: (
            1 if r.get("error") else 0,
            r.get("wer_pct", 0.0) if has_ref else 0.0,
            r.get("stt_ms", 1e9),
        ))
        return {
            "audio_sec": audio_sec,
            "in_rms_db": in_rms_db,
            "in_peak_db": in_peak_db,
            "has_reference": has_ref,
            "preset_stats": preset_stats,
            "results": results,
        }
    finally:
        if temp_den is not None:
            temp_den.close()
        if temp_vad is not None:
            temp_vad.close()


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

    with avf.TTS(tts_path, language="en", backend="auto") as tts:
        inter_buf = tts.synthesize("Stop talking now please.")
        inter_pcm = np.asarray(inter_buf.samples, dtype=np.float32)
        if inter_buf.sample_rate != 16000:
            with avf.Resampler(inter_buf.sample_rate, 16000, 1, 1, "sinc") as r:
                inter_pcm = np.asarray(r.process(inter_pcm), dtype=np.float32)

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
            time.sleep(0.05)

            for off in range(0, len(blip_pcm) - 159, 160):
                sess.push_capture_pcm(blip_pcm[off : off + 160])
            blip_interrupted = done.is_set()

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


class _BufferedLiveSttSession:
    """Live VAD + WebRTC AP + GTCRN + external STT (Qwen3-ASR / Balbal ONNX) adapter matching VoiceSession."""

    def __init__(self, stt_path: Path, vad_path: Path | None, den_path: Path | None, cfg_d: dict[str, Any]) -> None:
        self.cfg_d = cfg_d
        self.language = str(cfg_d.get("language") or "auto")
        self.qwen_context = str(cfg_d.get("qwen_context") or "")
        self.qwen_max_tokens = int(cfg_d.get("qwen_max_tokens") or 256)
        self.qwen_top_p = float(cfg_d.get("qwen_top_p") if cfg_d.get("qwen_top_p") is not None else 0.95)
        self.temperature = float(cfg_d.get("temperature") or 0.0)
        self.balbal_itn = bool(cfg_d.get("balbal_itn", True))
        self.balbal_temperature = float(cfg_d.get("balbal_temperature") if cfg_d.get("balbal_temperature") is not None else 1.0)
        self.balbal_blank_bias = float(cfg_d.get("balbal_blank_bias") or 0.0)
        self.step_ms = max(400, int(cfg_d.get("step_ms") or 1200))
        self.end_silence_ms = max(200, int(cfg_d.get("end_silence_ms") or 800))
        self.pre_roll_samples = max(0, int(cfg_d.get("pre_roll_ms") or 350)) * 16
        self.den_mode = str(cfg_d.get("denoise_mode") or "off")

        if _is_balbal_stt(stt_path):
            with MANAGER._lock:
                existing = MANAGER.stt if (isinstance(MANAGER.stt, BalbalAsrEngine) and MANAGER.stt.model_path == stt_path) else None
            self._owns_engine = existing is None
            self.engine: Any = existing or BalbalAsrEngine(model=stt_path, threads=int(cfg_d.get("threads") or 0))
        else:
            with MANAGER._lock:
                existing = MANAGER.stt if (isinstance(MANAGER.stt, QwenAsrEngine) and MANAGER.stt.model_path == stt_path) else None
            self._owns_engine = existing is None
            self.engine = existing or QwenAsrEngine(
                model=stt_path,
                backend=str(cfg_d.get("backend") or "auto"),
                threads=int(cfg_d.get("threads") or 0),
                ctx_size=int(cfg_d.get("qwen_ctx_size") or 4096),
            )
        self.vad = avf.VAD(vad_path, threshold=float(cfg_d.get("vad_threshold") or 0.35)) if vad_path else None
        self.denoiser = avf.Denoiser(den_path) if (den_path and self.den_mode != "off") else None
        use_agc2 = bool(cfg_d.get("agc2", True))
        use_hpf = bool(cfg_d.get("high_pass_filter", True))
        self.ap = avf.AudioProcessor(
            sample_rate=16000,
            channels=1,
            aec3=False,
            agc2=use_agc2,
            high_pass_filter=use_hpf,
            agc2_fixed_gain_db=float(cfg_d.get("agc2_fixed_gain_db") or 0.0),
            agc2_headroom_db=float(cfg_d.get("agc2_headroom_db") or 6.0),
            agc2_max_gain_db=float(cfg_d.get("agc2_max_gain_db") or 30.0),
        ) if (use_agc2 or use_hpf) else None

        self._speech_cb: Any = None
        self._partial_cb: Any = None
        self._utt_cb: Any = None
        self._fifo = np.zeros(0, dtype=np.float32)
        self._pre_roll = np.zeros(0, dtype=np.float32)
        self._utt_buf: list[np.ndarray] = []
        self._in_speech = False
        self._silence_ms = 0
        self._since_step_ms = 0
        self._silent_frames = 0
        self.last_vad_prob = 0.0

    def on_speech_state(self, cb: Any) -> None:
        self._speech_cb = cb

    def on_partial_transcript(self, cb: Any) -> None:
        self._partial_cb = cb

    def on_utterance(self, cb: Any) -> None:
        self._utt_cb = cb

    def start(self) -> None:
        pass

    def interrupt(self) -> None:
        pass

    def _run_stt(self, full: np.ndarray) -> tuple[str, str]:
        if isinstance(self.engine, BalbalAsrEngine):
            return self.engine.transcribe(full, itn=self.balbal_itn, temperature=self.balbal_temperature, blank_bias=self.balbal_blank_bias)
        return self.engine.transcribe(full, self.language, self.qwen_context, self.qwen_max_tokens, self.temperature, self.qwen_top_p)

    def push_capture_pcm(self, pcm: np.ndarray) -> None:
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.size == 0:
            return
        if self.ap is not None:
            outs = []
            for off in range(0, len(arr) - 159, 160):
                outs.append(np.asarray(self.ap.process_capture(arr[off : off + 160]), dtype=np.float32))
            if outs:
                arr = np.concatenate(outs)
        if self.denoiser is not None:
            arr = np.asarray(self.denoiser.process_pcm(arr), dtype=np.float32)
        self._fifo = np.concatenate([self._fifo, arr])
        while len(self._fifo) >= 512:
            win = self._fifo[:512]
            self._fifo = self._fifo[512:]
            is_speech = True
            if self.vad is not None:
                is_speech = self.vad.detect(win)
                self.last_vad_prob = float(self.vad._lib.avf_vad_last_prob(self.vad._handle))
            if is_speech:
                self._silent_frames = 0
                if not self._in_speech:
                    self._in_speech = True
                    self._silence_ms = 0
                    self._since_step_ms = 0
                    self._utt_buf = [self._pre_roll] if len(self._pre_roll) > 0 else []
                    if self._speech_cb:
                        self._speech_cb(True)
                self._utt_buf.append(win)
                self._since_step_ms += 32
                if self._since_step_ms >= self.step_ms:
                    self._since_step_ms = 0
                    full = np.concatenate(self._utt_buf)
                    if len(full) >= 12800 and self._partial_cb:
                        txt, _ = self._run_stt(full)
                        self._partial_cb(txt, False)
            elif self._in_speech:
                self._utt_buf.append(win)
                self._silence_ms += 32
                if self._silence_ms >= self.end_silence_ms:
                    self._in_speech = False
                    self._silence_ms = 0
                    if self._speech_cb:
                        self._speech_cb(False)
                    full = np.concatenate(self._utt_buf) if self._utt_buf else np.zeros(0, dtype=np.float32)
                    self._utt_buf = []
                    if len(full) >= 4800:
                        txt, lang = self._run_stt(full)
                        if self._utt_cb:
                            self._utt_cb(avf.SttResult(text=txt, language=lang, segments=[]))
                    if self.vad is not None:
                        self.vad.reset()
            else:
                if self.pre_roll_samples > 0:
                    self._pre_roll = np.concatenate([self._pre_roll, win])[-self.pre_roll_samples :]
                self._silent_frames += 1
                if self.vad is not None and self._silent_frames >= 50:
                    self.vad.reset()
                    self._silent_frames = 0

    def close(self) -> None:
        if self.ap is not None:
            self.ap.close()
        if self.denoiser is not None:
            self.denoiser.close()
        if self.vad is not None:
            self.vad.close()
        if self._owns_engine:
            self.engine.close()


@app.websocket("/ws/duplex")
async def ws_duplex(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    session: avf.VoiceSession | None = None
    speaking_lock = threading.Lock()
    tts_active = False
    pcm_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=128)
    pcm_worker_thread: threading.Thread | None = None

    def _stop_pcm_worker() -> None:
        nonlocal pcm_worker_thread
        if pcm_worker_thread is not None:
            while not pcm_queue.empty():
                try:
                    pcm_queue.get_nowait()
                except queue.Empty:
                    break
            pcm_queue.put(None)
            pcm_worker_thread.join()
            pcm_worker_thread = None

    async def _close_active_session() -> None:
        nonlocal session
        s = session
        session = None
        def _teardown() -> None:
            _stop_pcm_worker()
            if s is not None:
                s.close()
        await asyncio.to_thread(_teardown)

    def _start_pcm_worker(active_session: avf.VoiceSession) -> None:
        nonlocal pcm_worker_thread
        _stop_pcm_worker()

        def _worker() -> None:
            last_vad_emit = 0.0
            while True:
                item = pcm_queue.get()
                if item is None:
                    break
                batch = [item]
                stop_after = False
                while not pcm_queue.empty():
                    try:
                        nxt = pcm_queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop_after = True
                        break
                    batch.append(nxt)
                try:
                    merged = batch[0] if len(batch) == 1 else np.concatenate(batch)
                    active_session.push_capture_pcm(merged)
                    now = time.monotonic()
                    if now - last_vad_emit >= 0.10:
                        last_vad_emit = now
                        send_evt({"type": "vad_level", "prob": round(active_session.last_vad_prob, 3)})
                except Exception:
                    pass
                if stop_after:
                    break

        pcm_worker_thread = threading.Thread(target=_worker, daemon=True)
        pcm_worker_thread.start()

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
            if msg.get("type") == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"] is not None:
                if session is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.float32).copy()
                    if pcm_queue.full():
                        try:
                            pcm_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        pcm_queue.put_nowait(pcm)
                    except queue.Full:
                        pass
                continue

            if "text" not in msg or msg["text"] is None:
                continue
            data = json.loads(msg["text"])
            cmd = data.get("cmd")

            if cmd == "start":
                await _close_active_session()

                t_start = time.perf_counter()
                cfg_d = data.get("config") or {}
                duplex_mode = str(cfg_d.get("duplex_mode") or "echo")
                llm_url = str(cfg_d.get("llm_url") or "").strip()
                audio_io = bool(cfg_d.get("audio_io", True))
                stt_stream_mode = str(cfg_d.get("stt_stream_mode") or "auto")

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
                    c.stt_stream.max_window_ms = int(cfg_d.get("max_window_ms") or 15000)
                    c.stt_stream.align_att_tail_frames = int(cfg_d.get("align_att_tail_frames") or 0)

                    c.tts.steps = int(cfg_d.get("tts_steps") or 0)
                    c.tts.speed = float(cfg_d.get("tts_speed") or 0.0)
                    c.tts.seed = int(cfg_d.get("tts_seed") if cfg_d.get("tts_seed") is not None else 42)
                    c.tts.stream_chunk_tokens = int(cfg_d.get("stream_chunk_tokens") if cfg_d.get("stream_chunk_tokens") is not None else 80)
                    c.tts.stream_first_chunk_tokens = int(cfg_d.get("stream_first_chunk_tokens") if cfg_d.get("stream_first_chunk_tokens") is not None else 45)
                    c.tts.stream_min_chunk_tokens = int(cfg_d.get("stream_min_chunk_tokens") if cfg_d.get("stream_min_chunk_tokens") is not None else 30)
                    c.tts.stream_chunk_tolerance_pct = int(cfg_d.get("stream_chunk_tolerance_pct") if cfg_d.get("stream_chunk_tolerance_pct") is not None else 20)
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
                    c.audio_stream.capture_device_index = int(cfg_d.get("capture_device_index") if cfg_d.get("capture_device_index") is not None else -1)
                    c.audio_stream.playback_device_index = int(cfg_d.get("playback_device_index") if cfg_d.get("playback_device_index") is not None else -1)
                    c.pre_roll_ms = int(cfg_d.get("pre_roll_ms") or 200)

                if _is_qwen_stt(stt_path) or _is_balbal_stt(stt_path):
                    session = _BufferedLiveSttSession(stt_path, vad_path, den_path, cfg_d)
                else:
                    session = avf.VoiceSession(
                        stt_model=stt_path,
                        tts_model=tts_path,
                        vad_model=vad_path,
                        denoiser_model=den_path,
                        language=str(cfg_d.get("language") or "auto"),
                        backend=str(cfg_d.get("backend") or "auto"),
                        stt_stream_mode=stt_stream_mode,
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

                partial_state = {"step": 0, "last_t": time.perf_counter()}

                def _on_speech(spk: bool) -> None:
                    send_evt({"type": "speech_state", "speaking": spk, "tts_active": tts_active})

                def _on_partial(txt: str, is_fin: bool) -> None:
                    now_t = time.perf_counter()
                    step_elapsed_ms = round((now_t - partial_state["last_t"]) * 1000.0, 2)
                    partial_state["last_t"] = now_t
                    partial_state["step"] += 1
                    send_evt({
                        "type": "partial",
                        "text": txt,
                        "is_final": is_fin,
                        "step": partial_state["step"],
                        "step_elapsed_ms": step_elapsed_ms,
                        "stream_mode": stt_stream_mode,
                    })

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
                _start_pcm_worker(session)
                init_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                send_evt({
                    "type": "status",
                    "state": "running",
                    "duplex_mode": duplex_mode,
                    "audio_io": audio_io,
                    "stt_stream_mode": stt_stream_mode,
                    "init_ms": init_ms,
                })

            elif cmd == "speak" and session is not None:
                threading.Thread(target=_speak_async, args=(str(data.get("text") or ""),), daemon=True).start()

            elif cmd == "interrupt" and session is not None:
                session.interrupt()
                send_evt({"type": "barge_in", "source": "manual"})

            elif cmd == "stop":
                await _close_active_session()
                send_evt({"type": "status", "state": "stopped"})

    except WebSocketDisconnect:
        pass
    finally:
        await _close_active_session()


if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = WEB_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
