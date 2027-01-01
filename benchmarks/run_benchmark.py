#!/usr/bin/env python3
"""AssistVoxFlow configurable hardware & model benchmark suite (v2)."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import os
import platform
import re
import statistics
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent


def _resolve_voxflow_root() -> Path:
    for env_var in ("ASSISTVOXFLOW_ROOT", "ASSISTFLOW_VOXFLOW_ROOT"):
        val = os.environ.get(env_var)
        if val and Path(val).exists():
            return Path(val).resolve()
    local_root = BENCH_ROOT.parent
    if (local_root / "bindings" / "python" / "src" / "__init__.py").exists():
        return local_root.resolve()
    for candidate in (
        local_root.parent / "assistvoxflow",
        local_root.parent / "local-voice-runtime",
        local_root.parent.parent.parent / "local-voice-runtime",
    ):
        if (candidate / "bindings" / "python" / "src" / "__init__.py").exists():
            return candidate.resolve()
    return local_root


ROOT = _resolve_voxflow_root()
_PKG_SRC = ROOT / "bindings" / "python" / "src"
if (_PKG_SRC / "__init__.py").exists():
    _SPEC = importlib.util.spec_from_file_location(
        "assistvoxflow", _PKG_SRC / "__init__.py", submodule_search_locations=[str(_PKG_SRC)]
    )
    assert _SPEC and _SPEC.loader
    avf = importlib.util.module_from_spec(_SPEC)
    sys.modules["assistvoxflow"] = avf
    _SPEC.loader.exec_module(avf)
else:
    import assistvoxflow as avf

MODELS_DIR = Path(os.environ.get("ASSISTFLOW_MODELS_DIR") or (ROOT / "data" / "models"))
AUDIO_DIR = Path(os.environ.get("ASSISTFLOW_BENCH_AUDIO_DIR") or (BENCH_ROOT / "data"))
REPORTS_DIR = Path(os.environ.get("ASSISTFLOW_REPORTS_DIR") or (BENCH_ROOT / "reports"))

EN_TEXT = "AssistVoxFlow is an offline real time voice runtime with hardware acceleration."
TR_TEXT = "Merhaba, ben yerel sesli asistan altyapısı AssistVoxFlow. Bugün hava çok güzel."


def normalize_text(text: str, language: str = "") -> str:
    text = unicodedata.normalize("NFC", text)
    if language.lower().replace("_", "-").partition("-")[0] == "tr":
        text = text.translate(str.maketrans({"I": "ı", "İ": "i"}))
    cleaned = re.sub(r"[^\w\s]", " ", text.casefold(), flags=re.UNICODE)
    return " ".join(cleaned.split())


def similarity(ref: str, hyp: str, language: str = "") -> float:
    return round(difflib.SequenceMatcher(None, normalize_text(ref, language), normalize_text(hyp, language)).ratio(), 4)


def edit_distance(a, b) -> int:
    if len(b) > len(a):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, right in enumerate(b, 1):
            row[j], diagonal = min(row[j] + 1, row[j - 1] + 1, diagonal + (left != right)), row[j]
    return row[-1]


def error_rates(reference: str, hypothesis: str, language: str) -> dict:
    ref = normalize_text(reference, language).split()
    hyp = normalize_text(hypothesis, language).split()
    ref_chars, hyp_chars = "".join(ref), "".join(hyp)
    words, chars = edit_distance(ref, hyp), edit_distance(ref_chars, hyp_chars)
    return {"word_errors": words, "reference_words": len(ref),
            "character_errors": chars, "reference_characters": len(ref_chars),
            "wer": round(words / len(ref), 6) if ref else None,
            "cer": round(chars / len(ref_chars), 6) if ref_chars else None}


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    return {
        "count": len(s),
        "stdev": round(statistics.stdev(s), 2) if len(s) > 1 else 0.0,
        "min": round(s[0], 2),
        "mean": round(statistics.fmean(s), 2),
        "p50": percentile(s, 50.0),
        "p95": percentile(s, 95.0),
        "max": round(s[-1], 2),
    }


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
        "audio_devices": {
            "capture_count": len(cap_audio),
            "playback_count": len(play_audio),
            "default_capture": next((a.name for a in cap_audio if a.is_default), None),
            "default_playback": next((a.name for a in play_audio if a.is_default), None),
        },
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
    }


def resolve_model_candidates(kind: str, requested: list[str]) -> list[tuple[str, Path]]:
    if requested and requested != ["auto"]:
        out: list[tuple[str, Path]] = []
        reg = avf.ModelRegistry()
        for item in requested:
            p = Path(item)
            if p.is_file():
                out.append((p.stem, p))
                continue
            direct = MODELS_DIR / item
            if direct.is_file():
                out.append((direct.stem, direct))
                continue
            try:
                spec = reg.resolve(kind, item)
                out.append((spec.stem if hasattr(spec, "stem") else Path(spec).stem, Path(spec)))
            except Exception as exc:
                print(f"[WARN] Could not resolve {kind} model '{item}': {exc}", file=sys.stderr)
        return out

    if kind == "tts":
        candidates = sorted(MODELS_DIR.glob("supertonic-*.gguf"))
        return [(p.stem, p) for p in candidates if p.is_file()]
    if kind == "stt":
        candidates = sorted(list(MODELS_DIR.glob("ggml-*.bin")) + list(MODELS_DIR.glob("balbal-*.gguf")))
        # Skip Silero VAD .bin files
        return [(p.stem, p) for p in candidates if p.is_file() and "silero" not in p.name.lower()]
    return []


def ensure_test_audio_16k(custom_wav: str | None) -> tuple[np.ndarray, np.ndarray]:
    if custom_wav:
        wav = avf.load_audio(custom_wav, sample_rate=16000, channels=1).samples
        return wav, wav
    en_wav = AUDIO_DIR / "bench_en_16k.wav"
    tr_wav = AUDIO_DIR / "bench_tr_16k.wav"
    if en_wav.is_file() and tr_wav.is_file():
        return (
            avf.load_audio(en_wav, sample_rate=16000, channels=1).samples,
            avf.load_audio(tr_wav, sample_rate=16000, channels=1).samples,
        )
    # Synthesize fallback reference audio using Supertonic if available
    tts_cands = resolve_model_candidates("tts", ["auto"])
    if tts_cands:
        _, mpath = tts_cands[0]
        with avf.TTS(model=str(mpath), language="en", voice="F1", steps=5, prewarm=False) as tts:
            res_en = tts.synthesize(EN_TEXT)
        with avf.TTS(model=str(mpath), language="tr", voice="F1", steps=5, prewarm=False) as tts_tr:
            res_tr = tts_tr.synthesize(TR_TEXT)
        with avf.Resampler(res_en.sample_rate, 16000, 1, 1, quality="sinc") as rs:
            pcm_en = np.concatenate((rs.process(res_en.samples), rs.flush()))
            pcm_tr = np.concatenate((rs.process(res_tr.samples), rs.flush()))
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        avf.save_wav(en_wav, pcm_en, 16000, 1)
        avf.save_wav(tr_wav, pcm_tr, 16000, 1)
        return pcm_en, pcm_tr
    # Deterministic speech-like sine fallback
    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sine = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return sine, sine


def bench_tts(args: argparse.Namespace) -> list[dict]:
    models = resolve_model_candidates("tts", args.tts_models)
    input_text = args.tts_text_file.read_text(encoding="utf-8").strip() if args.tts_text_file else (
        TR_TEXT if args.tts_lang.lower() == "tr" else EN_TEXT
    )
    if not input_text:
        raise ValueError("TTS input text is empty")
    results: list[dict] = []
    for label, mpath in models:
        for backend in args.backends:
            t0 = time.perf_counter()
            with avf.TTS(
                model=str(mpath),
                voice=args.tts_voice,
                language=args.tts_lang,
                steps=args.tts_steps,
                speed=args.tts_speed,
                backend=backend,
                device_index=args.device_index,
                threads=args.threads,
                stream_chunk_tokens=args.tts_stream_chunk_tokens,
                prewarm=args.tts_prewarm,
            ) as tts:
                cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                active_be = tts.active_backend

                for _ in range(args.warmup):
                    _ = tts.synthesize(input_text)

                batch_ms: list[float] = []
                audio_dur_s = 0.0
                sample_rate = 44100
                for _ in range(args.runs):
                    t1 = time.perf_counter()
                    res = tts.synthesize(input_text)
                    batch_ms.append((time.perf_counter() - t1) * 1000.0)
                    audio_dur_s = res.duration_s
                    sample_rate = res.sample_rate

                ttfa_ms_list: list[float] = []
                stream_total_ms_list: list[float] = []
                max_gap_ms_list: list[float] = []
                max_boundary_jump: list[float] = []
                stream_chunks = 0
                for _ in range(args.runs):
                    ts0 = time.perf_counter()
                    ttfa = None
                    previous_arrival = None
                    previous_sample = None
                    max_gap = 0.0
                    max_jump = 0.0
                    cnt = 0
                    for chunk in tts.stream(input_text):
                        if not chunk.samples.size:
                            continue
                        arrival = time.perf_counter()
                        if ttfa is None:
                            ttfa = (arrival - ts0) * 1000.0
                        if previous_arrival is not None:
                            max_gap = max(max_gap, (arrival - previous_arrival) * 1000.0)
                            max_jump = max(max_jump, abs(float(chunk.samples[0]) - previous_sample))
                        previous_arrival = arrival
                        previous_sample = float(chunk.samples[-1])
                        cnt += 1
                    stream_total_ms_list.append((time.perf_counter() - ts0) * 1000.0)
                    if ttfa is not None:
                        ttfa_ms_list.append(ttfa)
                    if cnt > 1:
                        max_gap_ms_list.append(max_gap)
                        max_boundary_jump.append(max_jump)
                    stream_chunks = cnt

                batch_stats = summarize_latencies(batch_ms)
                rtf = round((batch_stats["mean"] / 1000.0) / max(audio_dur_s, 1e-6), 4)
                entry = {
                    "model": label,
                    "backend_requested": backend,
                    "backend_active": active_be,
                    "language": args.tts_lang,
                    "input_text": input_text,
                    "voice": args.tts_voice,
                    "steps": args.tts_steps,
                    "speed": args.tts_speed,
                    "sample_rate": sample_rate,
                    "audio_duration_s": round(audio_dur_s, 3),
                    "cold_load_ms": cold_load_ms,
                    "batch_latency_ms": batch_stats,
                    "batch_rtf": rtf,
                    "stream_ttfa_ms": summarize_latencies(ttfa_ms_list) if ttfa_ms_list else None,
                    "stream_total_ms": summarize_latencies(stream_total_ms_list),
                    "stream_chunks": stream_chunks,
                    "stream_max_inter_chunk_ms": summarize_latencies(max_gap_ms_list) if max_gap_ms_list else None,
                    "stream_max_boundary_sample_step": max(max_boundary_jump, default=None),
                }
                results.append(entry)
                print(
                    f"[TTS] {label} | {active_be} | mean={batch_stats['mean']} ms "
                    f"(p95={batch_stats['p95']} ms, rtf={rtf}x) | ttfa={entry['stream_ttfa_ms']['mean'] if entry['stream_ttfa_ms'] else 'n/a'} ms",
                    flush=True,
                )
    return results


def bench_stt(args: argparse.Namespace, pcm_en: np.ndarray, pcm_tr: np.ndarray,
              reference: str | None = None, case_id: str | None = None,
              reference_language: str | None = None) -> list[dict]:
    models = resolve_model_candidates("stt", args.stt_models)
    results: list[dict] = []
    input_hashes: dict[bool, str] = {}
    for label, mpath in models:
        is_balbal = mpath.name.startswith("balbal-") and mpath.suffix == ".gguf"
        lang = args.stt_lang if args.stt_lang != "auto" or case_id is not None else ("tr" if is_balbal else "en")
        use_turkish_audio = lang == "tr"
        pcm = pcm_tr if use_turkish_audio else pcm_en
        if use_turkish_audio not in input_hashes:
            input_hashes[use_turkish_audio] = hashlib.sha256(np.ascontiguousarray(pcm)).hexdigest()
        ref = reference if args.audio_file else (TR_TEXT if lang == "tr" else EN_TEXT)
        scoring_language = reference_language or lang
        audio_dur_s = float(pcm.size) / 16000.0
        whisper_opts = avf.WhisperOptions(flash_attn=args.stt_flash_attn, beam_size=args.stt_beam_size) if not is_balbal else None

        for backend in args.backends:
            t0 = time.perf_counter()
            with avf.STT(
                model=str(mpath),
                language=lang,
                backend=backend,
                device_index=args.device_index,
                threads=args.threads,
                temperature=args.stt_temperature,
                whisper=whisper_opts,
                balbal=avf.BalbalOptions(turkish_prefix_search=args.balbal_turkish_prefix_search) if is_balbal else None,
            ) as stt:
                cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                active_be = stt.active_backend
                eng_name = stt.engine_name

                for _ in range(args.warmup):
                    _ = stt.transcribe(pcm)

                lat_ms: list[float] = []
                cpu_ms: list[float] = []
                last_text = ""
                for _ in range(args.runs):
                    t1 = time.perf_counter()
                    cpu_start = time.process_time()
                    res = stt.transcribe(pcm)
                    cpu_ms.append((time.process_time() - cpu_start) * 1000.0)
                    lat_ms.append((time.perf_counter() - t1) * 1000.0)
                    last_text = res.text

                stats = summarize_latencies(lat_ms)
                rtf = round((stats["mean"] / 1000.0) / max(audio_dur_s, 1e-6), 4)
                sim = similarity(ref, last_text, scoring_language) if ref is not None else None
                entry = {
                    "model": label,
                    "engine": eng_name,
                    "backend_requested": backend,
                    "backend_active": active_be,
                    "language": lang,
                    "reference_language": scoring_language,
                    "input_pcm_sha256": input_hashes[use_turkish_audio],
                    "decoder_options": {
                        "temperature": args.stt_temperature,
                        "flash_attn": args.stt_flash_attn if not is_balbal else None,
                        "beam_size": args.stt_beam_size if not is_balbal else None,
                        **({"turkish_prefix_search": True} if is_balbal and args.balbal_turkish_prefix_search else {}),
                    },
                    "audio_duration_s": round(audio_dur_s, 3),
                    "cold_load_ms": cold_load_ms,
                    "latency_ms": stats,
                    "cpu_time_ms": summarize_latencies(cpu_ms),
                    "rtf": rtf,
                    "similarity": sim,
                    "case_id": case_id,
                    "error_rates": error_rates(ref, last_text, scoring_language) if ref is not None else None,
                    "text": last_text,
                }
                results.append(entry)
                print(
                    f"[STT] {label} ({eng_name}) | {active_be} | mean={stats['mean']} ms "
                    f"(p95={stats['p95']} ms, rtf={rtf}x) | sim={sim if sim is not None else 'n/a'}",
                    flush=True,
                )
    return results


def bench_stt_corpus(args: argparse.Namespace) -> list[dict]:
    results: list[dict] = []
    with args.stt_corpus.open(encoding="utf-8") as manifest:
        for number, line in enumerate(manifest, 1):
            if not line.strip():
                continue
            case = json.loads(line)
            audio = args.stt_corpus.parent / case["audio"]
            reference = case["reference"]
            language = case.get("language", args.stt_lang)
            reference_language = case.get("reference_language", language)
            if not isinstance(reference, str) or not reference.strip() or not audio.is_file():
                raise ValueError(f"Invalid corpus entry at line {number}")
            if not all(isinstance(value, str) and value.strip() for value in (language, reference_language)):
                raise ValueError(f"Invalid language at line {number}")
            case_args = argparse.Namespace(**{**vars(args), "audio_file": str(audio), "stt_lang": language})
            pcm, _ = ensure_test_audio_16k(case_args.audio_file)
            results.extend(bench_stt(case_args, pcm, pcm, reference, str(case.get("id", number)), reference_language))
    if not results:
        raise ValueError("The STT corpus produced no measurements")
    return results


def summarize_corpus(entries: list[dict]) -> list[dict]:
    groups = {}
    for entry in entries:
        key = tuple(entry[field] for field in
                    ("model", "backend_requested", "backend_active", "language", "reference_language"))
        group = groups.setdefault(key, {"cases": 0, "word_errors": 0, "reference_words": 0,
                                        "character_errors": 0, "reference_characters": 0})
        group["cases"] += 1
        for field in ("word_errors", "reference_words", "character_errors", "reference_characters"):
            group[field] += entry["error_rates"][field]
    results = []
    for (model, requested, active, language, reference_language), totals in groups.items():
        results.append({"model": model, "backend_requested": requested, "backend_active": active,
                        "language": language, "reference_language": reference_language, **totals,
                        "wer": totals["word_errors"] / totals["reference_words"] if totals["reference_words"] else None,
                        "cer": totals["character_errors"] / totals["reference_characters"] if totals["reference_characters"] else None})
    return results


def bench_vad(args: argparse.Namespace, pcm: np.ndarray) -> dict:
    with avf.VAD(threshold=args.vad_threshold, threads=max(1, args.threads or 2)) as vad:
        n_frames = pcm.size // 512
        t0 = time.perf_counter()
        speech_frames = 0
        for _ in range(args.runs):
            vad.reset()
            speech_frames = 0
            for i in range(n_frames):
                if vad.detect(pcm[i * 512 : (i + 1) * 512]):
                    speech_frames += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_run = round(total_ms / args.runs, 2)
        us_per_frame = round((total_ms * 1000.0) / max(1, n_frames * args.runs), 2)
        out = {
            "frames_per_run": n_frames,
            "speech_frames": speech_frames,
            "mean_run_ms": ms_per_run,
            "us_per_32ms_frame": us_per_frame,
        }
        print(f"[VAD] {n_frames} frames/run | mean={ms_per_run} ms | {us_per_frame} us/frame", flush=True)
        return out


def bench_denoiser(args: argparse.Namespace, pcm: np.ndarray) -> dict | None:
    try:
        with avf.Denoiser(threads=max(1, args.threads or 1)) as den:
            lat_ms: list[float] = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                _ = den.denoise_offline(pcm)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            stats = summarize_latencies(lat_ms)
            audio_dur_s = float(pcm.size) / 16000.0
            rtf = round((stats["mean"] / 1000.0) / max(audio_dur_s, 1e-6), 4)
            print(f"[Denoiser] GTCRN | mean={stats['mean']} ms (rtf={rtf}x)", flush=True)
            return {"model": "gtcrn", "audio_duration_s": round(audio_dur_s, 3), "latency_ms": stats, "rtf": rtf}
    except Exception as exc:
        print(f"[Denoiser] Skipped: {exc}", flush=True)
        return None


def bench_audio_processor(args: argparse.Namespace, pcm: np.ndarray) -> dict:
    with avf.AudioProcessor(sample_rate=16000, channels=1, aec3=True, agc2=True) as ap:
        n_frames = pcm.size // 160
        t0 = time.perf_counter()
        for _ in range(args.runs):
            ap.reset()
            for i in range(n_frames):
                frame = pcm[i * 160 : (i + 1) * 160]
                ap.analyze_render(frame)
                _ = ap.process_capture(frame)
        total_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_run = round(total_ms / args.runs, 2)
        us_per_frame = round((total_ms * 1000.0) / max(1, n_frames * args.runs), 2)
        print(f"[AudioProcessor] AEC3+AGC2 {n_frames} frames/run | mean={ms_per_run} ms | {us_per_frame} us/10ms_frame", flush=True)
        return {"frames_per_run": n_frames, "mean_run_ms": ms_per_run, "us_per_10ms_frame": us_per_frame}


def bench_session(args: argparse.Namespace, pcm: np.ndarray) -> list[dict]:
    results: list[dict] = []
    for backend in args.backends:
        t0 = time.perf_counter()
        with avf.VoiceSession(
            stt_model="auto",
            tts_model=None,
            vad_model="auto",
            backend=backend,
            device_index=args.device_index,
            stt_threads=args.threads,
            audio_io=False,
            aec3=False,
            agc2=False,
            end_silence_ms=250,
        ) as sess:
            cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            first: list[tuple[str, float]] = []
            ready = threading.Event()

            def on_utterance(result: avf.SttResult) -> None:
                if not first:
                    first.append((result.text, time.perf_counter()))
                    ready.set()

            sess.on_utterance(on_utterance)
            t1 = time.perf_counter()
            for off in range(0, pcm.size, 160):
                chunk = pcm[off : off + 160]
                if chunk.size == 160:
                    sess.push_capture_pcm(chunk)
                time.sleep(0.002)
            sess.push_capture_pcm(np.zeros(9600, dtype=np.float32))
            passed = ready.wait(10.0)
            transcript, finished_at = first[0] if passed else ("", time.perf_counter())
            e2e_ms = round((finished_at - t1) * 1000.0, 2)
            results.append({
                "backend": backend,
                "cold_load_ms": cold_load_ms,
                "utterance_e2e_ms": e2e_ms,
                "transcribed": transcript,
                "passed": passed,
            })
            print(f"[Session] {backend} | load={cold_load_ms} ms | utt={e2e_ms} ms | text={transcript if passed else 'NONE'}", flush=True)
    return results


def compare_with_previous(current: dict, prev_path: Path) -> None:
    if not prev_path.is_file():
        print(f"[Compare] File not found: {prev_path}", file=sys.stderr)
        return
    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    print(f"\n=== Comparison vs {prev_path.name} (schema v{prev.get('schema_version', 1)}) ===", flush=True)
    previous_results = prev.get("results", prev)
    current_threads = current.get("config", {}).get("threads")
    previous_threads = prev.get("config", {}).get("threads")
    if current_threads != previous_threads:
        print("  No comparison: the recorded CPU thread settings differ.", flush=True)
        return
    shared_fields = ("model", "backend_requested", "backend_active", "language")
    comparisons = (
        ("tts", ("input_text", "voice", "steps", "speed"), "batch_latency_ms"),
        ("stt", ("input_pcm_sha256", "decoder_options"), "latency_ms"),
    )
    matches = 0
    for suite, fields, latency in comparisons:
        key_fields = shared_fields + fields
        for cur in current["results"].get(suite, []):
            match = next((
                old for old in previous_results.get(suite, [])
                if all(field in old and field in cur and old[field] == cur[field] for field in key_fields)
            ), None)
            if match is None:
                continue
            old_ms = match.get(latency, {}).get("mean")
            new_ms = cur[latency]["mean"]
            if old_ms is None or old_ms <= 0:
                continue
            matches += 1
            delta_pct = (new_ms - old_ms) / old_ms * 100.0
            print(
                f"  {suite.upper()} {cur['model']} ({cur['backend_requested']}, {cur['language']}): "
                f"{old_ms} ms -> {new_ms} ms ({delta_pct:+.1f}%)", flush=True,
            )
    if matches == 0:
        print("  No comparable STT or TTS entries with matching model, backend and input.", flush=True)


def write_reports(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = report["hardware"]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    devs = hw["compute_devices"]
    picked = (
        next((d for d in devs if d["type"] in ("gpu", "npu")), None)
        or next((d for d in devs if d["type"] == "igpu"), None)
        or (devs[0] if devs else None)
    )
    primary_dev = (picked.get("description") or picked["name"]) if picked else hw["cpu_model"]
    slug = re.sub(r"[^a-z0-9]+", "_", f"{hw['os']}_{hw['arch']}_{primary_dev}".lower()).strip("_")
    stem = f"{ts}_{slug}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    aud = hw.get("audio_devices", {})
    md = [
        f"# AssistVoxFlow Hardware Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report['timestamp_utc']}` (Schema v{report['schema_version']})",
        f"- **OS / Arch:** `{hw['os']} {hw['os_release']} ({hw['arch']})` · Python `{hw['python']}`",
        f"- **CPU / RAM:** `{hw['cpu_model']}` (`{hw['cpu_cores']}` cores, `{hw['ram_mb']} MB` RAM)",
        f"- **Audio I/O:** capture={aud.get('capture_count', 0)} (`{aud.get('default_capture')}`), playback={aud.get('playback_count', 0)} (`{aud.get('default_playback')}`)",
        f"- **Config:** `backends={report['config']['backends']}`, `device_index={report['config']['device_index']}`, `threads={report['config']['threads']}`, `warmup={report['config']['warmup']}`, `runs={report['config']['runs']}`",
        "",
        "## Compute Devices",
        "",
        "| Index | Type | Name | Description | VRAM (MB) |",
        "|---:|---|---|---|---:|",
    ]
    if "process_peak_rss_mib" in report:
        md.insert(7, f"- **Process peak RSS:** `{report['process_peak_rss_mib']} MiB` across this run")
    if report["config"]["runs"] < 20:
        md.insert(8, "- **Sampling:** Fewer than 20 runs. Treat p95 as exploratory.")
    for d in hw.get("compute_devices", []):
        md.append(f"| {d['index']} | `{d['type']}` | `{d['name']}` | {d['description']} | {d['vram_mb']} |")
    md.append("")

    if report["results"].get("tts"):
        md += [
            "## 1. TTS",
            "",
            "| Model | Req | Active | Lang | Audio (s) | Load (ms) | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | RTF | Stream TTFA (ms) | Stream Total (ms) | Chunks |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in report["results"]["tts"]:
            lat = r["batch_latency_ms"]
            ttfa = r["stream_ttfa_ms"]["mean"] if r["stream_ttfa_ms"] else "—"
            st_tot = r["stream_total_ms"]["mean"] if r.get("stream_total_ms") else "—"
            md.append(
                f"| `{r['model']}` | `{r['backend_requested']}` | `{r['backend_active']}` | `{r['language']}` | "
                f"{r['audio_duration_s']} | {r['cold_load_ms']} | {lat['min']} | **{lat['mean']}** | {lat['p50']} | {lat['p95']} | {lat['max']} | "
                f"**{r['batch_rtf']}x** | {ttfa} | {st_tot} | {r['stream_chunks']} |"
            )
        md.append("")
    if report["results"].get("stt"):
        md += [
            "## 2. STT",
            "",
            "| Case | Model | Engine | Req | Active | Lang | Audio (s) | Load (ms) | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | RTF | WER / CER | Output |",
            "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in report["results"]["stt"]:
            lat = r["latency_ms"]
            txt = " ".join((r.get("text") or "").split()).replace("|", "\\|")
            case_id = str(r.get("case_id") or "—").replace("|", "\\|")
            rates = r.get("error_rates") or {}
            scores = " / ".join(f"{rates[k]:.1%}" if rates.get(k) is not None else "—" for k in ("wer", "cer"))
            md.append(
                f"| {case_id} | `{r['model']}` | `{r['engine']}` | `{r['backend_requested']}` | `{r['backend_active']}` | `{r['language']}` | "
                f"{r['audio_duration_s']} | {r['cold_load_ms']} | {lat['min']} | **{lat['mean']}** | {lat['p50']} | {lat['p95']} | {lat['max']} | "
                f"**{r['rtf']}x** | {scores} | {txt} |"
            )
        md.append("")
    if report["results"].get("vad") or report["results"].get("denoiser") or report["results"].get("audio_processor"):
        md += ["## 3. Audio Pipeline (VAD / Denoiser / WebRTC AP)", "", "| Component | Metric | Value |", "|---|---|---|"]
        if v := report["results"].get("vad"):
            md.append(f"| Silero VAD | 32ms Frame / Run | **{v['us_per_32ms_frame']} us/frame** ({v['mean_run_ms']} ms/run, {v['speech_frames']}/{v['frames_per_run']} speech frames) |")
        if d := report["results"].get("denoiser"):
            lat = d["latency_ms"]
            md.append(f"| GTCRN Denoiser | Latency / RTF | min={lat['min']} ms, **mean={lat['mean']} ms**, p95={lat['p95']} ms (**{d['rtf']}x** RTF) |")
        if a := report["results"].get("audio_processor"):
            md.append(f"| WebRTC AEC3+AGC2+HPF | 10ms Frame / Run | **{a['us_per_10ms_frame']} us/frame** ({a['mean_run_ms']} ms/run, {a['frames_per_run']} frames) |")
        md.append("")
    if report["results"].get("session"):
        md += ["## 4. VoiceSession", "", "| Backend | Load (ms) | Utterance E2E (ms) | Passed | Output |", "|---|---:|---:|---|---|"]
        for s in report["results"]["session"]:
            txt = (s.get("transcribed") or "").replace("|", "\\|").strip()
            md.append(f"| `{s['backend']}` | {s['cold_load_ms']} | **{s['utterance_e2e_ms']}** | {s['passed']} | {txt} |")
        md.append("")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return json_path, md_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AssistVoxFlow Configurable Benchmark Suite (v2)")
    p.add_argument("--suite", default="all", help="Comma-separated suites: all,tts,stt,vad,denoiser,audio_proc,session")
    p.add_argument("--backends", default="auto", help="Comma-separated backends to test: auto,gpu,cpu,vulkan")
    p.add_argument("--device-index", type=int, default=-1, help="Compute device index (-1 = auto)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto)")
    p.add_argument("--warmup", type=int, default=1, help="Warmup iterations per model")
    p.add_argument("--runs", type=int, default=3, help="Measured iterations per model")

    p.add_argument("--tts-models", default="auto", help="Comma-separated TTS models/paths (default: all local supertonic)")
    p.add_argument("--tts-voice", default="F1")
    p.add_argument("--tts-lang", default="en")
    p.add_argument("--tts-text-file", type=Path, help="UTF-8 text for multi-chunk TTS measurements")
    p.add_argument("--tts-steps", type=int, default=5)
    p.add_argument("--tts-speed", type=float, default=1.0)
    p.add_argument("--tts-stream-chunk-tokens", type=int, default=80)
    p.add_argument("--no-tts-prewarm", dest="tts_prewarm", action="store_false", default=True)

    p.add_argument("--stt-models", default="auto", help="Comma-separated STT models/paths (default: all local Whisper/Balbal)")
    p.add_argument("--stt-lang", default="auto")
    p.add_argument("--stt-corpus", type=Path, help="JSONL audio/reference/language corpus for WER and CER")
    p.add_argument("--balbal-turkish-prefix-search", action="store_true", help="Evaluate Balbal's opt-in Turkish CTC search")
    p.add_argument("--stt-beam-size", type=int, default=0)
    p.add_argument("--stt-temperature", type=float, default=0.0)
    p.add_argument("--no-stt-flash-attn", dest="stt_flash_attn", action="store_false", default=True)

    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--audio-file", default=None, help="Optional 16 kHz WAV input for STT/VAD/Denoiser/AudioProcessor")
    p.add_argument("--out-dir", default=str(REPORTS_DIR))
    p.add_argument("--no-save", action="store_true", help="Print results without saving JSON/MD report")
    p.add_argument("--compare", default=None, help="Path to a previous JSON report to compare against")
    args = p.parse_args()
    if args.runs < 1 or args.warmup < 0:
        p.error("--runs must be positive and --warmup must be nonnegative")
    valid_suites = {"all", "tts", "stt", "vad", "denoiser", "audio_proc", "session"}
    suites = {part.strip().lower() for part in args.suite.split(",") if part.strip()}
    if not suites or not suites <= valid_suites:
        p.error("--suite must contain valid suite names")
    args.suites = valid_suites - {"all"} if "all" in suites else suites
    if args.stt_corpus and ("stt" not in args.suites or args.audio_file):
        p.error("--stt-corpus requires the STT suite and cannot be combined with --audio-file")
    if not any(part.strip() for part in args.backends.split(",")):
        p.error("--backends must contain at least one backend")
    return args


def main() -> int:
    args = parse_args()
    args.backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    args.tts_models = [m.strip() for m in args.tts_models.split(",") if m.strip()]
    args.stt_models = [m.strip() for m in args.stt_models.split(",") if m.strip()]
    suites = args.suites

    os.environ.setdefault("ASSISTVOXFLOW_CACHE_DIR", str(MODELS_DIR.parent))
    hw = collect_hardware_info()
    print(f"[Hardware] {hw['cpu_model']} | RAM={hw['ram_mb']} MB | devices={[d['name'] for d in hw['compute_devices']]}", flush=True)

    if suites - ({"tts", "stt"} if args.stt_corpus else {"tts"}):
        pcm_en, pcm_tr = ensure_test_audio_16k(args.audio_file)
    results: dict = {}

    if "tts" in suites:
        results["tts"] = bench_tts(args)
    if "stt" in suites:
        results["stt"] = bench_stt_corpus(args) if args.stt_corpus else bench_stt(args, pcm_en, pcm_tr)
        if args.stt_corpus:
            results["stt_corpus"] = summarize_corpus(results["stt"])
    if "vad" in suites:
        results["vad"] = bench_vad(args, pcm_en)
    if "denoiser" in suites:
        results["denoiser"] = bench_denoiser(args, pcm_en)
    if "audio_proc" in suites:
        results["audio_processor"] = bench_audio_processor(args, pcm_en)
    if "session" in suites:
        results["session"] = bench_session(args, pcm_en)

    report = {
        "schema_version": 2,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "suites": sorted(suites),
            "backends": args.backends,
            "device_index": args.device_index,
            "threads": args.threads,
            "warmup": args.warmup,
            "runs": args.runs,
        },
        "hardware": hw,
        "results": results,
    }
    if sys.platform in {"linux", "darwin"}:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_rss_mib"] = round(rss / (1024 ** (2 if sys.platform == "darwin" else 1)), 2)

    if args.compare:
        compare_with_previous(report, Path(args.compare))

    if not args.no_save:
        json_path, md_path = write_reports(report, Path(args.out_dir))
        print(f"[Report] JSON: {json_path}\n[Report] MD  : {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
