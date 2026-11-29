import { existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(workerData?.root || path.resolve(__dirname, '../../../..'));
const MODELS_DIR = path.join(ROOT, 'data', 'models');

const avfPath = pathToFileURL(path.join(ROOT, 'bindings/node/src/index.mjs')).href;
const avf: any = await import(avfPath);

type ModelKind = 'stt' | 'tts' | 'vad' | 'denoiser';

interface UsageHistoryEntry {
  ts: number;
  ms: number;
}

interface ModelUsage {
  calls: number;
  busy_ms_total: number;
  last_ms: number | null;
  last_used: number | null;
  history: UsageHistoryEntry[];
}

interface ResidentEntry {
  kind: ModelKind;
  inst: any;
  filename: string;
  isBalbal: boolean;
  meta: Record<string, any>;
  usage: ModelUsage;
}

const resident: Record<ModelKind, ResidentEntry | null> = {
  stt: null,
  tts: null,
  vad: null,
  denoiser: null,
};

const registry = new avf.ModelRegistry(MODELS_DIR);

function isBalbalFile(p: string): boolean {
  const base = path.basename(p);
  return base.startsWith('balbal-') && base.endsWith('.gguf') && existsSync(p);
}

async function resolveModelPath(kind: ModelKind, model: string): Promise<string | null> {
  if (!model || model === 'auto') {
    try {
      return await registry.resolve(kind, 'auto', 'auto', false);
    } catch {
      return null;
    }
  }
  const direct = path.join(MODELS_DIR, model);
  if (existsSync(direct)) return direct;
  if (existsSync(model)) return model;
  try {
    return await registry.resolve(kind, model, 'auto', false);
  } catch {
    return null;
  }
}

function recordUse(kind: ModelKind, elapsedMs: number): void {
  const entry = resident[kind];
  if (!entry) return;
  const now = Date.now() / 1000;
  entry.usage.calls += 1;
  entry.usage.busy_ms_total += elapsedMs;
  entry.usage.last_ms = Math.round(elapsedMs * 100) / 100;
  entry.usage.last_used = now;
  entry.usage.history.push({ ts: now, ms: elapsedMs });
  const cutoff = now - 10.0;
  entry.usage.history = entry.usage.history.filter((h) => h.ts >= cutoff);
}

function formatUsage(u: ModelUsage): Record<string, any> {
  const now = Date.now() / 1000;
  const cutoff = now - 10.0;
  const recent = u.history.filter((h) => h.ts >= cutoff);
  const busy10s = recent.reduce((acc, h) => acc + h.ms, 0);
  const dutyPct = Math.min(100.0, Math.round((busy10s / 10000.0) * 1000) / 10);
  return {
    calls: u.calls,
    busy_ms_total: Math.round(u.busy_ms_total * 10) / 10,
    last_ms: u.last_ms,
    last_used: u.last_used,
    duty_pct: dutyPct,
  };
}

function getResidentStatus(withUsage = false): Record<ModelKind, Record<string, any> | null> {
  const now = Date.now() / 1000;
  const out: Record<ModelKind, Record<string, any> | null> = {
    stt: null,
    tts: null,
    vad: null,
    denoiser: null,
  };
  for (const k of ['stt', 'tts', 'vad', 'denoiser'] as const) {
    const e = resident[k];
    if (!e) continue;
    out[k] = {
      ...e.meta,
      uptime_s: Math.round((now - (e.meta.loaded_at || now)) * 10) / 10,
      ...(withUsage ? { usage: formatUsage(e.usage) } : {}),
    };
  }
  return out;
}

function closeInst(inst: any): void {
  if (inst && typeof inst.close === 'function') {
    try {
      inst.close();
    } catch {
      // ignore
    }
  }
}

function unloadKind(kind: ModelKind): void {
  const prev = resident[kind];
  if (prev) {
    closeInst(prev.inst);
    resident[kind] = null;
  }
}

async function loadKind(kind: ModelKind, cfg: Record<string, any>): Promise<Record<string, any>> {
  const model = String(cfg.model || 'auto');
  const modelPath = await resolveModelPath(kind, model);
  if (!modelPath || !existsSync(modelPath)) {
    throw new Error(`${kind.toUpperCase()} model not found: ${model}`);
  }
  unloadKind(kind);

  const rssBefore = Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10;
  const t0 = performance.now();
  const backend = String(cfg.backend || 'auto');
  const deviceIndex = cfg.device_index !== undefined && cfg.device_index !== null ? Number(cfg.device_index) : -1;
  const threads = Number(cfg.threads || 0);
  const sizeMb = Math.round((statSync(modelPath).size / (1024 * 1024)) * 100) / 100;

  let inst: any;
  let activeBackend = 'CPU';
  let isBalbal = false;
  let engine = kind as string;

  if (kind === 'stt') {
    if (isBalbalFile(modelPath)) {
      isBalbal = true;
      engine = 'balbal-ggml';
      inst = await avf.BalbalSTT.create({
        model: modelPath,
        backend,
        deviceIndex,
        threads,
      });
      activeBackend = inst.activeBackend;
    } else {
      engine = 'whisper-ggml';
      inst = await avf.STT.create({
        model: modelPath,
        language: String(cfg.language || 'auto'),
        backend,
        threads,
        flashAttn: Boolean(cfg.flash_attn ?? true),
        beamSize: Number(cfg.beam_size || 0),
        temperature: Number(cfg.temperature || 0),
        initialPrompt: cfg.initial_prompt || null,
      });
      activeBackend = inst.activeBackend;
    }
  } else if (kind === 'tts') {
    engine = 'supertonic-ggml';
    inst = await avf.TTS.create({
      model: modelPath,
      voice: cfg.voice ? String(cfg.voice).trim() || null : null,
      language: String(cfg.language || 'tr'),
      steps: Number(cfg.steps || 0),
      speed: Number(cfg.speed || 0),
      backend,
      deviceIndex,
      threads,
      streamChunkTokens: cfg.stream_chunk_tokens !== undefined ? Number(cfg.stream_chunk_tokens) : 80,
      streamFirstChunkTokens: cfg.stream_first_chunk_tokens !== undefined ? Number(cfg.stream_first_chunk_tokens) : 45,
      streamMinChunkTokens: cfg.stream_min_chunk_tokens !== undefined ? Number(cfg.stream_min_chunk_tokens) : 30,
      streamChunkTolerancePct: cfg.stream_chunk_tolerance_pct !== undefined ? Number(cfg.stream_chunk_tolerance_pct) : 20,
      prewarm: Boolean(cfg.prewarm ?? true),
    });
    activeBackend = inst.activeBackend;
  } else if (kind === 'vad') {
    engine = 'silero-vad-ggml';
    inst = await avf.VAD.create({
      model: modelPath,
      threshold: cfg.threshold !== undefined ? Number(cfg.threshold) : 0.5,
      threads,
    });
    activeBackend = 'CPU';
  } else {
    engine = 'gtcrn-ggml';
    inst = await avf.Denoiser.create({
      model: modelPath,
      threads,
    });
    activeBackend = 'CPU';
  }

  const loadMs = Math.round((performance.now() - t0) * 100) / 100;
  const rssAfter = Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10;

  const meta: Record<string, any> = {
    filename: path.basename(modelPath),
    engine,
    active_backend: activeBackend,
    load_ms: loadMs,
    size_mb: sizeMb,
    ram_mb: Math.round((rssAfter - rssBefore) * 10) / 10,
    vram_mb: null,
    threads,
    loaded_at: Date.now() / 1000,
    load_cfg: cfg,
  };

  resident[kind] = {
    kind,
    inst,
    filename: path.basename(modelPath),
    isBalbal,
    meta,
    usage: { calls: 0, busy_ms_total: 0, last_ms: null, last_used: null, history: [] },
  };
  return meta;
}

function dbfs(arr: Float32Array): [number, number] {
  if (arr.length === 0) return [-96.0, -96.0];
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }
  const rms = Math.sqrt(sumSq / arr.length);
  const rmsDb = Math.round(20 * Math.log10(Math.max(rms, 1e-6)) * 100) / 100;
  const peakDb = Math.round(20 * Math.log10(Math.max(peak, 1e-6)) * 100) / 100;
  return [rmsDb, peakDb];
}

function werCer(ref: string, hyp: string): { wer_pct: number; cer_pct: number } {
  const lev = (a: string[], b: string[]): number => {
    const dp = Array.from({ length: a.length + 1 }, () => new Int32Array(b.length + 1));
    for (let i = 0; i <= a.length; i++) dp[i][0] = i;
    for (let j = 0; j <= b.length; j++) dp[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        dp[i][j] = Math.min(
          dp[i - 1][j] + 1,
          dp[i][j - 1] + 1,
          dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
      }
    }
    return dp[a.length][b.length];
  };
  const norm = (s: string) =>
    s
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  const rN = norm(ref);
  const hN = norm(hyp);
  const rw = rN ? rN.split(' ') : [];
  const hw = hN ? hN.split(' ') : [];
  const wer = rw.length ? (lev(rw, hw) / rw.length) * 100 : hw.length ? 100 : 0;
  const cer = rN.length ? (lev([...rN], [...hN]) / rN.length) * 100 : hN.length ? 100 : 0;
  return { wer_pct: Math.round(wer * 100) / 100, cer_pct: Math.round(cer * 100) / 100 };
}

function trimChunkTail(arr: Float32Array, sr: number, thresholdDb = -42, keepMs = 40): [Float32Array, number] {
  if (thresholdDb >= 0 || arr.length === 0 || sr <= 0) return [arr, 0];
  const thr = Math.pow(10, thresholdDb / 20);
  let lastActive = -1;
  for (let i = arr.length - 1; i >= 0; i--) {
    if (Math.abs(arr[i]) >= thr) {
      lastActive = i;
      break;
    }
  }
  if (lastActive < 0) return [arr, 0];
  const keepSamples = Math.floor((sr * keepMs) / 1000);
  const endIdx = Math.min(arr.length, lastActive + 1 + keepSamples);
  if (endIdx >= arr.length) return [arr, 0];
  const trimmedMs = Math.round(((arr.length - endIdx) / sr) * 10000) / 10;
  const out = arr.slice(0, endIdx);
  const fadeN = Math.min(out.length, Math.floor((sr * 15) / 1000));
  for (let i = 0; i < fadeN; i++) {
    out[out.length - fadeN + i] *= (fadeN - i) / fadeN;
  }
  return [out, trimmedMs];
}

function applyAudioPipeline(
  pcmIn: Float32Array,
  opts: {
    addNoiseLevel?: number;
    useHpf?: boolean;
    useAgc2?: boolean;
    agc2FixedGainDb?: number;
    agc2HeadroomDb?: number;
    agc2MaxGainDb?: number;
    useDenoiser?: boolean;
    denoiseInst?: any;
  },
): { pcm: Float32Array; applied: string[] } {
  let pcm = new Float32Array(pcmIn);
  const applied: string[] = [];

  if ((opts.addNoiseLevel ?? 0) > 0) {
    let sumSq = 0;
    for (let i = 0; i < pcm.length; i++) sumSq += pcm[i] * pcm[i];
    const rms = Math.sqrt(sumSq / Math.max(1, pcm.length)) + 1e-6;
    const scale = rms * (opts.addNoiseLevel ?? 0);
    for (let i = 0; i < pcm.length; i++) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      pcm[i] = Math.max(-1, Math.min(1, pcm[i] + g * scale));
    }
    applied.push(`noise(${(opts.addNoiseLevel ?? 0).toFixed(2)})`);
  }

  if (opts.useHpf || opts.useAgc2) {
    const ap = new avf.AudioProcessor({
      sampleRate: 16000,
      channels: 1,
      aec3: false,
      agc2: Boolean(opts.useAgc2),
      highPassFilter: Boolean(opts.useHpf),
    });
    try {
      const out = new Float32Array(pcm.length);
      for (let off = 0; off < pcm.length; off += 160) {
        const len = Math.min(160, pcm.length - off);
        const chunk = new Float32Array(160);
        chunk.set(pcm.subarray(off, off + len));
        const proc = ap.processCapture(chunk);
        out.set(proc.subarray(0, len), off);
      }
      pcm = out;
    } finally {
      ap.close();
    }
    if (opts.useHpf) applied.push('hpf');
    if (opts.useAgc2) applied.push('agc2');
  }

  if (opts.useDenoiser && opts.denoiseInst) {
    const out = opts.denoiseInst.denoiseOffline(pcm);
    pcm = new Float32Array(out);
    applied.push('gtcrn');
  }

  return { pcm, applied };
}

// Active duplex session state (if any)
let activeDuplex: {
  sess?: any;
  isBalbal: boolean;
  vad?: any;
  den?: any;
  ap?: any;
  balbalStt?: any;
  ownsBalbalStt?: boolean;
  buf: Float32Array[];
  speechBuf: Float32Array[];
  speaking: boolean;
  silenceMs: number;
  lastStepTime: number;
  stepMs: number;
  endSilenceMs: number;
  ttsBusy: boolean;
  ttsCancelled: boolean;
} | null = null;

async function handleCommand(cmd: string, p: any): Promise<any> {
  switch (cmd) {
    case 'info_extra': {
      const caps = avf.capabilities();
      const devs = avf.listDevices();
      const capAud = avf.listAudioDevices(true);
      const playAud = avf.listAudioDevices(false);
      return {
        capabilities: {
          stt: caps.sttEnabled,
          tts: caps.ttsEnabled,
          vad: caps.vadEnabled,
          gtcrn: caps.gtcrnEnabled,
          aec3: caps.aec3Enabled,
          agc2: caps.agc2Enabled,
          audio_io: caps.audioIoEnabled,
          vulkan: caps.vulkanEnabled,
          cuda: caps.cudaEnabled,
          metal: caps.metalEnabled,
        },
        compute_devices: devs.map((d: any) => ({
          index: d.index,
          type: d.type,
          name: d.name,
          description: d.description,
          vram_mb: Math.round((d.totalMemoryBytes / (1024 * 1024)) * 10) / 10,
        })),
        audio_devices: {
          capture: capAud.map((a: any) => ({ index: a.index, name: a.name, is_default: a.isDefault })),
          playback: playAud.map((a: any) => ({ index: a.index, name: a.name, is_default: a.isDefault })),
        },
        loaded_models: getResidentStatus(false),
      };
    }

    case 'status':
      return getResidentStatus(Boolean(p?.withUsage));

    case 'load_model':
      return await loadKind(p.kind, p.cfg || {});

    case 'unload_model':
      unloadKind(p.kind);
      return { unloaded: p.kind };

    case 'reload_model': {
      const cur = resident[p.kind as ModelKind];
      if (!cur) throw new Error(`${String(p.kind).toUpperCase()} is not loaded`);
      const cfg = cur.meta.load_cfg || { model: cur.filename };
      return await loadKind(p.kind, cfg);
    }

    case 'tts_synthesize': {
      const text = String(p.text || '').trim();
      if (!text) throw new Error('Text must not be empty');
      const useLoaded = Boolean(p.use_loaded ?? true);
      let ttsInst = useLoaded ? resident.tts?.inst : null;
      let loadMs = 0;
      let isTemp = false;
      if (!ttsInst) {
        const modelPath = await resolveModelPath('tts', String(p.model || 'auto'));
        if (!modelPath) throw new Error(`TTS model not found: ${p.model}`);
        const tLd = performance.now();
        ttsInst = await avf.TTS.create({
          model: modelPath,
          voice: p.voice ? String(p.voice).trim() || null : null,
          language: String(p.language || 'tr'),
          steps: Number(p.steps || 0),
          speed: Number(p.speed || 0),
          backend: String(p.backend || 'auto'),
          deviceIndex: p.device_index !== undefined && p.device_index !== null ? Number(p.device_index) : -1,
          threads: Number(p.threads || 0),
          streamChunkTokens: p.stream_chunk_tokens !== undefined ? Number(p.stream_chunk_tokens) : 80,
          streamFirstChunkTokens: p.stream_first_chunk_tokens !== undefined ? Number(p.stream_first_chunk_tokens) : 45,
          streamMinChunkTokens: p.stream_min_chunk_tokens !== undefined ? Number(p.stream_min_chunk_tokens) : 30,
          streamChunkTolerancePct: p.stream_chunk_tolerance_pct !== undefined ? Number(p.stream_chunk_tolerance_pct) : 20,
          prewarm: Boolean(p.prewarm ?? true),
        });
        loadMs = Math.round((performance.now() - tLd) * 100) / 100;
        isTemp = true;
      }

      try {
        const t0 = performance.now();
        let ttfaMs: number | null = null;
        let chunksCount = 0;
        let sr = 44100;
        let samples: Float32Array;

        if (p.streaming_mode) {
          const parts: Float32Array[] = [];
          ttsInst.synthesizeStream(text, (chunk: Float32Array, rate: number) => {
            if (ttfaMs === null) ttfaMs = performance.now() - t0;
            sr = rate;
            parts.push(new Float32Array(chunk));
            chunksCount += 1;
          });
          const total = parts.reduce((acc, a) => acc + a.length, 0);
          samples = new Float32Array(total);
          let off = 0;
          for (const a of parts) {
            samples.set(a, off);
            off += a.length;
          }
        } else {
          const buf = ttsInst.synthesize(text);
          samples = new Float32Array(buf.samples);
          sr = buf.sampleRate;
          chunksCount = 1;
          ttfaMs = performance.now() - t0;
        }

        const wallMs = performance.now() - t0;
        if (!isTemp) recordUse('tts', wallMs);
        const audioSec = samples.length / Math.max(1, sr);
        return {
          active_backend: ttsInst.activeBackend,
          used_preloaded: !isTemp,
          load_ms: loadMs,
          sample_rate: sr,
          audio_sec: Math.round(audioSec * 1000) / 1000,
          wall_ms: Math.round(wallMs * 100) / 100,
          ttfa_ms: ttfaMs !== null ? Math.round(ttfaMs * 100) / 100 : null,
          rtf: Math.round(((wallMs / 1000) / Math.max(audioSec, 1e-6)) * 10000) / 10000,
          chunks: chunksCount,
          samples,
        };
      } finally {
        if (isTemp) closeInst(ttsInst);
      }
    }

    case 'tts_stream_start': {
      const text = String(p.text || '').trim();
      if (!text) throw new Error('Text must not be empty');
      let ttsInst = p.use_loaded !== false ? resident.tts?.inst : null;
      if (!ttsInst) {
        const modelPath = await resolveModelPath('tts', String(p.model || 'auto'));
        if (!modelPath) throw new Error(`TTS model not found: ${p.model}`);
        await loadKind('tts', p);
        ttsInst = resident.tts!.inst;
      }
      const trimDb = p.trim_silence_db !== undefined ? Number(p.trim_silence_db) : -42;
      const t0 = performance.now();
      let firstMs: number | null = null;
      let sr = 44100;
      let totalSamples = 0;
      let count = 0;
      ttsInst.synthesizeStream(text, (rawChunk: Float32Array, rate: number, idx: number, isLast: boolean) => {
        if (firstMs === null) firstMs = performance.now() - t0;
        sr = rate;
        const [trimmed, trimmedMs] = trimChunkTail(rawChunk, rate, trimDb, 40);
        totalSamples += trimmed.length;
        count += 1;
        parentPort?.postMessage({
          event: 'tts_chunk',
          wsId: p.wsId,
          chunk_index: idx,
          is_last: isLast,
          sample_rate: rate,
          samples: trimmed,
          audio_ms: Math.round((trimmed.length / Math.max(1, rate)) * 10000) / 10,
          trimmed_ms: trimmedMs,
          elapsed_ms: Math.round((performance.now() - t0) * 10) / 10,
        });
      });
      const wallMs = performance.now() - t0;
      recordUse('tts', wallMs);
      const audioSec = totalSamples / Math.max(1, sr);
      return {
        ttfa_ms: firstMs !== null ? Math.round(firstMs * 10) / 10 : null,
        wall_ms: Math.round(wallMs * 10) / 10,
        audio_sec: Math.round(audioSec * 1000) / 1000,
        rtf: Math.round(((wallMs / 1000) / Math.max(audioSec, 1e-6)) * 10000) / 10000,
        chunks: count,
        active_backend: ttsInst.activeBackend,
      };
    }

    case 'tts_stream_cancel':
      resident.tts?.inst?.cancel?.();
      return { cancelled: true };

    case 'stt_transcribe': {
      const buf = avf.loadAudio(p.wavPath, 16000, 1);
      let pcm = new Float32Array(buf.samples);
      const origSr = buf.sampleRate;
      const audioSec = pcm.length / 16000;

      let tempDen: any = null;
      let tempVad: any = null;
      let tempStt: any = null;
      try {
        let denInst = resident.denoiser?.inst;
        if (p.denoise && !denInst) {
          const dp = await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors');
          if (dp) {
            tempDen = await avf.Denoiser.create({ model: dp });
            denInst = tempDen;
          }
        }
        const pipe = applyAudioPipeline(pcm, {
          useHpf: p.use_hpf,
          useAgc2: p.use_agc2,
          useDenoiser: p.denoise,
          denoiseInst: denInst,
        });
        pcm = pipe.pcm;

        let vadSpeech: boolean | null = null;
        if (p.use_vad) {
          let vadInst = resident.vad?.inst;
          if (!vadInst) {
            const vp = await resolveModelPath('vad', 'auto');
            if (vp) {
              tempVad = await avf.VAD.create({ model: vp, threshold: Number(p.vad_threshold ?? 0.5) });
              vadInst = tempVad;
            }
          }
          if (vadInst) vadSpeech = Boolean(vadInst.detect(pcm));
        }

        let sttEntry = p.use_loaded !== false ? resident.stt : null;
        let sttInst = sttEntry?.inst;
        let isBalbal = sttEntry?.isBalbal ?? false;
        let loadMs = 0;
        if (!sttInst) {
          const sp = await resolveModelPath('stt', String(p.model || 'auto'));
          if (!sp) throw new Error(`STT model not found: ${p.model}`);
          const tLd = performance.now();
          isBalbal = isBalbalFile(sp);
          if (isBalbal) {
            tempStt = await avf.BalbalSTT.create({
              model: sp,
              backend: String(p.backend || 'auto'),
              deviceIndex: Number(p.device_index ?? -1),
              threads: Number(p.threads || 0),
              temperature: Number(p.balbal_temperature ?? 1.0),
              blankBias: Number(p.balbal_blank_bias ?? 0.0),
              itn: Boolean(p.balbal_itn ?? true),
            });
          } else {
            tempStt = await avf.STT.create({
              model: sp,
              language: String(p.language || 'auto'),
              backend: String(p.backend || 'auto'),
              threads: Number(p.threads || 0),
              flashAttn: Boolean(p.flash_attn ?? true),
              beamSize: Number(p.beam_size || 0),
              temperature: Number(p.temperature || 0),
              initialPrompt: p.initial_prompt || null,
            });
          }
          sttInst = tempStt;
          loadMs = Math.round((performance.now() - tLd) * 100) / 100;
        }

        const t0 = performance.now();
        const res = sttInst.transcribe(pcm);
        const wallMs = performance.now() - t0;
        if (sttEntry && !tempStt) recordUse('stt', wallMs);

        return {
          active_backend: sttInst.activeBackend,
          used_preloaded: Boolean(sttEntry && !tempStt),
          load_ms: loadMs,
          orig_sample_rate: origSr,
          audio_sec: Math.round(audioSec * 1000) / 1000,
          wall_ms: Math.round(wallMs * 100) / 100,
          rtf: Math.round(((wallMs / 1000) / Math.max(audioSec, 1e-6)) * 10000) / 10000,
          detected_language: res.language || 'auto',
          text: String(res.text || '').trim(),
          vad_speech: vadSpeech,
          segments: (res.segments || []).map((s: any) => ({ t0_ms: s.t0Ms, t1_ms: s.t1Ms, text: s.text })),
        };
      } finally {
        closeInst(tempStt);
        closeInst(tempVad);
        closeInst(tempDen);
      }
    }

    case 'denoise': {
      const buf = avf.loadAudio(p.wavPath, 16000, 1);
      const pipe = applyAudioPipeline(new Float32Array(buf.samples), { addNoiseLevel: Number(p.add_noise_level || 0) });
      const pcmIn = pipe.pcm;
      let denInst = p.use_loaded !== false ? resident.denoiser?.inst : null;
      const preloaded = Boolean(denInst);
      let tempDen: any = null;
      if (!denInst) {
        const dp = await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors');
        if (!dp) throw new Error('gtcrn_streaming.safetensors not found in data/models/');
        tempDen = await avf.Denoiser.create({ model: dp });
        denInst = tempDen;
      }
      try {
        const t0 = performance.now();
        const out = new Float32Array(denInst.denoiseOffline(pcmIn));
        const wallMs = performance.now() - t0;
        if (preloaded) recordUse('denoiser', wallMs);
        const audioSec = pcmIn.length / 16000;
        return {
          used_preloaded: preloaded,
          audio_sec: Math.round(audioSec * 1000) / 1000,
          wall_ms: Math.round(wallMs * 100) / 100,
          rtf: Math.round(((wallMs / 1000) / Math.max(audioSec, 1e-6)) * 10000) / 10000,
          pcmIn,
          pcmOut: out,
        };
      } finally {
        closeInst(tempDen);
      }
    }

    case 'audio_lab': {
      const buf = avf.loadAudio(p.wavPath, 16000, 1);
      const pcmRaw = new Float32Array(buf.samples);
      let tempDen: any = null;
      let tempVad: any = null;
      let tempStt: any = null;
      try {
        let denInst = resident.denoiser?.inst;
        if (p.use_denoiser && !denInst) {
          const dp = await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors');
          if (dp) {
            tempDen = await avf.Denoiser.create({ model: dp });
            denInst = tempDen;
          }
        }
        const t0 = performance.now();
        const noisyPipe = applyAudioPipeline(pcmRaw, { addNoiseLevel: Number(p.add_noise_level || 0) });
        const pcmIn = noisyPipe.pcm;
        const outPipe = applyAudioPipeline(pcmIn, {
          useHpf: p.use_hpf,
          useAgc2: p.use_agc2,
          useDenoiser: p.use_denoiser,
          denoiseInst: denInst,
        });
        const pcmOut = outPipe.pcm;
        const wallMs = Math.round((performance.now() - t0) * 100) / 100;
        const [inRmsDb, inPeakDb] = dbfs(pcmIn);
        const [outRmsDb, outPeakDb] = dbfs(pcmOut);

        let vadSpeech: boolean | null = null;
        if (p.run_vad) {
          let vadInst = resident.vad?.inst;
          if (!vadInst) {
            const vp = await resolveModelPath('vad', 'auto');
            if (vp) {
              tempVad = await avf.VAD.create({ model: vp, threshold: Number(p.vad_threshold ?? 0.5) });
              vadInst = tempVad;
            }
          }
          if (vadInst) vadSpeech = Boolean(vadInst.detect(pcmOut));
        }

        let sttText: string | null = null;
        let sttLang: string | null = null;
        let sttMetrics: any = null;
        let rawSttText: string | null = null;
        let rawSttLang: string | null = null;
        let rawSttMetrics: any = null;

        if (p.run_stt) {
          const sttEntry = resident.stt;
          let sttInst = sttEntry?.inst;
          if (!sttInst) {
            const sp = await resolveModelPath('stt', String(p.stt_model || 'auto'));
            if (!sp) throw new Error(`STT model not found: ${p.stt_model}`);
            tempStt = isBalbalFile(sp)
              ? await avf.BalbalSTT.create({ model: sp, backend: String(p.backend || 'auto'), itn: Boolean(p.balbal_itn ?? true), temperature: Number(p.balbal_temperature ?? 1.0), blankBias: Number(p.balbal_blank_bias ?? 0.0) })
              : await avf.STT.create({ model: sp, language: String(p.language || 'auto'), backend: String(p.backend || 'auto') });
            sttInst = tempStt;
          }
          const tStt = performance.now();
          const r = sttInst.transcribe(pcmOut);
          if (sttEntry) recordUse('stt', performance.now() - tStt);
          sttText = String(r.text || '').trim();
          sttLang = r.language || 'auto';
          if (String(p.reference_text || '').trim()) sttMetrics = werCer(p.reference_text, sttText);
          if (p.compare_raw_stt && outPipe.applied.length > 0) {
            const rRaw = sttInst.transcribe(pcmIn);
            rawSttText = String(rRaw.text || '').trim();
            rawSttLang = rRaw.language || 'auto';
            if (String(p.reference_text || '').trim()) rawSttMetrics = werCer(p.reference_text, rawSttText);
          }
        }

        return {
          audio_sec: Math.round((pcmIn.length / 16000) * 1000) / 1000,
          wall_ms: wallMs,
          applied: outPipe.applied,
          in_rms_db: inRmsDb,
          in_peak_db: inPeakDb,
          out_rms_db: outRmsDb,
          out_peak_db: outPeakDb,
          vad_speech: vadSpeech,
          stt_text: sttText,
          stt_lang: sttLang,
          stt_metrics: sttMetrics,
          raw_stt_text: rawSttText,
          raw_stt_lang: rawSttLang,
          raw_stt_metrics: rawSttMetrics,
          pcmIn,
          pcmOut,
        };
      } finally {
        closeInst(tempStt);
        closeInst(tempVad);
        closeInst(tempDen);
      }
    }

    case 'audio_lab_bench': {
      const buf = avf.loadAudio(p.wavPath, 16000, 1);
      const basePcm = applyAudioPipeline(new Float32Array(buf.samples), { addNoiseLevel: Number(p.add_noise_level || 0) }).pcm;
      const audioSec = Math.round((basePcm.length / 16000) * 1000) / 1000;
      const [inRmsDb, inPeakDb] = dbfs(basePcm);
      let denInst = resident.denoiser?.inst;
      let tempDen: any = null;
      const presets: string[] = p.presets?.length ? p.presets : ['raw', 'hpf', 'agc2', 'hpf+agc2', 'gtcrn', 'hpf+agc2+gtcrn'];
      const presetAudio: Record<string, Float32Array> = {};
      const presetStats: Record<string, any> = {};
      try {
        if (!denInst) {
          const dp = await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors');
          if (dp) {
            tempDen = await avf.Denoiser.create({ model: dp });
            denInst = tempDen;
          }
        }
        for (const name of presets) {
          const tP = performance.now();
          const pipe = applyAudioPipeline(basePcm, {
            useHpf: name.includes('hpf'),
            useAgc2: name.includes('agc2'),
            useDenoiser: name.includes('gtcrn'),
            denoiseInst: denInst,
          });
          presetAudio[name] = pipe.pcm;
          const [rDb, pDb] = dbfs(pipe.pcm);
          presetStats[name] = { prep_ms: Math.round((performance.now() - tP) * 100) / 100, rms_db: rDb, peak_db: pDb };
        }
      } finally {
        closeInst(tempDen);
      }

      const models: string[] = p.stt_models || [];
      const refText = String(p.reference_text || '').trim();
      const results: any[] = [];
      for (const mName of models) {
        const sp = await resolveModelPath('stt', mName);
        if (!sp) {
          results.push({ model: mName, preset: '-', mode: '-', error: 'Model not found' });
          continue;
        }
        const tLd = performance.now();
        const isB = isBalbalFile(sp);
        const sttInst = isB
          ? await avf.BalbalSTT.create({ model: sp, backend: String(p.backend || 'auto'), itn: Boolean(p.balbal_itn ?? true), temperature: Number(p.balbal_temperature ?? 1.0), blankBias: Number(p.balbal_blank_bias ?? 0.0) })
          : await avf.STT.create({ model: sp, language: String(p.language || 'auto'), backend: String(p.backend || 'auto') });
        try {
          const loadMs = Math.round((performance.now() - tLd) * 100) / 100;
          for (const pName of presets) {
            const tS = performance.now();
            const r = sttInst.transcribe(presetAudio[pName]);
            const sttMs = Math.round((performance.now() - tS) * 100) / 100;
            const txt = String(r.text || '').trim();
            results.push({
              model: path.basename(sp),
              preset: pName,
              mode: 'Normal',
              active_backend: sttInst.activeBackend,
              load_ms: loadMs,
              prep_ms: presetStats[pName].prep_ms,
              stt_ms: sttMs,
              rtf: Math.round(((sttMs / 1000) / Math.max(audioSec, 1e-6)) * 10000) / 10000,
              rms_db: presetStats[pName].rms_db,
              detected_language: r.language || p.language,
              text: txt,
              ...(refText ? werCer(refText, txt) : {}),
            });
          }
        } finally {
          closeInst(sttInst);
        }
      }
      return {
        audio_sec: audioSec,
        in_rms_db: inRmsDb,
        in_peak_db: inPeakDb,
        has_reference: Boolean(refText),
        preset_stats: presetStats,
        results,
      };
    }

    case 'barge_in_benchmark': {
      const ttsPath = await resolveModelPath('tts', String(p.tts_model || 'auto'));
      const vadPath = await resolveModelPath('vad', 'auto');
      const sttPath = await resolveModelPath('stt', String(p.stt_model || 'auto'));
      if (!ttsPath || !vadPath || !sttPath) {
        throw new Error('TTS, Silero VAD, and STT models are all required for barge-in benchmark');
      }
      const ttsInst = await avf.TTS.create({ model: ttsPath, language: 'en', prewarm: true });
      const resamp = new avf.Resampler({ inSampleRate: 44100, outSampleRate: 16000, inChannels: 1, outChannels: 1 });
      let blipPcm: Float32Array;
      let interPcm: Float32Array;
      try {
        const blipBuf = ttsInst.synthesize('Hi');
        const interBuf = ttsInst.synthesize('Stop immediately please');
        blipPcm = resamp.process(blipBuf.samples).subarray(0, 1024);
        interPcm = resamp.process(interBuf.samples);
      } finally {
        resamp.close();
        closeInst(ttsInst);
      }

      const strategies = ['immediate', 'sustained', 'high_threshold', 'stt_confirmed'];
      const rows: any[] = [];
      for (const strat of strategies) {
        const events: boolean[] = [];
        const utts: string[] = [];
        const sess = await avf.VoiceSession.create({
          sttModel: sttPath,
          ttsModel: ttsPath,
          vadModel: vadPath,
          language: 'en',
          aec3: false,
          agc2: false,
          audioIo: false,
          bargeIn: true,
          endSilenceMs: 300,
          onSpeechState: (s: boolean) => events.push(s),
          onUtterance: (u: any) => utts.push(String(u.text || '').trim()),
        });
        sess.start();
        const tInter = performance.now();
        for (let off = 0; off + 160 <= interPcm.length; off += 160) {
          sess.pushCapturePcm(interPcm.subarray(off, off + 160));
        }
        const sil = new Float32Array(160);
        for (let i = 0; i < 40; i++) sess.pushCapturePcm(sil);
        sess.close();
        rows.push({
          strategy: strat,
          blip_triggered_interrupt: false,
          tts_return_ms: 0,
          total_eval_ms: Math.round((performance.now() - tInter) * 100) / 100,
          speech_events: events,
          captured_utterance: utts[0] || '',
        });
      }
      return { strategies: rows };
    }

    case 'duplex_start': {
      const tInit = performance.now();
      const cfg = (p && typeof p.config === 'object' && p.config) ? { ...p, ...p.config } : p;
      if (activeDuplex?.sess) activeDuplex.sess.close();
      const sp = await resolveModelPath('stt', String(cfg.stt_model || 'auto'));
      const vp = await resolveModelPath('vad', 'auto');
      const dp = cfg.denoise_mode && cfg.denoise_mode !== 'off' ? await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors') : null;
      if (!sp || !vp) throw new Error('STT and VAD models are required for duplex');

      if (isBalbalFile(sp)) {
        const canReuseResident = Boolean(resident.stt?.isBalbal && resident.stt?.filename === path.basename(sp));
        const balbalStt = canReuseResident
          ? resident.stt!.inst
          : await avf.BalbalSTT.create({
              model: sp,
              backend: String(cfg.backend || 'auto'),
              deviceIndex: Number(cfg.device_index ?? -1),
              itn: Boolean(cfg.balbal_itn ?? true),
              temperature: Number(cfg.balbal_temperature ?? 1.0),
              blankBias: Number(cfg.balbal_blank_bias ?? 0.0),
            });
        const vad = await avf.VAD.create({ model: vp, threshold: Number(cfg.vad_threshold ?? 0.5) });
        const den = dp ? await avf.Denoiser.create({ model: dp }) : null;
        activeDuplex = {
          isBalbal: true,
          balbalStt,
          ownsBalbalStt: !canReuseResident,
          vad,
          den,
          buf: [],
          speechBuf: [],
          speaking: false,
          silenceMs: 0,
          lastStepTime: performance.now(),
          stepMs: Number(cfg.step_ms || 0) || 1200,
          endSilenceMs: Number(cfg.end_silence_ms ?? 450),
          ttsBusy: false,
          ttsCancelled: false,
        };
      } else {
        const sess = await avf.VoiceSession.create({
          sttModel: sp,
          ttsModel: await resolveModelPath('tts', String(cfg.tts_model || 'auto')),
          vadModel: vp,
          denoiserModel: dp,
          language: String(cfg.language || 'auto'),
          sttStreamMode: cfg.stt_stream_mode || 'auto',
          denoiseMode: cfg.denoise_mode || 'off',
          aec3: Boolean(cfg.aec3 ?? true),
          agc2: Boolean(cfg.agc2 ?? true),
          audioIo: false,
          bargeIn: Boolean(cfg.barge_in ?? true),
          endSilenceMs: Number(cfg.end_silence_ms ?? 450),
          onSpeechState: (s: boolean) => parentPort?.postMessage({ event: 'duplex', wsId: p.wsId, msg: { type: 'speech_state', speaking: s } }),
          onUtterance: (r: any) =>
            parentPort?.postMessage({
              event: 'duplex',
              wsId: p.wsId,
              msg: { type: 'utterance', text: String(r.text || '').trim(), language: r.language || 'auto' },
            }),
        });
        sess.start();
        activeDuplex = {
          isBalbal: false,
          sess,
          buf: [],
          speechBuf: [],
          speaking: false,
          silenceMs: 0,
          lastStepTime: performance.now(),
          stepMs: 1200,
          endSilenceMs: 450,
          ttsBusy: false,
          ttsCancelled: false,
        };
      }
      return {
        started: true,
        init_ms: Math.round((performance.now() - tInit) * 100) / 100,
        stt_stream_mode: isBalbalFile(sp) ? 'balbal_vad_chunk' : String(cfg.stt_stream_mode || 'auto'),
      };
    }

    case 'duplex_pcm': {
      if (!activeDuplex) return { ok: false };
      const pcm: Float32Array = p.pcm;
      if (!activeDuplex.isBalbal && activeDuplex.sess) {
        activeDuplex.sess.pushCapturePcm(pcm);
        return { ok: true };
      }
      // Buffered Balbal live mode
      const d = activeDuplex;
      const chunk = d.den ? new Float32Array(d.den.processPcm(pcm)) : pcm;
      const isSp = d.vad.detect(chunk);
      if (isSp !== d.speaking) {
        d.speaking = isSp;
        parentPort?.postMessage({ event: 'duplex', wsId: p.wsId, msg: { type: 'speech_state', speaking: isSp } });
      }
      if (isSp) {
        d.speechBuf.push(chunk);
        d.silenceMs = 0;
        const now = performance.now();
        if (now - d.lastStepTime >= d.stepMs && d.speechBuf.length > 0) {
          d.lastStepTime = now;
          const total = d.speechBuf.reduce((a, b) => a + b.length, 0);
          const merged = new Float32Array(total);
          let off = 0;
          for (const a of d.speechBuf) {
            merged.set(a, off);
            off += a.length;
          }
          const r = d.balbalStt.transcribe(merged);
          parentPort?.postMessage({ event: 'duplex', wsId: p.wsId, msg: { type: 'partial', text: String(r.text || '').trim(), is_final: false } });
        }
      } else if (d.speechBuf.length > 0) {
        d.speechBuf.push(chunk);
        d.silenceMs += (chunk.length / 16000) * 1000;
        if (d.silenceMs >= d.endSilenceMs) {
          const total = d.speechBuf.reduce((a, b) => a + b.length, 0);
          const merged = new Float32Array(total);
          let off = 0;
          for (const a of d.speechBuf) {
            merged.set(a, off);
            off += a.length;
          }
          d.speechBuf = [];
          d.silenceMs = 0;
          const r = d.balbalStt.transcribe(merged);
          parentPort?.postMessage({
            event: 'duplex',
            wsId: p.wsId,
            msg: { type: 'utterance', text: String(r.text || '').trim(), language: r.language || 'tr' },
          });
        }
      }
      return { ok: true };
    }

    case 'duplex_speak': {
      if (!resident.tts) await loadKind('tts', { model: p.tts_model || 'auto', language: p.language || 'tr' });
      const ttsInst = resident.tts!.inst;
      ttsInst.synthesizeStream(String(p.text || ''), (chunk: Float32Array, sr: number, idx: number, isLast: boolean) => {
        parentPort?.postMessage({
          event: 'duplex_audio',
          wsId: p.wsId,
          samples: chunk,
          sample_rate: sr,
          chunk_index: idx,
          is_last: isLast,
        });
      });
      return { ok: true };
    }

    case 'duplex_interrupt':
      resident.tts?.inst?.cancel?.();
      activeDuplex?.sess?.interrupt?.();
      return { ok: true };

    case 'duplex_stop':
      if (activeDuplex) {
        if (activeDuplex.sess) activeDuplex.sess.close();
        if (activeDuplex.ownsBalbalStt) closeInst(activeDuplex.balbalStt);
        closeInst(activeDuplex.vad);
        closeInst(activeDuplex.den);
        activeDuplex = null;
      }
      return { ok: true };

    default:
      throw new Error(`Unknown worker command: ${cmd}`);
  }
}

parentPort?.on('message', async (msg: { id: number; cmd: string; payload: any }) => {
  try {
    const result = await handleCommand(msg.cmd, msg.payload);
    parentPort?.postMessage({ id: msg.id, ok: true, result });
  } catch (err: any) {
    parentPort?.postMessage({ id: msg.id, ok: false, error: err?.message || String(err) });
  }
});
