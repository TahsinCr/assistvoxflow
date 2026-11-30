import { existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { workerData } from 'node:worker_threads';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const ROOT = path.resolve(workerData?.root || process.env.AVF_WORKBENCH_ROOT || path.resolve(__dirname, '../../../..'));
export const MODELS_DIR = path.join(ROOT, 'data', 'models');

const avfPath = pathToFileURL(path.join(ROOT, 'bindings/node/src/index.mjs')).href;
export const avf: any = await import(avfPath);

export type ModelKind = 'stt' | 'tts' | 'vad' | 'denoiser';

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

export const resident: Record<ModelKind, ResidentEntry | null> = {
  stt: null,
  tts: null,
  vad: null,
  denoiser: null,
};

const registry = new avf.ModelRegistry(MODELS_DIR);

export function isBalbalFile(p: string): boolean {
  const base = path.basename(p);
  return base.startsWith('balbal-') && base.endsWith('.gguf') && existsSync(p);
}

export async function resolveModelPath(kind: ModelKind, model: string): Promise<string | null> {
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

export function recordUse(kind: ModelKind, elapsedMs: number): void {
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

export function getResidentStatus(withUsage = false): Record<ModelKind, Record<string, any> | null> {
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

export function closeInst(inst: any): void {
  if (inst && typeof inst.close === 'function') {
    try {
      inst.close();
    } catch {
      // ignore
    }
  }
}

export function unloadKind(kind: ModelKind): void {
  const prev = resident[kind];
  if (prev) {
    closeInst(prev.inst);
    resident[kind] = null;
  }
}

export function countLoadedModels(): number {
  let count = 0;
  for (const k of ['stt', 'tts', 'vad', 'denoiser'] as const) {
    if (resident[k] !== null) count += 1;
  }
  return count;
}

export function unloadAllKinds(): void {
  for (const k of ['stt', 'tts', 'vad', 'denoiser'] as const) {
    unloadKind(k);
  }
}

export async function loadKind(kind: ModelKind, cfg: Record<string, any>): Promise<Record<string, any>> {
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
    isBalbal = isBalbalFile(modelPath);
    inst = await avf.STT.create({
      model: modelPath,
      language: String(cfg.language || 'auto'),
      backend,
      deviceIndex,
      threads,
      temperature: isBalbal ? Number(cfg.balbal_temperature ?? 1.0) : Number(cfg.temperature || 0),
      whisper: {
        flashAttn: Boolean(cfg.flash_attn ?? true),
        beamSize: Number(cfg.beam_size || 0),
        initialPrompt: cfg.initial_prompt || null,
      },
      balbal: {
        blankBias: Number(cfg.balbal_blank_bias ?? 0.0),
        itn: Boolean(cfg.balbal_itn ?? true),
      },
    });
    engine = inst.engineName === 'balbal' ? 'balbal-ggml' : 'whisper-ggml';
    activeBackend = inst.activeBackend;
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
      streamChunkTolerancePct: cfg.stream_chunk_tolerance_pct !== undefined ? Number(cfg.stream_chunk_tolerance_pct) : 30,
      streamMaxChunkTokens: cfg.stream_max_chunk_tokens !== undefined ? Number(cfg.stream_max_chunk_tokens) : 240,
      streamAdaptive: cfg.stream_adaptive !== undefined ? Boolean(cfg.stream_adaptive) : true,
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
