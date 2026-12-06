import express, { Request, RequestHandler, Response } from 'express';
import { ChildProcess, fork, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import multer from 'multer';
import { WebSocket, WebSocketServer } from 'ws';
import { createHash } from 'node:crypto';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

import { getSystemStats } from './telemetry.js';
import { encodeWavInt16, float32ToPcm16Bytes, pcm16BytesToFloat32, withTempAudioFile } from './wav.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../../../..');
const MODELS_DIR = path.join(ROOT, 'data', 'models');
const REPORTS_DIR = path.join(ROOT, 'benchmarks', 'reports');
const BENCH_SCRIPT = path.join(ROOT, 'benchmarks', 'run_benchmark.py');
const CONFIG_PATH = path.join(ROOT, 'data', 'workbench.config.json');
const CATALOG_PATH = path.join(ROOT, 'manifests', 'models.catalog.json');
const WEB_DIST_DIR = path.join(ROOT, 'tools', 'workbench', 'web', 'dist');

fs.mkdirSync(MODELS_DIR, { recursive: true });

// ---------------------------------------------------------------------------
// Dedicated Inference Child Process + Thread Host
// (non-blocking chunk streaming via worker_threads, 100% OS RAM/VRAM reclaim on unload)
// ---------------------------------------------------------------------------

const EMPTY_MODELS = { stt: null, tts: null, vad: null, denoiser: null };

let worker: ChildProcess | null = null;
let workerStopPromise: Promise<void> | null = null;
let activeLoads = 0;

interface StaticInfo {
  capabilities: any;
  compute_devices: any[];
  audio_devices: any;
  resolved_defaults: any;
}

let cachedStaticInfo: StaticInfo | null = null;
let staticInfoPromise: Promise<StaticInfo> | null = null;

let nextReqId = 1;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; owner: ChildProcess }>();
const wsClients = new Map<string, WebSocket>();
let activeTtsWsId: string | null = null;
let activeTtsRun: Promise<any> | null = null;
const wsTtsStreams = new Map<
  string,
  {
    pacing: 'just_in_time' | 'burst';
    safetyBufferMs: number;
    tolerancePct: number;
    recentSynthMs: number[];
    startedAt: number;
    emittedAudioMs: number;
    emittedChunks: number;
    queue: any[];
    pumping: boolean;
    stopped: boolean;
    cancelWait: (() => void) | null;
  }
>();

function abortTtsStreamWait(st: { stopped: boolean; queue: any[]; cancelWait: (() => void) | null }): void {
  st.stopped = true;
  st.queue = [];
  if (st.cancelWait) {
    const wake = st.cancelWait;
    st.cancelWait = null;
    wake();
  }
}

function waitCancellable(
  st: { stopped: boolean; cancelWait: (() => void) | null },
  ms: number,
): Promise<void> {
  if (ms <= 0 || st.stopped) return Promise.resolve();
  return new Promise<void>((resolve) => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const done = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      if (st.cancelWait === done) st.cancelWait = null;
      resolve();
    };
    st.cancelWait = done;
    timer = setTimeout(done, ms);
  });
}

function rejectPendingForWorker(owner: ChildProcess, err: Error): void {
  for (const [id, entry] of pending.entries()) {
    if (entry.owner === owner) {
      pending.delete(id);
      entry.reject(err);
    }
  }
}

function handleWorkerMessage(msg: any): void {
  if (typeof msg.id === 'number') {
    const entry = pending.get(msg.id);
    if (!entry) return;
    pending.delete(msg.id);
    if (msg.ok) entry.resolve(msg.result);
    else entry.reject(new Error(msg.error || 'Worker error'));
    return;
  }

  const ws = msg.wsId ? wsClients.get(msg.wsId) : undefined;
  if (!ws) return;

  if (msg.event === 'tts_chunk') {
    const st = wsTtsStreams.get(msg.wsId);
    if (st && !st.stopped) {
      st.queue.push(msg);
      void pumpTtsQueue(msg.wsId);
    }
  } else if (msg.event === 'duplex') {
    sendJson(ws, msg.msg);
  } else if (msg.event === 'duplex_audio') {
    const samples: Float32Array = msg.samples instanceof Float32Array ? msg.samples : new Float32Array(msg.samples);
    sendJson(ws, {
      type: 'tts_chunk',
      chunk_index: msg.chunk_index,
      is_last: msg.is_last,
      sample_rate: msg.sample_rate,
      synthesis_id: msg.synthesis_id,
    });
    if (ws.readyState === WebSocket.OPEN) ws.send(float32ToPcm16Bytes(samples));
  }
}

function ensureWorker(): ChildProcess {
  if (worker && worker.connected && !worker.killed && worker.exitCode === null) {
    return worker;
  }
  const child = fork(path.join(__dirname, 'workerHost.js'), [], {
    serialization: 'advanced',
    env: {
      ...process.env,
      AVF_WORKBENCH_ROOT: ROOT,
    },
  });
  worker = child;
  child.on('message', handleWorkerMessage);
  child.on('error', (err: Error) => {
    console.error('[workbench-worker] error:', err);
    rejectPendingForWorker(child, err);
    if (worker === child) worker = null;
  });
  child.on('exit', (code, signal) => {
    rejectPendingForWorker(child, new Error(`Inference worker exited (code=${code}, signal=${signal})`));
    if (worker === child) worker = null;
  });
  return child;
}

async function recycleWorkerIfIdle(): Promise<boolean> {
  if (workerStopPromise) {
    await workerStopPromise;
    return false;
  }
  if (!worker || pending.size > 0 || activeTtsRun !== null || activeLoads > 0) {
    return false;
  }
  const child = worker;
  worker = null;
  workerStopPromise = new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(killTimer);
      workerStopPromise = null;
      resolve();
    };
    const killTimer = setTimeout(() => {
      try {
        if (child.exitCode === null) child.kill('SIGKILL');
      } catch {
        // ignore
      }
      finish();
    }, 1500);
    child.once('exit', finish);
    try {
      if (child.connected) child.disconnect();
    } catch {
      // ignore
    }
    try {
      if (child.exitCode === null) child.kill('SIGTERM');
      else finish();
    } catch {
      finish();
    }
  });
  await workerStopPromise;
  return true;
}

async function callWorker<T = any>(cmd: string, payload: any = {}): Promise<T> {
  if (workerStopPromise) await workerStopPromise;
  const child = ensureWorker();
  return new Promise<T>((resolve, reject) => {
    const id = nextReqId++;
    pending.set(id, { resolve, reject, owner: child });
    try {
      child.send({ id, cmd, payload });
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}

function sendJson(ws: WebSocket | undefined, obj: any): void {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

async function pumpTtsQueue(wsId: string): Promise<void> {
  const st = wsTtsStreams.get(wsId);
  const ws = wsClients.get(wsId);
  if (!st || !ws || st.pumping) return;
  st.pumping = true;
  try {
    while (st.queue.length > 0 && !st.stopped && ws.readyState === WebSocket.OPEN) {
      const ev = st.queue.shift()!;
      const synthMs = Number(ev.chunk_wall_ms ?? 0);
      if (Number.isFinite(synthMs) && synthMs > 0) {
        st.recentSynthMs.push(synthMs);
        if (st.recentSynthMs.length > 5) st.recentSynthMs.shift();
      }
      const maxSynthMs = st.recentSynthMs.length > 0 ? Math.max(...st.recentSynthMs) : 0;
      const adaptiveLeadMs = maxSynthMs * (1 + st.tolerancePct / 100) + st.safetyBufferMs;

      if (st.startedAt === 0) st.startedAt = performance.now();
      if (st.pacing === 'just_in_time' && st.emittedChunks >= 2 && st.emittedAudioMs > 0) {
        const playedMs = performance.now() - st.startedAt;
        const bufferedAheadMs = st.emittedAudioMs - playedMs;
        const waitMs = bufferedAheadMs - adaptiveLeadMs;
        if (waitMs > 5) {
          await waitCancellable(st, waitMs);
        }
        if (st.stopped || ws.readyState !== WebSocket.OPEN) break;
      }
      const rawSamples = ev.samples;
      const samples: Float32Array = rawSamples instanceof Float32Array ? rawSamples : new Float32Array(rawSamples);
      const pcm16 = float32ToPcm16Bytes(samples);
      const nowBufferedSec = Math.max(
        0,
        Math.round(((st.emittedAudioMs - (performance.now() - st.startedAt)) / 1000) * 100) / 100,
      );
      sendJson(ws, {
        type: 'chunk_meta',
        index: ev.chunk_index,
        chunk_index: ev.chunk_index,
        is_last: ev.is_last,
        sample_rate: ev.sample_rate,
        samples: samples.length,
        audio_ms: ev.audio_ms,
        audio_sec: Math.round((ev.audio_ms / 1000) * 1000) / 1000,
        trimmed_ms: ev.trimmed_ms,
        chunk_wall_ms: ev.chunk_wall_ms ?? ev.elapsed_ms,
        chunk_rtf: ev.chunk_rtf ?? 0,
        elapsed_ms: ev.elapsed_ms,
        buffered_ahead_sec: nowBufferedSec,
        adaptive_lead_sec: Math.round((adaptiveLeadMs / 1000) * 100) / 100,
        pace_mode: st.pacing,
      });
      if (ws.readyState === WebSocket.OPEN) ws.send(pcm16);
      st.emittedAudioMs += ev.audio_ms;
      st.emittedChunks += 1;
    }
  } finally {
    st.pumping = false;
  }
}

// (worker lifecycle events attached dynamically in ensureWorker)

// ---------------------------------------------------------------------------
// Catalog & Local Model Discovery
// ---------------------------------------------------------------------------

interface DownloadState {
  status: string;
  pct: number;
  error: string | null;
}

const downloadStates = new Map<string, DownloadState>();

function readCatalog(): any[] {
  try {
    const raw = JSON.parse(fs.readFileSync(CATALOG_PATH, 'utf8'));
    return Array.isArray(raw.models) ? raw.models : [];
  } catch {
    return [];
  }
}

type LocalModelKind = 'stt' | 'tts' | 'vad' | 'denoiser';

function localModelKind(filename: string): LocalModelKind | null {
  if (filename.endsWith('.bin')) {
    if (filename.includes('silero')) return 'vad';
    if (filename.startsWith('ggml-')) return 'stt';
  }
  if (filename.endsWith('.gguf')) return filename.startsWith('balbal-') ? 'stt' : 'tts';
  if (filename.includes('gtcrn') && filename.endsWith('.safetensors')) return 'denoiser';
  return null;
}

function ignoreMissingModel<T>(err: NodeJS.ErrnoException, fallback: T): T {
  if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return fallback;
  throw err;
}

async function modelInventory() {
  const catalog = readCatalog();
  const catalogNames = new Set(catalog.map((model) => model.filename));
  const entries = await fs.promises.readdir(MODELS_DIR, { withFileTypes: true })
    .catch((err) => ignoreMissingModel(err, []));
  type LocalModel = { filename: string; path: string; size_mb: number };
  const models: Record<LocalModelKind, LocalModel[]> = {
    stt: [], tts: [], vad: [], denoiser: [],
  };
  const sizes = new Map<string, number>();

  const stats = await Promise.all(entries.map(async (entry) => {
    const kind = entry.isFile() ? localModelKind(entry.name) : null;
    if (!kind && !catalogNames.has(entry.name)) return null;

    const modelPath = path.join(MODELS_DIR, entry.name);
    const stat = await fs.promises.stat(modelPath).catch((err) => ignoreMissingModel(err, null));
    if (!stat?.isFile()) return null;
    const size_mb = Math.round((stat.size / (1024 * 1024)) * 100) / 100;
    return { kind, model: { filename: entry.name, path: modelPath, size_mb } };
  }));
  for (const entry of stats) {
    if (!entry) continue;
    sizes.set(entry.model.filename, entry.model.size_mb);
    if (entry.kind) models[entry.kind].push(entry.model);
  }
  for (const files of Object.values(models)) {
    files.sort((a, b) => a.filename.localeCompare(b.filename));
  }
  return {
    models,
    catalog: catalog.map((model) => ({
      ...model,
      downloaded: sizes.has(model.filename),
      size_mb: sizes.get(model.filename) ?? null,
      download_state: downloadStates.get(model.filename) ?? null,
    })),
  };
}

function resolveDownloadUrl(m: any): string | null {
  const url = String(m.url || '');
  if (!url || url.startsWith('local-gguf://') || url.startsWith('hf-whisper://')) return null;
  return url;
}

async function downloadFile(url: string, destPath: string, filename: string, sha256?: string): Promise<void> {
  downloadStates.set(filename, { status: 'downloading', pct: 0, error: null });
  let tempDir: string | undefined;
  try {
    const res = await fetch(url, { redirect: 'follow' });
    if (!res.ok || !res.body) {
      await res.body?.cancel();
      throw new Error(`HTTP ${res.status}`);
    }
    tempDir = await fs.promises.mkdtemp(path.join(path.dirname(destPath), '.download-'));
    const tmpPath = path.join(tempDir, 'model');
    const total = Number(res.headers.get('content-length') || 0);
    const hash = sha256 ? createHash('sha256') : null;
    let received = 0;
    // Node's fetch implements the same stream interface as node:stream/web.
    const body = res.body as unknown as Parameters<typeof Readable.fromWeb>[0];
    await pipeline(
      Readable.fromWeb(body),
      async function* (source: AsyncIterable<Buffer>) {
        for await (const chunk of source) {
          hash?.update(chunk);
          received += chunk.byteLength;
          if (total > 0) {
            downloadStates.set(filename, {
              status: 'downloading',
              pct: Math.min(99, Math.round((received / total) * 100)),
              error: null,
            });
          }
          yield chunk;
        }
      },
      fs.createWriteStream(tmpPath),
    );
    if (hash && hash.digest('hex') !== sha256?.toLowerCase()) {
      throw new Error(`SHA-256 mismatch for ${filename}`);
    }
    await fs.promises.rename(tmpPath, destPath);
    downloadStates.set(filename, { status: 'done', pct: 100, error: null });
  } catch (err: any) {
    downloadStates.set(filename, { status: 'error', pct: 0, error: err?.message || String(err) });
  } finally {
    if (tempDir) {
      try {
        await fs.promises.rm(tempDir, { recursive: true, force: true });
      } catch (err) {
        console.warn('[workbench] Failed to clean download directory:', err);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Express App & Routes
// ---------------------------------------------------------------------------

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 128 * 1024 * 1024 } });
app.use(express.json({ limit: '16mb' }));

function limitRequests(maxRequests: number): RequestHandler {
  const windowMs = 60_000;
  let resetAt = 0;
  let accepted = 0;

  return (_req, res, next) => {
    const now = performance.now();
    if (now >= resetAt) {
      resetAt = now + windowMs;
      accepted = 0;
    }
    if (accepted >= maxRequests) {
      res.setHeader('Retry-After', Math.ceil((resetAt - now) / 1000));
      res.status(429).json({ detail: 'Too many requests. Try again later.' });
      return;
    }
    accepted++;
    next();
  };
}

const asBool = (v: any, def = false): boolean => {
  if (v === undefined || v === null || v === '') return def;
  if (typeof v === 'boolean') return v;
  return String(v).toLowerCase() === 'true' || String(v) === '1';
};

const asNum = (v: any, def: number): number => {
  if (v === undefined || v === null || v === '') return def;
  const n = Number(v);
  return Number.isFinite(n) ? n : def;
};

async function getStaticInfo(): Promise<StaticInfo> {
  if (cachedStaticInfo) return cachedStaticInfo;
  if (!staticInfoPromise) {
    staticInfoPromise = (async () => {
      const hadWorker = worker !== null;
      const extra = await callWorker('info_extra');
      const staticData: StaticInfo = {
        capabilities: extra.capabilities,
        compute_devices: extra.compute_devices,
        audio_devices: extra.audio_devices,
        resolved_defaults: extra.resolved_defaults,
      };
      cachedStaticInfo = staticData;
      const hasLoaded = Object.values(extra.loaded_models || {}).some(Boolean);
      if (!hadWorker && !hasLoaded) {
        await recycleWorkerIfIdle();
      }
      return staticData;
    })().finally(() => {
      staticInfoPromise = null;
    });
  }
  const res = await staticInfoPromise;
  return res!;
}

app.get('/api/info', async (_req: Request, res: Response) => {
  try {
    const staticData = await getStaticInfo();
    const loaded_models = worker ? await callWorker('status', { withUsage: false }) : { ...EMPTY_MODELS };
    res.json({
      ...staticData,
      loaded_models,
      ...await modelInventory(),
      options: {
        backends: ['auto', 'vulkan', 'gpu', 'cpu'],
        stt_stream_modes: ['none', 'auto', 'local_agreement', 'token_timestamps'],
        denoise_modes: ['off', 'vad_only', 'stt_only', 'full'],
        barge_in_strategies: ['immediate', 'sustained', 'high_threshold', 'stt_confirmed'],
        tts_voices: ['', 'F1', 'F2', 'F3', 'F4', 'F5', 'M1', 'M2', 'M3', 'M4', 'M5'],
        languages: ['auto', 'tr', 'en', 'de', 'fr', 'es', 'ja', 'ko'],
      },
    });
  } catch (err: any) {
    res.status(500).json({ detail: err.message });
  }
});

app.get('/api/config', limitRequests(120), (_req: Request, res: Response) => {
  try {
    if (!fs.existsSync(CONFIG_PATH)) {
      res.json({});
      return;
    }
    const raw = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
    res.json(raw && typeof raw === 'object' ? raw : {});
  } catch {
    res.json({});
  }
});

app.post('/api/config', limitRequests(60), (req: Request, res: Response) => {
  try {
    if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
      res.status(400).json({ detail: 'Invalid config object' });
      return;
    }
    fs.mkdirSync(path.dirname(CONFIG_PATH), { recursive: true });
    const tmp = `${CONFIG_PATH}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(req.body, null, 2) + '\n', 'utf8');
    fs.renameSync(tmp, CONFIG_PATH);
    res.json({ ok: true });
  } catch (err: any) {
    res.status(500).json({ detail: err.message });
  }
});

app.get('/api/models/catalog', async (_req: Request, res: Response, next) => {
  try {
    res.json(await modelInventory());
  } catch (err) {
    next(err);
  }
});

app.post('/api/models/load', async (req: Request, res: Response) => {
  activeLoads += 1;
  try {
    const kind = String(req.body?.kind || '');
    if (!['stt', 'tts', 'vad', 'denoiser'].includes(kind)) {
      res.status(400).json({ detail: `Unsupported model kind: ${kind}` });
      return;
    }
    if (kind === 'tts' && activeTtsWsId) {
      if (worker) void callWorker('tts_stream_cancel').catch(() => {});
      const st = wsTtsStreams.get(activeTtsWsId);
      if (st) {
        st.stopped = true;
        st.queue = [];
      }
    }
    const meta = await callWorker('load_model', { kind, cfg: req.body });
    res.json({ kind, meta });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  } finally {
    activeLoads = Math.max(0, activeLoads - 1);
  }
});

app.post('/api/models/unload', async (req: Request, res: Response) => {
  try {
    const kind = String(req.body?.kind || '');
    if (!worker) {
      res.json({ unloaded: kind, worker_recycled: false });
      return;
    }
    const out = await callWorker('unload_model', { kind });
    let recycled = false;
    if (out && out.remaining_models === 0 && !out.active_duplex) {
      recycled = await recycleWorkerIfIdle();
    }
    res.json({ unloaded: kind, worker_recycled: recycled });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/models/reload', async (req: Request, res: Response) => {
  try {
    const kind = String(req.body?.kind || '');
    const meta = await callWorker('reload_model', { kind });
    res.json({ kind, meta });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.get('/api/system/usage', async (_req: Request, res: Response) => {
  try {
    if (!worker) {
      const stats = await getSystemStats(null);
      res.json({ ...stats, models: { ...EMPTY_MODELS } });
      return;
    }
    const [stats, models] = await Promise.all([
      getSystemStats(worker.pid ?? null),
      callWorker('status', { withUsage: true }),
    ]);
    res.json({ ...stats, models });
  } catch (err: any) {
    res.status(500).json({ detail: err.message });
  }
});

app.post('/api/models/download', limitRequests(20), (req: Request, res: Response) => {
  const filename = String(req.body?.filename || '').trim();
  const entry = readCatalog().find((m) => m.filename === filename);
  if (!entry) {
    res.status(404).json({ detail: `Model not found in catalog: ${filename}` });
    return;
  }
  const dest = path.join(MODELS_DIR, filename);
  if (fs.existsSync(dest)) {
    res.json({ status: 'already_exists', filename });
    return;
  }
  const url = resolveDownloadUrl(entry);
  if (!url) {
    res.status(400).json({ detail: `Local model conversion required: ${entry.url}` });
    return;
  }
  if (downloadStates.get(filename)?.status === 'downloading') {
    res.json({ status: 'already_downloading', filename });
    return;
  }
  void downloadFile(url, dest, filename, entry.sha256);
  res.json({ status: 'started', filename });
});

app.post('/api/models/delete', limitRequests(20), async (req: Request, res: Response) => {
  const filename = String(req.body?.filename || '').trim();
  if (!filename || filename === '.' || filename === '..' ||
      filename !== path.posix.basename(filename) || filename !== path.win32.basename(filename)) {
    res.status(400).json({ detail: 'Expected a local model filename' });
    return;
  }
  const p = path.join(MODELS_DIR, filename);
  try {
    await fs.promises.unlink(p);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
      res.status(404).json({ detail: `Model not found on disk: ${filename}` });
    } else {
      res.status(400).json({ detail: (err as Error).message });
    }
    return;
  }
  downloadStates.delete(filename);
  res.json({ deleted: filename });
});

app.post('/api/tts', async (req: Request, res: Response) => {
  try {
    const r = await callWorker('tts_synthesize', req.body || {});
    const wavBuf = encodeWavInt16(r.samples, r.sample_rate, 1);
    res.json({
      active_backend: r.active_backend,
      used_preloaded: r.used_preloaded,
      load_ms: r.load_ms,
      sample_rate: r.sample_rate,
      audio_sec: r.audio_sec,
      wall_ms: r.wall_ms,
      ttfa_ms: r.ttfa_ms,
      rtf: r.rtf,
      chunks: r.chunks,
      wav_base64: wavBuf.toString('base64'),
    });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/stt', upload.single('file'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      res.status(400).json({ detail: 'Missing audio file' });
      return;
    }
    const b = req.body || {};
    const ext = path.extname(req.file.originalname) || '.wav';
    const out = await withTempAudioFile(req.file.buffer, ext, (wavPath) =>
      callWorker('stt_transcribe', {
        wavPath,
        model: String(b.model || 'auto'),
        language: String(b.language || 'auto'),
        backend: String(b.backend || 'auto'),
        device_index: asNum(b.device_index, -1),
        threads: asNum(b.threads, 0),
        beam_size: asNum(b.beam_size, 0),
        temperature: asNum(b.temperature, 0.0),
        initial_prompt: String(b.initial_prompt || ''),
        flash_attn: asBool(b.flash_attn, true),
        use_vad: asBool(b.use_vad, false),
        vad_threshold: asNum(b.vad_threshold, 0.5),
        denoise: asBool(b.denoise, false),
        use_hpf: asBool(b.use_hpf, false),
        use_agc2: asBool(b.use_agc2, false),
        balbal_itn: asBool(b.balbal_itn, true),
        balbal_temperature: asNum(b.balbal_temperature, 1.0),
        balbal_blank_bias: asNum(b.balbal_blank_bias, 0.0),
        use_loaded: asBool(b.use_loaded, true),
      }),
    );
    res.json(out);
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/denoise', upload.single('file'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      res.status(400).json({ detail: 'Missing audio file' });
      return;
    }
    const b = req.body || {};
    const ext = path.extname(req.file.originalname) || '.wav';
    const r = await withTempAudioFile(req.file.buffer, ext, (wavPath) =>
      callWorker('denoise', {
        wavPath,
        add_noise_level: asNum(b.add_noise_level, 0.0),
        use_loaded: asBool(b.use_loaded, true),
      }),
    );
    res.json({
      used_preloaded: r.used_preloaded,
      audio_sec: r.audio_sec,
      wall_ms: r.wall_ms,
      rtf: r.rtf,
      input_wav_base64: encodeWavInt16(new Float32Array(r.pcmIn), 16000, 1).toString('base64'),
      denoised_wav_base64: encodeWavInt16(new Float32Array(r.pcmOut), 16000, 1).toString('base64'),
    });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/audio-lab', upload.single('file'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      res.status(400).json({ detail: 'Missing audio file' });
      return;
    }
    const b = req.body || {};
    const ext = path.extname(req.file.originalname) || '.wav';
    const r = await withTempAudioFile(req.file.buffer, ext, (wavPath) =>
      callWorker('audio_lab', {
        wavPath,
        add_noise_level: asNum(b.add_noise_level, 0.0),
        use_hpf: asBool(b.use_hpf, false),
        use_agc2: asBool(b.use_agc2, false),
        use_denoiser: asBool(b.use_denoiser, false),
        run_vad: asBool(b.run_vad, true),
        vad_threshold: asNum(b.vad_threshold, 0.5),
        run_stt: asBool(b.run_stt, true),
        compare_raw_stt: asBool(b.compare_raw_stt, true),
        stt_model: String(b.stt_model || 'auto'),
        language: String(b.language || 'auto'),
        backend: String(b.backend || 'auto'),
        reference_text: String(b.reference_text || ''),
        balbal_itn: asBool(b.balbal_itn, true),
        balbal_temperature: asNum(b.balbal_temperature, 1.0),
        balbal_blank_bias: asNum(b.balbal_blank_bias, 0.0),
      }),
    );
    res.json({
      audio_sec: r.audio_sec,
      wall_ms: r.wall_ms,
      applied: r.applied,
      in_rms_db: r.in_rms_db,
      in_peak_db: r.in_peak_db,
      out_rms_db: r.out_rms_db,
      out_peak_db: r.out_peak_db,
      vad_speech: r.vad_speech,
      stt_text: r.stt_text,
      stt_lang: r.stt_lang,
      stt_metrics: r.stt_metrics,
      raw_stt_text: r.raw_stt_text,
      raw_stt_lang: r.raw_stt_lang,
      raw_stt_metrics: r.raw_stt_metrics,
      input_wav_base64: encodeWavInt16(new Float32Array(r.pcmIn), 16000, 1).toString('base64'),
      output_wav_base64: encodeWavInt16(new Float32Array(r.pcmOut), 16000, 1).toString('base64'),
    });
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/audio-lab-bench', upload.single('file'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      res.status(400).json({ detail: 'Missing audio file' });
      return;
    }
    const b = req.body || {};
    const ext = path.extname(req.file.originalname) || '.wav';
    const parseJsonArr = (raw: any, fallback: string[]) => {
      try {
        const v = JSON.parse(String(raw || '[]'));
        return Array.isArray(v) && v.length > 0 ? v : fallback;
      } catch {
        return fallback;
      }
    };
    const out = await withTempAudioFile(req.file.buffer, ext, (wavPath) =>
      callWorker('audio_lab_bench', {
        wavPath,
        add_noise_level: asNum(b.add_noise_level, 0.0),
        presets: parseJsonArr(b.presets_json, ['raw', 'hpf', 'agc2', 'hpf+agc2', 'gtcrn', 'hpf+agc2+gtcrn']),
        stt_models: parseJsonArr(b.stt_models_json, [String(b.stt_model || 'auto')]),
        language: String(b.language || 'auto'),
        backend: String(b.backend || 'auto'),
        reference_text: String(b.reference_text || ''),
        balbal_itn: asBool(b.balbal_itn, true),
        balbal_temperature: asNum(b.balbal_temperature, 1.0),
        balbal_blank_bias: asNum(b.balbal_blank_bias, 0.0),
      }),
    );
    res.json(out);
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/barge-in-benchmark', async (req: Request, res: Response) => {
  try {
    const out = await callWorker('barge_in_benchmark', req.body || {});
    res.json(out);
  } catch (err: any) {
    res.status(400).json({ detail: err.message });
  }
});

// ---------------------------------------------------------------------------
// Hardware Benchmark Suite Runner & Saved Reports (benchmarks/reports/)
// ---------------------------------------------------------------------------

const REPORT_FILE_RE = /^[A-Za-z0-9_.-]+\.(json|md)$/;
const ALLOWED_SUITES = new Set(['tts', 'stt', 'vad', 'denoiser', 'audio_proc', 'session']);
const ALLOWED_BACKENDS = new Set(['auto', 'gpu', 'cpu', 'vulkan']);
const SAFE_ARG_RE = /^[A-Za-z0-9_,./-]+$/;

function listSavedBenchmarkReports() {
  fs.mkdirSync(REPORTS_DIR, { recursive: true });
  const files = fs.readdirSync(REPORTS_DIR).filter((f) => REPORT_FILE_RE.test(f));
  const grouped = new Map<
    string,
    { id: string; json_file: string | null; md_file: string | null; mtime_ms: number; size_kb: number; summary: any }
  >();

  for (const file of files) {
    const ext = file.endsWith('.json') ? '.json' : '.md';
    const id = file.slice(0, -ext.length);
    const full = path.join(REPORTS_DIR, file);
    let st: fs.Stats;
    try {
      st = fs.statSync(full);
    } catch {
      continue;
    }
    let entry = grouped.get(id);
    if (!entry) {
      entry = { id, json_file: null, md_file: null, mtime_ms: st.mtimeMs, size_kb: 0, summary: null };
      grouped.set(id, entry);
    }
    if (st.mtimeMs > entry.mtime_ms) entry.mtime_ms = st.mtimeMs;
    entry.size_kb = Math.round((entry.size_kb + st.size / 1024) * 10) / 10;
    if (ext === '.json') {
      entry.json_file = file;
      try {
        const parsed = JSON.parse(fs.readFileSync(full, 'utf8'));
        const suiteKeys = parsed?.suites && typeof parsed.suites === 'object' ? Object.keys(parsed.suites) : [];
        entry.summary = {
          timestamp_utc: parsed?.timestamp_utc || null,
          primary_device: parsed?.hardware?.primary_device || null,
          os: parsed?.hardware?.os || null,
          arch: parsed?.hardware?.arch || null,
          suites: suiteKeys,
        };
      } catch {
        // Ignore malformed JSON preview metadata
      }
    } else {
      entry.md_file = file;
    }
  }

  return Array.from(grouped.values()).sort((a, b) => b.mtime_ms - a.mtime_ms);
}

app.get('/api/benchmark/reports', (_req: Request, res: Response) => {
  try {
    res.json({ reports: listSavedBenchmarkReports() });
  } catch (err: any) {
    res.status(500).json({ detail: err.message });
  }
});

app.get('/api/benchmark/reports/:filename', limitRequests(120), (req: Request, res: Response) => {
  const filename = String(req.params.filename || '');
  if (!REPORT_FILE_RE.test(filename)) {
    res.status(400).json({ detail: 'Invalid report filename' });
    return;
  }
  const full = path.join(REPORTS_DIR, filename);
  if (!fs.existsSync(full)) {
    res.status(404).json({ detail: 'Report not found' });
    return;
  }
  if (filename.endsWith('.json')) {
    res.type('application/json').send(fs.readFileSync(full, 'utf8'));
  } else {
    res.type('text/markdown; charset=utf-8').send(fs.readFileSync(full, 'utf8'));
  }
});

let benchmarkRunning = false;
app.post('/api/benchmark/run', limitRequests(10), (req: Request, res: Response) => {
  if (benchmarkRunning) {
    res.status(429).json({ detail: 'A benchmark is already running.' });
    return;
  }
  if (!fs.existsSync(BENCH_SCRIPT)) {
    res.status(404).json({ detail: 'benchmarks/run_benchmark.py not found' });
    return;
  }
  const b = (req.body || {}) as Record<string, any>;
  const suites = Array.isArray(b.suites)
    ? b.suites.map((s) => String(s).trim()).filter((s) => ALLOWED_SUITES.has(s))
    : ['tts', 'stt'];
  const backends = Array.isArray(b.backends)
    ? b.backends.map((x) => String(x).trim()).filter((x) => ALLOWED_BACKENDS.has(x))
    : ['auto'];
  if (suites.length === 0 || backends.length === 0) {
    res.status(400).json({ detail: 'Select at least one valid suite and backend' });
    return;
  }

  const warmup = Math.max(0, Math.min(10, Math.trunc(asNum(b.warmup, 1))));
  const runs = Math.max(1, Math.min(20, Math.trunc(asNum(b.runs, 3))));
  const deviceIdx = Math.trunc(asNum(b.device_index, -1));
  const threads = Math.max(0, Math.min(64, Math.trunc(asNum(b.threads, 0))));
  const saveReport = asBool(b.save, true);

  const args = [
    BENCH_SCRIPT,
    '--suite',
    suites.join(','),
    '--backends',
    backends.join(','),
    '--device-index',
    String(deviceIdx),
    '--threads',
    String(threads),
    '--warmup',
    String(warmup),
    '--runs',
    String(runs),
  ];

  const ttsModels = String(b.tts_models || '').trim();
  if (ttsModels && ttsModels !== 'auto' && SAFE_ARG_RE.test(ttsModels)) {
    args.push('--tts-models', ttsModels);
  }
  const sttModels = String(b.stt_models || '').trim();
  if (sttModels && sttModels !== 'auto' && SAFE_ARG_RE.test(sttModels)) {
    args.push('--stt-models', sttModels);
  }
  const ttsLang = String(b.tts_lang || '').trim();
  if (ttsLang && SAFE_ARG_RE.test(ttsLang)) args.push('--tts-lang', ttsLang);
  const sttLang = String(b.stt_lang || '').trim();
  if (sttLang && SAFE_ARG_RE.test(sttLang)) args.push('--stt-lang', sttLang);

  const compare = String(b.compare || '').trim();
  if (compare) {
    if (!REPORT_FILE_RE.test(compare) || !compare.endsWith('.json')) {
      res.status(400).json({ detail: 'Invalid compare report filename' });
      return;
    }
    const comparePath = path.join(REPORTS_DIR, compare);
    if (fs.existsSync(comparePath)) args.push('--compare', comparePath);
  }
  if (!saveReport) {
    args.push('--no-save');
  } else {
    fs.mkdirSync(REPORTS_DIR, { recursive: true });
    args.push('--out-dir', REPORTS_DIR);
  }

  const beforeFiles = new Set(fs.existsSync(REPORTS_DIR) ? fs.readdirSync(REPORTS_DIR) : []);

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const sendSse = (event: string, data: any) => {
    if (res.destroyed || res.writableEnded) return;
    res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  };

  const venvPy = path.join(ROOT, '.venv', 'bin', 'python');
  const pythonBin = fs.existsSync(venvPy) ? venvPy : 'python3';
  const env = { ...process.env };
  delete env.VK_LOADER_DRIVERS_DISABLE;
  const sharedLib = path.join(ROOT, 'build', 'libassistvoxflow.so');
  if (fs.existsSync(sharedLib)) env.ASSISTVOXFLOW_LIB = sharedLib;
  env.PYTHONUNBUFFERED = '1';

  sendSse('log', { line: `$ ${path.basename(pythonBin)} ${args.map((a) => path.basename(a) === 'run_benchmark.py' ? 'benchmarks/run_benchmark.py' : a).join(' ')}` });

  const child = spawn(pythonBin, args, { cwd: ROOT, env });
  benchmarkRunning = true;

  const pushChunk = (buf: Buffer) => {
    const text = buf.toString('utf8');
    for (const rawLine of text.split(/\r?\n/)) {
      const line = rawLine.trimEnd();
      if (line) sendSse('log', { line });
    }
  };

  child.stdout.on('data', pushChunk);
  child.stderr.on('data', pushChunk);

  res.on('close', () => {
    if (!res.writableEnded && child.pid !== undefined && child.exitCode === null && child.signalCode === null) {
      child.kill('SIGTERM');
    }
  });

  child.on('error', (err) => {
    sendSse('log', { line: `[ERR] ${err.message}` });
    sendSse('done', { code: 1, ok: false, new_reports: [] });
    if (!res.writableEnded) res.end();
  });

  child.on('close', (code) => {
    benchmarkRunning = false;
    if (res.destroyed || res.writableEnded) return;
    const afterFiles = fs.existsSync(REPORTS_DIR) ? fs.readdirSync(REPORTS_DIR) : [];
    const newReports = afterFiles.filter((f) => !beforeFiles.has(f) && REPORT_FILE_RE.test(f));
    sendSse('done', { code: code ?? 1, ok: code === 0, new_reports: newReports });
    if (!res.writableEnded) res.end();
  });
});

if (fs.existsSync(WEB_DIST_DIR)) {
  app.use(express.static(WEB_DIST_DIR));
  const indexPath = path.join(WEB_DIST_DIR, 'index.html');
  if (fs.existsSync(indexPath)) {
    const indexHtml = fs.readFileSync(indexPath);
    app.get('/{*splat}', (_req: Request, res: Response) => {
      res.type('html').send(indexHtml);
    });
  }
}

// ---------------------------------------------------------------------------
// HTTP + WebSocket Server (/ws/tts-live & /ws/duplex)
// ---------------------------------------------------------------------------

const server = http.createServer(app);
const wss = new WebSocketServer({ noServer: true });
let duplexPcmInFlight = 0;

function isAllowedWsOrigin(originHeader: string | undefined): boolean {
  if (!originHeader) return true;
  try {
    const parsed = new URL(originHeader);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
    return parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1' ||
      parsed.hostname === '::1' || parsed.hostname === '[::1]';
  } catch {
    return false;
  }
}

server.on('upgrade', (request, socket, head) => {
  if (!isAllowedWsOrigin(request.headers.origin)) {
    socket.write('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
    socket.destroy();
    return;
  }
  const pathname = new URL(request.url || '/', 'http://127.0.0.1').pathname;
  if (pathname === '/ws/tts-live' || pathname === '/ws/duplex') {
    wss.handleUpgrade(request, socket, head, (ws) => {
      wss.emit('connection', ws, request, pathname);
    });
  } else {
    socket.destroy();
  }
});

wss.on('connection', (ws: WebSocket, _req: http.IncomingMessage, pathname: string) => {
  const wsId = `ws_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  wsClients.set(wsId, ws);

  if (pathname === '/ws/tts-live') {
    wsTtsStreams.set(wsId, {
      pacing: 'just_in_time',
      safetyBufferMs: 500,
      tolerancePct: 30,
      recentSynthMs: [],
      startedAt: 0,
      emittedAudioMs: 0,
      emittedChunks: 0,
      queue: [],
      pumping: false,
      stopped: false,
      cancelWait: null,
    });
    ws.on('message', async (data, isBinary) => {
      if (isBinary) return;
      let msg: any;
      try {
        msg = JSON.parse(data.toString('utf8'));
      } catch {
        return;
      }
      const st = wsTtsStreams.get(wsId)!;
      if (msg.cmd === 'stop') {
        abortTtsStreamWait(st);
        if (activeTtsWsId === wsId) {
          activeTtsWsId = null;
          if (worker) void callWorker('tts_stream_cancel').catch(() => {});
        }
        sendJson(ws, { type: 'cancelled' });
        return;
      }
      if (msg.cmd === 'synthesize' || msg.cmd === 'speak') {
        if (activeTtsWsId && activeTtsWsId !== wsId) {
          const prevSt = wsTtsStreams.get(activeTtsWsId);
          if (prevSt) abortTtsStreamWait(prevSt);
        }
        if (activeTtsRun) {
          if (worker) void callWorker('tts_stream_cancel').catch(() => {});
          await activeTtsRun.catch(() => {});
          if (st.stopped || ws.readyState !== WebSocket.OPEN) return;
        }
        activeTtsWsId = wsId;
        st.stopped = false;
        st.queue = [];
        st.recentSynthMs = [];
        st.cancelWait = null;
        st.startedAt = 0;
        st.emittedAudioMs = 0;
        st.emittedChunks = 0;
        const pace = msg.pace_mode ?? msg.pacing;
        st.pacing = pace === 'burst' ? 'burst' : 'just_in_time';
        st.safetyBufferMs = Math.max(0, Number(msg.jit_lookahead_sec ?? 0.5)) * 1000;
        st.tolerancePct = Math.max(0, Math.min(100, Number(msg.stream_chunk_tolerance_pct ?? 30)));
        const run = callWorker('tts_stream_start', { ...msg, wsId });
        activeTtsRun = run;
        try {
          const stats = await run;
          while (st.pumping && !st.stopped) {
            await new Promise((r) => setTimeout(r, 10));
          }
          if (!st.stopped) sendJson(ws, { type: 'done', ...stats });
        } catch (err: any) {
          if (!st.stopped) sendJson(ws, { type: 'error', detail: err.message });
        } finally {
          if (activeTtsRun === run) activeTtsRun = null;
          if (activeTtsWsId === wsId) activeTtsWsId = null;
        }
      }
    });
    ws.on('close', () => {
      const st = wsTtsStreams.get(wsId);
      if (st) abortTtsStreamWait(st);
      if (activeTtsWsId === wsId) {
        activeTtsWsId = null;
        if (worker) void callWorker('tts_stream_cancel').catch(() => {});
      }
      wsTtsStreams.delete(wsId);
      wsClients.delete(wsId);
    });
    return;
  }

  // /ws/duplex
  let connectionPcmInFlight = 0;
  let lastSynthesisId = 0;
  ws.on('message', async (data, isBinary) => {
    if (isBinary) {
      const bytes = Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
      const frames = Math.floor(bytes.length / 2);
      if (frames === 0 || ws.readyState !== WebSocket.OPEN) return;
      // Reserve queue space for the IPC request even for very small packets.
      const units = Math.max(frames, 256);
      if (connectionPcmInFlight + units > 32000 || duplexPcmInFlight + units > 64000) {
        sendJson(ws, { type: 'error', detail: 'Duplex capture exceeded its PCM backlog limit' });
        ws.close(1013, 'Capture backlog exceeded');
        return;
      }
      const pcm = pcm16BytesToFloat32(bytes);
      connectionPcmInFlight += units;
      duplexPcmInFlight += units;
      void callWorker('duplex_pcm', { wsId, pcm }).catch((error) => {
        sendJson(ws, { type: 'error', detail: error.message });
      }).finally(() => {
        connectionPcmInFlight -= units;
        duplexPcmInFlight -= units;
      });
      return;
    }
    let msg: any;
    try {
      msg = JSON.parse(data.toString('utf8'));
    } catch {
      return;
    }
    try {
      if (msg.cmd === 'start') {
        const res = await callWorker('duplex_start', { ...msg, wsId });
        sendJson(ws, {
          type: 'status',
          state: 'running',
          init_ms: res?.init_ms ?? 0,
          stt_stream_mode: res?.stt_stream_mode ?? 'auto',
        });
        sendJson(ws, { type: 'ready' });
      } else if (msg.cmd === 'speak') {
        const synthesisId = msg.synthesis_id;
        if (!Number.isSafeInteger(synthesisId) || synthesisId <= lastSynthesisId) {
          sendJson(ws, { type: 'error', detail: 'Invalid duplex synthesis ID' });
          return;
        }
        lastSynthesisId = synthesisId;
        try {
          const result = await callWorker('duplex_speak', { ...msg, wsId });
          const status = result.cancelled ? 'cancelled' : result.ok ? 'completed' : 'rejected';
          sendJson(ws, { type: 'tts_done', status, synthesis_id: synthesisId });
        } catch (error) {
          sendJson(ws, { type: 'tts_done', status: 'failed', synthesis_id: synthesisId, detail: String(error) });
        }
      } else if (msg.cmd === 'interrupt') {
        await callWorker('duplex_interrupt', { wsId });
        sendJson(ws, { type: 'interrupted' });
      } else if (msg.cmd === 'stop') {
        let telemetry = null;
        if (worker) {
          const out = await callWorker('duplex_stop', { wsId });
          telemetry = out?.audio_telemetry ?? null;
          if (out && out.remaining_models === 0 && !out.active_duplex) {
            void recycleWorkerIfIdle();
          }
        }
        sendJson(ws, { type: 'stopped', audio_telemetry: telemetry });
      }
    } catch (err: any) {
      sendJson(ws, { type: 'error', detail: err.message });
    }
  });
  ws.on('close', () => {
    if (worker) {
      void callWorker('duplex_stop', { wsId })
        .then((out) => {
          if (out && out.remaining_models === 0 && !out.active_duplex) {
            void recycleWorkerIfIdle();
          }
        })
        .catch(() => {});
    }
    wsClients.delete(wsId);
  });
});

function cleanupOnExit(): void {
  if (worker && worker.exitCode === null) {
    try {
      worker.kill('SIGTERM');
    } catch {
      // ignore
    }
  }
}

process.on('exit', cleanupOnExit);
process.on('SIGINT', () => {
  cleanupOnExit();
  process.exit(0);
});
process.on('SIGTERM', () => {
  cleanupOnExit();
  process.exit(0);
});

const port = Number(process.env.PORT || 8765);
const host = process.env.HOST || '127.0.0.1';
server.listen(port, host, () => {
  console.log(`AssistVoxFlow Node.js Workbench running at http://${host}:${port}`);
});
