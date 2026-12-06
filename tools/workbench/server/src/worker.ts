import os from 'node:os';
import path from 'node:path';
import { parentPort, Transferable, Worker, workerData } from 'node:worker_threads';

const ttsCancelView = workerData?.ttsCancelSab ? new Int32Array(workerData.ttsCancelSab) : null;

function sendToParent(msg: any, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    parentPort?.postMessage(msg, transfer);
  } else {
    parentPort?.postMessage(msg);
  }
}

async function resolvedModelMatches(
  entry: { filename: string },
  kind: ModelKind,
  reqModel: any,
): Promise<boolean> {
  const reqStr = reqModel ? String(reqModel).trim() : 'auto';
  if (!reqStr || reqStr === 'auto') return true;
  if (path.basename(reqStr) === entry.filename) return true;
  const resolved = await resolveModelPath(kind, reqStr);
  return resolved ? path.basename(resolved) === entry.filename : false;
}

async function ttsWeightsMatch(
  entry: { filename: string; meta: Record<string, any> },
  req: Record<string, any>,
): Promise<boolean> {
  const cur = entry.meta.load_cfg;
  if (!cur) return false;
  const num = (v: any, d: number) => (v !== undefined && v !== null ? Number(v) : d);
  const str = (v: any, d: string) => (v !== undefined && v !== null ? String(v) : d);
  if (
    str(cur.backend, 'auto') !== str(req.backend, 'auto') ||
    num(cur.device_index, -1) !== num(req.device_index, -1) ||
    num(cur.threads, 0) !== num(req.threads, 0)
  ) {
    return false;
  }
  return resolvedModelMatches(entry, 'tts', req.model);
}

async function sttWeightsMatch(
  entry: { filename: string; meta: Record<string, any> },
  req: Record<string, any>,
): Promise<boolean> {
  const cur = entry.meta.load_cfg;
  if (!cur) return false;
  const num = (v: any, d: number) => (v !== undefined && v !== null ? Number(v) : d);
  const str = (v: any, d: string) => (v !== undefined && v !== null ? String(v) : d);
  const bool = (v: any, d: boolean) => (v !== undefined && v !== null ? Boolean(v) : d);
  if (
    str(cur.backend, 'auto') !== str(req.backend, 'auto') ||
    num(cur.device_index, -1) !== num(req.device_index, -1) ||
    num(cur.threads, 0) !== num(req.threads, 0) ||
    bool(cur.flash_attn, true) !== bool(req.flash_attn, true)
  ) {
    return false;
  }
  return resolvedModelMatches(entry, 'stt', req.model);
}

function applyTtsRuntimeOptions(entry: { inst: any; meta: Record<string, any> }, req: Record<string, any>): void {
  const opts: Record<string, any> = {};
  const nextCfg = { ...(entry.meta.load_cfg || {}) };
  if (req.voice !== undefined) {
    const v = req.voice ? String(req.voice).trim() : '';
    opts.voice = v;
    nextCfg.voice = v || null;
  }
  if (req.language !== undefined && req.language !== null) {
    const lang = String(req.language || 'tr');
    opts.language = lang;
    nextCfg.language = lang;
  }
  if (req.steps !== undefined && req.steps !== null) {
    opts.steps = Number(req.steps || 0);
    nextCfg.steps = opts.steps;
  }
  if (req.speed !== undefined && req.speed !== null) {
    opts.speed = Number(req.speed || 0);
    nextCfg.speed = opts.speed;
  }
  if (req.seed !== undefined && req.seed !== null) {
    opts.seed = Number(req.seed);
    nextCfg.seed = opts.seed;
  }
  if (req.stream_chunk_tokens !== undefined && req.stream_chunk_tokens !== null) {
    opts.streamChunkTokens = Number(req.stream_chunk_tokens);
    nextCfg.stream_chunk_tokens = opts.streamChunkTokens;
  }
  if (req.stream_first_chunk_tokens !== undefined && req.stream_first_chunk_tokens !== null) {
    opts.streamFirstChunkTokens = Number(req.stream_first_chunk_tokens);
    nextCfg.stream_first_chunk_tokens = opts.streamFirstChunkTokens;
  }
  if (req.stream_min_chunk_tokens !== undefined && req.stream_min_chunk_tokens !== null) {
    opts.streamMinChunkTokens = Number(req.stream_min_chunk_tokens);
    nextCfg.stream_min_chunk_tokens = opts.streamMinChunkTokens;
  }
  if (req.stream_chunk_tolerance_pct !== undefined && req.stream_chunk_tolerance_pct !== null) {
    opts.streamChunkTolerancePct = Number(req.stream_chunk_tolerance_pct);
    nextCfg.stream_chunk_tolerance_pct = opts.streamChunkTolerancePct;
  }
  if (req.stream_max_chunk_tokens !== undefined && req.stream_max_chunk_tokens !== null) {
    opts.streamMaxChunkTokens = Number(req.stream_max_chunk_tokens);
    nextCfg.stream_max_chunk_tokens = opts.streamMaxChunkTokens;
  }
  if (req.stream_adaptive !== undefined && req.stream_adaptive !== null) {
    opts.streamAdaptive = Boolean(req.stream_adaptive);
    nextCfg.stream_adaptive = opts.streamAdaptive;
  }
  if (Object.keys(opts).length > 0) {
    entry.inst.setOptions(opts);
    entry.meta.load_cfg = nextCfg;
  }
}

function applySttRuntimeOptions(
  entry: { inst: any; isBalbal: boolean; meta: Record<string, any> },
  req: Record<string, any>,
): void {
  const opts: Record<string, any> = {};
  const nextCfg = { ...(entry.meta.load_cfg || {}) };
  if (req.language !== undefined && req.language !== null) {
    opts.language = String(req.language || 'auto');
    nextCfg.language = opts.language;
  }
  if (entry.isBalbal) {
    if (req.balbal_temperature !== undefined && req.balbal_temperature !== null) {
      opts.temperature = Number(req.balbal_temperature);
      nextCfg.balbal_temperature = opts.temperature;
    }
  } else if (req.temperature !== undefined && req.temperature !== null) {
    opts.temperature = Number(req.temperature);
    nextCfg.temperature = opts.temperature;
  }
  const whisper: Record<string, any> = {};
  if (req.beam_size !== undefined && req.beam_size !== null) {
    whisper.beamSize = Number(req.beam_size || 0);
    nextCfg.beam_size = whisper.beamSize;
  }
  if (req.initial_prompt !== undefined) {
    whisper.initialPrompt = req.initial_prompt ? String(req.initial_prompt) : '';
    nextCfg.initial_prompt = whisper.initialPrompt || null;
  }
  if (req.translate !== undefined && req.translate !== null) {
    whisper.translate = Boolean(req.translate);
    nextCfg.translate = whisper.translate;
  }
  if (req.no_timestamps !== undefined && req.no_timestamps !== null) {
    whisper.noTimestamps = Boolean(req.no_timestamps);
    nextCfg.no_timestamps = whisper.noTimestamps;
  }
  if (req.suppress_blank !== undefined && req.suppress_blank !== null) {
    whisper.suppressBlank = Boolean(req.suppress_blank);
    nextCfg.suppress_blank = whisper.suppressBlank;
  }
  if (Object.keys(whisper).length > 0) opts.whisper = whisper;

  const balbal: Record<string, any> = {};
  if (req.balbal_blank_bias !== undefined && req.balbal_blank_bias !== null) {
    balbal.blankBias = Number(req.balbal_blank_bias);
    nextCfg.balbal_blank_bias = balbal.blankBias;
  }
  if (req.balbal_itn !== undefined && req.balbal_itn !== null) {
    balbal.itn = Boolean(req.balbal_itn);
    nextCfg.balbal_itn = balbal.itn;
  }
  if (Object.keys(balbal).length > 0) opts.balbal = balbal;

  if (Object.keys(opts).length > 0) {
    entry.inst.setOptions(opts);
    entry.meta.load_cfg = nextCfg;
  }
}
import {
  avf,
  closeInst,
  countLoadedModels,
  getResidentStatus,
  isBalbalFile,
  loadKind,
  MODELS_DIR,
  ModelKind,
  recordUse,
  resident,
  resolveModelPath,
  ROOT,
  unloadAllKinds,
  unloadKind,
} from './workerState.js';
import { applyAudioPipeline, dbfs, trimChunkTail, werCer } from './workerAudio.js';

// Active duplex session state (if any) — delegates 100% of audio DSP, VAD, Pre-Roll, Denoiser & Streaming STT to core C++ avf_session
let duplexSessionGen = 0;
let activeDuplex: {
  gen: number;
  wsId: string;
  sess: any;
  sttStreamMode: string;
  nativeAudio: boolean;
  sttOnly: boolean;
  ttsConfig: Record<string, any>;
  markClosed: () => void;
  ttsWorker?: Worker;
  synthesis?: { cancel: Int32Array; done: Promise<unknown> };
} | null = null;
let duplexStart: { gen: number; wsId: string } | null = null;

function isNativeCancellation(error: unknown): boolean {
  return error instanceof Error && 'code' in error && error.code === 'AVF_7';
}

async function closeBrowserTts(owner: NonNullable<typeof activeDuplex>): Promise<void> {
  if (owner.synthesis) {
    Atomics.store(owner.synthesis.cancel, 0, 1);
    await owner.synthesis.done.catch(() => {});
  }
  await owner.ttsWorker?.terminate();
}

async function speakBrowser(owner: NonNullable<typeof activeDuplex>, payload: Record<string, any>) {
  if (owner.synthesis) return { ok: false };
  const cancel = payload.cancelToken as Int32Array;
  if (Atomics.load(cancel, 0) !== 0) return { ok: false, cancelled: true };
  if (!owner.ttsWorker) {
    unloadKind('tts');
    const worker = new Worker(new URL('./worker.js', import.meta.url), { workerData: { root: ROOT, duplexTts: true } });
    worker.on('error', (error) => console.error('[workbench-browser-tts]', error));
    worker.once('exit', () => {
      if (owner.ttsWorker === worker) owner.ttsWorker = undefined;
    });
    owner.ttsWorker = worker;
  }
  const worker = owner.ttsWorker;
  const cfg = owner.ttsConfig;
  const done = new Promise<{ ok: boolean; cancelled: boolean }>((resolve, reject) => {
    const onExit = () => {
      cleanup();
      reject(new Error('Browser TTS worker stopped'));
    };
    const onMessage = (msg: any) => {
      if (msg.event === 'duplex_audio') {
        if (activeDuplex === owner && Atomics.load(cancel, 0) === 0) {
          sendToParent(msg, [msg.samples.buffer]);
        }
        return;
      }
      cleanup();
      if (msg.ok) resolve(msg.result);
      else reject(new Error(msg.error));
    };
    function cleanup() {
      worker.off('message', onMessage);
      worker.off('exit', onExit);
    }
    worker.on('message', onMessage);
    worker.once('exit', onExit);
    try {
      worker.postMessage({
        id: 1,
        cmd: 'browser_tts',
        payload: {
          ...cfg,
          voice: cfg.tts_voice,
          steps: cfg.tts_steps,
          speed: cfg.tts_speed,
          seed: cfg.tts_seed,
          ...payload,
          model: payload.tts_model || cfg.tts_model || 'auto',
          language: payload.tts_language || cfg.tts_language || 'tr',
        },
      });
    } catch (error) {
      cleanup();
      reject(error);
    }
  });
  owner.synthesis = { cancel, done };
  try {
    const result = await done;
    return Atomics.load(cancel, 0) !== 0 ? { ok: false, cancelled: true } : result;
  } finally {
    owner.synthesis = undefined;
  }
}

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
        resolved_defaults: (() => {
          const hw = typeof avf.hardwareProfile === 'function' ? avf.hardwareProfile() : null;
          const primaryDev =
            devs.find((d: any) => d.type === 'gpu' || d.type === 'npu') ||
            devs.find((d: any) => d.type === 'igpu') ||
            devs[0] ||
            null;
          const safeRec = (k: ModelKind): string | null => {
            try {
              return avf.recommendModel(k, 'auto', 'auto')?.filename ?? null;
            } catch {
              return null;
            }
          };
          return {
            backend: hw?.bestDevice || primaryDev?.type || 'cpu',
            device_label: primaryDev ? `${primaryDev.name} (${primaryDev.description})` : 'CPU',
            threads: Math.max(1, Math.min(8, Math.floor((os.cpus().length || 4) / 2))),
            stt_model: safeRec('stt'),
            tts_model: safeRec('tts'),
            vad_model: safeRec('vad'),
            denoiser_model: safeRec('denoiser'),
            stt_stream_mode: 'local_agreement',
          };
        })(),
      };
    }

    case 'status':
      return getResidentStatus(Boolean(p?.withUsage));

    case 'load_model':
      return await loadKind(p.kind, p.cfg || {});

    case 'unload_model':
      if (p.kind === 'all') unloadAllKinds();
      else unloadKind(p.kind);
      return {
        unloaded: p.kind,
        remaining_models: countLoadedModels(),
        active_duplex: Boolean(activeDuplex),
      };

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
      let ttsInst: any = null;
      let loadMs = 0;
      let isTemp = false;
      if (useLoaded && resident.tts) {
        if (await ttsWeightsMatch(resident.tts, p)) {
          applyTtsRuntimeOptions(resident.tts, p);
          ttsInst = resident.tts.inst;
        } else {
          const tl0 = performance.now();
          await loadKind('tts', p);
          ttsInst = resident.tts!.inst;
          loadMs = Math.round((performance.now() - tl0) * 100) / 100;
        }
      } else {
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
          streamChunkTolerancePct: p.stream_chunk_tolerance_pct !== undefined ? Number(p.stream_chunk_tolerance_pct) : 30,
          streamMaxChunkTokens: p.stream_max_chunk_tokens !== undefined ? Number(p.stream_max_chunk_tokens) : 240,
          streamAdaptive: p.stream_adaptive !== undefined ? Boolean(p.stream_adaptive) : true,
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
            parts.push(chunk);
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
          samples = buf.samples;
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
      let ttsInst: any = null;
      let loadMs = 0;
      let usedPreloaded = false;
      if (p.use_loaded !== false && resident.tts && (await ttsWeightsMatch(resident.tts, p))) {
        applyTtsRuntimeOptions(resident.tts, p);
        ttsInst = resident.tts.inst;
        usedPreloaded = true;
      } else {
        const tl0 = performance.now();
        const modelPath = await resolveModelPath('tts', String(p.model || 'auto'));
        if (!modelPath) throw new Error(`TTS model not found: ${p.model}`);
        await loadKind('tts', p);
        ttsInst = resident.tts!.inst;
        loadMs = Math.round((performance.now() - tl0) * 10) / 10;
      }
      const trimDb = p.trim_tail_db !== undefined ? Number(p.trim_tail_db) : (p.trim_silence_db !== undefined ? Number(p.trim_silence_db) : 0);
      const t0 = performance.now();
      let lastChunkAt = t0;
      let firstMs: number | null = null;
      let sr = 44100;
      let totalSamples = 0;
      let count = 0;
      ttsInst.synthesizeStream(text, (rawChunk: Float32Array, rate: number, idx: number, isLast: boolean) => {
        if (ttsCancelView && Atomics.load(ttsCancelView, 0) !== 0) {
          ttsInst.cancel?.();
          return;
        }
        const now = performance.now();
        if (firstMs === null) firstMs = now - t0;
        const chunkWallMs = Math.round((now - lastChunkAt) * 10) / 10;
        lastChunkAt = now;
        sr = rate;
        // supertonic.cpp already trims excess vocoder silence while preserving
        // punctuation pauses (560 ms sentence / 300 ms clause). Do not chop
        // streaming chunk tails down to 40 ms here even if legacy config sends -42.
        const trimmed = rawChunk;
        const trimmedMs = 0;
        totalSamples += trimmed.length;
        count += 1;
        const audioMs = Math.round((trimmed.length / Math.max(1, rate)) * 10000) / 10;
        const chunkRtf = Math.round(((chunkWallMs / 1000) / Math.max(audioMs / 1000, 1e-6)) * 10000) / 10000;
        sendToParent(
          {
            event: 'tts_chunk',
            wsId: p.wsId,
            chunk_index: idx,
            is_last: isLast,
            sample_rate: rate,
            samples: trimmed,
            audio_ms: audioMs,
            trimmed_ms: trimmedMs,
            chunk_wall_ms: chunkWallMs,
            chunk_rtf: chunkRtf,
            elapsed_ms: Math.round((now - t0) * 10) / 10,
          },
          trimmed.buffer instanceof ArrayBuffer ? [trimmed.buffer] : undefined,
        );
      });
      const wallMs = performance.now() - t0;
      recordUse('tts', wallMs);
      const audioSec = totalSamples / Math.max(1, sr);
      return {
        used_preloaded: usedPreloaded,
        load_ms: loadMs,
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
        let sttInst: any = null;
        let isBalbal = false;
        let loadMs = 0;
        let usedPreloaded = false;
        if (sttEntry) {
          if (await sttWeightsMatch(sttEntry, p)) {
            applySttRuntimeOptions(sttEntry, p);
            sttInst = sttEntry.inst;
            isBalbal = sttEntry.isBalbal;
            usedPreloaded = true;
          } else {
            const tLd = performance.now();
            await loadKind('stt', p);
            sttEntry = resident.stt!;
            sttInst = sttEntry.inst;
            isBalbal = sttEntry.isBalbal;
            loadMs = Math.round((performance.now() - tLd) * 100) / 100;
          }
        } else {
          const sp = await resolveModelPath('stt', String(p.model || 'auto'));
          if (!sp) throw new Error(`STT model not found: ${p.model}`);
          const tLd = performance.now();
          isBalbal = isBalbalFile(sp);
          tempStt = await avf.STT.create({
            model: sp,
            language: String(p.language || 'auto'),
            backend: String(p.backend || 'auto'),
            deviceIndex: Number(p.device_index ?? -1),
            threads: Number(p.threads || 0),
            temperature: isBalbal ? Number(p.balbal_temperature ?? 1.0) : Number(p.temperature || 0),
            whisper: {
              flashAttn: Boolean(p.flash_attn ?? true),
              beamSize: Number(p.beam_size || 0),
              initialPrompt: p.initial_prompt || null,
            },
            balbal: {
              blankBias: Number(p.balbal_blank_bias ?? 0.0),
              itn: Boolean(p.balbal_itn ?? true),
            },
          });
          isBalbal = tempStt.engineName === 'balbal';
          sttInst = tempStt;
          loadMs = Math.round((performance.now() - tLd) * 100) / 100;
        }

        const t0 = performance.now();
        const res = sttInst.transcribe(pcm);
        const wallMs = performance.now() - t0;
        if (usedPreloaded) recordUse('stt', wallMs);

        return {
          active_backend: sttInst.activeBackend,
          used_preloaded: usedPreloaded,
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
          if (sttEntry) {
            applySttRuntimeOptions(sttEntry, p);
          } else {
            const sp = await resolveModelPath('stt', String(p.stt_model || 'auto'));
            if (!sp) throw new Error(`STT model not found: ${p.stt_model}`);
            tempStt = await avf.STT.create({
              model: sp,
              language: String(p.language || 'auto'),
              backend: String(p.backend || 'auto'),
              deviceIndex: Number(p.device_index ?? -1),
              temperature: isBalbalFile(sp) ? Number(p.balbal_temperature ?? 1.0) : Number(p.temperature || 0),
              balbal: {
                blankBias: Number(p.balbal_blank_bias ?? 0.0),
                itn: Boolean(p.balbal_itn ?? true),
              },
            });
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
        const sttInst = await avf.STT.create({
          model: sp,
          language: String(p.language || 'auto'),
          backend: String(p.backend || 'auto'),
          deviceIndex: Number(p.device_index ?? -1),
          temperature: isBalbalFile(sp) ? Number(p.balbal_temperature ?? 1.0) : Number(p.temperature || 0),
          balbal: {
            blankBias: Number(p.balbal_blank_bias ?? 0.0),
            itn: Boolean(p.balbal_itn ?? true),
          },
        });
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
        await sess.close();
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
      const gen = ++duplexSessionGen;
      const start = { gen, wsId: p.wsId as string };
      duplexStart = start;
      const tInit = performance.now();
      const cfg = (p && typeof p.config === 'object' && p.config) ? { ...p, ...p.config } : p;
      if (activeDuplex?.sess) {
        const previous = activeDuplex;
        activeDuplex = null;
        previous.markClosed();
        try {
          await previous.sess.close();
        } finally {
          await closeBrowserTts(previous);
        }
      }
      const sp = await resolveModelPath('stt', String(cfg.stt_model || 'auto'));
      const vp = await resolveModelPath('vad', 'auto');
      const dp = cfg.denoise_mode && cfg.denoise_mode !== 'off'
        ? await resolveModelPath('denoiser', 'gtcrn_streaming.safetensors')
        : null;
      if (!sp || !vp) throw new Error('STT and VAD models are required for duplex');

      const sttOnly = cfg.duplex_mode === 'stt_only';
      const nativeAudio = cfg.audio_io === true;
      const ttsPath = nativeAudio && !sttOnly
        ? await resolveModelPath('tts', String(cfg.tts_model || 'auto'))
        : null;
      if (nativeAudio && !sttOnly && !ttsPath) throw new Error('TTS model is required for native duplex');
      if (ttsPath) unloadKind('tts');
      if (duplexStart !== start || duplexSessionGen !== gen) throw new Error('Duplex start was cancelled');
      const isBalbal = isBalbalFile(sp);
      const effectiveStreamMode = String(cfg.stt_stream_mode ?? 'auto');
      let partialStep = 0;
      let lastStepTs = performance.now();
      let lastVadEmitTs = 0;
      let sessionClosed = false;
      const isLiveCallback = () => !sessionClosed && duplexSessionGen === gen;

      const sess = await avf.VoiceSession.create({
        sttModel: sp,
        ttsModel: ttsPath,
        ttsOptions: {
          voice: cfg.tts_voice || null,
          language: cfg.tts_language || undefined,
          steps: cfg.tts_steps,
          speed: cfg.tts_speed,
          seed: cfg.tts_seed,
          streamChunkTokens: cfg.stream_chunk_tokens,
          streamFirstChunkTokens: cfg.stream_first_chunk_tokens,
          streamMinChunkTokens: cfg.stream_min_chunk_tokens,
          streamChunkTolerancePct: cfg.stream_chunk_tolerance_pct,
          streamMaxChunkTokens: cfg.stream_max_chunk_tokens,
          streamAdaptive: cfg.stream_adaptive,
          prewarm: cfg.prewarm,
        },
        vadModel: vp,
        denoiserModel: dp,
        language: String(cfg.language || 'auto'),
        backend: String(cfg.backend || 'auto'),
        deviceIndex: Number(cfg.device_index ?? -1),
        sttTemperature: isBalbal ? Number(cfg.balbal_temperature ?? 1.0) : Number(cfg.temperature || 0),
        whisper: {
          beamSize: Number(cfg.beam_size || 0),
          flashAttn: Boolean(cfg.flash_attn ?? true),
          initialPrompt: cfg.initial_prompt || null,
        },
        balbal: {
          blankBias: Number(cfg.balbal_blank_bias ?? 0.0),
          itn: Boolean(cfg.balbal_itn ?? true),
        },
        vadThreshold: Number(cfg.vad_threshold ?? 0.5),
        sttStreamMode: effectiveStreamMode as any,
        stepMs: Number(cfg.step_ms || 0),
        maxWindowMs: Number(cfg.max_window_ms || 15000),
        timestampTailFrames: Number(cfg.timestamp_tail_frames || 20),
        adaptiveFinalRefinement: Boolean(cfg.adaptive_final_refinement ?? false),
        denoiseMode: (cfg.denoise_mode || (dp ? 'full' : 'off')) as any,
        highPassFilter: Boolean(cfg.high_pass_filter ?? true),
        aec3: nativeAudio && !sttOnly && Boolean(cfg.aec3 ?? true),
        agc2: Boolean(cfg.agc2 ?? true),
        audioIo: nativeAudio,
        captureDeviceIndex: Number(cfg.capture_device_index ?? -1),
        playbackDeviceIndex: Number(cfg.playback_device_index ?? -1),
        bargeIn: nativeAudio && !sttOnly && Boolean(cfg.barge_in ?? true),
        bargeInStrategy: cfg.barge_in_strategy || 'immediate',
        bargeInMinSpeechMs: Number(cfg.barge_in_min_speech_ms ?? 180),
        bargeInVadThreshold: Number(cfg.barge_in_vad_threshold ?? 0.75),
        endSilenceMs: Number(cfg.end_silence_ms ?? 450),
        preRollMs: Number(cfg.pre_roll_ms ?? 200),
        onSpeechState: (s: boolean) => {
          if (!isLiveCallback()) return;
          sendToParent({ event: 'duplex', wsId: start.wsId, msg: { type: 'speech_state', speaking: s } });
        },
        onVadProb: (ev: { prob: number; isSpeaking: boolean }) => {
          if (!isLiveCallback()) return;
          const now = performance.now();
          if (now - lastVadEmitTs >= 80) {
            lastVadEmitTs = now;
            sendToParent({
              event: 'duplex',
              wsId: start.wsId,
              msg: { type: 'vad_level', prob: Math.round(ev.prob * 1000) / 1000, speaking: ev.isSpeaking },
            });
          }
        },
        onPartial: (ev: { confirmed: string; partial: string; isFinal: boolean }) => {
          if (!isLiveCallback() || ev.isFinal) return;
          const now = performance.now();
          partialStep += 1;
          const joined = [ev.confirmed, ev.partial].filter(Boolean).join(' ').trim();
          sendToParent({
            event: 'duplex',
            wsId: start.wsId,
            msg: {
              type: 'partial',
              text: joined,
              is_final: false,
              step: partialStep,
              step_elapsed_ms: Math.round((now - lastStepTs) * 100) / 100,
              stream_mode: effectiveStreamMode,
            },
          });
          lastStepTs = now;
        },
        onUtterance: (r: any) => {
          if (!isLiveCallback()) return;
          partialStep = 0;
          lastStepTs = performance.now();
          sendToParent({
            event: 'duplex',
            wsId: start.wsId,
            msg: { type: 'utterance', text: String(r.text || '').trim(), language: r.language || (isBalbal ? 'tr' : 'auto') },
          });
        },
        onError: (status: number, detail: string) => {
          if (isLiveCallback()) {
            sendToParent({ event: 'duplex', wsId: start.wsId, msg: { type: 'error', status, detail } });
          }
        },
      });
      try {
        if (duplexStart !== start || duplexSessionGen !== gen) throw new Error('Duplex start was cancelled');
        sess.start();
      } catch (error) {
        sessionClosed = true;
        await sess.close();
        throw error;
      }
      activeDuplex = {
        gen,
        wsId: start.wsId,
        sess,
        sttStreamMode: effectiveStreamMode,
        nativeAudio,
        sttOnly,
        ttsConfig: cfg,
        markClosed: () => { sessionClosed = true; },
      };
      return {
        started: true,
        init_ms: Math.round((performance.now() - tInit) * 100) / 100,
        stt_stream_mode: effectiveStreamMode,
      };
    }

    case 'duplex_pcm': {
      const owner = activeDuplex;
      if (!owner || owner.nativeAudio || owner.wsId !== p.wsId || owner.gen !== duplexSessionGen) return { ok: false };
      const pcm = p.pcm instanceof Float32Array ? p.pcm : new Float32Array(p.pcm);
      owner.sess.pushCapturePcm(pcm);
      return { ok: true };
    }

    case 'duplex_speak': {
      const owner = activeDuplex;
      if (!owner || owner.wsId !== p.wsId || owner.gen !== duplexSessionGen || owner.sttOnly) return { ok: false };
      if (!owner.nativeAudio) return await speakBrowser(owner, p);
      const cancel: Int32Array | null = p.cancelToken instanceof Int32Array ? p.cancelToken : null;
      const cancelled = () => cancel !== null && Atomics.load(cancel, 0) !== 0;
      if (cancelled()) return { ok: false, cancelled: true };
      const text = String(p.text || '');
      sendToParent({ event: 'duplex', wsId: owner.wsId, msg: { type: 'tts_start', text, synthesis_id: p.synthesis_id } });
      try {
        await owner.sess.speakAsync(text);
      } catch (err) {
        if (!cancelled() && !isNativeCancellation(err)) throw err;
        return { ok: false, cancelled: true };
      }
      return { ok: !cancelled(), cancelled: cancelled() };
    }

    case 'browser_tts': {
      if (!workerData?.duplexTts) throw new Error('Browser TTS requires a dedicated worker');
      const cancel: Int32Array = p.cancelToken;
      const cancelled = () => Atomics.load(cancel, 0) !== 0;
      if (cancelled()) return { ok: false, cancelled: true };
      if (!resident.tts || !await ttsWeightsMatch(resident.tts, p)) {
        await loadKind('tts', p);
      } else {
        applyTtsRuntimeOptions(resident.tts, p);
      }
      if (cancelled()) return { ok: false, cancelled: true };
      const ttsInst = resident.tts!.inst;
      try {
        ttsInst.synthesizeStream(String(p.text || ''), (chunk: Float32Array, sr: number, idx: number, isLast: boolean) => {
          if (cancelled()) {
            ttsInst.cancel();
            return;
          }
          sendToParent(
            {
              event: 'duplex_audio',
              wsId: p.wsId,
              samples: chunk,
              sample_rate: sr,
              chunk_index: idx,
              is_last: isLast,
              synthesis_id: p.synthesis_id,
            },
            chunk.buffer instanceof ArrayBuffer ? [chunk.buffer] : undefined,
          );
        }, cancelled);
      } catch (err) {
        if (!cancelled() && !isNativeCancellation(err)) throw err;
        return { ok: false, cancelled: true };
      }
      return { ok: !cancelled(), cancelled: cancelled() };
    }

    case 'duplex_interrupt':
      if (activeDuplex && activeDuplex.wsId === p.wsId && activeDuplex.gen === duplexSessionGen) {
        if (activeDuplex.synthesis) Atomics.store(activeDuplex.synthesis.cancel, 0, 1);
        if (activeDuplex.nativeAudio) activeDuplex.sess.interrupt();
      }
      return { ok: true };

    case 'duplex_stop':
      let telemetry = null;
      if (duplexStart?.wsId === p.wsId) duplexStart = null;
      if (activeDuplex && activeDuplex.wsId === p.wsId) {
        const stopped = activeDuplex;
        activeDuplex = null;
        try {
          await stopped.sess.stop();
          telemetry = stopped.sess.audioTelemetry();
        } finally {
          stopped.markClosed();
          try {
            await stopped.sess.close();
          } finally {
            await closeBrowserTts(stopped);
          }
        }
      }
      return {
        ok: true,
        audio_telemetry: telemetry,
        remaining_models: countLoadedModels(),
        active_duplex: Boolean(activeDuplex),
      };

    case 'shutdown':
      duplexStart = null;
      if (activeDuplex) {
        const stopped = activeDuplex;
        activeDuplex = null;
        try {
          stopped.markClosed();
          await stopped.sess?.close();
        } catch {
          // ignore
        } finally {
          await closeBrowserTts(stopped);
        }
      }
      unloadAllKinds();
      return { ok: true };

    default:
      throw new Error(`Unknown worker command: ${cmd}`);
  }
}

let stateCommands = Promise.resolve();

parentPort?.on('message', (msg: { id: number; cmd: string; payload: any }) => {
  const run = async () => {
    try {
      const result = await handleCommand(msg.cmd, msg.payload);
      sendToParent({ id: msg.id, ok: true, result });
    } catch (err: any) {
      sendToParent({ id: msg.id, ok: false, error: err?.message || String(err) });
    }
  };
  if (msg.cmd === 'duplex_stop' && activeDuplex?.nativeAudio && activeDuplex.wsId === msg.payload?.wsId) {
    const stopping = run();
    stateCommands = Promise.all([stateCommands, stopping]).then(() => {});
    return;
  }
  const browserSpeak = msg.cmd === 'duplex_speak' && activeDuplex && !activeDuplex.nativeAudio;
  if (msg.cmd === 'duplex_pcm' || msg.cmd === 'duplex_interrupt' || browserSpeak) void run();
  else stateCommands = stateCommands.then(run);
});
