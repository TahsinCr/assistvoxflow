import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { DEFAULT_CATALOG, ModelRegistry as _ModelRegistry } from './_models.mjs';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));

function loadNativeAddon() {
  const candidates = [
    process.env.ASSISTVOXFLOW_NODE_ADDON,
    path.resolve(__dirname, '../assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/bindings/node/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/Release/assistvoxflow_node.node'),
  ].filter(Boolean);

  for (const p of candidates) {
    if (existsSync(p)) return require(p);
  }
  throw new Error(
    'Could not locate assistvoxflow_node.node. Build with -DAVF_ENABLE_NODE_BINDING=ON or set ASSISTVOXFLOW_NODE_ADDON.',
  );
}

const native = loadNativeAddon();

export const BACKEND = Object.freeze({
  auto: 0,
  cpu: 1,
  gpu: 2,
  vulkan: 3,
  metal: 4,
  cuda: 5,
  opencl: 6,
  npu: 7,
});

function parseBackend(b = 'auto') {
  if (typeof b === 'number') return b;
  const k = String(b).trim().toLowerCase();
  if (!(k in BACKEND)) throw new Error(`Unsupported backend: ${b}`);
  return BACKEND[k];
}

export { DEFAULT_CATALOG };

export class ModelRegistry extends _ModelRegistry {
  constructor(cacheDir = null) {
    super(native, cacheDir);
  }
}

const defaultRegistry = new ModelRegistry();

export function capabilities() {
  return native.capabilities();
}

export function listDevices() {
  return native.listDevices();
}

export function listAudioDevices(capture = true) {
  return native.listAudioDevices(capture);
}

export function loadAudio(filePath, sampleRate = 16000, channels = 1) {
  return native.loadAudio(filePath, sampleRate, channels);
}

export function saveWav(filePath, samples, sampleRate, channels = 1) {
  return native.saveWav(filePath, samples, sampleRate, channels);
}

export class Resampler {
  constructor({ inSampleRate = 48000, outSampleRate = 16000, inChannels = 1, outChannels = 1, quality = 'linear' } = {}) {
    this._inSr = inSampleRate;
    this._outSr = outSampleRate;
    this._h = native.resamplerCreate({
      inSampleRate,
      outSampleRate,
      inChannels,
      outChannels,
      quality: quality === 'sinc' ? 1 : 0,
    });
  }

  process(samples) {
    return native.resamplerProcess(this._h, samples, this._inSr, this._outSr);
  }

  close() {
    if (this._h) {
      native.resamplerFree(this._h);
      this._h = null;
    }
  }
}

export class AudioProcessor {
  constructor(opts = {}) {
    this._h = native.audioProcCreate(opts);
  }
  analyzeRender(render10ms) {
    native.audioProcAnalyzeRender(this._h, render10ms);
  }
  processCapture(capture10ms) {
    return native.audioProcProcessCapture(this._h, capture10ms);
  }
  close() {
    if (this._h) {
      native.audioProcFree(this._h);
      this._h = null;
    }
  }
}

export class Denoiser {
  constructor(handle) {
    this._h = handle;
  }
  static async create({ model = 'auto', threads = 1, registry = defaultRegistry } = {}) {
    const modelPath = await registry.resolve('denoiser', model);
    return new Denoiser(native.denoiserCreate({ modelPath, threads }));
  }
  processPcm(samples16k) {
    return native.denoiserProcessPcm(this._h, samples16k);
  }
  denoiseOffline(samples16k) {
    return native.denoiserDenoiseOffline(this._h, samples16k);
  }
  close() {
    if (this._h) {
      native.denoiserFree(this._h);
      this._h = null;
    }
  }
}

export class VAD {
  constructor(handle) {
    this._h = handle;
  }
  static async create({ model = 'auto', threshold = 0.5, threads = 2, registry = defaultRegistry } = {}) {
    const modelPath = await registry.resolve('vad', model);
    return new VAD(native.vadCreate({ modelPath, threshold, threads }));
  }
  detect(samples16k) {
    return native.vadDetect(this._h, samples16k);
  }
  close() {
    if (this._h) {
      native.vadFree(this._h);
      this._h = null;
    }
  }
}

export class STT {
  constructor(handle) {
    this._h = handle;
  }
  static async create({
    model = 'auto',
    quant = 'auto',
    language = 'auto',
    backend = 'auto',
    threads = 0,
    flashAttn = true,
    beamSize = 0,
    temperature = 0.0,
    initialPrompt = null,
    registry = defaultRegistry,
  } = {}) {
    const modelPath = await registry.resolve('stt', model, quant);
    return new STT(
      native.sttCreate({
        modelPath,
        language,
        backend: parseBackend(backend),
        threads,
        flashAttn,
        beamSize,
        temperature,
        initialPrompt,
      }),
    );
  }
  get activeBackend() {
    return native.sttActiveBackend(this._h);
  }
  transcribe(input) {
    if (typeof input === 'string') return native.sttTranscribeFile(this._h, input);
    return native.sttTranscribePcm(this._h, input);
  }
  close() {
    if (this._h) {
      native.sttFree(this._h);
      this._h = null;
    }
  }
}

export class BalbalSTT {
  constructor(handle) {
    this._h = handle;
  }
  static async create({
    model = 'balbal-v2-manas',
    quant = 'q8_0',
    backend = 'auto',
    deviceIndex = -1,
    threads = 0,
    temperature = 1.0,
    blankBias = 0.0,
    itn = true,
    registry = defaultRegistry,
  } = {}) {
    let modelPath = model;
    if (typeof model !== 'string' || !existsSync(model)) {
      modelPath = await registry.resolve('stt', model, quant);
    }
    return new BalbalSTT(
      native.balbalCreate({
        modelPath,
        backend: parseBackend(backend),
        deviceIndex,
        threads,
        temperature,
        blankBias,
        itn,
      }),
    );
  }
  get activeBackend() {
    return native.balbalActiveBackend(this._h);
  }
  transcribe(input) {
    if (typeof input === 'string') {
      const buf = native.loadAudio(input, 16000, 1);
      return native.balbalTranscribePcm(this._h, buf.samples);
    }
    return native.balbalTranscribePcm(this._h, input);
  }
  close() {
    if (this._h) {
      native.balbalFree(this._h);
      this._h = null;
    }
  }
}

export class TTS {
  constructor(handle) {
    this._h = handle;
  }
  static async create({
    model = 'auto',
    quant = 'auto',
    voice = null,
    language = 'en',
    steps = 0,
    speed = 0.0,
    backend = 'auto',
    deviceIndex = -1,
    threads = 0,
    streamChunkTokens = 300,
    streamFirstChunkTokens = 0,
    streamMinChunkTokens = 0,
    streamChunkTolerancePct = 0,
    prewarm = true,
    registry = defaultRegistry,
  } = {}) {
    const modelPath = await registry.resolve('tts', model, quant);
    return new TTS(
      native.ttsCreate({
        modelPath,
        voice,
        language,
        steps,
        speed,
        backend: parseBackend(backend),
        deviceIndex,
        threads,
        streamChunkTokens,
        streamFirstChunkTokens,
        streamMinChunkTokens,
        streamChunkTolerancePct,
        prewarm,
      }),
    );
  }
  get activeBackend() {
    return native.ttsActiveBackend(this._h);
  }
  synthesize(text) {
    return native.ttsSynthesize(this._h, text);
  }
  synthesizeStream(text, onChunk) {
    return native.ttsSynthesizeStream(this._h, text, onChunk);
  }
  cancel() {
    return native.ttsCancel(this._h);
  }
  close() {
    if (this._h) {
      native.ttsFree(this._h);
      this._h = null;
    }
  }
}

export class VoiceSession {
  constructor(handle) {
    this._h = handle;
  }
  static async create({
    sttModel = 'auto',
    ttsModel = 'auto',
    vadModel = 'auto',
    denoiserModel = null,
    language = 'auto',
    sttStreamMode = 'none',
    denoiseMode = 'off',
    aec3 = true,
    agc2 = true,
    audioIo = true,
    bargeIn = true,
    endSilenceMs = 450,
    onSpeechState = null,
    onUtterance = null,
    registry = defaultRegistry,
  } = {}) {
    const sttModelPath = sttModel ? await registry.resolve('stt', sttModel) : null;
    const ttsModelPath = ttsModel ? await registry.resolve('tts', ttsModel) : null;
    const vadModelPath = vadModel ? await registry.resolve('vad', vadModel) : null;
    const denoiserModelPath = denoiserModel ? await registry.resolve('denoiser', denoiserModel) : null;

    const sttStreamModeMap = { none: 0, auto: 1, local_agreement: 2, align_att: 3 };
    const denoiseModeMap = { off: 0, vad_only: 1, stt_only: 2, full: 3 };

    return new VoiceSession(
      native.sessionCreate({
        sttModelPath,
        ttsModelPath,
        vadModelPath,
        denoiserModelPath,
        language,
        sttStreamMode: sttStreamModeMap[sttStreamMode] ?? 0,
        denoiseMode: denoiseModeMap[denoiseMode] ?? 0,
        aec3,
        agc2,
        audioIo,
        bargeIn,
        endSilenceMs,
        onSpeechState,
        onUtterance,
      }),
    );
  }
  start() { native.sessionStart(this._h); }
  stop() { native.sessionStop(this._h); }
  pushCapturePcm(samples16k) { native.sessionPushPcm(this._h, samples16k); }
  speak(text) { native.sessionSpeak(this._h, text); }
  interrupt() { native.sessionInterrupt(this._h); }
  close() {
    if (this._h) {
      native.sessionClose(this._h);
      this._h = null;
    }
  }
}
