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

export function hardwareProfile() {
  return native.hardwareProfile();
}

export function recommendModel(kind, model = 'auto', quant = 'auto') {
  return defaultRegistry.recommend(kind, model, quant);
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
    deviceIndex = -1,
    threads = 0,
    flashAttn = true,
    beamSize = 0,
    temperature = 0.0,
    initialPrompt = null,
    blankBias = 0.0,
    itn = true,
    registry = defaultRegistry,
  } = {}) {
    const modelPath = (typeof model === 'string' && existsSync(model))
      ? model
      : await registry.resolve('stt', model, quant);
    return new STT(
      native.sttCreate({
        modelPath,
        language,
        backend: parseBackend(backend),
        deviceIndex,
        threads,
        flashAttn,
        beamSize,
        temperature,
        initialPrompt,
        blankBias,
        itn,
      }),
    );
  }
  get activeBackend() {
    return native.sttActiveBackend(this._h);
  }
  get engineName() {
    return native.sttEngineName(this._h);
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

/** Deprecated compatibility alias; prefer unified STT.create(). */
export class BalbalSTT {
  constructor(handleOrStt) {
    this._h = handleOrStt?._h ?? handleOrStt;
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
    const stt = await STT.create({
      model,
      quant,
      language: 'tr',
      backend,
      deviceIndex,
      threads,
      temperature,
      blankBias,
      itn,
      registry,
    });
    const inst = new BalbalSTT(stt);
    return inst;
  }
  get activeBackend() {
    return native.sttActiveBackend(this._h);
  }
  get engineName() {
    return native.sttEngineName(this._h);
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
    backend = 'auto',
    sttBackend = null,
    ttsBackend = null,
    deviceIndex = -1,
    sttDeviceIndex = null,
    ttsDeviceIndex = null,
    sttThreads = 0,
    beamSize = 0,
    flashAttn = true,
    initialPrompt = null,
    sttTemperature = 0.0,
    blankBias = 0.0,
    itn = true,
    vadThreshold = 0.5,
    sttStreamMode = 'none',
    stepMs = 0,
    maxWindowMs = 15000,
    alignAttTailFrames = 20,
    denoiseMode = 'off',
    highPassFilter = null,
    aec3 = true,
    agc2 = true,
    audioIo = true,
    bargeIn = true,
    endSilenceMs = 450,
    preRollMs = 200,
    maxUtteranceMs = 15000,
    onSpeechState = null,
    onUtterance = null,
    onPartial = null,
    onVadProb = null,
    registry = defaultRegistry,
  } = {}) {
    const resolveIfSet = async (kind, val) => {
      if (!val) return null;
      if (typeof val === 'string' && existsSync(val)) return val;
      return registry.resolve(kind, val);
    };
    const sttModelPath = await resolveIfSet('stt', sttModel);
    const ttsModelPath = await resolveIfSet('tts', ttsModel);
    const vadModelPath = await resolveIfSet('vad', vadModel);
    const denoiserModelPath = await resolveIfSet('denoiser', denoiserModel);

    const sttStreamModeMap = { none: 0, auto: 1, local_agreement: 2, align_att: 3 };
    const denoiseModeMap = { off: 0, vad_only: 1, stt_only: 2, full: 3 };

    const effHpf = highPassFilter === null || highPassFilter === undefined ? (aec3 || agc2) : Boolean(highPassFilter);

    return new VoiceSession(
      native.sessionCreate({
        sttModelPath,
        ttsModelPath,
        vadModelPath,
        denoiserModelPath,
        language,
        sttBackend: parseBackend(sttBackend ?? backend),
        ttsBackend: parseBackend(ttsBackend ?? backend),
        sttDeviceIndex: sttDeviceIndex ?? deviceIndex,
        ttsDeviceIndex: ttsDeviceIndex ?? deviceIndex,
        sttThreads,
        beamSize,
        flashAttn,
        initialPrompt,
        sttTemperature,
        blankBias,
        itn,
        vadThreshold,
        sttStreamMode: sttStreamModeMap[sttStreamMode] ?? (onPartial ? 1 : 0),
        stepMs,
        maxWindowMs,
        alignAttTailFrames,
        denoiseMode: denoiseModeMap[denoiseMode] ?? 0,
        highPassFilter: effHpf,
        aec3,
        agc2,
        audioIo,
        bargeIn,
        endSilenceMs,
        preRollMs,
        maxUtteranceMs,
        onSpeechState,
        onUtterance,
        onPartial,
        onVadProb,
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
