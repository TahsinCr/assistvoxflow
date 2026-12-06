import { NativeHandle, native } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

export function loadAudio(filePath, sampleRate = 16000, channels = 1) {
  return native.loadAudio(filePath, sampleRate, channels);
}

export function saveWav(filePath, samples, sampleRate, channels = 1) {
  return native.saveWav(filePath, samples, sampleRate, channels);
}

export class Resampler extends NativeHandle {
  constructor({ inSampleRate = 48000, outSampleRate = 16000, inChannels = 1, outChannels = 1, quality = 'linear' } = {}) {
    super(
      native.resamplerCreate({
        inSampleRate,
        outSampleRate,
        inChannels,
        outChannels,
        quality: quality === 'sinc' ? 1 : 0,
      }),
      native.resamplerFree,
    );
  }

  process(samples) {
    return native.resamplerProcess(this._h, samples);
  }

  flush() {
    return native.resamplerFlush(this._h);
  }

  reset() {
    native.resamplerReset(this._h);
  }
}

export class AudioProcessor extends NativeHandle {
  constructor(opts = {}) {
    super(native.audioProcCreate(opts), native.audioProcFree);
  }

  analyzeRender(render10ms) {
    native.audioProcAnalyzeRender(this._h, render10ms);
  }

  processCapture(capture10ms) {
    return native.audioProcProcessCapture(this._h, capture10ms);
  }

  reset() {
    native.audioProcReset(this._h);
  }

  setStreamDelayMs(delayMs) {
    native.audioProcSetStreamDelayMs(this._h, delayMs);
  }
}

export class Denoiser extends NativeHandle {
  constructor(handle) {
    super(handle, native.denoiserFree);
  }

  static async create({ model = 'auto', threads = 1, registry = defaultRegistry } = {}) {
    const modelPath = await registry.resolve('denoiser', model);
    return new Denoiser(native.denoiserCreate({ modelPath, threads }));
  }

  processPcm(samples16k) {
    return native.denoiserProcessPcm(this._h, samples16k);
  }

  flushPcm() {
    return native.denoiserFlushPcm(this._h);
  }

  denoiseOffline(samples16k) {
    return native.denoiserDenoiseOffline(this._h, samples16k);
  }

  reset() {
    native.denoiserReset(this._h);
  }
}

export class VAD extends NativeHandle {
  constructor(handle) {
    super(handle, native.vadFree);
  }

  static async create({ model = 'auto', threshold = 0.5, threads = 2, registry = defaultRegistry } = {}) {
    const modelPath = await registry.resolve('vad', model);
    return new VAD(native.vadCreate({ modelPath, threshold, threads }));
  }

  detect(samples16k) {
    return native.vadDetect(this._h, samples16k);
  }

  reset() {
    native.vadReset(this._h);
  }
}
