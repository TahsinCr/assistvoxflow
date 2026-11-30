import { existsSync } from 'node:fs';

import { NativeHandle, native, parseBackend } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

const STT_STREAM_MODE_MAP = Object.freeze({
  none: 0,
  auto: 1,
  local_agreement: 2,
  align_att: 3,
});

const DENOISE_MODE_MAP = Object.freeze({
  off: 0,
  vad_only: 1,
  stt_only: 2,
  full: 3,
});

export class VoiceSession extends NativeHandle {
  constructor(handle, onPushUtterance = null) {
    super(handle, native.sessionClose);
    this._asyncItems = [];
    this._asyncWaiters = [];
    this._stopped = false;
    this._onPushUtterance = onPushUtterance;
  }

  _enqueueUtterance(utt) {
    if (this._asyncWaiters.length > 0) {
      const resolve = this._asyncWaiters.shift();
      resolve({ value: utt, done: false });
    } else {
      this._asyncItems.push(utt);
    }
  }

  _finishIterators() {
    this._stopped = true;
    while (this._asyncWaiters.length > 0) {
      const resolve = this._asyncWaiters.shift();
      resolve({ value: undefined, done: true });
    }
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
    sttTemperature = 0.0,
    whisper = null,
    balbal = null,
    vadThreshold = 0.5,
    sttStreamMode = 'none',
    stepMs = 0,
    maxWindowMs = 15000,
    alignAttTailFrames = 20,
    adaptiveFinalRefinement = false,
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
    onError = null,
    registry = defaultRegistry,
  } = {}) {
    const resolveIfSet = async (kind, val) => {
      if (!val) return null;
      if (typeof val === 'string' && existsSync(val)) return val;
      return registry.resolve(kind, val);
    };

    const [sttModelPath, ttsModelPath, vadModelPath, denoiserModelPath] = await Promise.all([
      resolveIfSet('stt', sttModel),
      resolveIfSet('tts', ttsModel),
      resolveIfSet('vad', vadModel),
      resolveIfSet('denoiser', denoiserModel),
    ]);

    const effHpf = highPassFilter === null || highPassFilter === undefined ? (aec3 || agc2) : Boolean(highPassFilter);

    let sessionRef = null;
    const wrappedOnUtterance = (utt) => {
      if (sessionRef) sessionRef._enqueueUtterance(utt);
      if (onUtterance) onUtterance(utt);
    };

    sessionRef = new VoiceSession(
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
        sttTemperature,
        whisper,
        balbal,
        vadThreshold,
        sttStreamMode: STT_STREAM_MODE_MAP[sttStreamMode] ?? (onPartial ? 1 : 0),
        stepMs,
        maxWindowMs,
        alignAttTailFrames,
        adaptiveFinalRefinement,
        denoiseMode: DENOISE_MODE_MAP[denoiseMode] ?? 0,
        highPassFilter: effHpf,
        aec3,
        agc2,
        audioIo,
        bargeIn,
        endSilenceMs,
        preRollMs,
        maxUtteranceMs,
        onSpeechState,
        onUtterance: wrappedOnUtterance,
        onPartial,
        onVadProb,
        onError,
      }),
    );
    return sessionRef;
  }

  start() { this._stopped = false; native.sessionStart(this._h); }
  stop() { native.sessionStop(this._h); this._finishIterators(); }
  close() { this._finishIterators(); super.close(); }
  pushCapturePcm(samples16k) { native.sessionPushPcm(this._h, samples16k); }
  speak(text) { native.sessionSpeak(this._h, text); }
  async speakAsync(text) { return Promise.resolve().then(() => this.speak(text)); }
  interrupt() { native.sessionInterrupt(this._h); }

  async *listen() {
    while (!this._stopped || this._asyncItems.length > 0) {
      if (this._asyncItems.length > 0) {
        yield this._asyncItems.shift();
      } else {
        const res = await new Promise((resolve) => this._asyncWaiters.push(resolve));
        if (res.done) break;
        yield res.value;
      }
    }
  }

  [Symbol.asyncIterator]() {
    return this.listen();
  }
}
