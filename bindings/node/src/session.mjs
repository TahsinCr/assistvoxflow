import { existsSync } from 'node:fs';

import { STT_STREAM_MODES, native, parseBackend } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

const DENOISE_MODE_MAP = Object.freeze({
  off: 0,
  vad_only: 1,
  stt_only: 2,
  full: 3,
});

const BARGE_IN_STRATEGY_MAP = { immediate: 0, sustained: 1, high_threshold: 2, stt_confirmed: 3 };

function optionIndex(options, value) {
  if (!Object.hasOwn(options, value)) throw new TypeError(`Unsupported option: ${value}`);
  return options[value];
}

const ASYNC_DISPOSE = Symbol.asyncDispose ?? Symbol.for('Symbol.asyncDispose');

export class VoiceSession {
  #handle;

  constructor(handle) {
    this.#handle = handle;
    this._asyncItems = [];
    this._asyncWaiters = [];
    this._iteratorError = null;
    this._stopped = false;
    this._started = false;
    this._stopPromise = null;
    this._speakPromise = null;
    this._closePromise = null;
  }

  _enqueueUtterance(utt) {
    if (this._iteratorError) return;
    if (this._asyncWaiters.length > 0) {
      const resolve = this._asyncWaiters.shift();
      resolve({ value: utt, done: false });
    } else {
      if (this._asyncItems.length === 64) {
        this._iteratorError ??= new Error('Session iterator cannot keep up with final transcripts');
        return;
      }
      this._asyncItems.push(utt);
    }
  }

  _finishIterators() {
    this._stopped = true;
    while (this._asyncWaiters.length > 0) {
      const resolve = this._asyncWaiters.shift();
      resolve({ value: undefined, done: true, error: this._iteratorError });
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
    timestampTailFrames = 20,
    adaptiveFinalRefinement = false,
    denoiseMode = 'off',
    highPassFilter = null,
    aec3 = true,
    agc2 = true,
    audioIo = true,
    captureDeviceIndex = -1,
    playbackDeviceIndex = -1,
    ttsOptions = null,
    bargeIn = true,
    bargeInStrategy = 'immediate',
    bargeInMinSpeechMs = 180,
    bargeInVadThreshold = 0.75,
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
      resolveIfSet('denoiser', denoiseMode === 'off' ? null : denoiserModel),
    ]);

    const effHpf = highPassFilter === null || highPassFilter === undefined ? (aec3 || agc2) : Boolean(highPassFilter);

    let sessionRef = null;
    const wrappedOnUtterance = (utt) => {
      if (!sessionRef || sessionRef.closed) return;
      sessionRef._enqueueUtterance(utt);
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
        sttStreamMode: optionIndex(STT_STREAM_MODES, sttStreamMode),
        stepMs,
        maxWindowMs,
        timestampTailFrames,
        adaptiveFinalRefinement,
        denoiseMode: optionIndex(DENOISE_MODE_MAP, denoiseMode),
        highPassFilter: effHpf,
        aec3,
        agc2,
        audioIo,
        captureDeviceIndex,
        playbackDeviceIndex,
        ttsOptions,
        bargeIn,
        bargeInStrategy: optionIndex(BARGE_IN_STRATEGY_MAP, bargeInStrategy),
        bargeInMinSpeechMs,
        bargeInVadThreshold,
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

  start() {
    this._requireOpen();
    if (this._stopPromise || this._speakPromise) throw new Error('Wait for session work to complete before starting');
    native.sessionStart(this._h);
    this._started = true;
    if (this._stopped) {
      this._asyncItems.length = 0;
      this._iteratorError = null;
    }
    this._stopped = false;
  }
  async stop() {
    if (this._closePromise) return this._closePromise;
    if (this.closed || this._stopped) return Promise.resolve();
    this._stopPromise ??= Promise.resolve(native.sessionStop(this._h))
      .then(() => this._finishIterators(), (error) => {
        this._iteratorError ??= error;
        this._finishIterators();
        throw error;
      })
      .finally(() => { this._stopPromise = null; });
    return this._stopPromise;
  }
  get closed() { return this.#handle === null; }
  get _h() { return this.#handle; }

  close() {
    if (this._closePromise) return this._closePromise;
    const speaking = this._speakPromise;
    if (speaking) this.interrupt();
    const stop = this._stopPromise ??
      (this._started && !this._stopped && !this.closed ? this.stop() : null);
    this._closePromise = Promise.allSettled([stop, speaking]).then(([stopped]) => {
      try {
        if (!this.closed) {
          native.sessionClose(this.#handle);
          this.#handle = null;
        }
      } catch (error) {
        if (error.sessionClosed) this.#handle = null;
        if (this.closed) this._iteratorError ??= error;
        throw error;
      } finally {
        if (this.closed) this._finishIterators();
        else this._closePromise = null;
      }
      if (stopped.status === 'rejected') throw stopped.reason;
    });
    return this._closePromise;
  }

  [ASYNC_DISPOSE]() { return this.close(); }

  _requireOpen() {
    if (this.closed || this._closePromise) throw new Error('Session is closing or closed');
  }
  pushCapturePcm(samples16k) {
    this._requireOpen();
    native.sessionPushPcm(this._h, samples16k);
  }
  speak(text) {
    this._requireOpen();
    native.sessionSpeak(this._h, text);
  }
  async speakAsync(text) {
    this._requireOpen();
    if (this._speakPromise || this._stopPromise) throw new Error('Session operation is already pending');
    this._speakPromise = native.sessionSpeakAsync(this._h, text)
      .finally(() => { this._speakPromise = null; });
    return this._speakPromise;
  }
  interrupt() { if (!this.closed) native.sessionInterrupt(this._h); }
  audioTelemetry() { return this.closed ? null : native.sessionAudioTelemetry(this._h); }

  async *listen() {
    while (!this._stopped || this._asyncItems.length > 0) {
      if (this._asyncItems.length > 0) {
        yield this._asyncItems.shift();
      } else {
        if (this._iteratorError) throw this._iteratorError;
        const res = await new Promise((resolve) => this._asyncWaiters.push(resolve));
        if (res.error) throw res.error;
        if (res.done) break;
        yield res.value;
      }
    }
    if (this._iteratorError) throw this._iteratorError;
  }

  [Symbol.asyncIterator]() {
    return this.listen();
  }
}
