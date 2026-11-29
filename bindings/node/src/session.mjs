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
  constructor(handle) {
    super(handle, native.sessionClose);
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

    const [sttModelPath, ttsModelPath, vadModelPath, denoiserModelPath] = await Promise.all([
      resolveIfSet('stt', sttModel),
      resolveIfSet('tts', ttsModel),
      resolveIfSet('vad', vadModel),
      resolveIfSet('denoiser', denoiserModel),
    ]);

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
        sttTemperature,
        whisper,
        balbal,
        vadThreshold,
        sttStreamMode: STT_STREAM_MODE_MAP[sttStreamMode] ?? (onPartial ? 1 : 0),
        stepMs,
        maxWindowMs,
        alignAttTailFrames,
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
}
