import { existsSync } from 'node:fs';

import { NativeHandle, STT_STREAM_MODES, native, parseBackend } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

export class STT extends NativeHandle {
  constructor(handle) {
    super(handle, native.sttFree);
  }

  static async create({
    model = 'auto',
    quant = 'auto',
    language = 'auto',
    backend = 'auto',
    deviceIndex = -1,
    threads = 0,
    temperature = 0.0,
    whisper = null,
    balbal = null,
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
        temperature,
        ...(whisper ? { whisper } : {}),
        ...(balbal ? { balbal } : {}),
      }),
    );
  }

  get activeBackend() {
    return native.sttActiveBackend(this._h);
  }

  get engineName() {
    return native.sttEngineName(this._h);
  }

  setOptions(opts = {}) {
    native.sttSetOptions(this._h, opts);
    return this;
  }

  stream(options = {}) {
    return new SttStream(this, options);
  }

  transcribe(input) {
    if (typeof input === 'string') return native.sttTranscribeFile(this._h, input);
    return native.sttTranscribePcm(this._h, input);
  }
}

export class SttStream extends NativeHandle {
  #stt;

  constructor(stt, { mode = 'auto', ...options } = {}) {
    if (mode === 'none' || !Object.hasOwn(STT_STREAM_MODES, mode)) {
      throw new TypeError(`Unsupported standalone STT stream mode: ${mode}`);
    }
    super(native.sttStreamCreate(stt._h, { ...options, mode: STT_STREAM_MODES[mode] }), native.sttStreamFree);
    this.#stt = stt;
  }

  #requireStream() {
    if (this.#stt.closed) throw new Error('STT model is closed');
    return this._h;
  }

  pushPcm(samples) {
    return native.sttStreamPush(this.#requireStream(), samples);
  }

  flush() {
    return native.sttStreamFlush(this.#requireStream());
  }

  reset() {
    native.sttStreamReset(this.#requireStream());
  }
}
