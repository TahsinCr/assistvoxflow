import { existsSync } from 'node:fs';

import { NativeHandle, native, parseBackend } from './_addon.mjs';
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

  transcribe(input) {
    if (typeof input === 'string') return native.sttTranscribeFile(this._h, input);
    return native.sttTranscribePcm(this._h, input);
  }
}
