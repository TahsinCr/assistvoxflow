import { NativeHandle, native, parseBackend } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

export class TTS extends NativeHandle {
  constructor(handle) {
    super(handle, native.ttsFree);
    this._synthesizingStream = false;
  }

  static async create({
    model = 'auto',
    quant = 'auto',
    voice = null,
    language = 'en',
    steps = 0,
    speed = 0.0,
    seed = 42,
    backend = 'auto',
    deviceIndex = -1,
    threads = 0,
    streamChunkTokens = 80,
    streamFirstChunkTokens = 45,
    streamMinChunkTokens = 30,
    streamChunkTolerancePct = 30,
    streamMaxChunkTokens = 240,
    streamAdaptive = true,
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
        seed,
        backend: parseBackend(backend),
        deviceIndex,
        threads,
        streamChunkTokens,
        streamFirstChunkTokens,
        streamMinChunkTokens,
        streamChunkTolerancePct,
        streamMaxChunkTokens,
        streamAdaptive,
        prewarm,
      }),
    );
  }

  get activeBackend() {
    return native.ttsActiveBackend(this._h);
  }

  setOptions(opts = {}) {
    native.ttsSetOptions(this._h, opts);
    return this;
  }

  synthesize(text) {
    return native.ttsSynthesize(this._h, text);
  }

  synthesizeStream(text, onChunk, shouldCancel) {
    if (this._synthesizingStream) throw new Error('TTS synthesis is already active');
    this._synthesizingStream = true;
    try {
      return native.ttsSynthesizeStream(this._h, text, onChunk, shouldCancel);
    } finally {
      this._synthesizingStream = false;
    }
  }

  close() {
    if (this._synthesizingStream) throw new Error('Wait for TTS synthesis to complete before closing');
    super.close();
  }

  cancel() {
    return native.ttsCancel(this._h);
  }
}
