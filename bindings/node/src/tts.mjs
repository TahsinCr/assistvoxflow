import { NativeHandle, native, parseBackend } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

export class TTS extends NativeHandle {
  constructor(handle) {
    super(handle, native.ttsFree);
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
}
