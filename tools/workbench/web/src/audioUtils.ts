import captureWorkletUrl from './captureWorklet.js?url&no-inline';

/** 16 kHz WAV encoder/decoder, selectable browser mic stream, and live streaming PCM player. */

/** Convert Int16 PCM bytes received over WebSocket into Float32 PCM in [-1, 1]. */
export function pcm16ToFloat32(buf: ArrayBuffer): Float32Array {
  const i16 = new Int16Array(buf);
  const out = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) {
    out[i] = i16[i] / 32768.0;
  }
  return out;
}

/** Convert 16 kHz mono Float32 PCM in [-1, 1] into Int16 PCM bytes for WebSocket streaming. */
export function float32ToPcm16(samples: Float32Array): Int16Array<ArrayBuffer> {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = toPcm16Sample(samples[i]);
  }
  return out;
}

function toPcm16Sample(sample: number): number {
  const s = Math.max(-1, Math.min(1, sample));
  return Math.round(s * (s < 0 ? 32768 : 32767));
}

export function encodeWav16k(samples: Float32Array, sampleRate = 16000): Blob {
  return encodeWavChunks([samples], sampleRate);
}

function encodeWavChunks(chunks: readonly Float32Array[], sampleRate: number): Blob {
  const bytes = chunks.reduce((sum, chunk) => sum + chunk.length * 2, 0);
  const buffer = new ArrayBuffer(44 + bytes);
  const view = new DataView(buffer);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + bytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, bytes, true);

  let off = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      view.setInt16(off, toPcm16Sample(chunk[i]), true);
      off += 2;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export class BrowserCaptureResampler {
  private static readonly taps = 64;
  private static readonly phases = 128;
  private static readonly target = 16000;
  private elapsed = 0;
  private cursor = 0;
  private initialized = false;
  private readonly history: Float32Array;
  private readonly kernel: Float32Array;

  constructor(private readonly inputRate: number) {
    if (!Number.isSafeInteger(inputRate) || inputRate <= 0) throw new RangeError('Invalid capture sample rate');
    const { taps, phases, target } = BrowserCaptureResampler;
    this.history = new Float32Array(inputRate === target ? 0 : taps);
    this.kernel = new Float32Array(inputRate === target ? 0 : taps * phases);
    if (inputRate === target) return;
    const cutoff = 0.45 * Math.min(1, target / inputRate);
    const taper = new Float64Array(taps);
    for (let k = 0; k < taps; k++) {
      taper[k] = 0.42 - 0.5 * Math.cos(2 * Math.PI * k / (taps - 1))
        + 0.08 * Math.cos(4 * Math.PI * k / (taps - 1));
    }
    for (let phase = 0; phase < phases; phase++) {
      let sum = 0;
      for (let k = 0; k < taps; k++) {
        const x = k - (taps / 2 - 1) - phase / phases;
        const angle = 2 * Math.PI * cutoff * x;
        const weight = 2 * cutoff * (angle === 0 ? 1 : Math.sin(angle) / angle) * taper[k];
        this.kernel[phase * taps + k] = weight;
        sum += weight;
      }
      for (let k = 0; k < taps; k++) this.kernel[phase * taps + k] /= sum;
    }
  }

  process(input: Float32Array): Float32Array {
    const { taps, phases, target } = BrowserCaptureResampler;
    if (this.inputRate === target || input.length === 0) return input;
    if (!this.initialized) {
      this.history.fill(input[0]);
      this.initialized = true;
    }
    const out = new Float32Array(Math.floor((this.elapsed + input.length * target) / this.inputRate));
    let written = 0;
    for (const sample of input) {
      this.cursor = (this.cursor + 1) & (taps - 1);
      this.history[this.cursor] = sample;
      this.elapsed += target;
      while (this.elapsed >= this.inputRate) {
        this.elapsed -= this.inputRate;
        const offset = Math.floor(this.elapsed * phases / target) * taps;
        let sum = 0;
        for (let k = 0; k < taps; k++) {
          sum += this.history[(this.cursor - k) & (taps - 1)] * this.kernel[offset + k];
        }
        out[written++] = sum;
      }
    }
    return out;
  }
}

export async function listBrowserMicrophones(): Promise<Array<{ deviceId: string; label: string }>> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const devs = await navigator.mediaDevices.enumerateDevices();
  return devs
    .filter((d) => d.kind === 'audioinput')
    .map((d, idx) => ({ deviceId: d.deviceId, label: d.label || `Browser Mic #${idx + 1}` }));
}

export class BrowserMicStream {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private proc: AudioWorkletNode | ScriptProcessorNode | null = null;
  private chunks: Float32Array[] = [];
  public analyser: AnalyserNode | null = null;

  constructor(private readonly collectRecording = true) {}

  async start(onChunk16k?: (chunk: Float32Array, rms: number) => void, deviceId?: string): Promise<void> {
    this.chunks = [];
    const audioConstraint: MediaTrackConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    };
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
    try {
      this.ctx = new AudioContext({ sampleRate: 16000 });
    } catch {
      this.ctx = new AudioContext();
    }
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 256;
    this.analyser.smoothingTimeConstant = 0.72;
    const ctx = this.ctx;
    const analyser = this.analyser;
    const resampler = new BrowserCaptureResampler(ctx.sampleRate);
    const capture = (mono: Float32Array, reused: boolean) => {
      const pcm16k = resampler.process(mono);
      if (pcm16k.length === 0) return;
      if (this.collectRecording) {
        this.chunks.push((reused && pcm16k === mono) || onChunk16k ? new Float32Array(pcm16k) : pcm16k);
      }
      if (onChunk16k) {
        let sum = 0;
        for (const sample of pcm16k) sum += sample * sample;
        onChunk16k(pcm16k, Math.sqrt(sum / pcm16k.length));
      }
    };
    try {
      if (ctx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
        await ctx.audioWorklet.addModule(captureWorkletUrl);
        if (this.ctx !== ctx) return;
        const proc = new AudioWorkletNode(ctx, 'assistvoxflow-capture', {
          channelCount: 1, channelCountMode: 'explicit', outputChannelCount: [1],
        });
        proc.port.onmessage = (event: MessageEvent<Float32Array | null>) => {
          if (this.ctx === ctx && event.data !== null) capture(event.data, false);
        };
        this.proc = proc;
      } else {
        const proc = ctx.createScriptProcessor(1024, 1, 1);
        proc.onaudioprocess = (event) => {
          if (this.ctx === ctx) capture(event.inputBuffer.getChannelData(0), true);
        };
        this.proc = proc;
      }
      src.connect(analyser);
      analyser.connect(this.proc);
      this.proc.connect(ctx.destination);
      await ctx.resume();
    } catch (error) {
      if (this.ctx === ctx) this.stop();
      throw error;
    }
  }

  async finish(): Promise<Float32Array> {
    const proc = this.proc;
    if (proc && 'port' in proc) {
      const port = proc.port;
      await new Promise<void>((resolve) => {
        const done = () => {
          clearTimeout(timeout);
          port.removeEventListener('message', onMessage);
          resolve();
        };
        const onMessage = (event: MessageEvent) => { if (event.data === null) done(); };
        const timeout = setTimeout(done, 250);
        port.addEventListener('message', onMessage);
        port.postMessage('finish');
      });
    }
    return this.proc === proc ? this.stop() : new Float32Array(0);
  }

  stop(): Float32Array {
    if (this.proc && "port" in this.proc) this.proc.port.close();
    this.proc?.disconnect();
    this.analyser?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close();
    const total = this.chunks.reduce((acc, c) => acc + c.length, 0);
    const out = new Float32Array(total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.length;
    }
    this.chunks = [];
    this.proc = null;
    this.analyser = null;
    this.stream = null;
    this.ctx = null;
    return out;
  }
}

export type PlaybackState = 'idle' | 'buffered' | 'playing';

export class LivePcmPlayer {
  private ctx: AudioContext | null = null;
  private nextTime = 0;
  private collected: Float32Array[] = [];
  private activeSources = new Map<AudioBufferSourceNode, number>();
  private playbackState: PlaybackState = 'idle';
  private playbackTimer: ReturnType<typeof setTimeout> | undefined;
  public analyser: AnalyserNode | null = null;
  public sampleRate = 44100;

  constructor(
    private readonly collectRecording = true,
    private readonly onPlaybackState?: (state: PlaybackState) => void,
  ) {}

  get hasPendingAudio(): boolean {
    return this.activeSources.size !== 0;
  }

  warmUp(sampleRate = 44100): void {
    if (!this.ctx || this.ctx.state === 'closed' || this.ctx.sampleRate !== sampleRate) {
      this.reset(sampleRate);
    } else if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  }

  reset(sampleRate = 44100): void {
    this.stopSources();
    if (!this.ctx || this.ctx.state === 'closed' || this.ctx.sampleRate !== sampleRate) {
      if (this.ctx && this.ctx.state !== 'closed') {
        this.ctx.onstatechange = null;
        void this.ctx.close();
      }
      this.sampleRate = sampleRate;
      this.ctx = new AudioContext({ sampleRate });
      if (this.onPlaybackState) this.ctx.onstatechange = () => this.updatePlaybackState();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.72;
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    this.nextTime = this.ctx.currentTime + 0.04;
    this.collected = [];
  }

  enqueue(samples: Float32Array, sampleRate: number): void {
    if (!samples || samples.length === 0) return;
    if (!this.ctx || this.ctx.state === 'closed' || this.ctx.sampleRate !== sampleRate) {
      this.reset(sampleRate);
    }
    const ctx = this.ctx!;
    if (ctx.state === 'suspended') {
      void ctx.resume();
    }
    if (this.collectRecording) this.collected.push(new Float32Array(samples));
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.analyser ?? ctx.destination);
    src.onended = () => {
      if (this.activeSources.delete(src)) {
        src.disconnect();
        this.updatePlaybackState();
      }
    };
    const startAt = Math.max(ctx.currentTime + 0.015, this.nextTime);
    src.start(startAt);
    this.activeSources.set(src, startAt);
    this.nextTime = startAt + buf.duration;
    this.updatePlaybackState();
  }

  getCombinedWavBlob(): Blob | null {
    if (this.collected.length === 0) return null;
    return encodeWavChunks(this.collected, this.sampleRate);
  }

  private stopSources(): void {
    for (const src of this.activeSources.keys()) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped
      }
    }
    this.activeSources.clear();
    this.nextTime = this.ctx ? this.ctx.currentTime + 0.04 : 0;
    this.updatePlaybackState();
  }

  private updatePlaybackState(): void {
    if (!this.onPlaybackState) return;
    clearTimeout(this.playbackTimer);
    this.playbackTimer = undefined;
    const start = this.activeSources.values().next().value;
    const ctx = this.ctx;
    let state: PlaybackState = 'idle';
    if (ctx && start !== undefined) {
      state = 'buffered';
      if (ctx.state === 'running') {
        const delay = (start - ctx.currentTime) * 1000;
        if (delay <= 0) state = 'playing';
        else this.playbackTimer = setTimeout(() => this.updatePlaybackState(), Math.ceil(delay));
      }
    }
    if (this.playbackState !== state) {
      this.playbackState = state;
      this.onPlaybackState(state);
    }
  }

  stop(): void {
    this.stopSources();
  }

  close(): void {
    this.stop();
    if (this.ctx && this.ctx.state !== 'closed') {
      this.ctx.onstatechange = null;
      void this.ctx.close();
    }
    this.ctx = null;
    this.analyser = null;
    this.collected = [];
  }
}
