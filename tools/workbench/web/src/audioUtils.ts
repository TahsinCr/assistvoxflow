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
  private elapsed = 0;
  private sum = 0;
  private previous: number | undefined;

  constructor(private readonly inputRate: number) {}

  process(input: Float32Array): Float32Array {
    const target = 16000;
    if (this.inputRate === target) return input;
    const out = new Float32Array(Math.floor((this.elapsed + input.length * target) / this.inputRate));
    let written = 0;
    for (let i = 0; i < input.length; i++) {
      const sample = input[i];
      if (this.inputRate > target) {
        // Integrate each input sample over output intervals, retaining fractions across blocks.
        const needed = this.inputRate - this.elapsed;
        if (needed <= target) {
          out[written++] = (this.sum + sample * needed) / this.inputRate;
          this.elapsed = target - needed;
          this.sum = sample * this.elapsed;
        } else {
          this.elapsed += target;
          this.sum += sample * target;
        }
      } else {
        // Linear interpolation with one input sample of lookahead.
        const previous = this.previous ?? sample;
        for (let offset = this.inputRate - this.elapsed; offset <= target; offset += this.inputRate) {
          out[written++] = previous + (sample - previous) * (offset / target);
        }
        this.elapsed = (this.elapsed + target) % this.inputRate;
        this.previous = sample;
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
  private proc: ScriptProcessorNode | null = null;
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
    this.proc = this.ctx.createScriptProcessor(1024, 1, 1);
    const resampler = new BrowserCaptureResampler(this.ctx.sampleRate);
    this.proc.onaudioprocess = (ev) => {
      const mono = ev.inputBuffer.getChannelData(0);
      const pcm16k = resampler.process(mono);
      if (pcm16k.length === 0) return;
      if (this.collectRecording) {
        this.chunks.push(pcm16k === mono || onChunk16k ? new Float32Array(pcm16k) : pcm16k);
      }
      if (onChunk16k) {
        let sum = 0;
        for (let i = 0; i < pcm16k.length; i++) sum += pcm16k[i] * pcm16k[i];
        onChunk16k(pcm16k, Math.sqrt(sum / Math.max(1, pcm16k.length)));
      }
    };
    src.connect(this.analyser);
    this.analyser.connect(this.proc);
    this.proc.connect(this.ctx.destination);
  }

  stop(): Float32Array {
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

export class LivePcmPlayer {
  private ctx: AudioContext | null = null;
  private nextTime = 0;
  private collected: Float32Array[] = [];
  private activeSources: Set<AudioBufferSourceNode> = new Set();
  public analyser: AnalyserNode | null = null;
  public sampleRate = 44100;

  constructor(private readonly collectRecording = true) {}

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
        void this.ctx.close();
      }
      this.sampleRate = sampleRate;
      this.ctx = new AudioContext({ sampleRate });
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
    this.activeSources.add(src);
    src.onended = () => {
      this.activeSources.delete(src);
    };
    const startAt = Math.max(ctx.currentTime + 0.015, this.nextTime);
    src.start(startAt);
    this.nextTime = startAt + buf.duration;
  }

  getCombinedWavBlob(): Blob | null {
    if (this.collected.length === 0) return null;
    return encodeWavChunks(this.collected, this.sampleRate);
  }

  private stopSources(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped
      }
    }
    this.activeSources.clear();
    this.nextTime = this.ctx ? this.ctx.currentTime + 0.04 : 0;
  }

  stop(): void {
    this.stopSources();
  }
}
