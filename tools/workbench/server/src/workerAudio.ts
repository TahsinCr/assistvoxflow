import { avf, resident } from './workerState.js';

export function dbfs(arr: Float32Array): [number, number] {
  if (arr.length === 0) return [-96.0, -96.0];
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }
  const rms = Math.sqrt(sumSq / arr.length);
  const rmsDb = Math.round(20 * Math.log10(Math.max(rms, 1e-6)) * 100) / 100;
  const peakDb = Math.round(20 * Math.log10(Math.max(peak, 1e-6)) * 100) / 100;
  return [rmsDb, peakDb];
}

export function werCer(ref: string, hyp: string): { wer_pct: number; cer_pct: number } {
  const lev = (a: string[], b: string[]): number => {
    const dp = Array.from({ length: a.length + 1 }, () => new Int32Array(b.length + 1));
    for (let i = 0; i <= a.length; i++) dp[i][0] = i;
    for (let j = 0; j <= b.length; j++) dp[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        dp[i][j] = Math.min(
          dp[i - 1][j] + 1,
          dp[i][j - 1] + 1,
          dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
      }
    }
    return dp[a.length][b.length];
  };
  const norm = (s: string) =>
    s
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  const rN = norm(ref);
  const hN = norm(hyp);
  const rw = rN ? rN.split(' ') : [];
  const hw = hN ? hN.split(' ') : [];
  const wer = rw.length ? (lev(rw, hw) / rw.length) * 100 : hw.length ? 100 : 0;
  const cer = rN.length ? (lev([...rN], [...hN]) / rN.length) * 100 : hN.length ? 100 : 0;
  return { wer_pct: Math.round(wer * 100) / 100, cer_pct: Math.round(cer * 100) / 100 };
}

export function trimChunkTail(arr: Float32Array, sr: number, thresholdDb = -42, keepMs = 40): [Float32Array, number] {
  if (thresholdDb >= 0 || arr.length === 0 || sr <= 0) return [arr, 0];
  const thr = Math.pow(10, thresholdDb / 20);
  let lastActive = -1;
  for (let i = arr.length - 1; i >= 0; i--) {
    if (Math.abs(arr[i]) >= thr) {
      lastActive = i;
      break;
    }
  }
  if (lastActive < 0) return [arr, 0];
  const keepSamples = Math.floor((sr * keepMs) / 1000);
  const endIdx = Math.min(arr.length, lastActive + 1 + keepSamples);
  if (endIdx >= arr.length) return [arr, 0];
  const trimmedMs = Math.round(((arr.length - endIdx) / sr) * 10000) / 10;
  const out = arr.slice(0, endIdx);
  const fadeN = Math.min(out.length, Math.floor((sr * 15) / 1000));
  for (let i = 0; i < fadeN; i++) {
    out[out.length - fadeN + i] *= (fadeN - i) / fadeN;
  }
  return [out, trimmedMs];
}

export function applyAudioPipeline(
  pcmIn: Float32Array,
  opts: {
    addNoiseLevel?: number;
    useHpf?: boolean;
    useAgc2?: boolean;
    agc2FixedGainDb?: number;
    agc2HeadroomDb?: number;
    agc2MaxGainDb?: number;
    useDenoiser?: boolean;
    denoiseInst?: any;
  },
): { pcm: Float32Array; applied: string[] } {
  let pcm = new Float32Array(pcmIn);
  const applied: string[] = [];

  if ((opts.addNoiseLevel ?? 0) > 0) {
    let sumSq = 0;
    for (let i = 0; i < pcm.length; i++) sumSq += pcm[i] * pcm[i];
    const rms = Math.sqrt(sumSq / Math.max(1, pcm.length)) + 1e-6;
    const scale = rms * (opts.addNoiseLevel ?? 0);
    for (let i = 0; i < pcm.length; i++) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      pcm[i] = Math.max(-1, Math.min(1, pcm[i] + g * scale));
    }
    applied.push(`noise(${(opts.addNoiseLevel ?? 0).toFixed(2)})`);
  }

  if (opts.useHpf || opts.useAgc2) {
    const ap = new avf.AudioProcessor({
      sampleRate: 16000,
      channels: 1,
      aec3: false,
      agc2: Boolean(opts.useAgc2),
      highPassFilter: Boolean(opts.useHpf),
    });
    try {
      const out = new Float32Array(pcm.length);
      for (let off = 0; off < pcm.length; off += 160) {
        const len = Math.min(160, pcm.length - off);
        const chunk = new Float32Array(160);
        chunk.set(pcm.subarray(off, off + len));
        const proc = ap.processCapture(chunk);
        out.set(proc.subarray(0, len), off);
      }
      pcm = out;
    } finally {
      ap.close();
    }
    if (opts.useHpf) applied.push('hpf');
    if (opts.useAgc2) applied.push('agc2');
  }

  if (opts.useDenoiser && opts.denoiseInst) {
    const out = opts.denoiseInst.denoiseOffline(pcm);
    pcm = new Float32Array(out);
    applied.push('gtcrn');
  }

  return { pcm, applied };
}
