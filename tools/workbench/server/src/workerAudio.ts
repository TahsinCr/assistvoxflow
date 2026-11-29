import { avf } from './workerState.js';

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
    if (a.length < b.length) [a, b] = [b, a];
    const dp = new Int32Array(b.length + 1);
    for (let j = 0; j <= b.length; j++) dp[j] = j;
    for (let i = 1; i <= a.length; i++) {
      let diagonal = dp[0];
      dp[0] = i;
      for (let j = 1; j <= b.length; j++) {
        const above = dp[j];
        dp[j] = Math.min(
          above + 1,
          dp[j - 1] + 1,
          diagonal + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
        diagonal = above;
      }
    }
    return dp[b.length];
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
  const refChars = [...rN];
  const cer = refChars.length ? (lev(refChars, [...hN]) / refChars.length) * 100 : hN.length ? 100 : 0;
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
  let pcm = pcmIn;
  const applied: string[] = [];

  if ((opts.addNoiseLevel ?? 0) > 0) {
    pcm = new Float32Array(pcmIn);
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
      let off = 0;
      for (; off + 160 <= pcm.length; off += 160) {
        out.set(ap.processCapture(pcm.subarray(off, off + 160)), off);
      }
      if (off < pcm.length) {
        const tail = new Float32Array(160);
        tail.set(pcm.subarray(off));
        out.set(ap.processCapture(tail).subarray(0, pcm.length - off), off);
      }
      pcm = out;
    } finally {
      ap.close();
    }
    if (opts.useHpf) applied.push('hpf');
    if (opts.useAgc2) applied.push('agc2');
  }

  if (opts.useDenoiser && opts.denoiseInst) {
    pcm = opts.denoiseInst.denoiseOffline(pcm);
    applied.push('gtcrn');
  }

  return { pcm, applied };
}
