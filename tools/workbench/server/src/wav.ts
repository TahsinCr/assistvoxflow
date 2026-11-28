import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export function encodeWavInt16(samples: Float32Array, sampleRate: number, channels = 1): Buffer {
  const n = samples.length;
  const buf = Buffer.allocUnsafe(44 + n * 2);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + n * 2, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), 44 + i * 2);
  }
  return buf;
}

export async function withTempAudioFile<T>(
  rawBytes: Buffer,
  ext: string,
  fn: (tmpPath: string) => Promise<T>,
): Promise<T> {
  const safeExt = ext && ext.startsWith('.') ? ext : `.${ext || 'wav'}`;
  const tmpPath = path.join(os.tmpdir(), `avf_wb_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}${safeExt}`);
  fs.writeFileSync(tmpPath, rawBytes);
  try {
    return await fn(tmpPath);
  } finally {
    try {
      fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup error
    }
  }
}

export function float32ToPcm16Bytes(samples: Float32Array): Buffer {
  const buf = Buffer.allocUnsafe(samples.length * 2);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), i * 2);
  }
  return buf;
}

export function pcm16BytesToFloat32(bytes: Buffer): Float32Array {
  const n = Math.floor(bytes.length / 2);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = bytes.readInt16LE(i * 2) / 32768.0;
  }
  return out;
}
