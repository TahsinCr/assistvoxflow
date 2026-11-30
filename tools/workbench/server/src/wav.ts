import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const IS_LITTLE_ENDIAN = os.endianness() === 'LE';

function writeFloat32AsInt16LE(samples: Float32Array, buf: Buffer, byteOffset: number): void {
  const n = samples.length;
  if (IS_LITTLE_ENDIAN && (buf.byteOffset + byteOffset) % 2 === 0) {
    const view = new Int16Array(buf.buffer, buf.byteOffset + byteOffset, n);
    for (let i = 0; i < n; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), byteOffset + i * 2);
  }
}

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
  writeFloat32AsInt16LE(samples, buf, 44);
  return buf;
}

export async function withTempAudioFile<T>(
  rawBytes: Buffer,
  ext: string,
  fn: (tmpPath: string) => Promise<T>,
): Promise<T> {
  const suffix = ext.startsWith('.') ? ext : `.${ext}`;
  const safeExt = /^\.[a-z0-9]{1,16}$/i.test(suffix) ? suffix : '.wav';
  const dir = await mkdtemp(path.join(os.tmpdir(), 'avf_wb_'));
  const tmpPath = path.join(dir, `input${safeExt}`);
  try {
    await writeFile(tmpPath, rawBytes);
    return await fn(tmpPath);
  } finally {
    try {
      await rm(dir, { recursive: true, force: true });
    } catch {
      // ignore cleanup error
    }
  }
}

export function float32ToPcm16Bytes(samples: Float32Array): Buffer {
  const buf = Buffer.allocUnsafe(samples.length * 2);
  writeFloat32AsInt16LE(samples, buf, 0);
  return buf;
}

export function pcm16BytesToFloat32(bytes: Buffer): Float32Array {
  const n = Math.floor(bytes.length / 2);
  const out = new Float32Array(n);
  if (IS_LITTLE_ENDIAN && bytes.byteOffset % 2 === 0) {
    const view = new Int16Array(bytes.buffer, bytes.byteOffset, n);
    for (let i = 0; i < n; i++) {
      out[i] = view[i] / 32768.0;
    }
    return out;
  }
  for (let i = 0; i < n; i++) {
    out[i] = bytes.readInt16LE(i * 2) / 32768.0;
  }
  return out;
}
