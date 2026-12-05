import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, readFileSync } from 'node:fs';
import { mkdir, mkdtemp, open, rename, rm, stat } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

import { native } from './_addon.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const catalogPath = path.resolve(__dirname, '../../../manifests/models.catalog.json');
const catalog = JSON.parse(readFileSync(catalogPath, 'utf8'));
export const DEFAULT_CATALOG = Object.freeze(catalog.models.map((entry) => {
  const { min_vram_mb, min_ram_mb, download_size_mb, ...model } = entry;
  return Object.freeze({
    ...model,
    minVramMb: min_vram_mb ?? 0,
    minRamMb: min_ram_mb ?? 512,
    downloadSizeMb: download_size_mb ?? null,
  });
}));

function fingerprint(stats) {
  return [stats.dev, stats.ino, stats.size, stats.mtimeNs, stats.ctimeNs].join('/');
}

async function fileStats(filename) {
  try {
    const stats = await stat(filename, { bigint: true });
    return stats.isFile() ? stats : null;
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

async function verifySha256(filename, expected) {
  const handle = await open(filename);
  try {
    const before = fingerprint(await handle.stat({ bigint: true }));
    const hash = createHash('sha256');
    for await (const chunk of handle.createReadStream({ autoClose: false })) hash.update(chunk);
    const after = await fileStats(filename);
    if (!after || before !== fingerprint(after) ||
        before !== fingerprint(await handle.stat({ bigint: true }))) {
      throw new Error(`Model changed during verification: ${filename}`);
    }
    return { fingerprint: before, expected, matches: hash.digest('hex') === expected };
  } finally {
    await handle.close();
  }
}

export class ModelRegistry {
  constructor(cacheDir = null) {
    this._native = native;
    const localDataModels = path.join(process.cwd(), 'data', 'models');
    const defaultDir = process.env.ASSISTVOXFLOW_CACHE ??
      (existsSync(localDataModels) ? localDataModels : path.join(os.homedir(), '.cache', 'assistvoxflow'));
    this.cacheDir = cacheDir ?? defaultDir;
    this._catalog = [...DEFAULT_CATALOG];
    this._verified = new Map();
  }

  register(spec) {
    this._catalog.push(Object.freeze({ ...spec }));
  }

  listModels(kind = null) {
    return kind ? this._catalog.filter((m) => m.kind === kind) : [...this._catalog];
  }

  recommend(kind, model = 'auto', quant = 'auto') {
    const candidates = this._catalog.filter((m) => m.kind === kind);
    if (candidates.length === 0) throw new Error(`Unknown model kind: ${kind}`);

    const modelKey = String(model || 'auto').toLowerCase();
    const quantKey = String(quant || 'auto').toLowerCase();
    if (modelKey !== 'auto' && quantKey !== 'auto') {
      const spec = candidates.find((m) => m.name.toLowerCase() === modelKey && m.quant.toLowerCase() === quantKey);
      if (!spec) throw new Error(`Unknown quant '${quant}' for ${kind} model '${model}'`);
      return spec;
    }

    const kindMap = { stt: 0, tts: 1, vad: 2, denoiser: 3 };
    if (typeof this._native.recommendModel === 'function' && kind in kindMap) {
      try {
        const cSpec = this._native.recommendModel(kindMap[kind], String(model || 'auto'), String(quant || 'auto'));
        const matched = candidates.find((c) => c.filename === cSpec.filename)
          ?? candidates.find((c) => c.name === cSpec.name && c.quant === cSpec.quant);
        if (matched) return matched;
        return { kind: cSpec.kind, name: cSpec.name, quant: cSpec.quant, filename: cSpec.filename, url: '', minVramMb: 0, minRamMb: 512, downloadSizeMb: null, sha256: null };
      } catch {
        // Fall through to catalog search for custom registered models
      }
    }

    if (modelKey !== 'auto') {
      const spec = candidates.find((m) => m.name.toLowerCase() === modelKey);
      if (!spec) throw new Error(`Unknown ${kind} model: ${model}`);
      return spec;
    }
    if (quantKey !== 'auto') {
      throw new Error(`Quant '${quant}' is unavailable for the automatically selected ${kind} model`);
    }
    return candidates[0];
  }

  async resolve(kind, modelOrPath = 'auto', quant = 'auto', download = true) {
    if (modelOrPath && modelOrPath !== 'auto' && existsSync(modelOrPath)) {
      return modelOrPath;
    }
    const spec = this.recommend(kind, modelOrPath, quant);
    const dest = path.join(this.cacheDir, spec.kind, spec.filename);
    const expected = spec.sha256?.toLowerCase();
    let invalid = null;
    for (const cached of [path.join(this.cacheDir, spec.filename), dest]) {
      const stats = await fileStats(cached);
      if (!stats) continue;
      if (!expected) return cached;
      let entry = this._verified.get(cached);
      if (!entry || entry.fingerprint !== fingerprint(stats) || entry.expected !== expected) {
        entry = await verifySha256(cached, expected);
        this._verified.set(cached, entry);
      }
      if (entry.matches) return cached;
      invalid = cached;
    }
    if (!download) {
      if (invalid) throw new Error(`SHA-256 mismatch for cached model ${invalid}`);
      throw new Error(`Model ${spec.filename} not found at ${dest} and download=false`);
    }
    if (spec.url.startsWith('hf-whisper://')) {
      throw new Error(`Convert ${spec.url.slice('hf-whisper://'.length)} locally for ${spec.filename}`);
    }

    const dir = path.dirname(dest);
    await mkdir(dir, { recursive: true });
    const tempDir = await mkdtemp(path.join(dir, '.download-'));
    const tmp = path.join(tempDir, 'model');
    try {
      const res = await fetch(spec.url);
      if (!res.ok || !res.body) {
        await res.body?.cancel();
        throw new Error(`Failed to download ${spec.url}: HTTP ${res.status}`);
      }
      const hash = expected ? createHash('sha256') : null;
      const verify = new Transform({
        transform(chunk, _encoding, callback) {
          hash?.update(chunk);
          callback(null, chunk);
        },
      });
      await pipeline(Readable.fromWeb(res.body), verify, createWriteStream(tmp));
      if (hash) {
        const digest = hash.digest('hex');
        if (digest !== expected) {
          throw new Error(`SHA-256 mismatch for ${spec.filename}: ${digest}`);
        }
      }
      await rename(tmp, dest);
    } finally {
      await rm(tempDir, { recursive: true, force: true });
    }
    return dest;
  }
}

export const defaultRegistry = new ModelRegistry();
