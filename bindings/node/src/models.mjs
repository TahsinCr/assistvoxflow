import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, readFileSync } from 'node:fs';
import { mkdir, mkdtemp, rename, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

import { native } from './_addon.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function loadCatalog() {
  const candidates = [
    path.resolve(__dirname, '../../../manifests/models.catalog.json'),
    path.resolve(__dirname, '../models.catalog.json'),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      return JSON.parse(readFileSync(p, 'utf8')).models;
    }
  }
  throw new Error('Could not locate manifests/models.catalog.json');
}

export const DEFAULT_CATALOG = Object.freeze(loadCatalog());

export class ModelRegistry {
  constructor(cacheDir = null) {
    this._native = native;
    const localDataModels = path.join(process.cwd(), 'data', 'models');
    const defaultDir = process.env.ASSISTVOXFLOW_CACHE ??
      (existsSync(localDataModels) ? localDataModels : path.join(os.homedir(), '.cache', 'assistvoxflow'));
    this.cacheDir = cacheDir ?? defaultDir;
    this._catalog = [...DEFAULT_CATALOG];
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
        return { kind: cSpec.kind, name: cSpec.name, quant: cSpec.quant, filename: cSpec.filename, url: '', min_vram_mb: 0, min_ram_mb: 512, sha256: null };
      } catch {
        // Fall through to catalog search for custom registered models
      }
    }

    if (model !== 'auto') {
      const byName = candidates.filter((m) => m.name === model);
      if (byName.length === 0) throw new Error(`Unknown ${kind} model: ${model}`);
      if (quant !== 'auto') {
        const byQ = byName.filter((m) => m.quant === quant);
        if (byQ.length === 0) throw new Error(`Quant '${quant}' not found for ${model}`);
        return byQ[0];
      }
      return byName[0];
    }
    return candidates[0];
  }

  async resolve(kind, modelOrPath = 'auto', quant = 'auto', download = true) {
    if (modelOrPath && modelOrPath !== 'auto' && existsSync(modelOrPath)) {
      return modelOrPath;
    }
    const spec = this.recommend(kind, modelOrPath, quant);
    const flat = path.join(this.cacheDir, spec.filename);
    if (existsSync(flat)) return flat;
    const dest = path.join(this.cacheDir, spec.kind, spec.filename);
    if (existsSync(dest)) return dest;
    if (!download) {
      throw new Error(`Model ${spec.filename} not found at ${dest} and download=false`);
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
      const hash = spec.sha256 ? createHash('sha256') : null;
      const verify = new Transform({
        transform(chunk, _encoding, callback) {
          hash?.update(chunk);
          callback(null, chunk);
        },
      });
      await pipeline(Readable.fromWeb(res.body), verify, createWriteStream(tmp));
      if (hash) {
        const digest = hash.digest('hex');
        if (digest !== spec.sha256.toLowerCase()) {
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
