import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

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
  constructor(native, cacheDir = null) {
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

  _hardwareProfile() {
    const devs = this._native.listDevices();
    let bestType = 'cpu';
    let bestVramMb = 0;
    for (const d of devs) {
      const vramMb = Math.floor((d.totalMemoryBytes || 0) / (1024 * 1024));
      if ((d.type === 'gpu' || d.type === 'npu') && bestType !== 'gpu' && bestType !== 'npu') {
        bestType = d.type;
        bestVramMb = vramMb;
      } else if (d.type === 'igpu' && bestType === 'cpu') {
        bestType = d.type;
        bestVramMb = vramMb;
      } else if (d.type === bestType && vramMb > bestVramMb) {
        bestVramMb = vramMb;
      }
    }
    return {
      bestDevice: bestType,
      vramMb: bestVramMb,
      ramMb: Math.floor(os.totalmem() / (1024 * 1024)),
      cpuCores: os.cpus().length || 4,
    };
  }

  recommend(kind, model = 'auto', quant = 'auto') {
    const candidates = this._catalog.filter((m) => m.kind === kind);
    if (candidates.length === 0) throw new Error(`Unknown model kind: ${kind}`);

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

    const hw = this._hardwareProfile();
    let targetName = candidates[0].name;
    let targetQuant = candidates[0].quant;

    if (kind === 'stt') {
      if ((hw.bestDevice === 'gpu' || hw.bestDevice === 'npu') && (hw.vramMb === 0 || hw.vramMb >= 4096)) {
        targetName = 'large-v3-turbo';
        targetQuant = 'q5_0';
      } else if ((hw.bestDevice === 'gpu' || hw.bestDevice === 'igpu' || hw.bestDevice === 'npu') && hw.ramMb >= 4096) {
        targetName = 'small';
        targetQuant = 'q5_1';
      } else if (hw.ramMb >= 4096) {
        targetName = 'base';
        targetQuant = 'q5_1';
      } else {
        targetName = 'tiny';
        targetQuant = 'f16';
      }
    } else if (kind === 'tts') {
      targetName = 'supertonic-3';
      targetQuant = (hw.bestDevice === 'gpu' || hw.bestDevice === 'npu') && (hw.vramMb === 0 || hw.vramMb >= 2048) ? 'f16' : 'q8_0';
    } else if (kind === 'vad') {
      targetName = 'silero-v6.2.0';
      targetQuant = 'f32';
    } else if (kind === 'denoiser') {
      targetName = 'gtcrn-streaming';
      targetQuant = 'f32';
    }

    return (
      candidates.find(
        (c) => c.name === targetName && (quant === 'auto' ? c.quant === targetQuant : c.quant === quant),
      ) ?? candidates[0]
    );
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

    mkdirSync(path.dirname(dest), { recursive: true });
    const tmp = `${dest}.tmp`;
    const res = await fetch(spec.url);
    if (!res.ok) throw new Error(`Failed to download ${spec.url}: HTTP ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    if (spec.sha256) {
      const digest = createHash('sha256').update(buf).digest('hex');
      if (digest.toLowerCase() !== spec.sha256.toLowerCase()) {
        throw new Error(`SHA-256 mismatch for ${spec.filename}: ${digest}`);
      }
    }
    writeFileSync(tmp, buf);
    try {
      renameSync(tmp, dest);
    } catch (err) {
      if (existsSync(tmp)) unlinkSync(tmp);
      throw err;
    }
    return dest;
  }
}
