import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));

function loadNativeAddon() {
  const candidates = [
    process.env.ASSISTVOXFLOW_NODE_ADDON,
    path.resolve(__dirname, '../assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/bindings/node/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/Release/assistvoxflow_node.node'),
  ].filter(Boolean);

  for (const p of candidates) {
    if (existsSync(p)) return require(p);
  }
  throw new Error(
    'Could not locate assistvoxflow_node.node. Build with -DAVF_ENABLE_NODE_BINDING=ON or set ASSISTVOXFLOW_NODE_ADDON.',
  );
}

export const native = loadNativeAddon();

export const BACKEND = Object.freeze({
  auto: 0,
  cpu: 1,
  gpu: 2,
  vulkan: 3,
  metal: 4,
  cuda: 5,
  opencl: 6,
  npu: 7,
});

export function parseBackend(b = 'auto') {
  if (typeof b === 'number') return b;
  const k = String(b).trim().toLowerCase();
  if (!Object.hasOwn(BACKEND, k)) throw new Error(`Unsupported backend: ${b}`);
  return BACKEND[k];
}

const DISPOSE_SYM = Symbol.dispose ?? Symbol.for('Symbol.dispose');

export class NativeHandle {
  constructor(handle, freeFn) {
    this._h = handle;
    this._freeFn = freeFn;
  }

  get closed() {
    return this._h === null;
  }

  close() {
    if (this._h) {
      this._freeFn(this._h);
      this._h = null;
    }
  }

  [DISPOSE_SYM]() {
    this.close();
  }
}
