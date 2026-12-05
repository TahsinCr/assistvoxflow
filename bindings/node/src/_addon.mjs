import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const version = require('../../../package.json').version;

function loadNativeAddon() {
  const explicit = process.env.ASSISTVOXFLOW_NODE_ADDON;
  if (explicit && !existsSync(explicit)) throw new Error(`ASSISTVOXFLOW_NODE_ADDON does not exist: ${explicit}`);
  const candidates = explicit ? [explicit] : [
    path.resolve(__dirname, '../assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/bindings/node/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/assistvoxflow_node.node'),
    path.resolve(__dirname, '../../../build/Release/assistvoxflow_node.node'),
  ].filter(Boolean);

  for (const p of candidates) {
    if (!existsSync(p)) continue;
    const addon = require(path.resolve(p));
    const expected = version.split('-', 1)[0].split('.').reduce((abi, part) => (abi << 8) | Number(part), 0);
    if (typeof addon.abiVersion !== 'function' || addon.abiVersion() !== expected) {
      throw new Error(`Native AssistVoxFlow addon ABI does not match Node.js SDK ${version}`);
    }
    return addon;
  }
  throw new Error(
    'Could not locate assistvoxflow_node.node. Build with -DAVF_ENABLE_NODE_BINDING=ON or set ASSISTVOXFLOW_NODE_ADDON.',
  );
}

let loaded;
export const native = new Proxy({}, {
  get(_target, key) {
    loaded ??= loadNativeAddon();
    return loaded[key];
  },
});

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

export const STT_STREAM_MODES = Object.freeze({ none: 0, auto: 1, local_agreement: 2, align_att: 3 });

export function parseBackend(b = 'auto') {
  if (typeof b !== 'string') throw new TypeError('Backend must be a name');
  const k = b.trim().toLowerCase();
  if (!Object.hasOwn(BACKEND, k)) throw new Error(`Unsupported backend: ${b}`);
  return BACKEND[k];
}

const DISPOSE_SYM = Symbol.dispose ?? Symbol.for('Symbol.dispose');

export class NativeHandle {
  #handle;
  #free;

  constructor(handle, free) {
    this.#handle = handle;
    this.#free = free;
  }

  get _h() {
    if (this.closed) throw new Error(`${this.constructor.name} is closed`);
    return this.#handle;
  }

  get closed() {
    return this.#handle === null;
  }

  _takeHandle() {
    const handle = this.#handle;
    this.#handle = null;
    return handle;
  }

  close() {
    if (!this.closed) {
      const handle = this.#handle;
      this.#free(handle);
      this.#handle = null;
    }
  }

  [DISPOSE_SYM]() {
    this.close();
  }
}
