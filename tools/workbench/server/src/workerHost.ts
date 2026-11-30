import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(process.env.AVF_WORKBENCH_ROOT || path.resolve(__dirname, '../../../..'));

const ttsCancelSab = new SharedArrayBuffer(4);
const ttsCancelView = new Int32Array(ttsCancelSab);

const thread = new Worker(path.join(__dirname, 'worker.js'), {
  workerData: { root: ROOT, ttsCancelSab },
});

thread.on('message', (msg: any) => {
  if (typeof process.send === 'function' && process.connected) {
    process.send(msg);
  }
});

thread.on('error', (err) => {
  console.error('[workbench-worker-thread] error:', err);
  process.exit(1);
});

thread.on('exit', (code) => {
  process.exit(code ?? 0);
});

process.on('message', (msg: any) => {
  if (!msg || typeof msg !== 'object') return;
  if (msg.cmd === 'tts_stream_cancel') {
    Atomics.store(ttsCancelView, 0, 1);
    if (typeof msg.id === 'number' && typeof process.send === 'function' && process.connected) {
      process.send({ id: msg.id, ok: true, result: { ok: true } });
    }
    return;
  }
  if (msg.cmd === 'tts_stream_start') {
    Atomics.store(ttsCancelView, 0, 0);
  }
  const pcm = msg?.payload?.pcm;
  if (
    pcm instanceof Float32Array &&
    pcm.byteOffset === 0 &&
    pcm.byteLength === pcm.buffer.byteLength &&
    pcm.buffer instanceof ArrayBuffer
  ) {
    thread.postMessage(msg, [pcm.buffer]);
    return;
  }
  thread.postMessage(msg);
});

function shutdown(): void {
  void thread.terminate().finally(() => process.exit(0));
}

process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);
process.on('disconnect', shutdown);
