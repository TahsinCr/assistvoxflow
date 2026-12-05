import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { on, once } from 'node:events';
import { createServer } from 'node:net';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import WebSocket from 'ws';

const root = fileURLToPath(new URL('../../../../', import.meta.url));

async function availablePort() {
  const socket = createServer().listen(0, '127.0.0.1');
  await once(socket, 'listening');
  const { port } = socket.address();
  await new Promise((resolve, reject) => socket.close(error => error ? reject(error) : resolve()));
  return port;
}

async function waitFor(client, type) {
  for (;;) {
    const { value, done } = await client.messages.next();
    assert.equal(done, false, `Socket closed before ${type}`);
    const [data, binary] = value;
    if (binary) {
      if (type === 'pcm') return data;
      assert.notEqual(type, 'ready', 'A new connection received stale audio');
      continue;
    }
    const message = JSON.parse(data.toString());
    assert.notEqual(message.type, 'error', message.detail);
    if (message.type === type) return message;
    if (type === 'ready') assert.notEqual(message.type, 'tts_chunk', 'Stale chunk on new connection');
  }
}

test('browser duplex cancels on disconnect and reloads for the next client', { timeout: 60_000 }, async t => {
  const port = await availablePort();
  const server = spawn(process.execPath, ['tools/workbench/server/dist/index.js'], {
    cwd: root,
    env: { ...process.env, PORT: String(port), HOST: '127.0.0.1' },
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  const exited = once(server, 'exit');
  const sockets = new Set();
  t.after(async () => {
    for (const socket of sockets) socket.terminate();
    if (server.exitCode === null) server.kill();
    await exited;
  });
  const lines = on(server.stdout, 'data', { signal: AbortSignal.timeout(15_000), close: ['end'] });
  for await (const [data] of lines) {
    if (data.toString().includes('Workbench running')) break;
  }

  async function connect() {
    const socket = new WebSocket(`ws://127.0.0.1:${port}/ws/duplex`);
    sockets.add(socket);
    socket.once('close', () => sockets.delete(socket));
    const client = { socket, messages: on(socket, 'message', {
      close: ['close'], signal: AbortSignal.timeout(20_000),
    }) };
    await once(socket, 'open');
    socket.send(JSON.stringify({ cmd: 'start', config: {
      audio_io: false, backend: 'cpu', threads: 2,
      stt_model: 'balbal-v2-manas-q8_0.gguf', tts_model: 'supertonic-3-q8_0.gguf',
      tts_language: 'tr', tts_steps: 4, stream_first_chunk_tokens: 35,
    } }));
    await waitFor(client, 'ready');
    return client;
  }

  for (let round = 0; round < 3; ++round) {
    const old = await connect();
    old.socket.send(JSON.stringify({ cmd: 'speak',
      text: 'Bugün hava güzel. Birlikte yürüyüşe çıkıp biraz konuşalım. '.repeat(20) }));
    assert.ok((await waitFor(old, 'pcm')).length > 0);
    const closed = once(old.socket, 'close');
    old.socket.terminate();
    await closed;
    await old.messages.return();

    const fresh = await connect();
    fresh.socket.send(JSON.stringify({ cmd: 'speak', text: 'Yeni bağlantıda ses geldi.' }));
    assert.equal((await waitFor(fresh, 'tts_chunk')).chunk_index, 0);
    assert.ok((await waitFor(fresh, 'pcm')).length > 0);
    assert.equal((await waitFor(fresh, 'tts_done')).status, 'completed');
    fresh.socket.send(JSON.stringify({ cmd: 'stop' }));
    await waitFor(fresh, 'stopped');
    await fresh.messages.return();
    fresh.socket.close();
  }
});
