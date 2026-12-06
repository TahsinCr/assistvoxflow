import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { on, once } from 'node:events';
import { createServer } from 'node:net';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { performance } from 'node:perf_hooks';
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
      assert.ok(client.speaking, 'PCM arrived without an active synthesis');
      if (type === 'pcm') return data;
      assert.notEqual(type, 'ready', 'A new connection received stale audio');
      continue;
    }
    const message = JSON.parse(data.toString());
    assert.notEqual(message.type, 'error', message.detail);
    if (message.type === 'tts_chunk') {
      assert.ok(client.speaking, 'A chunk arrived without an active synthesis');
      assert.equal(message.synthesis_id, client.synthesisId);
      assert.equal(message.chunk_index, client.nextChunk++);
    }
    if (message.type === 'tts_done') {
      assert.ok(client.speaking, 'Completion arrived without an active synthesis');
      assert.equal(message.synthesis_id, client.synthesisId);
      client.speaking = false;
      assert.equal(type, 'tts_done', `Synthesis ended before ${type}`);
    }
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
    const client = { socket, speaking: false, nextChunk: 0, messages: on(socket, 'message', {
      close: ['close'], signal: AbortSignal.timeout(20_000),
    }) };
    await once(socket, 'open');
    socket.send(JSON.stringify({ cmd: 'start', config: {
      audio_io: false, backend: process.env.AVF_TEST_DUPLEX_BACKEND || 'cpu', threads: 2,
      stt_model: 'balbal-v2-manas-q8_0.gguf', tts_model: 'supertonic-3-q8_0.gguf',
      tts_language: 'tr', tts_steps: 4, stream_first_chunk_tokens: 35,
      vad_threshold: 0.25,
    } }));
    await waitFor(client, 'ready');
    return client;
  }

  let nextSynthesis = 0;
  function speak(client, text) {
    client.speaking = true;
    client.nextChunk = 0;
    client.synthesisId = ++nextSynthesis;
    client.socket.send(JSON.stringify({ cmd: 'speak', text, synthesis_id: client.synthesisId }));
  }
  const longText = 'Bugün hava güzel. Birlikte yürüyüşe çıkıp biraz konuşalım. '.repeat(20);

  for (let round = 0; round < 3; ++round) {
    const old = await connect();
    speak(old, longText);
    assert.ok((await waitFor(old, 'pcm')).length > 0);
    const closed = once(old.socket, 'close');
    old.socket.terminate();
    await closed;
    await old.messages.return();

    const fresh = await connect();
    speak(fresh, 'Yeni bağlantıda ses geldi.');
    assert.equal((await waitFor(fresh, 'tts_chunk')).chunk_index, 0);
    assert.ok((await waitFor(fresh, 'pcm')).length > 0);
    assert.equal((await waitFor(fresh, 'tts_done')).status, 'completed');
    fresh.socket.send(JSON.stringify({ cmd: 'stop' }));
    await waitFor(fresh, 'stopped');
    await fresh.messages.return();
    fresh.socket.close();
  }

  const concurrent = await connect();
  speak(concurrent, longText);
  await waitFor(concurrent, 'pcm');
  for (let block = 0; block < 32; ++block) {
    const pcm = Buffer.alloc(1024);
    for (let i = 0; i < 512; ++i) {
      const t = (block * 512 + i) / 16000;
      const env = 0.4 + 0.4 * Math.sin(2 * Math.PI * 4 * t);
      const sample = [150, 300, 600, 1200].reduce(
        (acc, hz, index) => acc + [0.45, 0.3, 0.2, 0.1][index] * Math.sin(2 * Math.PI * hz * t), 0);
      pcm.writeInt16LE(Math.round(30000 * env * sample), i * 2);
    }
    concurrent.socket.send(pcm);
    await delay(8);
  }
  let speech;
  do { speech = await waitFor(concurrent, 'speech_state'); } while (!speech.speaking);
  const interruptedAt = performance.now();
  concurrent.socket.send(JSON.stringify({ cmd: 'interrupt' }));
  assert.equal((await waitFor(concurrent, 'tts_done')).status, 'cancelled');
  const settlementMs = performance.now() - interruptedAt;
  t.diagnostic(`Interrupt to synthesis settlement: ${Math.round(settlementMs)} ms`);
  const budget = process.env.AVF_TEST_DUPLEX_CANCEL_BUDGET_MS;
  if (budget !== undefined) {
    assert.ok(Number.isFinite(Number(budget)) && Number(budget) > 0, 'Invalid cancellation budget');
    assert.ok(settlementMs <= Number(budget), `Cancellation exceeded the ${budget} ms budget`);
  }
  speak(concurrent, 'Kesintiden sonra yeni bir sentez.');
  assert.ok((await waitFor(concurrent, 'pcm')).length > 0);
  assert.equal((await waitFor(concurrent, 'tts_done')).status, 'completed');
  concurrent.socket.send(JSON.stringify({ cmd: 'stop' }));
  await waitFor(concurrent, 'stopped');
});
