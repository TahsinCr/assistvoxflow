import assert from 'node:assert/strict';
import { createHook } from 'node:async_hooks';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  AudioProcessor,
  ModelRegistry,
  Resampler,
  STT,
  VAD,
  VoiceSession,
  capabilities,
  hardwareProfile,
  listAudioDevices,
  listDevices,
  recommendModel,
} from '../src/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../../..');

async function verifyCachedModels() {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'assistvoxflow-integrity-'));
  try {
    const registry = new ModelRegistry(directory);
    const filename = 'integrity.bin';
    const payload = 'valid';
    registry.register({
      kind: 'stt', name: 'integrity', quant: 'f32', filename, url: '',
      sha256: createHash('sha256').update(payload).digest('hex'),
    });
    const target = path.join(directory, filename);
    await writeFile(target, payload);
    assert.equal(await registry.resolve('stt', 'integrity', 'f32', false), target);
    assert.equal(await registry.resolve('stt', 'integrity', 'f32', false), target);
    await writeFile(target, 'other');
    await assert.rejects(registry.resolve('stt', 'integrity', 'f32', false), /SHA-256 mismatch/);
    assert.equal(await registry.resolve('stt', target, 'auto', false), target);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

async function verifyAddonAbi() {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'assistvoxflow-abi-'));
  const original = process.env.ASSISTVOXFLOW_NODE_ADDON;
  try {
    const addon = path.join(directory, 'legacy.cjs');
    // Old addons simply forwarded the loaded runtime's number.
    await writeFile(addon, 'exports.abiVersion = () => 0x020000;');
    process.env.ASSISTVOXFLOW_NODE_ADDON = addon;
    const { native } = await import('../src/_addon.mjs?legacy');
    assert.throws(() => native.capabilities(), /ABI/);
  } finally {
    if (original === undefined) delete process.env.ASSISTVOXFLOW_NODE_ADDON;
    else process.env.ASSISTVOXFLOW_NODE_ADDON = original;
    await rm(directory, { recursive: true, force: true });
  }
}

async function main() {
  await verifyAddonAbi();
  await verifyCachedModels();
  const caps = capabilities();
  assert.equal(caps.abiVersion, '2.0.0');
  assert.equal(caps.sttEnabled, true);
  assert.equal(caps.ttsEnabled, true);
  assert.equal(caps.vadEnabled, true);
  assert.equal(caps.gtcrnEnabled, true);
  assert.equal(caps.aec3Enabled, true);
  assert.equal(caps.agc2Enabled, true);
  assert.equal(caps.audioIoEnabled, true);

  const devs = listDevices();
  assert.ok(devs.length >= 1);
  console.log('Node listDevices:', devs.map((d) => [d.type, d.name]));

  const capAudio = listAudioDevices(true);
  const pbAudio = listAudioDevices(false);
  console.log(`Node audio devices: capture=${capAudio.length} playback=${pbAudio.length}`);

  // C-side hardware profile & auto model recommendation
  const hw = hardwareProfile();
  assert.ok(hw.ramMb > 0 && hw.cpuCores >= 1);
  const reg = new ModelRegistry();
  const sttSpec = reg.recommend('stt', 'auto');
  const ttsSpec = recommendModel('tts', 'auto');
  console.log(`Node auto-selected models: stt=${sttSpec.filename}, tts=${ttsSpec.filename}`);
  assert.ok(reg.listModels('stt').some((model) => model.filename === sttSpec.filename));
  assert.ok(reg.listModels('tts').some((model) => model.filename === ttsSpec.filename));
  assert.equal(reg.recommend('stt', 'balbal-v2', 'f32').filename, 'balbal-v2-f32.gguf');

  assert.equal(reg.recommend('stt', 'auto', 'f16').quant, 'f16');
  assert.throws(() => reg.recommend('vad', 'auto', 'f16'), /quant/i);

  // Resampler (zero-copy Float32Array)
  const r = new Resampler({ inSampleRate: 48000, outSampleRate: 16000 });
  const in48k = new Float32Array(4800);
  for (let i = 0; i < in48k.length; i++) {
    in48k[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 48000);
  }
  const out16k = r.process(in48k);
  assert.ok(out16k instanceof Float32Array);
  assert.ok(out16k.length >= 1550 && out16k.length <= 1700);
  r.close();

  // AudioProcessor (AEC3 + AGC2 + HPF)
  const ap = new AudioProcessor({ sampleRate: 16000, channels: 1, aec3: true, agc2: true });
  const frame = new Float32Array(160);
  for (let i = 0; i < 160; i++) frame[i] = 0.01 * Math.sin((2 * Math.PI * 300 * i) / 16000);
  ap.analyzeRender(frame);
  const cleaned = ap.processCapture(frame);
  assert.equal(cleaned.length, 160);

  // Silero VAD
  const sileroPath = path.join(ROOT, 'tests/fixtures/for-tests-silero-v6.2.0-ggml.bin');
  const vad = await VAD.create({ model: sileroPath, threshold: 0.1 });
  const speech = new Float32Array(3072);
  for (let i = 0; i < 3072; i++) {
    const t = i / 16000;
    const env = 0.4 + 0.4 * Math.sin(2 * Math.PI * 4 * t);
    speech[i] = env * (
      0.45 * Math.sin(2 * Math.PI * 150 * t) +
      0.30 * Math.sin(2 * Math.PI * 300 * t) +
      0.20 * Math.sin(2 * Math.PI * 600 * t) +
      0.10 * Math.sin(2 * Math.PI * 1200 * t)
    );
  }
  assert.equal(vad.detect(speech), true);

  // Unified STT error handling check
  await assert.rejects(() => STT.create({ model: '/tmp/nonexistent_balbal_model.gguf' }));

  const balbalModel = path.join(ROOT, 'data/models/balbal-v2-manas-q8_0.gguf');
  if (existsSync(balbalModel)) {
    const stt = await STT.create({ model: balbalModel, backend: 'cpu', language: 'tr' });
    const stream = stt.stream({ mode: 'local_agreement', stepMs: 100 });
    assert.deepEqual(stream.pushPcm(new Float32Array(4800)), { confirmed: '', partial: '', isFinal: false });
    assert.equal(stream.flush().language, 'tr');
    stream.reset();
    stt.close();
    assert.throws(() => stream.flush(), /closed/);
    stream.close();
  }

  // VoiceSession (headless capture + thread-safe callback)
  const events = [];
  const errors = [];
  const session = await VoiceSession.create({
    sttModel: null,
    ttsModel: null,
    vadModel: sileroPath,
    aec3: false,
    agc2: false,
    audioIo: false,
    endSilenceMs: 250,
    onSpeechState: (speaking) => events.push(speaking),
    onError: (status, message) => errors.push({ status, message }),
  });
  session.start();
  const chunk = new Float32Array(160);
  for (let f = 0; f < 80; f++) {
    for (let i = 0; i < 160; i++) {
      const t = (f * 160 + i) / 16000;
      const env = 0.4 + 0.4 * Math.sin(2 * Math.PI * 4 * t);
      chunk[i] = env * (
        0.45 * Math.sin(2 * Math.PI * 150 * t) +
        0.30 * Math.sin(2 * Math.PI * 300 * t) +
        0.20 * Math.sin(2 * Math.PI * 600 * t) +
        0.10 * Math.sin(2 * Math.PI * 1200 * t)
      );
    }
    session.pushCapturePcm(chunk);
  }
  const silence = new Float32Array(160);
  for (let f = 0; f < 50; f++) session.pushCapturePcm(silence);

  // Yield so N-API threadsafe_function events flush onto JS event loop
  await new Promise((resolve) => setTimeout(resolve, 250));
  let asyncStop = false;
  const hook = createHook({ init(_id, type) {
    if (type === 'assistvoxflow:sessionStop') asyncStop = true;
  } }).enable();
  try {
    await Promise.all([session.stop(), session.stop()]);
  } finally {
    hook.disable();
  }
  assert.ok(asyncStop, 'session stop must use native async work');
  session.start();
  const stopping = session.stop();
  const closing = session.close();
  assert.throws(() => session.start(), /closing or closed/);
  assert.throws(() => session.pushCapturePcm(new Float32Array(160)), /closing or closed/);
  assert.throws(() => session.speak('test'), /closing or closed/);
  await assert.rejects(session.speakAsync('test'), /closing or closed/);
  await Promise.all([stopping, closing]);
  console.log('Node VoiceSession VAD events:', events);
  assert.ok(events.includes(true) && events.includes(false));
  assert.deepEqual(errors, []);

  const balbal = path.join(ROOT, 'data/models/balbal-v2-manas-q8_0.gguf');
  if (existsSync(balbal)) {
    const accepted = [];
    const drained = await VoiceSession.create({
      sttModel: balbal, ttsModel: null, vadModel: null, backend: 'cpu',
      sttThreads: 2, audioIo: false, aec3: false, agc2: false,
      onUtterance: result => accepted.push(result),
    });
    drained.start();
    drained.pushCapturePcm(new Float32Array(3200));
    await drained.close();
    assert.equal(accepted.length, 1);
    const results = drained.listen();
    assert.deepEqual(await results.next(), { value: accepted[0], done: false });
    assert.equal((await results.next()).done, true);

    let delivered = 0;
    const saturated = await VoiceSession.create({
      sttModel: balbal, ttsModel: null, vadModel: null, backend: 'cpu',
      sttThreads: 2, audioIo: false, aec3: false, agc2: false, maxUtteranceMs: 96,
      onUtterance: () => { ++delivered; },
    });
    try {
      assert.equal(saturated.audioTelemetry(), null);
      saturated.start();
      saturated.pushCapturePcm(new Float32Array(1536 * 48));
      // Silence finalizes cheaply while the event loop is blocked, filling the queue.
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 400);
      await assert.rejects(saturated.stop(), { code: 'AVF_SESSION_OVERLOAD' });
      assert.ok(delivered >= 16);
    } finally {
      await saturated.close();
    }
  }
  console.log('Node.js N-API + ModelRegistry tests PASSED.');
}

main();
