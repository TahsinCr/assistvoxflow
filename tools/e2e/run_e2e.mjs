import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  Denoiser,
  ModelRegistry,
  STT,
  TTS,
  VAD,
  VoiceSession,
  listDevices,
} from '../../bindings/node/src/index.mjs';

function readWav16k(filePath) {
  const buf = fs.readFileSync(filePath);
  const dataOffset = 44;
  const n = Math.floor((buf.length - dataOffset) / 2);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = buf.readInt16LE(dataOffset + i * 2) / 32768.0;
  }
  return out;
}

async function main() {
  const root = process.cwd();
  const modelsDir = path.join(root, 'data', 'models');
  const audioDir = path.join(root, 'data', 'audio');
  const reg = new ModelRegistry(modelsDir);

  const devices = listDevices();
  assert.ok(devices.length >= 1);

  const enWav = path.join(audioDir, 'tts_supertonic-3-q8_0_auto_en_16k.wav');
  const trWav = path.join(audioDir, 'tts_supertonic-3-q8_0_auto_tr_16k.wav');
  assert.ok(fs.existsSync(enWav) && fs.existsSync(trWav), 'Shared EN/TR WAV fixtures missing');

  const enPcm = readWav16k(enWav);
  const trPcm = readWav16k(trWav);

  const vad = await VAD.create({ model: 'auto', registry: reg });
  assert.equal(vad.detect(enPcm), true);
  assert.equal(vad.detect(trPcm), true);

  const tts = await TTS.create({ model: 'auto', language: 'en', backend: 'auto', registry: reg });
  const t0 = performance.now();
  const syn = tts.synthesize('AssistVoxFlow Node E2E test.');
  const ttsMs = +(performance.now() - t0).toFixed(2);
  assert.ok(syn.samples.length > 0);

  const stt = await STT.create({ model: 'auto', language: 'en', backend: 'auto', registry: reg });
  const t1 = performance.now();
  const enRes = stt.transcribe(enPcm);
  const sttEnMs = +(performance.now() - t1).toFixed(2);
  assert.ok(enRes.text.trim().length > 0);

  const den = await Denoiser.create({ model: 'auto', registry: reg });
  const denOut = den.processPcm(enPcm.subarray(0, 1600));
  assert.ok(denOut.length > 0);

  // Combined VoiceSession (streaming auto + EN speech)
  const events = [];
  const utts = [];
  const errors = [];
  let utteranceReady;
  const firstUtterance = new Promise((resolve) => { utteranceReady = resolve; });
  const sess = await VoiceSession.create({
    sttModel: 'auto',
    ttsModel: null,
    vadModel: 'auto',
    denoiserModel: 'auto',
    language: 'en',
    sttStreamMode: 'auto',
    denoiseMode: 'full',
    aec3: true,
    agc2: true,
    audioIo: false,
    endSilenceMs: 350,
    onSpeechState: (s) => events.push(s),
    onUtterance: (u) => {
      utts.push(u.text.trim());
      utteranceReady();
    },
    onError: (status, message) => errors.push({ status, message }),
    registry: reg,
  });
  sess.start();
  const t2 = performance.now();
  for (let off = 0; off + 160 <= enPcm.length; off += 160) {
    sess.pushCapturePcm(enPcm.subarray(off, off + 160));
  }
  const sil = new Float32Array(160);
  for (let f = 0; f < 60; f++) sess.pushCapturePcm(sil);
  let deliveryTimeout;
  try {
    sess.stop();
    // Native work is drained. Give the JS thread its queued callbacks.
    await Promise.race([firstUtterance, new Promise((resolve) => {
      deliveryTimeout = setTimeout(resolve, 2000);
    })]);
  } finally {
    clearTimeout(deliveryTimeout);
    sess.close();
  }
  const sessMs = +(performance.now() - t2).toFixed(2);

  assert.deepEqual(errors, []);
  assert.ok(events.includes(true) && events.includes(false), `Node VAD events=${events}`);
  assert.ok(utts.length >= 1 && utts[0].length > 0, `Node utterances=${utts}`);

  const summary = {
    devices: devices.map((d) => d.name),
    tts_ms: ttsMs,
    stt_en_ms: sttEnMs,
    stt_en_text: enRes.text.trim(),
    session_ms: sessMs,
    session_utterance: utts[0],
  };
  console.log('E2E_NODE_JSON:' + JSON.stringify(summary));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
