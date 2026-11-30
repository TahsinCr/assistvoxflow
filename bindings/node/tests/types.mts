import { BACKEND, DEFAULT_CATALOG, version, type BackendMode } from 'assistvoxflow';
import { STT, type SttOptions, type SttStreamOptions } from 'assistvoxflow/stt';
import { TTS, type TtsOptions } from 'assistvoxflow/tts';
import { Resampler, type ResamplerOptions } from 'assistvoxflow/audio';
import { VoiceSession, type VoiceSessionOptions } from 'assistvoxflow/session';
import { ModelRegistry, type ModelSpec } from 'assistvoxflow/models';
import { capabilities, type Capabilities } from 'assistvoxflow/runtime';

const backend: BackendMode = 'cpu';
const releaseVersion: string = version;
const sttOptions: SttOptions = { backend, model: 'balbal-v2' };
const ttsOptions: TtsOptions = { backend, language: 'tr' };
const streamOptions: SttStreamOptions = { mode: 'local_agreement', adaptiveFinalRefinement: true };
const sessionOptions: VoiceSessionOptions = { bargeInStrategy: 'sustained' };
const resamplerOptions: ResamplerOptions = { quality: 'sinc' };
const caps: Capabilities = capabilities();
const model: ModelSpec = DEFAULT_CATALOG[0];
new ModelRegistry().register(model);
const stt = await STT.create(sttOptions);
stt.setOptions({ balbal: { lowMemoryIdle: true } });
const stream = stt.stream(streamOptions);
const update: string | undefined = stream.pushPcm(new Float32Array(1600))?.partial;
const tts = await TTS.create(ttsOptions);
const session = await VoiceSession.create(sessionOptions);
new Resampler(resamplerOptions).reset();
void [BACKEND[backend], caps, releaseVersion, update, tts, session];

// @ts-expect-error Backend names are checked at compile time.
await STT.create({ backend: 'unknown' });
// @ts-expect-error Runtime options must use their engine-specific object.
stt.setOptions({ lowMemoryIdle: true });
// @ts-expect-error Standalone streams must run a decoder.
stt.stream({ mode: 'none' });
// @ts-expect-error Native factory handles are private.
new STT();
