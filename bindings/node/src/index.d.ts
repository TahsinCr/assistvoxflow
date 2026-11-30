export type BackendMode = 'auto' | 'cpu' | 'gpu' | 'vulkan' | 'metal' | 'cuda' | 'opencl' | 'npu';

export interface Capabilities {
  abiVersion: string;
  sttEnabled: boolean;
  ttsEnabled: boolean;
  vadEnabled: boolean;
  gtcrnEnabled: boolean;
  aec3Enabled: boolean;
  agc2Enabled: boolean;
  audioIoEnabled: boolean;
  vulkanEnabled: boolean;
  cudaEnabled: boolean;
  metalEnabled: boolean;
  deviceCount: number;
}

export interface DeviceInfo {
  index: number;
  vulkanIndex: number;
  type: 'cpu' | 'igpu' | 'gpu' | 'npu';
  name: string;
  description: string;
  freeMemoryBytes: number;
  totalMemoryBytes: number;
}

export interface AudioDeviceInfo {
  index: number;
  isCapture: boolean;
  isPlayback: boolean;
  isDefault: boolean;
  name: string;
}

export interface AudioBuffer {
  samples: Float32Array;
  sampleRate: number;
  channels: number;
  durationS: number;
}

export interface SttSegment {
  t0Ms: number;
  t1Ms: number;
  text: string;
}

export interface SttResult {
  text: string;
  language: string;
  segments: SttSegment[];
}

export interface ModelSpec {
  kind: 'stt' | 'tts' | 'vad' | 'denoiser';
  name: string;
  quant: string;
  filename: string;
  url: string;
  min_vram_mb: number;
  min_ram_mb: number;
  sha256: string | null;
}

export interface HardwareProfile {
  bestDevice: 'cpu' | 'igpu' | 'gpu' | 'npu';
  vramMb: number;
  ramMb: number;
  cpuCores: number;
  vulkanAvailable: boolean;
  cudaAvailable: boolean;
  metalAvailable: boolean;
}

export function capabilities(): Capabilities;
export function hardwareProfile(): HardwareProfile;
export function recommendModel(kind: 'stt' | 'tts' | 'vad' | 'denoiser', model?: string, quant?: string): ModelSpec;
export function listDevices(): DeviceInfo[];
export function listAudioDevices(capture?: boolean): AudioDeviceInfo[];
export function loadAudio(filePath: string, sampleRate?: number, channels?: number): AudioBuffer;
export function saveWav(filePath: string, samples: Float32Array, sampleRate: number, channels?: number): void;

export class ModelRegistry {
  constructor(cacheDir?: string | null);
  listModels(kind?: string | null): ModelSpec[];
  recommend(kind: string, model?: string, quant?: string): ModelSpec;
  resolve(kind: string, modelOrPath?: string, quant?: string, download?: boolean): Promise<string>;
}

export class Resampler {
  constructor(opts?: { inSampleRate?: number; outSampleRate?: number; inChannels?: number; outChannels?: number; quality?: 'linear' | 'sinc' });
  process(samples: Float32Array): Float32Array;
  flush(): Float32Array;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export class AudioProcessor {
  constructor(opts?: { sampleRate?: number; channels?: number; aec3?: boolean; agc2?: boolean; highPassFilter?: boolean; streamDelayMs?: number });
  analyzeRender(render10ms: Float32Array): void;
  processCapture(capture10ms: Float32Array): Float32Array;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export class Denoiser {
  static create(opts?: { model?: string; threads?: number; registry?: ModelRegistry }): Promise<Denoiser>;
  processPcm(samples16k: Float32Array): Float32Array;
  denoiseOffline(samples16k: Float32Array): Float32Array;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export class VAD {
  static create(opts?: { model?: string; threshold?: number; threads?: number; registry?: ModelRegistry }): Promise<VAD>;
  detect(samples16k: Float32Array): boolean;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export interface WhisperOptions {
  translate?: boolean;
  flashAttn?: boolean;
  beamSize?: number;
  initialPrompt?: string | null;
  noTimestamps?: boolean;
  suppressBlank?: boolean;
}

export interface BalbalOptions {
  blankBias?: number;
  itn?: boolean;
  lowMemoryIdle?: boolean;
}

export interface SttRuntimeOptions {
  language?: string;
  temperature?: number;
  translate?: boolean;
  beamSize?: number;
  initialPrompt?: string | null;
  noTimestamps?: boolean;
  suppressBlank?: boolean;
  blankBias?: number;
  balbalBlankBias?: number;
  itn?: boolean;
  balbalItn?: boolean;
  lowMemoryIdle?: boolean;
  balbalLowMemoryIdle?: boolean;
  whisper?: WhisperOptions;
  balbal?: BalbalOptions;
}

export interface TtsRuntimeOptions {
  voice?: string | null;
  language?: string;
  steps?: number;
  speed?: number;
  seed?: number;
  streamChunkTokens?: number;
  streamFirstChunkTokens?: number;
  streamMinChunkTokens?: number;
  streamChunkTolerancePct?: number;
  streamMaxChunkTokens?: number;
  streamAdaptive?: boolean;
}

export class STT {
  static create(opts?: { model?: string; quant?: string; language?: string; backend?: BackendMode; deviceIndex?: number; threads?: number; temperature?: number; whisper?: WhisperOptions; balbal?: BalbalOptions; registry?: ModelRegistry }): Promise<STT>;
  readonly activeBackend: string;
  readonly engineName: string;
  setOptions(opts: SttRuntimeOptions): this;
  transcribe(input: string | Float32Array): SttResult;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export class TTS {
  static create(opts?: { model?: string; quant?: string; voice?: string | null; language?: string; steps?: number; speed?: number; seed?: number; backend?: BackendMode; deviceIndex?: number; threads?: number; streamChunkTokens?: number; streamFirstChunkTokens?: number; streamMinChunkTokens?: number; streamChunkTolerancePct?: number; streamMaxChunkTokens?: number; streamAdaptive?: boolean; prewarm?: boolean; registry?: ModelRegistry }): Promise<TTS>;
  readonly activeBackend: string;
  setOptions(opts: TtsRuntimeOptions): this;
  synthesize(text: string): AudioBuffer;
  synthesizeStream(text: string, onChunk: (samples: Float32Array, sampleRate: number, chunkIndex: number, isLast: boolean) => void): void;
  cancel(): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export type SttStreamMode = 'none' | 'auto' | 'local_agreement' | 'align_att';
export type DenoiseMode = 'off' | 'vad_only' | 'stt_only' | 'full';

export class VoiceSession {
  static create(opts?: {
    sttModel?: string | null;
    ttsModel?: string | null;
    vadModel?: string | null;
    denoiserModel?: string | null;
    language?: string;
    backend?: BackendMode;
    sttBackend?: BackendMode | null;
    ttsBackend?: BackendMode | null;
    deviceIndex?: number;
    sttDeviceIndex?: number | null;
    ttsDeviceIndex?: number | null;
    sttThreads?: number;
    sttTemperature?: number;
    whisper?: WhisperOptions;
    balbal?: BalbalOptions;
    vadThreshold?: number;
    sttStreamMode?: SttStreamMode;
    stepMs?: number;
    adaptiveFinalRefinement?: boolean;
    maxWindowMs?: number;
    alignAttTailFrames?: number;
    denoiseMode?: DenoiseMode;
    highPassFilter?: boolean;
    aec3?: boolean;
    agc2?: boolean;
    audioIo?: boolean;
    bargeIn?: boolean;
    endSilenceMs?: number;
    preRollMs?: number;
    maxUtteranceMs?: number;
    onSpeechState?: ((speaking: boolean) => void) | null;
    onUtterance?: ((result: SttResult) => void) | null;
    onPartial?: ((ev: { confirmed: string; partial: string; isFinal: boolean }) => void) | null;
    onVadProb?: ((ev: { prob: number; isSpeaking: boolean }) => void) | null;
    onError?: ((status: number, message: string) => void) | null;
    registry?: ModelRegistry;
  }): Promise<VoiceSession>;
  start(): void;
  stop(): void;
  pushCapturePcm(samples16k: Float32Array): void;
  speak(text: string): void;
  speakAsync(text: string): Promise<void>;
  interrupt(): void;
  listen(): AsyncIterableIterator<SttResult>;
  [Symbol.asyncIterator](): AsyncIterableIterator<SttResult>;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}
