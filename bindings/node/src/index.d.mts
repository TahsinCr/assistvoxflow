export type ModelKind = 'stt' | 'tts' | 'vad' | 'denoiser';
export type DeviceType = 'cpu' | 'igpu' | 'gpu' | 'npu';
export type ResampleQuality = 'linear' | 'sinc';
export type BargeInStrategy = 'immediate' | 'sustained' | 'high_threshold' | 'stt_confirmed';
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
  type: DeviceType;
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
  isLoopback: boolean;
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
  kind: ModelKind;
  name: string;
  quant: string;
  filename: string;
  url: string;
  minVramMb: number;
  minRamMb: number;
  downloadSizeMb: number | null;
  sha256: string | null;
}

export interface HardwareProfile {
  bestDevice: DeviceType;
  vramMb: number;
  ramMb: number;
  cpuCores: number;
  vulkanAvailable: boolean;
  cudaAvailable: boolean;
  metalAvailable: boolean;
}

export function capabilities(): Capabilities;
export function hardwareProfile(): HardwareProfile;
export function recommendModel(kind: ModelKind, model?: string, quant?: string): ModelSpec;
export function listDevices(): DeviceInfo[];
export function listAudioDevices(capture?: boolean): AudioDeviceInfo[];
export function loadAudio(filePath: string, sampleRate?: number, channels?: number): AudioBuffer;
export function saveWav(filePath: string, samples: Float32Array, sampleRate: number, channels?: number): void;

export const BACKEND: Readonly<Record<BackendMode, number>>;
export const version: string;
export const DEFAULT_CATALOG: readonly Readonly<ModelSpec>[];
export const defaultRegistry: ModelRegistry;

export class ModelRegistry {
  constructor(cacheDir?: string | null);
  readonly cacheDir: string;
  register(spec: ModelSpec): void;
  listModels(kind?: ModelKind | null): ModelSpec[];
  recommend(kind: ModelKind, model?: string, quant?: string): ModelSpec;
  resolve(kind: ModelKind, modelOrPath?: string, quant?: string, download?: boolean): Promise<string>;
}

export interface ResamplerOptions {
  inSampleRate?: number;
  outSampleRate?: number;
  inChannels?: number;
  outChannels?: number;
  quality?: ResampleQuality;
}

export class Resampler {
  constructor(opts?: ResamplerOptions);
  process(samples: Float32Array): Float32Array;
  flush(): Float32Array;
  reset(): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export interface AudioProcessorOptions {
  sampleRate?: number;
  channels?: number;
  aec3?: boolean;
  agc2?: boolean;
  highPassFilter?: boolean;
  streamDelayMs?: number;
  agc2FixedGainDb?: number;
  agc2HeadroomDb?: number;
  agc2MaxGainDb?: number;
  agc2InitialGainDb?: number;
}

export class AudioProcessor {
  constructor(opts?: AudioProcessorOptions);
  analyzeRender(render10ms: Float32Array): void;
  processCapture(capture10ms: Float32Array): Float32Array;
  reset(): void;
  setStreamDelayMs(delayMs: number): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export interface DenoiserOptions {
  model?: string;
  threads?: number;
  registry?: ModelRegistry;
}

export class Denoiser {
  private constructor();
  static create(opts?: DenoiserOptions): Promise<Denoiser>;
  processPcm(samples16k: Float32Array): Float32Array;
  flushPcm(): Float32Array;
  denoiseOffline(samples16k: Float32Array): Float32Array;
  reset(): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export interface VadOptions {
  model?: string;
  threshold?: number;
  threads?: number;
  registry?: ModelRegistry;
}

export class VAD {
  private constructor();
  static create(opts?: VadOptions): Promise<VAD>;
  detect(samples16k: Float32Array): boolean;
  reset(): void;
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
  turkishPrefixSearch?: boolean;
}

export type WhisperRuntimeOptions = Pick<WhisperOptions,
  'translate' | 'beamSize' | 'noTimestamps' | 'suppressBlank'> & { initialPrompt?: string };

export type BalbalRuntimeOptions = BalbalOptions;

export interface SttRuntimeOptions {
  language?: string;
  temperature?: number;
  whisper?: WhisperRuntimeOptions;
  balbal?: BalbalRuntimeOptions;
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

export interface SttOptions {
  model?: string;
  quant?: string;
  language?: string;
  backend?: BackendMode;
  deviceIndex?: number;
  threads?: number;
  temperature?: number;
  whisper?: WhisperOptions;
  balbal?: BalbalOptions;
  registry?: ModelRegistry;
}

export class STT {
  private constructor();
  static create(opts?: SttOptions): Promise<STT>;
  readonly activeBackend: string;
  readonly engineName: 'whisper' | 'balbal';
  setOptions(opts?: SttRuntimeOptions): this;
  transcribe(input: string | Float32Array): SttResult;
  stream(options?: SttStreamOptions): SttStream;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export interface TtsOptions {
  model?: string;
  quant?: string;
  voice?: string | null;
  language?: string;
  steps?: number;
  speed?: number;
  seed?: number;
  backend?: BackendMode;
  deviceIndex?: number;
  threads?: number;
  streamChunkTokens?: number;
  streamFirstChunkTokens?: number;
  streamMinChunkTokens?: number;
  streamChunkTolerancePct?: number;
  streamMaxChunkTokens?: number;
  streamAdaptive?: boolean;
  prewarm?: boolean;
  registry?: ModelRegistry;
}

export class TTS {
  private constructor();
  static create(opts?: TtsOptions): Promise<TTS>;
  readonly activeBackend: string;
  setOptions(opts?: TtsRuntimeOptions): this;
  synthesize(text: string): AudioBuffer;
  synthesizeStream(text: string, onChunk: (samples: Float32Array, sampleRate: number, chunkIndex: number, isLast: boolean) => void, shouldCancel?: () => boolean): void;
  cancel(): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export type SttStreamMode = 'none' | 'auto' | 'local_agreement' | 'token_timestamps';
export type StreamingSttMode = Exclude<SttStreamMode, 'none'>;

export interface SttStreamOptions {
  mode?: StreamingSttMode;
  stepMs?: number;
  maxWindowMs?: number;
  timestampTailFrames?: number;
  adaptiveFinalRefinement?: boolean;
}

export class SttStream {
  constructor(stt: STT, options?: SttStreamOptions);
  pushPcm(samples: Float32Array): PartialTranscript | null;
  flush(): SttResult;
  reset(): void;
  readonly closed: boolean;
  close(): void;
  [Symbol.dispose](): void;
}

export type DenoiseMode = 'off' | 'vad_only' | 'stt_only' | 'full';

export interface VoiceSessionOptions {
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
  timestampTailFrames?: number;
  denoiseMode?: DenoiseMode;
  highPassFilter?: boolean | null;
  aec3?: boolean;
  agc2?: boolean;
  audioIo?: boolean;
  captureDeviceIndex?: number;
  playbackDeviceIndex?: number;
  ttsOptions?: Omit<TtsOptions, 'model' | 'quant' | 'backend' | 'deviceIndex' | 'registry'> | null;
  bargeIn?: boolean;
  bargeInStrategy?: BargeInStrategy;
  bargeInMinSpeechMs?: number;
  bargeInVadThreshold?: number;
  endSilenceMs?: number;
  preRollMs?: number;
  maxUtteranceMs?: number;
  onSpeechState?: ((speaking: boolean) => void) | null;
  onUtterance?: ((result: SttResult) => void) | null;
  onPartial?: ((event: PartialTranscript) => void) | null;
  onVadProb?: ((event: VadProbability) => void) | null;
  onError?: ((status: number, message: string) => void) | null;
  registry?: ModelRegistry;
}

export interface PartialTranscript {
  confirmed: string;
  partial: string;
  isFinal: boolean;
}

export interface VadProbability {
  prob: number;
  isSpeaking: boolean;
}

export interface AudioStreamTelemetry {
  captureInputFrames: number;
  captureInputFramesDropped: number;
  captureOutputFrames: number;
  captureRingFramesDropped: number;
  captureResamplerErrors: number;
  renderFramesDropped: number;
  playbackFramesWritten: number;
  playbackFramesRendered: number;
  playbackFramesDiscarded: number;
  playbackUnderrunFrames: number;
  captureInputRate: number;
  captureOutputRate: number;
  playbackRate: number;
}

export class VoiceSession {
  private constructor();
  static create(opts?: VoiceSessionOptions): Promise<VoiceSession>;
  start(): void;
  /** Finalizes speech off the event loop and waits for queued utterance callbacks. */
  stop(): Promise<void>;
  pushCapturePcm(samples16k: Float32Array): void;
  speak(text: string): void;
  speakAsync(text: string): Promise<void>;
  interrupt(): void;
  audioTelemetry(): AudioStreamTelemetry | null;
  listen(): AsyncIterableIterator<SttResult>;
  [Symbol.asyncIterator](): AsyncIterableIterator<SttResult>;
  readonly closed: boolean;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}
