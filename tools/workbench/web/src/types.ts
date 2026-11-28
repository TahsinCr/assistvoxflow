export interface ModelItem {
  filename: string;
  path: string;
  size_mb: number;
}

export interface WorkbenchInfo {
  capabilities: Record<string, boolean>;
  compute_devices: Array<{
    index: number;
    type: string;
    name: string;
    description: string;
    vram_mb: number;
  }>;
  audio_devices: {
    capture: Array<{ index: number; name: string; is_default: boolean }>;
    playback: Array<{ index: number; name: string; is_default: boolean }>;
  };
  models: {
    stt: ModelItem[];
    tts: ModelItem[];
    vad: ModelItem[];
    denoiser: ModelItem[];
  };
  options: {
    backends: string[];
    stt_stream_modes: string[];
    denoise_modes: string[];
    barge_in_strategies: string[];
    tts_voices: string[];
    languages: string[];
  };
}

export type TabId = 'stt' | 'tts' | 'denoise' | 'duplex';
