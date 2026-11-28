export interface ModelItem {
  filename: string;
  path: string;
  size_mb: number;
}

export interface CatalogModel {
  kind: 'stt' | 'tts' | 'vad' | 'denoiser';
  name: string;
  quant: string;
  filename: string;
  url: string | null;
  min_vram_mb: number;
  min_ram_mb: number;
  downloaded: boolean;
  size_mb: number | null;
  download_size_mb?: number | null;
  download_state?: { status: string; pct: number; error: string | null } | null;
}

export interface LoadedModelMeta {
  filename: string;
  active_backend: string;
  load_ms: number;
  size_mb?: number;
  [key: string]: unknown;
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
  catalog: CatalogModel[];
  loaded_models: Record<'stt' | 'tts' | 'vad' | 'denoiser', LoadedModelMeta | null>;
  options: {
    backends: string[];
    stt_stream_modes: string[];
    denoise_modes: string[];
    barge_in_strategies: string[];
    tts_voices: string[];
    languages: string[];
  };
}

export type TabId = 'stt' | 'tts' | 'denoise' | 'duplex' | 'models';
