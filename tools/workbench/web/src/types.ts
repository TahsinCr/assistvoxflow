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
  resolved_defaults?: {
    backend: string;
    device_label: string;
    threads: number;
    stt_model: string | null;
    tts_model: string | null;
    vad_model: string | null;
    denoiser_model: string | null;
    stt_stream_mode: string;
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

export type TabId = 'stt' | 'tts' | 'audiolab' | 'benchmark' | 'duplex' | 'models' | 'resources';

export type ModelKind = 'stt' | 'tts' | 'vad' | 'denoiser';

export interface ModelUsageStats {
  calls: number;
  busy_ms_total: number;
  last_ms: number | null;
  last_used: number | null;
  duty_pct: number;
}

export interface ResidentModel {
  filename: string;
  active_backend: string;
  load_ms: number;
  size_mb?: number;
  ram_mb?: number;
  vram_mb?: number;
  threads?: number;
  threads_effective?: number;
  uptime_s?: number;
  usage?: ModelUsageStats | null;
  [key: string]: unknown;
}

export interface GpuUsage {
  index: number;
  name: string;
  mem_used_mb: number | null;
  mem_total_mb: number | null;
  util_pct: number | null;
  temp_c: number | null;
  power_w: number | null;
}

export interface SystemUsage {
  process: {
    pid: number;
    rss_mb: number;
    cpu_pct: number | null;
    cpu_pct_norm: number | null;
    threads: number;
    vram_mb: number | null;
  };
  system: {
    cpu_count: number;
    cpu_pct: number | null;
    ram_used_mb: number;
    ram_total_mb: number;
    load_avg: number[] | null;
  };
  gpus: GpuUsage[];
  models: Record<ModelKind, ResidentModel | null>;
}
