# AssistVoxFlow Hardware Benchmark Report

- **Generated (UTC):** `2026-11-29T06:59:40.883204+00:00` (Schema v2)
- **OS / Arch:** `Linux 7.3.6-arch1-1 (x86_64)` · Python `3.14.10`
- **CPU / RAM:** `12th Gen Intel(R) Core(TM) i7-12700H` (`20` cores, `15640 MB` RAM)
- **Audio I/O:** capture=7 (`Alder Lake PCH-P High Definition Audio Controller Digital Microphone`), playback=5 (`Alder Lake PCH-P High Definition Audio Controller Speaker`)
- **Config:** `backends=['auto']`, `device_index=-1`, `threads=0`, `warmup=1`, `runs=2`

## Compute Devices

| Index | Type | Name | Description | VRAM (MB) |
|---:|---|---|---|---:|
| 0 | `igpu` | `Vulkan0` | Intel(R) Iris(R) Xe Graphics (ADL GT2) | 11730.2 |
| 1 | `gpu` | `Vulkan1` | NVIDIA GeForce RTX 3060 Laptop GPU | 6144.0 |
| 2 | `cpu` | `CPU` | 12th Gen Intel(R) Core(TM) i7-12700H | 15640.3 |

## 1. TTS

| Model | Req | Active | Lang | Audio (s) | Load (ms) | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | RTF | Stream TTFA (ms) | Stream Total (ms) | Chunks |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `supertonic-3-f16` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.883 | 651.16 | 47.26 | **49.4** | 49.4 | 51.33 | 51.55 | **0.0084x** | 70.43 | 72.63 | 1 |
| `supertonic-3-f32` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.876 | 530.25 | 46.06 | **46.35** | 46.35 | 46.6 | 46.63 | **0.0079x** | 64.67 | 66.93 | 1 |
| `supertonic-3-q8_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.876 | 477.53 | 47.61 | **47.8** | 47.8 | 47.96 | 47.98 | **0.0081x** | 65.65 | 68.11 | 1 |

## 3. Audio Pipeline (VAD / Denoiser / WebRTC AP)

| Component | Metric | Value |
|---|---|---|
| Silero VAD | 32ms Frame / Run | **191.15 us/frame** (33.45 ms/run, 141/175 speech frames) |
| GTCRN Denoiser | Latency / RTF | min=304.82 ms, **mean=307.6 ms**, p95=310.11 ms (**0.0549x** RTF) |
| WebRTC AEC3+AGC2+HPF | 10ms Frame / Run | **57.58 us/frame** (32.24 ms/run, 560 frames) |

