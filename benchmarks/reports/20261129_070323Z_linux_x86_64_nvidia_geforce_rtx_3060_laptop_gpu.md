# AssistVoxFlow Hardware Benchmark Report

- **Generated (UTC):** `2026-11-29T07:03:23.950108+00:00` (Schema v2)
- **OS / Arch:** `Linux 7.3.6-arch1-1 (x86_64)` · Python `3.14.10`
- **CPU / RAM:** `12th Gen Intel(R) Core(TM) i7-12700H` (`20` cores, `15640 MB` RAM)
- **Audio I/O:** capture=7 (`Alder Lake PCH-P High Definition Audio Controller Digital Microphone`), playback=5 (`Alder Lake PCH-P High Definition Audio Controller Speaker`)
- **Config:** `backends=['auto']`, `device_index=-1`, `threads=0`, `warmup=1`, `runs=3`

## Compute Devices

| Index | Type | Name | Description | VRAM (MB) |
|---:|---|---|---|---:|
| 0 | `igpu` | `Vulkan0` | Intel(R) Iris(R) Xe Graphics (ADL GT2) | 11730.2 |
| 1 | `gpu` | `Vulkan1` | NVIDIA GeForce RTX 3060 Laptop GPU | 6144.0 |
| 2 | `cpu` | `CPU` | 12th Gen Intel(R) Core(TM) i7-12700H | 15640.3 |

## 1. TTS

| Model | Req | Active | Lang | Audio (s) | Load (ms) | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | RTF | Stream TTFA (ms) | Stream Total (ms) | Chunks |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `supertonic-3-f16` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.883 | 657.26 | 55.54 | **58.73** | 60.06 | 60.54 | 60.59 | **0.01x** | 66.57 | 69.28 | 1 |
| `supertonic-3-f32` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.876 | 500.09 | 46.98 | **47.11** | 47.17 | 47.19 | 47.19 | **0.008x** | 64.15 | 66.38 | 1 |
| `supertonic-3-q8_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.876 | 488.76 | 45.93 | **46.32** | 46.32 | 46.68 | 46.72 | **0.0079x** | 64.87 | 67.18 | 1 |

## 2. STT

| Model | Engine | Req | Active | Lang | Audio (s) | Load (ms) | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | RTF | Similarity | Output |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `balbal-v2-manas-q8_0` | `balbal` | `auto` | `Vulkan1 (GGML)` | `tr` | 6.283 | 161.25 | 61.14 | **62.69** | 62.22 | 64.47 | 64.72 | **0.01x** | 0.9935 | Merhaba, ben yerel sesli asistan altyapısı assist voxflow, bugün hava çok güzel. |
| `ggml-base-q5_1` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 69.3 | 41.42 | **41.85** | 41.55 | 42.46 | 42.56 | **0.0075x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-base` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 124.27 | 46.2 | **46.76** | 46.48 | 47.49 | 47.6 | **0.0083x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-large-v3-turbo-q5_0` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 346.67 | 197.94 | **198.71** | 198.85 | 199.29 | 199.33 | **0.0355x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-large-v3-turbo` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 49738.93 | 175.08 | **178.48** | 178.46 | 181.56 | 181.9 | **0.0319x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-medium-q5_0` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 295.46 | 195.69 | **196.28** | 196.03 | 197.01 | 197.12 | **0.035x** | 1.0 | AssistVoxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-small-q5_1` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 115.19 | 90.92 | **91.51** | 91.4 | 92.14 | 92.22 | **0.0163x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-small-q8_0` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 163.85 | 87.88 | **88.62** | 88.05 | 89.73 | 89.92 | **0.0158x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-small` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 270.39 | 93.0 | **93.87** | 93.18 | 95.2 | 95.42 | **0.0168x** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-tiny` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 79.69 | 33.43 | **33.56** | 33.47 | 33.75 | 33.78 | **0.006x** | 0.9747 | Assist Fox Flow is an offline real-time voice runtime with hardware acceleration. |
| `ggml-whisper-small-tr-f16` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 272.33 | 89.6 | **91.7** | 90.97 | 94.16 | 94.52 | **0.0164x** | 0.9809 | Assist Foxflow is an offline real time voice runtime with hardware acceleration. |
| `ggml-whisper-small-tr-q8_0` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 162.52 | 86.38 | **90.76** | 87.49 | 97.31 | 98.41 | **0.0162x** | 0.9809 | Assist Foxflow is an offline real time voice runtime with hardware acceleration. |
| `ggml-whisper-small-tr` | `whisper` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 546.85 | 107.51 | **108.78** | 108.91 | 109.82 | 109.92 | **0.0194x** | 0.9809 | Assist Foxflow is an offline real time voice runtime with hardware acceleration. |

## 3. Audio Pipeline (VAD / Denoiser / WebRTC AP)

| Component | Metric | Value |
|---|---|---|
| Silero VAD | 32ms Frame / Run | **180.51 us/frame** (31.59 ms/run, 141/175 speech frames) |
| GTCRN Denoiser | Latency / RTF | min=296.72 ms, **mean=298.66 ms**, p95=301.71 ms (**0.0533x** RTF) |
| WebRTC AEC3+AGC2+HPF | 10ms Frame / Run | **56.55 us/frame** (31.67 ms/run, 560 frames) |

## 4. VoiceSession

| Backend | Load (ms) | Utterance E2E (ms) | Passed | Output |
|---|---:|---:|---|---|
| `auto` | 312.23 | **3605.14** | True | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |

