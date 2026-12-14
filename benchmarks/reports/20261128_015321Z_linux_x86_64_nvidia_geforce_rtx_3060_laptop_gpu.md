# AssistVoxFlow End-to-End Benchmark & Validation Report

- **Generated (UTC):** `2026-11-28T01:53:21.790944+00:00`
- **OS / Arch:** `Linux 7.3.5-arch1-1 (x86_64)`
- **CPU:** `12th Gen Intel(R) Core(TM) i7-12700H` (`20` cores, `15640 MB` RAM)
- **Audio I/O:** capture=7 (`Alder Lake PCH-P High Definition Audio Controller Digital Microphone`), playback=5 (`Alder Lake PCH-P High Definition Audio Controller Speaker`)

## Compute Devices

| Index | Type | Name | Description | VRAM (MB) |
|---:|---|---|---|---:|
| 0 | `igpu` | `Vulkan0` | Intel(R) Iris(R) Xe Graphics (ADL GT2) | 11730.2 |
| 1 | `gpu` | `Vulkan1` | NVIDIA GeForce RTX 3060 Laptop GPU | 6144.0 |
| 2 | `cpu` | `CPU` | 12th Gen Intel(R) Core(TM) i7-12700H | 15640.3 |

## 1. Supertonic 3 TTS

| Model | Req | Active | Lang | Audio (s) | Wall (ms) | RTF | TTFA (ms) |
|---|---|---|---|---:|---:|---:|---:|
| `supertonic-3-q8_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.596 | 74.23 | **0.0133** | 59.03 |
| `supertonic-3-q8_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.283 | 68.38 | **0.0109** | 61.77 |
| `supertonic-3-q8_0` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `en` | 5.601 | 397.12 | **0.0709** | None |
| `supertonic-3-q8_0` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `tr` | 6.283 | 460.77 | **0.0733** | None |
| `supertonic-3-f16` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.603 | 69.29 | **0.0124** | 137.11 |
| `supertonic-3-f16` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.283 | 56.61 | **0.009** | 50.24 |
| `supertonic-3-f16` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `en` | 5.601 | 405.68 | **0.0724** | None |
| `supertonic-3-f16` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `tr` | 6.282 | 442.47 | **0.0704** | None |

## 2. Whisper STT (CPU vs Vulkan GPU)

| Model | Req | Active | Lang | Audio (s) | Wall (ms) | RTF | Similarity | Output |
|---|---|---|---|---:|---:|---:|---:|---|
| `whisper-small-q5_1` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `en` | 5.6 | 5421.91 | **0.9682** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-small-q5_1` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `tr` | 6.287 | 5295.57 | **0.8422** | 0.9804 | Merhaba, ben Yerel Sesli Asistan Alt Yapısı AssistWoxflow. Bugün hava çok güzel. |
| `whisper-small-q5_1` | `gpu` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.6 | 510.61 | **0.0912** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-small-q5_1` | `gpu` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.287 | 179.08 | **0.0285** | 0.9804 | Merhaba, ben Yerel Sesli Asistan Alt Yapısı AssistWoxFlow. Bugün hava çok güzel. |
| `whisper-small-q5_1` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.6 | 147.25 | **0.0263** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-small-q5_1` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.287 | 200.66 | **0.0319** | 0.9804 | Merhaba, ben Yerel Sesli Asistan Alt Yapısı AssistWoxFlow. Bugün hava çok güzel. |
| `whisper-large-v3-turbo-q5_0` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `en` | 5.6 | 26438.19 | **4.721** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-large-v3-turbo-q5_0` | `cpu` | `cpu (12th Gen Intel(R) Core(TM) i7-12700H)` | `tr` | 6.287 | 26340.82 | **4.1894** | 0.987 | Merhaba, ben Yerel Sesli Asistan Altyapısı Assist Vox Flow. Bugün hava çok güzel. |
| `whisper-large-v3-turbo-q5_0` | `gpu` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.6 | 569.08 | **0.1016** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-large-v3-turbo-q5_0` | `gpu` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.287 | 388.56 | **0.0618** | 0.9935 | Merhaba, ben Yerel Sesli Asistan Altyapısı AssistVox Flow. Bugün hava çok güzel. |
| `whisper-large-v3-turbo-q5_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `en` | 5.6 | 358.54 | **0.064** | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `whisper-large-v3-turbo-q5_0` | `auto` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | `tr` | 6.287 | 380.06 | **0.0604** | 0.9935 | Merhaba, ben Yerel Sesli Asistan Altyapısı AssistVox Flow. Bugün hava çok güzel. |

## 3. Silero VAD & GTCRN + WebRTC APM

| Check | Lang | Result / Metric |
|---|---|---|
| Silero VAD | `en` | passed=True (speech=32.83 ms, silence=6.04 ms) |
| Silero VAD | `tr` | passed=True (speech=36.59 ms, silence=6.06 ms) |
| GTCRN Denoiser | `en` | denoise=467.4 ms (RTF=0.0835), sim noisy=0.9809 -> denoised=0.9809 |
| GTCRN Denoiser | `tr` | denoise=514.07 ms (RTF=0.0818), sim noisy=0.974 -> denoised=0.974 |
| Resampler 48k->16k (1s) | - | 0.84 ms |
| WebRTC AEC3+AGC2+HPF (100x10ms) | - | 101.56 us / 10ms frame |

## 4. Combined VoiceSession (Normal, Live Streaming, Full Pipeline & Barge-in)

| Mode | Denoise | Lang | Events | Partials | First Partial (ms) | Wall (ms) | Sim | Output |
|---|---|---|---|---:|---:|---:|---:|---|
| `none` | `off` | `en` | [True, False] | 0 | None | 2714.48 | 0.8 | Assist Fox Fox In real-time voice on with hardware acceleration you |
| `none` | `off` | `tr` | [True, False] | 0 | None | 28059.28 | 0.5174 | M Mərə Mə M Məl, sesli asistan altyapıdır Altyazı M. M abone M. M. M. M. Bugün Bugün hava çok çok güzel. İzlədiyiniz üçün təşəkkürlər. |
| `auto` | `full` | `en` | [True, False] | 12 | 821.45 | 3219.81 | 0.8538 | Assist Fox is an offline real-time voice runtime with hardware acceler acceleration. Thank you. |
| `auto` | `full` | `tr` | [True, False] | 14 | 546.68 | 5830.07 | 0.7514 | Me Mer Mer Ben Yerel Sesli As As Asistan Altyap As Asist Vox Flo Bugün H Dün Hava Çok G Güzel Altyazı M.K. |
| `local_agreement` | `off` | `en` | [True, False] | 9 | 698.62 | 2226.09 | 0.9809 | Assist Foxflow is an offline real-time voice runtime with hardware acceleration. |
| `local_agreement` | `off` | `tr` | [True, False] | 10 | 863.75 | 2687.17 | 0.8243 | Merhaba, ben ben yerel sesli asistan Asist Vox Bugün Bugün hava çok güzel |
| `align_att` | `off` | `en` | [True, False] | 12 | 642.18 | 2717.69 | 0.8 | Assist Fox Fox In real-time voice on with hardware acceleration you |
| `align_att` | `off` | `tr` | [True, False] | 14 | 469.32 | 27714.26 | 0.5174 | M Mərə Mə M Məl, sesli asistan altyapıdır Altyazı M. M abone M. M. M. M. Bugün Bugün hava çok çok güzel. İzlədiyiniz üçün təşəkkürlər. |
| `barge_in_duplex` | - | `en` | [True, False] | - | tts_ret=135.56 | - | - | and this time. |

## 5. Cross-Binding Verification (Node.js N-API & Native CLI)

- **Node.js N-API (`tools/e2e/run_e2e.mjs`):** exit=0, metrics=`{"devices": ["Vulkan0", "Vulkan1", "CPU"], "tts_ms": 42.68, "stt_en_ms": 226.09, "stt_en_text": "Assist Foxflow is an offline real-time voice runtime with hardware acceleration.", "session_ms": 3150.18, "session_utterance": "Assist Fox is an offline real-time voice runtime with hardware acceler acceleration. Thank you."}`
- **Native CLI (`tools/e2e/run_cli_e2e.sh`):** exit=0
