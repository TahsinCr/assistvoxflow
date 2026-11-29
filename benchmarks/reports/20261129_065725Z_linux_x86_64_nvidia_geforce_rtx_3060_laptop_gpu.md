# AssistVoxFlow Benchmark Report (2026-11-29T06:57:25.831163+00:00)

- **Schema:** v2
- **OS / Arch:** `Linux 7.3.6-arch1-1 (x86_64)`
- **CPU / RAM:** `12th Gen Intel(R) Core(TM) i7-12700H` (20 cores), `15640 MB`
- **Config:** `backends=['auto']`, `warmup=1`, `runs=2`

## TTS
| Model | Backend | Load (ms) | Mean (ms) | p95 (ms) | RTF | Stream TTFA (ms) |
|---|---|---:|---:|---:|---:|---:|
| `supertonic-3-f16` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | 670.68 | 60.3 | 60.57 | 0.0102x | 69.23 |
| `supertonic-3-f32` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | 477.23 | 48.09 | 48.13 | 0.0082x | 65.8 |
| `supertonic-3-q8_0` | `Vulkan1 (NVIDIA GeForce RTX 3060 Laptop GPU)` | 520.61 | 48.52 | 48.69 | 0.0083x | 66.38 |

## Audio Pipeline (VAD / Denoiser / WebRTC AP)
| Component | Metric | Value |
|---|---|---|
| Silero VAD | us / 32ms frame | 186.01 us (32.55 ms/run) |
| GTCRN Denoiser | Mean / RTF | 317.43 ms (0.0567x) |
| WebRTC AEC3+AGC2 | us / 10ms frame | 58.09 us (32.53 ms/run) |

