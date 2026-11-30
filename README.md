[![CI][ci-shield]][ci-url]
[![C99 / C++17][cpp-shield]][repository]
[![Python 3.10+][python-shield]][python-url]
[![Node.js 18+][node-shield]][node-url]
[![GPL-3.0-only][license-shield]][license]

# AssistVoxFlow (`assistvoxflow.cpp`)

> **Offline. Lightweight. Real-Time. Hardware-Accelerated.**

[Changelog][changelog] · [Notice & Attribution][notice] · [GPL-3.0 License][license]

AssistVoxFlow is a lightweight, cross-platform, hardware-accelerated native C/C++ framework for building real-time, offline conversational AI assistants. It unifies Speech-to-Text, Text-to-Speech, Voice Activity Detection, Neural Noise Suppression, Acoustic Echo Cancellation, Automatic Gain Control, and Full-Duplex Audio I/O on top of **one single GGML engine** (`QVAC GGML v0.27.0`).

---

## Core Architecture

| Layer | Component | Source |
|---|---|---|
| **Neural Inference** | Single `QVAC GGML v0.27.0` (`Vulkan` + `NoBLAS` CPU) | `third_party/qvac-ggml` |
| **Speech-to-Text (Whisper)** | Whisper (`v1.9.4` + QVAC mobile/GPU patches, pure GGML) | `src/models/whisper`, `src/models/stt.cpp` |
| **Speech-to-Text (Balbal)** | Balbal-v2 / Balbal-v2-manas (Conformer-CTC + 3-pass Loop Refiner + PKM) | `src/models/balbal.cpp` |
| **Streaming STT** | `Adaptive AlignAtt` (GPU/NPU) & `LocalAgreement-2` (iGPU/CPU) | `src/models/stt_stream.cpp` |
| **Text-to-Speech** | Supertonic 3 (`stream_chunk_tokens=300` adaptive chunking) | `src/models/supertonic*.cpp` |
| **Voice Activity Detection** | Silero VAD (`whisper_vad_*` GGML) | `src/models/whisper`, `src/models/vad.cpp` |
| **Neural Denoiser** | GTCRN (`512-FFT / 256-hop` streaming + `OFF/VAD_ONLY/STT_ONLY/FULL`) | `src/models/gtcrn` |
| **Acoustic Echo & Gain** | WebRTC `AEC3` + `AGC2` + High-Pass Filter (`v2.1`) | `third_party/webrtc-ap` |
| **Audio Engine** | Miniaudio (`v0.11.24`, lock-free SPSC ring buffer, resampler, WAV/FLAC/MP3) | `third_party/miniaudio` |
| **Public APIs** | C99 ABI (`avf_*`), C++17 RAII (`assistvoxflow.hpp`), Native CLI, Python 3.10+, Node.js / TS (`N-API`) | `include/`, `src/cli/`, `bindings/` |

**Hardware Auto-Policy:** `NPU > Discrete GPU > iGPU > CPU` with **zero silent CPU fallback** when an accelerator is explicitly requested.

---

## Build (C/C++ & Native CLI)

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DAVF_BUILD_SHARED=ON \
  -DAVF_ENABLE_CLI=ON \
  -DAVF_ENABLE_NODE_BINDING=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

### Modular CMake Flags

Every engine can be toggled independently (e.g. an STT-only offline build with zero audio/TTS/WebRTC overhead):

- `AVF_ENABLE_STT` (`ON`)
- `AVF_ENABLE_TTS` (`ON`)
- `AVF_ENABLE_VAD` (`ON`)
- `AVF_ENABLE_GTCRN` (`ON`)
- `AVF_ENABLE_AEC3` (`ON`)
- `AVF_ENABLE_AGC2` (`ON`)
- `AVF_ENABLE_AUDIO_IO` (`ON`)
- `AVF_ENABLE_VULKAN` (`ON`) / `AVF_ENABLE_CUDA` (`OFF`)
- `AVF_ENABLE_CLI` (`ON`) / `AVF_ENABLE_NODE_BINDING` (`ON`) / `AVF_BUILD_SHARED` (`OFF`)

---

## Quick Start

### 1. Native CLI

```bash
./build/assistvoxflow info
./build/assistvoxflow stt -m ggml-large-v3-turbo-q5_0.bin -i speech.wav --lang tr
./build/assistvoxflow tts -m supertonic-3-f16.gguf -t "Merhaba!" -o out.wav --play
./build/assistvoxflow live --stt ggml-base.bin --vad ggml-silero-v6.2.0.bin
```

### 2. C99 / C++17

```cpp
#include <assistvoxflow/assistvoxflow.hpp>

int main() {
    avf::STT stt("ggml-large-v3-turbo-q5_0.bin", "tr");
    auto res = stt.transcribe_file("speech.wav");
    return res.text.empty() ? 1 : 0;
}
```

### 3. Python 3.10+ (`bindings/python`)

```bash
pip install -e bindings/python
```

```python
import assistvoxflow as avf

with avf.VoiceSession(stt_model="auto", tts_model="auto", stt_stream_mode="auto") as session:
    for turn in session.listen():
        session.speak(f"Heard: {turn.text}")

# Or use the native Balbal GGML + Vulkan/CPU Turkish STT engine via unified STT:
with avf.STT("data/models/balbal-v2-manas-q8_0.gguf", language="tr", backend="auto") as balbal:
    print(balbal.transcribe("speech.wav").text)
```

### 4. Node.js 18+ / TypeScript (`bindings/node`)

```js
import { VoiceSession, capabilities } from './bindings/node/src/index.mjs';

console.log(capabilities());
const session = await VoiceSession.create({
  sttModel: 'auto',
  ttsModel: 'auto',
  sttStreamMode: 'auto',
  onUtterance: (res) => console.log(res.text),
});
session.start();
```

For finite PCM clips, append `Resampler.flush()` to the output of the last
`process()` call. The native sinc path retains up to 16 input frames of
lookahead. Continuous capture can keep feeding blocks without flushing.

Live STT queues up to 30 seconds of PCM across pending partial and final work
(about 1.83 MiB of mono float32 payload, plus allocation overhead and in-flight
work). Under load it skips interim work first and decodes the retained utterance
when it ends. If a final utterance cannot fit, the session reports an error
through `session.on_error(callback)` in Python or `onError` in Node.

Balbal sessions can opt into `adaptive_final_refinement=True` in Python or
`adaptiveFinalRefinement: true` in Node. This can skip the last refinement
pass when two passes agree and the emitted tokens have high score margins.
The default runs all configured final passes.

---

## Pre-converted GGUF Models (Hugging Face Hub)

Ready-to-run GGUF weights (`f32`, `f16`, `q8_0`) for AssistVoxFlow are hosted on Hugging Face Hub and referenced directly in [`manifests/models.catalog.json`](manifests/models.catalog.json):

| Model | Task | Variants | Hugging Face Repository |
|---|---|---|---|
| **Supertonic 3** | Multilingual TTS (31 languages) | `f32`, `f16`, `q8_0` | [TahsinCr/supertonic-3-gguf](https://huggingface.co/TahsinCr/supertonic-3-gguf) |
| **Balbal v2 & v2-manas** | Turkish & English STT (Conformer-CTC) | `f32`, `f16`, `q8_0` | [TahsinCr/balbal-gguf](https://huggingface.co/TahsinCr/balbal-gguf) |

---

## Project Layout

- `include/assistvoxflow/` — C99 ABI (`assistvoxflow.h`, `types.h`) and C++17 RAII wrapper (`assistvoxflow.hpp`)
- `src/` — Core runtime (`models/`, `audio/`, `pipeline/`, `cli/`)
- `bindings/` — Python 3.10+ (`ctypes`) and Node.js 18+ (`N-API` + TypeScript) bindings
- `tests/` — CTest suite (`backend_smoke_test.cpp`, `c_api_test.cpp`, `session_test.cpp`, `balbal_stt_test.cpp`, `gtcrn_denoiser_test.cpp`, `audio_io_test.cpp`, `webrtc_ap_test.cpp`)
- `tools/` — E2E/validation scripts (`run_e2e.py`, `run_e2e.mjs`, `run_cli_e2e.sh`, `validation_run_all.sh`), `models/` converters/downloader, and `workbench/` UI
- `manifests/` — Model catalog (`models.catalog.json`), upstream lockfile, and third-party licenses

---

## License & Attribution

AssistVoxFlow is licensed under **GPL-3.0-only** (compatible with all bundled permissive upstream components: MIT, Apache-2.0, BSD-3-Clause, and Public Domain / MIT-0). See [LICENSE][license], [NOTICE][notice], [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [manifests/licenses/](manifests/licenses/).

[ci-shield]: https://img.shields.io/github/actions/workflow/status/TahsinCr/assistvoxflow/ci.yml?branch=main&event=push&label=CI&style=for-the-badge&logo=github&logoColor=white
[cpp-shield]: https://img.shields.io/badge/C99%20%2F%20C%2B%2B17-Native-00599C.svg?style=for-the-badge&logo=cplusplus&logoColor=white
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=for-the-badge&logo=python&logoColor=white
[node-shield]: https://img.shields.io/badge/Node.js-18%2B%20N--API-339933.svg?style=for-the-badge&logo=nodedotjs&logoColor=white
[license-shield]: https://img.shields.io/badge/license-GPL--3.0--only-blue.svg?style=for-the-badge
[ci-url]: https://github.com/TahsinCr/assistvoxflow/actions/workflows/ci.yml
[python-url]: https://www.python.org/downloads/
[node-url]: https://nodejs.org/
[repository]: https://github.com/TahsinCr/assistvoxflow
[changelog]: CHANGELOG.md
[license]: LICENSE
[notice]: NOTICE
