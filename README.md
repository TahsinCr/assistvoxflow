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
| **Speech-to-Text** | Whisper (`v1.9.4` + QVAC mobile/GPU patches) | `third_party/whisper.cpp` |
| **Streaming STT** | `Adaptive AlignAtt` (GPU/NPU) & `LocalAgreement-2` (iGPU/CPU) | `src/models/avf_stt_stream.cpp` |
| **Text-to-Speech** | Supertonic 3 (`stream_chunk_tokens=300` adaptive chunking) | `third_party/qvac-speech` |
| **Voice Activity Detection** | Silero VAD (`whisper_vad_*` GGML) | `third_party/whisper.cpp` |
| **Neural Denoiser** | GTCRN (`512-FFT / 256-hop` streaming + `OFF/VAD_ONLY/STT_ONLY/FULL`) | `third_party/gtcrn` |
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

---

## License & Attribution

AssistVoxFlow is licensed under **GPL-3.0-only** (compatible with all bundled permissive upstream components: MIT, Apache-2.0, BSD-3-Clause, and Public Domain / MIT-0). See [LICENSE][license], [NOTICE][notice], and [manifests/licenses/](manifests/licenses/).

[ci-shield]: https://img.shields.io/github/actions/workflow/status/TahsinCr/assistvoxflow.cpp/ci.yml?branch=main&event=push&label=CI&style=for-the-badge&logo=github&logoColor=white
[cpp-shield]: https://img.shields.io/badge/C99%20%2F%20C%2B%2B17-Native-00599C.svg?style=for-the-badge&logo=cplusplus&logoColor=white
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=for-the-badge&logo=python&logoColor=white
[node-shield]: https://img.shields.io/badge/Node.js-18%2B%20N--API-339933.svg?style=for-the-badge&logo=nodedotjs&logoColor=white
[license-shield]: https://img.shields.io/badge/license-GPL--3.0--only-blue.svg?style=for-the-badge
[ci-url]: https://github.com/TahsinCr/assistvoxflow.cpp/actions/workflows/ci.yml
[python-url]: https://www.python.org/downloads/
[node-url]: https://nodejs.org/
[repository]: https://github.com/TahsinCr/assistvoxflow.cpp
[changelog]: CHANGELOG.md
[license]: LICENSE
[notice]: NOTICE
