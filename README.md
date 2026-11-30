# AssistVoxFlow

[![CI](https://github.com/TahsinCr/assistvoxflow/actions/workflows/ci.yml/badge.svg)](https://github.com/TahsinCr/assistvoxflow/actions/workflows/ci.yml)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue)](https://github.com/TahsinCr/assistvoxflow/blob/main/LICENSE)

AssistVoxFlow is a native runtime for local speech recognition, speech synthesis, and real-time audio processing. It provides a C99 API, a C++17 RAII wrapper, typed Python and Node.js SDKs, a CLI, and a browser Workbench. Inference runs locally once model files are available.

| Use case | Components |
| --- | --- |
| Speech recognition | Whisper and bilingual Turkish/English Balbal. Batch and incremental decoding. |
| Speech synthesis | Supertonic 3. Batch and incremental PCM output with adaptive text chunking. |
| Audio processing | Silero VAD, GTCRN noise reduction, WebRTC AEC3/AGC2, high-pass filtering, and resampling. |
| Live sessions | Full-duplex capture and playback, configurable barge-in, and speech events. |

[API guide](https://github.com/TahsinCr/assistvoxflow/blob/main/docs/API.md) · [Build and release guide](https://github.com/TahsinCr/assistvoxflow/blob/main/docs/BUILDING.md) · [Changelog](https://github.com/TahsinCr/assistvoxflow/blob/main/CHANGELOG.md) · [Benchmarks](https://github.com/TahsinCr/assistvoxflow/blob/main/benchmarks/README.md)

## Build and run locally

Install a C/C++ toolchain, CMake 3.20 or newer, and the dependencies listed for your platform in the build guide. The CPU preset builds the shared runtime and the CLI. The Node.js addon also requires N-API headers.

```sh
cmake --preset release-cpu
cmake --build --preset release-cpu --parallel
ctest --preset release-cpu
./build-cpu/assistvoxflow info
```

Download a set of models for local testing, or supply paths to your own supported model files.

```sh
python tools/models/download.py --profile quick
./build-cpu/assistvoxflow stt -m data/models/ggml-small-q5_1.bin -i speech.wav --lang en
```

The model downloader and first-use SDK resolution can access the network. To stay offline, supply local model paths or resolve cached models with downloading disabled. The [model catalog](https://github.com/TahsinCr/assistvoxflow/blob/main/manifests/models.catalog.json) contains available formats, quantizations, checksums, and weight locations. Model weights have their own licenses.

## Python

The Python package contains the typed SDK and model catalog. It loads a separate native runtime at the matching ABI version.

```sh
python -m pip install .
export ASSISTVOXFLOW_LIB="$PWD/build-cpu/libassistvoxflow.so"
```

```python
from assistvoxflow import STT, BalbalOptions

with STT("data/models/balbal-v2-manas-q8_0.gguf", language="tr", balbal=BalbalOptions()) as stt:
    print(stt.transcribe("speech.wav").text)
```

## Node.js and TypeScript

Build the N-API addon with the runtime, then install the SDK package. It exposes ESM entry points with TypeScript declarations.

```sh
cmake --preset release-cpu -DAVF_ENABLE_NODE_BINDING=ON
cmake --build --preset release-cpu --parallel
npm pack
npm install ./assistvoxflow-0.1.0.tgz
export ASSISTVOXFLOW_NODE_ADDON="$PWD/build-cpu/bindings/node/assistvoxflow_node.node"
```

```ts
import { STT } from 'assistvoxflow/stt';

const stt = await STT.create({ model: 'data/models/balbal-v2-manas-q8_0.gguf', language: 'en' });
try {
  console.log(stt.transcribe('speech.wav').text);
} finally {
  stt.close();
}
```

## C and C++

For C, include `<assistvoxflow/assistvoxflow.h>`. For C++, include `<assistvoxflow/assistvoxflow.hpp>` and link the installed CMake target `avf::assistvoxflow`.

```cpp
#include <assistvoxflow/assistvoxflow.hpp>
#include <iostream>

int main() {
    avf::STT stt("data/models/balbal-v2-manas-q8_0.gguf", "tr");
    std::cout << stt.transcribe_file("speech.wav").text << '\n';
}
```

## Workbench

`make workbench` starts the local browser interface for model management, live STT/TTS, audio processing, resource telemetry, and benchmarks. It requires the native Node addon and the Workbench server and web dependencies. The build guide covers setup and local verification.

## License

AssistVoxFlow is [GPL-3.0-only](https://github.com/TahsinCr/assistvoxflow/blob/main/LICENSE). See [NOTICE](https://github.com/TahsinCr/assistvoxflow/blob/main/NOTICE) and [third-party licenses](https://github.com/TahsinCr/assistvoxflow/tree/main/manifests/licenses) for component attribution. See [Contributing](https://github.com/TahsinCr/assistvoxflow/blob/main/CONTRIBUTING.md) and [Security](https://github.com/TahsinCr/assistvoxflow/blob/main/SECURITY.md) for project policies.
