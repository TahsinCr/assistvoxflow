# AssistVoxFlow

[![CI][ci-shield]][ci-url]
[![Python 3.10+][python-shield]][python-url]
[![Node.js 18+][node-shield]][node-url]
[![PyPI][pypi-shield]][pypi-url]
[![npm][npm-shield]][npm-url]
[![C99 / C++17][native-shield]][api-url]
[![TypeScript declarations][typescript-shield]][api-url]
[![GPL-3.0-only][license-shield]][license-url]

**English** | [Türkçe][readme-tr]

[API guide][api-url] · [Build and release guide][build-url] · [Changelog][changelog-url] · [Fork][fork-url] · [Issues][issues-url]

AssistVoxFlow is a native runtime for local speech recognition, speech synthesis, and real-time audio processing. It provides a C99 API, a C++17 RAII wrapper, typed Python and Node.js SDKs, and a CLI. Inference runs locally once model files are available.

| Use case | Components |
| --- | --- |
| Speech recognition | Whisper and bilingual Turkish/English Balbal. Batch and incremental decoding. |
| Speech synthesis | Supertonic 3. Batch and incremental PCM output with adaptive text chunking. |
| Audio processing | Silero VAD, GTCRN noise reduction, WebRTC AEC3/AGC2, high-pass filtering, and resampling. |
| Live sessions | Full-duplex capture and playback, configurable barge-in, and speech events. Duplex and barge-in are experimental. |

## Install AssistVoxFlow 1.5.1

Default Python and Node.js packages install ready to run zero-config — platform wheels and `@tahsincr/assistvoxflow-*` packages bundle `libassistvoxflow`, `assistvoxflow_node.node`, and dynamic CPU + Vulkan (macOS Metal) backends:

```sh
# Python (CPU + Vulkan on Linux/Windows, CPU + Metal on macOS)
python -m pip install assistvoxflow==1.5.1

# Python with optional NVIDIA CUDA backend plugin (adds CUDA alongside CPU + Vulkan)
python -m pip install "assistvoxflow[cuda]==1.5.1"

# Node.js 18+ (automatically installs the matching @tahsincr/assistvoxflow-* platform package)
npm install assistvoxflow@1.5.1
```

For manual/offline native archive extraction from the [GitHub release page][version-url] or source builds, set `ASSISTVOXFLOW_LIB` and `ASSISTVOXFLOW_NODE_ADDON`:

| Platform | Shared runtime for `ASSISTVOXFLOW_LIB` | Addon for `ASSISTVOXFLOW_NODE_ADDON` |
| --- | --- | --- |
| Linux x86-64 | `lib/libassistvoxflow.so` | `lib/assistvoxflow/assistvoxflow_node.node` |
| macOS arm64 | `lib/libassistvoxflow.dylib` | `lib/assistvoxflow/assistvoxflow_node.node` |
| Windows x86-64 | `bin/assistvoxflow-2.dll` | `bin/assistvoxflow_node.node` |

```sh
export ASSISTVOXFLOW_LIB=/path/to/assistvoxflow/lib/libassistvoxflow.so
export ASSISTVOXFLOW_NODE_ADDON=/path/to/assistvoxflow/lib/assistvoxflow/assistvoxflow_node.node
```

Run `assistvoxflow --version` from your source build or archive `bin` directory, or see the [build guide][build-url] for dynamic backend packaging (`package-vulkan`, `package-cuda`, `package-metal`). Use `$env:ASSISTVOXFLOW_LIB` and `$env:ASSISTVOXFLOW_NODE_ADDON` in PowerShell.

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

The Python SDK exposes the installed package version as `assistvoxflow.__version__`. For a Linux source checkout built with the CPU preset:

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

The Node.js SDK exposes ESM entry points with TypeScript declarations and a named `version` export. For a Linux source checkout, build the N-API addon with the runtime and then pack the SDK:

```sh
cmake --preset release-cpu -DAVF_ENABLE_NODE_BINDING=ON
cmake --build --preset release-cpu --parallel
npm pack
```

From your application directory, install the tarball with `npm install /path/to/assistvoxflow-1.5.1.tgz`. Set `ASSISTVOXFLOW_NODE_ADDON` to the absolute path of `build-cpu/bindings/node/assistvoxflow_node.node`.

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

For C, include `<assistvoxflow/assistvoxflow.h>`. For C++, include `<assistvoxflow/assistvoxflow.hpp>` and link the installed CMake target `avf::assistvoxflow`. Query the loaded runtime version with `avf_version()` in C or `avf::version()` in C++.

```cpp
#include <assistvoxflow/assistvoxflow.hpp>
#include <iostream>

int main() {
    avf::STT stt("data/models/balbal-v2-manas-q8_0.gguf", "tr");
    std::cout << stt.transcribe_file("speech.wav").text << '\n';
}
```

## License

AssistVoxFlow is [GPL-3.0-only](https://github.com/TahsinCr/assistvoxflow/blob/main/LICENSE). See [NOTICE](https://github.com/TahsinCr/assistvoxflow/blob/main/NOTICE) and [third-party licenses](https://github.com/TahsinCr/assistvoxflow/tree/main/manifests/licenses) for component attribution. See [Contributing](https://github.com/TahsinCr/assistvoxflow/blob/main/CONTRIBUTING.md) and [Security](https://github.com/TahsinCr/assistvoxflow/blob/main/SECURITY.md) for project policies.

[ci-shield]: https://img.shields.io/github/actions/workflow/status/TahsinCr/assistvoxflow/ci.yml?branch=main&style=for-the-badge&label=CI&logo=github&logoColor=white
[ci-url]: https://github.com/TahsinCr/assistvoxflow/actions/workflows/ci.yml?query=branch%3Amain
[version-url]: https://github.com/TahsinCr/assistvoxflow/releases/tag/v1.5.1
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/downloads/
[node-shield]: https://img.shields.io/badge/Node.js-18%2B-339933.svg?style=for-the-badge&logo=node.js&logoColor=white
[node-url]: https://nodejs.org/en/download
[pypi-shield]: https://img.shields.io/pypi/v/assistvoxflow?style=for-the-badge&label=PyPI&logo=pypi&logoColor=white&color=3775A9
[pypi-url]: https://pypi.org/project/assistvoxflow/1.5.1/
[npm-shield]: https://img.shields.io/npm/v/assistvoxflow?style=for-the-badge&label=npm&logo=npm&logoColor=white&color=CB3837
[npm-url]: https://www.npmjs.com/package/assistvoxflow/v/1.5.1
[native-shield]: https://img.shields.io/badge/Native-C99%20%2F%20C%2B%2B17-00599C.svg?style=for-the-badge&logo=cplusplus&logoColor=white
[typescript-shield]: https://img.shields.io/badge/Types-TypeScript-3178C6.svg?style=for-the-badge&logo=typescript&logoColor=white
[license-shield]: https://img.shields.io/badge/license-GPL--3.0--only-blue.svg?style=for-the-badge
[license-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/LICENSE
[readme-tr]: https://github.com/TahsinCr/assistvoxflow/blob/main/README-TR.md
[api-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/docs/API.md
[build-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/docs/BUILDING.md
[changelog-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/CHANGELOG.md
[fork-url]: https://github.com/TahsinCr/assistvoxflow/fork
[issues-url]: https://github.com/TahsinCr/assistvoxflow/issues
