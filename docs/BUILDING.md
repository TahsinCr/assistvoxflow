# Build and release guide

## Prerequisites

- CMake 3.20 or newer and a C11/C++17 toolchain. The public C headers can be consumed as C99.
- Linux build dependencies include a C/C++ toolchain, `pkg-config`, and `libabsl-dev` where required by the vendored WebRTC build. Install `nodejs` and `libnode-dev` for the Node addon.
- Vulkan builds require Vulkan headers, a loader, SPIR-V headers and shader build tools, and a compatible driver. Use the CPU preset for a build without Vulkan requirements.
- Python 3.10 or newer. Node.js 18 or newer for the SDK. For TypeScript, use ES module resolution such as NodeNext and include the `esnext.disposable` library.

## Configure and install

```sh
cmake --preset release-cpu
cmake --build --preset release-cpu --parallel
ctest --preset release-cpu
cmake --install build-cpu --prefix "$PWD/install"
```

For a native package without build-host CPU tuning, use the `package-linux-cpu` configure and build preset. It produces a shared runtime, CLI, C/C++ headers, CMake package files, and the Node addon. The `default` preset enables Vulkan. On Linux the installed CLI and addon find sibling runtime libraries using relative runtime paths.

Set `AVF_ENABLE_NODE_BINDING=OFF` when Node development headers are unavailable. Individual STT, TTS, VAD, GTCRN, WebRTC, and audio I/O components can be compiled out. The C ABI remains available to SDKs in those builds.

For CMake consumers of an installed shared runtime:

```cmake
find_package(AssistVoxFlow 0.1.0 EXACT CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE avf::assistvoxflow)
```

Pass the install prefix through `CMAKE_PREFIX_PATH`. An installed Linux addon is at `lib/assistvoxflow/assistvoxflow_node.node` for a standard `lib` layout.

## Build and validate artifacts

```sh
python -m pip install build twine
cmake --preset package-linux-cpu
cmake --build --preset package-linux-cpu --parallel
python tools/package_release.py
```

The Python wheel and npm tarball are typed SDK distributions for the matching native package. They include the model catalog and require the native shared library or N-API addon at runtime. The native CPU package keeps model weights separate. Build on a supported target platform and check the platform's shared-library dependencies before distributing native binaries.

Verify the wheel and npm tarball by installing them outside the source tree against the installed native runtime. Compare versions in CMake, the C ABI header, Python metadata and runtime, and Node metadata. Run the source build and test matrix before archiving the native install prefix. The artifact workflow builds and checks packages without publishing them.

## Workbench and model-backed tests

```sh
npm ci --prefix tools/workbench/server
npm ci --prefix tools/workbench/web
make workbench
```

Run `make test`, `make test-python`, and `make test-node` for the local suites. Run `make e2e` for real-model Python, Node, and CLI checks after the quick model set is available. Some native engine tests use optional local model and audio fixtures.
