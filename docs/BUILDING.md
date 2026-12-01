# Build and release guide

## Prerequisites

- CMake 3.20 or newer and a C11/C++17 toolchain. The public C headers can be consumed as C99.
- Linux build dependencies include a C/C++ toolchain, `pkg-config`, and an Abseil CMake package with `absl/strings/has_absl_stringify.h`. The CI workflows pin a compatible revision for WebRTC. Pass its install prefix through `CMAKE_PREFIX_PATH` when the distribution package is older. Install `nodejs` and `libnode-dev` for the Node addon.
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
find_package(AssistVoxFlow 1.0.0 EXACT CONFIG REQUIRED)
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

Verify SDKs by installing them outside the source tree against the installed native runtime. Run `python tools/package_release.py --check-version` to check the native header, CMake, both SDKs, Workbench manifests and lockfiles, and the release entry in the changelog.

The source and npm release version use SemVer. The Python distribution uses PEP 440, and CMake and the native ABI use the numeric release core. For `v1.0.0-beta`, the Python distribution is `1.0.0b0` and the numeric version is `1.0.0`.

The Release workflow can be run manually to validate and collect artifacts. A matching `vMAJOR.MINOR.PATCH` tag, with an optional prerelease suffix such as `-beta`, runs the same checks on a commit reachable from `main` before publishing.

## GitHub Actions and registry setup

CI compiles and tests C and C++ on Linux x86-64 (CPU and Vulkan), macOS arm64, and Windows x86-64. On each CPU platform, CI reuses a single native build to install and exercise the Python wheel on 3.10 through 3.15 and the npm tarball on Node.js 18, 20, 22, 24, and 26. The Python SDK uses ctypes and the Node.js SDK uses Node-API. The Vulkan job verifies build and execution on the runner's available drivers. Release checks also exercise real Whisper, Balbal, Supertonic, and GTCRN models on Linux CPU. Linux and macOS reuse compiler caches, all native platforms cache the pinned Abseil build, and release model downloads are cached separately. CodeQL analyzes C/C++, Python, and JavaScript/TypeScript. Dependency review runs on relevant pull requests and Dependabot tracks supported manifests.

Register the following publishers before pushing the first release tag:

- **PyPI** — Set up a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for `assistvoxflow`, repository `TahsinCr/assistvoxflow`, workflow `release.yml`, environment `pypi`.
- **npm** — For a new package, run the release workflow manually to generate the verified tarball. Publish that tarball from an authenticated npm session using the appropriate dist-tag, such as `beta` for a beta release. Then register a [Trusted Publisher](https://docs.npmjs.com/trusted-publishers/) on the package for the same repository and workflow, with environment `npm` and direct publish enabled. Tag-triggered runs use OIDC and verify the integrity of versions already on the registry.

Successful checks produce the Python wheel and source package, the npm tarball, and the native platform archives. The workflow publishes the verified SDK distributions to PyPI and npm. It then creates a GitHub Release with those packages, the native archives, and SHA-256 checksums. Beta tags publish on npm’s `beta` channel and are marked as prereleases on GitHub. The release workflow keeps registry credentials out of build and test jobs. Registry publications are separate operations, so a failed publishing job can require a rerun after another registry has already accepted the version.

## Workbench and model-backed tests

The Workbench frontend requires Node.js 20.19 or newer on the 20.x line, or Node.js 22.12 and newer. CI tests the Workbench with Node.js 22.

```sh
npm ci --prefix tools/workbench/server
npm ci --prefix tools/workbench/web
make workbench
```

Run `make test`, `make test-python`, and `make test-node` for the local suites. Run `make e2e` for real-model Python, Node, and CLI checks after the quick model set is available. Some native engine tests use optional local model and audio fixtures.
