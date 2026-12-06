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
find_package(AssistVoxFlow 1.3.0 EXACT CONFIG REQUIRED)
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

Verify SDKs by installing them outside the source tree against the installed native runtime. Run `python tools/package_release.py --check-version` to check the native header, CMake, both SDKs, Workbench manifests and lockfiles, and the published release links. Before tagging, add `--release-tag` to require a matching release entry in the changelog.

The source and npm release version use SemVer. The Python distribution uses PEP 440, and CMake and the native ABI use the numeric release core. For `v1.3.0`, the Python distribution is `1.3.0` and the numeric version is `1.3.0`.

Run the Release workflow manually with **Publish** disabled to validate and collect artifacts. A matching `vMAJOR.MINOR.PATCH` tag, with an optional prerelease suffix such as `-beta`, runs the same checks on a commit reachable from `main` before publishing.

## GitHub Actions and registry setup

CI compiles and tests C and C++ on Linux x86-64 (CPU and Vulkan), macOS arm64, and Windows x86-64. On each CPU platform, CI reuses a single native build to install and exercise the Python wheel on 3.10 through 3.15 and the npm tarball on Node.js 18, 20, 22, 24, and 26. The Python SDK uses ctypes and the Node.js SDK uses Node-API. The Vulkan job verifies build and execution on the runner's available drivers. Release checks also exercise real Whisper, Balbal, Supertonic, and GTCRN models on Linux CPU. Linux and macOS reuse compiler caches, all native platforms cache the pinned Abseil build, and release model downloads are cached separately. CodeQL analyzes C/C++, Python, and JavaScript/TypeScript. Dependency review runs on relevant pull requests and Dependabot tracks supported manifests.

### Configure PyPI

Sign in to [PyPI's account Publishing page](https://pypi.org/manage/account/publishing/) and add a GitHub Actions publisher under **Add a new pending publisher**. A pending publisher creates the project on its first successful upload. PyPI accepts this release as `1.3.0`. [PyPI pending publisher documentation](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

| PyPI field | Value |
| --- | --- |
| Project name | `assistvoxflow` |
| Owner | `TahsinCr` |
| Repository name | `assistvoxflow` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

The GitHub workflow already references the `pypi` environment and requests `id-token: write`. Save the pending publisher before pushing the release tag. PyPI assigns the project name on the first successful upload.

### Bootstrap npm for a new package

Use this procedure only if the package does not exist on npm.

1. Run the [Release workflow](https://github.com/TahsinCr/assistvoxflow/actions/workflows/release.yml) manually on `main`. Open the successful run for the exact commit you intend to tag. Under **Artifacts**, download **verified-release**.
2. Extract the ZIP and open a terminal in the folder containing `assistvoxflow-1.3.0.tgz` and `SHA256SUMS`. Run `sha256sum --check SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS. Check that each file reports `OK`.
3. Sign in with your npm account. Follow the browser login prompt, then use `npm whoami` to check the account in the terminal.

   ```sh
   npm login --registry=https://registry.npmjs.org
   npm whoami --registry=https://registry.npmjs.org
   ```

4. In the same folder, publish the verified file under the `latest` dist-tag. Complete npm's two-factor authentication prompt if requested. The last command should return `1.3.0`.

   ```sh
   npm publish ./assistvoxflow-1.3.0.tgz --access public --tag latest --registry=https://registry.npmjs.org
   npm view assistvoxflow@latest version --registry=https://registry.npmjs.org
   ```

The tag workflow checks the published tarball's integrity before reusing that version. If the release contents change after the initial npm upload, prepare a fresh version before publishing again. [npm public package publishing](https://docs.npmjs.com/creating-and-publishing-unscoped-public-packages/)

### Configure npm Trusted Publishing

Under **Packages → assistvoxflow → Settings → Trusted publishing** on npmjs.com, add a GitHub Actions publisher with these values.

| npm field | Value |
| --- | --- |
| Organization or user | `TahsinCr` |
| Repository | `assistvoxflow` |
| Workflow filename | `release.yml` |
| Environment name | `npm` |
| Allowed actions | Enable direct publishing with `npm publish` |

Configure the publisher when a new version is ready to publish through OIDC. npm requires a successful publish within two days of registration to keep a new publisher active. For an existing package with Trusted Publishing configured, the release tag triggers the registry upload. [npm Trusted Publishing documentation](https://docs.npmjs.com/trusted-publishers/)

### Publish the release tag

After confirming registry setup, tag the same commit used for the verified artifact. Replace `RELEASE_COMMIT_SHA` in the command with the successful run's commit SHA.

```sh
git tag -s v1.3.0 RELEASE_COMMIT_SHA -m "Release v1.3.0"
git push origin refs/tags/v1.3.0
```

Successful checks produce the Python wheel and source package, the npm tarball, and the native platform archives. The workflow publishes the verified SDK distributions to PyPI and npm. The stable release publishes on npm’s `latest` channel. The release workflow keeps registry credentials out of build and test jobs. Registry publications are separate operations, so a failed publishing job can require a rerun after another registry has already accepted the version.

### Publish the GitHub Release manually

After the tag workflow succeeds, download its **verified-release** artifact and validate it with `sha256sum --check SHA256SUMS`. Create the GitHub Release for the existing tag, copy the matching entry from [the changelog](../CHANGELOG.md), and attach the verified packages, native archives, and `SHA256SUMS`. Create 1.3.0 as a stable GitHub Release.

## Native distribution options

The beta distributes the C/C++ runtime through [GitHub Releases](https://github.com/TahsinCr/assistvoxflow/releases). Extract the archive for your target platform, set `CMAKE_PREFIX_PATH` to the extracted prefix, and link `avf::assistvoxflow` as shown above. The native archive also includes the CLI and Node-API addon. Model weights are distributed separately.

A [vcpkg overlay port](https://learn.microsoft.com/en-us/vcpkg/concepts/overlay-ports) fits the existing CMake build. It can pin the source tag and checksum, declare the native dependencies, and test the installed CMake target on each supported platform. A port can later be submitted to the [curated vcpkg registry](https://learn.microsoft.com/en-us/vcpkg/contributing/maintainer-guide) for review.

[Conan Center](https://github.com/conan-io/conan-center-index/tree/master/docs/adding_packages) also accepts recipes through pull requests and builds packages for supported compiler and platform profiles. A vcpkg overlay is a smaller first step for this repository because it can use the existing CMake install rules.

## Workbench and model-backed tests

The Workbench frontend requires Node.js 20.19 or newer on the 20.x line, or Node.js 22.12 and newer. CI tests the Workbench with Node.js 22.

```sh
npm ci --prefix tools/workbench/server
npm ci --prefix tools/workbench/web
make workbench
```

Run `make test`, `make test-python`, and `make test-node` for the local suites. Run `make e2e` for real-model Python, Node, and CLI checks after the quick model set is available. Some native engine tests use optional local model and audio fixtures.

With the Workbench server built, set `ASSISTVOXFLOW_NODE_ADDON` to the local addon and run
`node --test tools/workbench/server/test/duplex-lifecycle.test.mjs` to exercise browser
duplex reconnects with the Balbal Manas Q8_0, Supertonic Q8_0, and Silero models in `data/models`.

### Local model conversion

The Turkish fine-tuned Whisper catalog entries are generated locally from a pinned safetensors checkpoint. Install NumPy, Safetensors and Hugging Face Hub in a separate Python environment and run:

```sh
python tools/models/convert_hf_whisper.py \
  --repo-id emredeveloper/whisper-small-tr \
  --revision 430efac85db349615981897f13338ccd464ae732 \
  --ftype q8_0 --out data/models/ggml-whisper-small-tr-q8_0.bin
```

Compare the generated file with the catalog's SHA-256, or pass an explicit local path for custom conversions. The Balbal converter records hashes for its ONNX graph, external weight files, tokenizer and converter source, along with the Python and dependency versions, architecture and output quantization. A Balbal GGUF with F32 storage can contain values dequantized from INT8. Inspect `balbal.source_precision` when comparing quantizations.
