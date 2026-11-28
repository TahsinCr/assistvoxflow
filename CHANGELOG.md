# Changelog

All notable changes to AssistVoxFlow (`assistvoxflow.cpp`) are documented in this file.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initialize repository structure with `GPL-3.0-only` license, third-party `NOTICE` attributions, `manifests/licenses/`, `manifests/upstream.lock.json`, shared `manifests/models.catalog.json`, and GitHub Actions CI (`.github/workflows/ci.yml`).
- Add single-engine `QVAC GGML v0.27.0` inference foundation (`Vulkan` + `NoBLAS` CPU default, `GGML_LLAMAFILE=ON`).
- Add modular C99 ABI (`include/assistvoxflow/types.h`, `include/assistvoxflow/assistvoxflow.h`) with `avf_` prefix, capability discovery (`avf_get_capabilities`), and hardware auto-selection policy (`NPU > GPU > iGPU > CPU` with zero silent CPU fallback).
- Add modular CMake build system (`CMakeLists.txt`) with `AVF_ENABLE_*` feature toggles and `GNUInstallDirs` install targets.
