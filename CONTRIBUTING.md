# Contributing to AssistVoxFlow

See the [build guide](docs/BUILDING.md) for platform dependencies and artifact checks.

## Development Setup

```bash
# Configure, build shared lib, CLI, tests, and Node.js N-API addon
make build

# Run C/C++ CTest suite
make test

# Run Python 3.10+ binding tests
make test-python

# Run Node.js N-API binding tests
make test-node

# Build Workbench Web UI
cd tools/workbench/web && npm ci && npm run build
```

## Code Standards

- **C/C++ (`include/`, `src/`, `tests/`):** C99 public ABI (`avf_*`), C++17 internal implementation, formatted with `.clang-format` (4-space indent, 120-column limit). Keep engine-specific behavior behind the unified STT interface.
- **Python (`bindings/python/`, `tools/`):** Python 3.10+ with type annotations and the packaged PEP 561 types. Keep Node public types aligned with the ESM subpaths.
- **Tests:** Add focused tests under `tests/` (registered in `CMakeLists.txt`) or `bindings/python/tests/` / `bindings/node/tests/` so CI can run them without external downloads.
- **Licenses:** All third-party attributions and licenses must be recorded in `NOTICE` and `manifests/licenses/`.

## Pull Requests

1. Keep commits focused and descriptive (Conventional Commits style: `feat(stt): ...`, `fix(audio): ...`, `chore(tests): ...`).
2. Run the affected tests and update the changelog for user-visible changes. Check installed artifacts when changing public APIs or packaging.
