# Contributing to AssistVoxFlow

Thank you for your interest in contributing to AssistVoxFlow!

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

- **C/C++ (`include/`, `src/`, `tests/`):** C99 public ABI (`avf_*`), C++17 internal implementation, formatted with `.clang-format` (4-space indent, 120-column limit). Keep Whisper (`avf_stt_*`) and Balbal (`avf_balbal_*`) interfaces decoupled.
- **Python (`bindings/python/`, `tools/`):** Python 3.10+ with type annotations and standard library / `numpy` compatibility.
- **Tests:** Add focused tests under `tests/` (registered in `CMakeLists.txt`) or `bindings/python/tests/` / `bindings/node/tests/` so CI can run them without external downloads.
- **Licenses:** All third-party attributions and licenses must be recorded in `NOTICE` and `manifests/licenses/`.

## Pull Requests

1. Keep commits focused and descriptive (Conventional Commits style: `feat(stt): ...`, `fix(audio): ...`, `chore(tests): ...`).
2. Ensure `make build`, `make test`, `make test-python`, and `make test-node` pass before submitting.
