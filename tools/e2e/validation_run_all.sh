#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "=== 1/4 Building C/C++, CLI, and Node.js N-API targets ==="
if [ -d /tmp/qvac_spike/spirv-install/include ]; then
  export CPATH="/tmp/qvac_spike/spirv-install/include${CPATH:+:$CPATH}"
  export CMAKE_PREFIX_PATH="/tmp/qvac_spike/spirv-install${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
fi

cmake -B build \
  -Wno-deprecated \
  -DCMAKE_BUILD_TYPE=Release \
  -DAVF_BUILD_SHARED=ON \
  -DAVF_ENABLE_CLI=ON \
  -DAVF_ENABLE_NODE_BINDING=ON \
  -DAVF_ENABLE_AEC3=ON \
  -DAVF_ENABLE_AGC2=ON \
  -DAVF_ENABLE_AUDIO_IO=ON \
  -DAVF_ENABLE_GTCRN=ON

cmake --build build -j"$(nproc)"
cmake --build build --target assistvoxflow_node -j"$(nproc)"

echo "=== 2/4 Running C/C++ CTest suite ==="
env -u VK_LOADER_DRIVERS_DISABLE ctest --test-dir build --output-on-failure

echo "=== 3/4 Running Python 3.10+ binding tests ==="
env -u VK_LOADER_DRIVERS_DISABLE \
  ASSISTVOXFLOW_LIB="$ROOT/build/libassistvoxflow.so" \
  python3 "$ROOT/bindings/python/tests/test_python_api.py"

echo "=== 4/4 Running Node.js / TS N-API binding tests ==="
env -u VK_LOADER_DRIVERS_DISABLE \
  node "$ROOT/bindings/node/tests/test_node_api.mjs"

echo "All AssistVoxFlow validation checks PASSED."
