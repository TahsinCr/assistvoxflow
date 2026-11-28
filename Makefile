# AssistVoxFlow (assistvoxflow.cpp) — Developer Makefile
# Wraps CMake / CTest, native CLI, Node.js N-API, Python bindings, and upstream tools.

SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

BUILD_DIR ?= build
CPU_BUILD_DIR ?= build-cpu
DEBUG_BUILD_DIR ?= build-debug
BUILD_TYPE ?= Release
JOBS ?= $(shell nproc 2>/dev/null || echo 4)
PREFIX ?= /usr/local

# Optional local SPIR-V headers (for Vulkan shader compilation when not installed system-wide)
SPIRV_PREFIX ?= /tmp/qvac_spike/spirv-install
ifneq ($(wildcard $(SPIRV_PREFIX)/include),)
  export CPATH := $(SPIRV_PREFIX)/include$(if $(CPATH),:$(CPATH),)
  export CMAKE_PREFIX_PATH := $(SPIRV_PREFIX)$(if $(CMAKE_PREFIX_PATH),:$(CMAKE_PREFIX_PATH),)
endif

CMAKE_COMMON_FLAGS := \
	-Wno-deprecated \
	-DAVF_ENABLE_CLI=ON \
	-DAVF_ENABLE_NODE_BINDING=ON \
	-DAVF_ENABLE_AEC3=ON \
	-DAVF_ENABLE_AGC2=ON \
	-DAVF_ENABLE_AUDIO_IO=ON \
	-DAVF_ENABLE_GTCRN=ON \
	-DAVF_ENABLE_TESTS=ON

.PHONY: help all build shared static cpu debug cli node \
        test test-python test-node validate download-models e2e workbench install \
        check-updates clean distclean

help: ## Show available build, test, and maintenance targets
	@echo "AssistVoxFlow Build & Maintenance Targets:"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

all: build ## Default alias for 'build'

build: shared ## Build Release shared library, CLI, tests, and Node.js addon

shared: ## Configure and build Release shared library + CLI + tests + Node.js N-API
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DAVF_BUILD_SHARED=ON $(CMAKE_COMMON_FLAGS)
	cmake --build $(BUILD_DIR) -j$(JOBS)
	cmake --build $(BUILD_DIR) --target assistvoxflow_node -j$(JOBS)

static: ## Configure and build Release static library + CLI + tests
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DAVF_BUILD_SHARED=OFF $(CMAKE_COMMON_FLAGS)
	cmake --build $(BUILD_DIR) -j$(JOBS)

cpu: ## Configure and build CPU-only (NoBLAS, Vulkan OFF) in $(CPU_BUILD_DIR)
	cmake -B $(CPU_BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DAVF_BUILD_SHARED=ON -DAVF_ENABLE_VULKAN=OFF $(CMAKE_COMMON_FLAGS)
	cmake --build $(CPU_BUILD_DIR) -j$(JOBS)

debug: ## Configure and build Debug shared library + tests in $(DEBUG_BUILD_DIR)
	cmake -B $(DEBUG_BUILD_DIR) -DCMAKE_BUILD_TYPE=Debug -DAVF_BUILD_SHARED=ON $(CMAKE_COMMON_FLAGS)
	cmake --build $(DEBUG_BUILD_DIR) -j$(JOBS)

cli: ## Build only the native assistvoxflow_cli binary
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DAVF_BUILD_SHARED=ON $(CMAKE_COMMON_FLAGS)
	cmake --build $(BUILD_DIR) --target assistvoxflow_cli -j$(JOBS)

node: ## Build only the Node.js N-API addon (assistvoxflow_node)
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DAVF_BUILD_SHARED=ON $(CMAKE_COMMON_FLAGS)
	cmake --build $(BUILD_DIR) --target assistvoxflow_node -j$(JOBS)

test: ## Run C/C++ CTest suite (all Vulkan devices visible)
	env -u VK_LOADER_DRIVERS_DISABLE ctest --test-dir $(BUILD_DIR) --output-on-failure

test-python: ## Run Python 3.10+ binding tests against $(BUILD_DIR)/libassistvoxflow.so
	env -u VK_LOADER_DRIVERS_DISABLE ASSISTVOXFLOW_LIB="$(CURDIR)/$(BUILD_DIR)/libassistvoxflow.so" \
		python3 bindings/python/tests/test_python_api.py

test-node: ## Run Node.js / TypeScript N-API binding tests
	env -u VK_LOADER_DRIVERS_DISABLE node bindings/node/tests/test_node_api.mjs

validate: ## Run full end-to-end validation (build + CTest + Python + Node.js)
	./tools/validation/run_all.sh

download-models: ## Download shared real models into data/models/ (PROFILE=full|quick)
	python3 tools/models/download.py --profile $(or $(PROFILE),full)

e2e: ## Run full real-model E2E & benchmark suite (Python + Node.js + CLI) and archive report
	env -u VK_LOADER_DRIVERS_DISABLE ASSISTVOXFLOW_LIB="$(CURDIR)/$(BUILD_DIR)/libassistvoxflow.so" \
		python3 tools/e2e/run_e2e.py
	env -u VK_LOADER_DRIVERS_DISABLE node tools/e2e/run_e2e.mjs
	env -u VK_LOADER_DRIVERS_DISABLE bash tools/e2e/run_cli_e2e.sh

workbench: ## Launch AssistVoxFlow Engineering Workbench UI on http://127.0.0.1:8765
	env -u VK_LOADER_DRIVERS_DISABLE ASSISTVOXFLOW_LIB="$(CURDIR)/$(BUILD_DIR)/libassistvoxflow.so" \
		data/.venv/bin/uvicorn tools.workbench.server:app --host 127.0.0.1 --port 8765

install: ## Install AssistVoxFlow headers, libraries, CMake config, and CLI to $(PREFIX)
	cmake --install $(BUILD_DIR) --prefix $(PREFIX)

check-updates: ## Check pinned upstream versions in manifests/upstream.lock.json
	python3 tools/upstream/check_updates.py

clean: ## Remove primary build directory ($(BUILD_DIR))
	rm -rf $(BUILD_DIR)

distclean: ## Remove all build directories and Python caches
	rm -rf $(BUILD_DIR) $(CPU_BUILD_DIR) $(DEBUG_BUILD_DIR)
	find bindings/python -name "__pycache__" -type d -exec rm -rf {} +
