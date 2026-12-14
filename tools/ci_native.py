#!/usr/bin/env python3
"""Build, test, and stage one native CI platform."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

from package_release import ROOT, normalized_machine, package, version


def run(*args: str, env: dict[str, str] | None = None, cwd: Path = ROOT) -> None:
    subprocess.run(args, cwd=cwd, env=env, check=True)


def installed_env(stage: Path) -> dict[str, str]:
    library_name = {"Windows": "assistvoxflow.dll", "Darwin": "libassistvoxflow.dylib"}.get(
        platform.system(), "libassistvoxflow.so"
    )
    library, = stage.rglob(library_name)
    addon, = stage.rglob("assistvoxflow_node.node")
    return {**os.environ, "ASSISTVOXFLOW_LIB": str(library), "ASSISTVOXFLOW_NODE_ADDON": str(addon)}


def node_sdk(directory: Path, system: str, machine: str) -> list[str]:
    node_version = subprocess.check_output(["node", "--version"], text=True).strip()
    archive = f"node-{node_version}-headers.tar.gz"
    base = f"https://nodejs.org/dist/{node_version}"
    with urllib.request.urlopen(f"{base}/SHASUMS256.txt", timeout=30) as response:
        hashes = {name.lstrip("*"): digest for digest, name in (line.split() for line in response.read().decode().splitlines())}

    def download(name: str) -> Path:
        path = directory / Path(name).name
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise RuntimeError(f"Checksum mismatch: {name}")
        path.write_bytes(data)
        return path

    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(download(archive)) as headers:
        headers.extractall(directory, filter="data")
    flags = [f"-DNODE_API_INCLUDE_DIR={directory / ('node-' + node_version) / 'include/node'}"]
    if system == "windows":
        arch = "arm64" if machine == "arm64" else "x64"
        flags.append(f"-DNODE_API_LIBRARY={download(f'win-{arch}/node.lib')}")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-ci")
    parser.add_argument("--dependency-prefix", type=Path)
    parser.add_argument("--backend-dl", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--node-include", type=Path, help="Use local Node headers on Unix")
    parser.add_argument("--test-models", action="store_true")
    args = parser.parse_args()
    build = args.build_dir.resolve()
    system = platform.system().lower()
    machine = normalized_machine()
    if args.node_include and system != "windows":
        flags = [f"-DNODE_API_INCLUDE_DIR={args.node_include.resolve()}"]
    else:
        flags = node_sdk(build / "node-sdk", system, machine)
    test_audio = build / "test-audio"
    if args.test_models:
        flags += [f"-DAVF_TEST_WAV_{lang.upper()}={test_audio / (lang + '.wav')}" for lang in ("tr", "en")]
    if args.vulkan and os.environ.get("AVF_CI_VULKAN_HEADERS"):
        flags += [f"-DVulkan_INCLUDE_DIR={os.environ['AVF_CI_VULKAN_HEADERS']}"]
    if args.dependency_prefix:
        flags.append(f"-DCMAKE_PREFIX_PATH={args.dependency_prefix.resolve()}")
    if system != "windows":
        flags += ["-DCMAKE_BUILD_TYPE=Release"]
        if shutil.which("ninja") and not (build / "CMakeCache.txt").exists():
            flags += ["-G", "Ninja"]
        if os.environ.get("CCACHE_DIR"):
            flags += ["-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"]
    run("cmake", "-S", str(ROOT), "-B", str(build), *flags,
        f"-DBUILD_SHARED_LIBS={'ON' if args.backend_dl else 'OFF'}",
        "-DAVF_BUILD_SHARED=ON", "-DAVF_NATIVE_CPU=OFF",
        f"-DAVF_BACKEND_DL={'ON' if args.backend_dl else 'OFF'}",
        "-DAVF_ENABLE_NODE_BINDING=ON",
        "-DAVF_ENABLE_TESTS=ON",
        f"-DGGML_METAL={'ON' if args.metal else 'OFF'}",
        f"-DAVF_ENABLE_CUDA={'ON' if args.cuda else 'OFF'}",
        f"-DAVF_ENABLE_VULKAN={'ON' if args.vulkan else 'OFF'}")
    jobs = str(min(4, os.cpu_count() or 2))
    run("cmake", "--build", str(build), "--config", "Release", "--parallel", jobs)
    stage = build / "installed"
    run("cmake", "--install", str(build), "--config", "Release", "--prefix", str(stage))
    cli = stage / "bin" / ("assistvoxflow.exe" if system == "windows" else "assistvoxflow")
    env = installed_env(stage)
    env["GGML_BACKEND_PATH"] = str(stage / "bin" if system == "windows" else stage / "lib")
    if system == "windows":
        extra_paths = [str(stage / "bin"), str(build / "bin" / "Release"), str(build / "Release")]
        if args.dependency_prefix:
            extra_paths.append(str(args.dependency_prefix.resolve() / "bin"))
        env["PATH"] = os.pathsep.join(extra_paths + [env.get("PATH", "")])
    if subprocess.check_output([str(cli), "--version"], cwd=build, env=env, text=True).strip() != version():
        raise RuntimeError("Installed CLI version does not match release metadata")
    run(str(cli), "info", cwd=build, env=env)
    if args.test_models:
        test_audio.mkdir(parents=True, exist_ok=True)
        model = ROOT / "data/models/supertonic-3-q8_0.gguf"
        for lang, phrase in (("tr", "Merhaba, bugün yerel ses motorunu deniyoruz."),
                             ("en", "This is a local voice runtime for speech recognition.")):
            run(str(cli), "tts", "-m", str(model), "--lang", lang, "--backend", "cpu",
                "-t", phrase, "-o", str(test_audio / f"{lang}.wav"), env=env)
    run("ctest", "--test-dir", str(build), "-C", "Release", "--output-on-failure", "--parallel", jobs, env=env)
    run(sys.executable, "bindings/python/tests/test_python_api.py", env=env)
    node_cmd = "node.exe" if system == "windows" else "node"
    run(node_cmd, "--test", "bindings/node/tests/test_node_api.mjs", env=env)
    if args.archive_dir:
        backend = "cuda" if args.cuda else ("metal" if args.metal else ("vulkan" if args.vulkan else "cpu"))
        package(build, args.archive_dir.resolve(), sdk_only=False, backend_label=backend)


if __name__ == "__main__":
    main()
