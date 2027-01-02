#!/usr/bin/env python3
"""Verify the built AssistVoxFlow platform wheels and npm packages zero-config (no env overrides)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

from package_release import abi_version, python_version, version


def run(*args: str, env: dict[str, str] | None = None, cwd: Path) -> None:
    subprocess.run(args, cwd=cwd, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Directory containing built wheels and npm tarballs")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter used to create consumer venv")
    args = parser.parse_args()

    release = version()
    dist = args.dist.resolve()
    wheels = [p for p in dist.glob("assistvoxflow-*.whl") if not p.name.startswith("assistvoxflow_cuda-")]
    if not wheels:
        raise RuntimeError(f"No assistvoxflow platform wheel found in {dist}")
    main_wheel = next((w for w in wheels if not w.name.endswith("-py3-none-any.whl")), wheels[0])
    cuda_wheels = list(dist.glob("assistvoxflow_cuda-*.whl"))

    main_tgz = dist / f"assistvoxflow-{release}.tgz"
    plat_tgzs = list(dist.glob(f"tahsincr-assistvoxflow-[!c]*-{release}.tgz"))
    cuda_tgzs = list(dist.glob(f"tahsincr-assistvoxflow-cuda-*-{release}.tgz"))
    if not main_tgz.is_file() or not plat_tgzs:
        raise RuntimeError(f"Missing npm main/platform tarballs in {dist}")

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ASSISTVOXFLOW_LIB", "ASSISTVOXFLOW_NODE_ADDON", "GGML_BACKEND_PATH")
    }

    with tempfile.TemporaryDirectory(prefix="assistvoxflow-consumer-") as directory:
        work = Path(directory)
        venv_dir = work / "venv"
        has_host_numpy = importlib.util.find_spec("numpy") is not None
        venv.create(venv_dir, with_pip=True, system_site_packages=has_host_numpy)
        vpy = str(venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))

        if not has_host_numpy:
            run(vpy, "-m", "pip", "install", "numpy>=1.24", env=clean_env, cwd=work)

        install_wheels = [str(main_wheel)]
        if cuda_wheels:
            install_wheels.append(str(cuda_wheels[0]))
        run(vpy, "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", *install_wheels, env=clean_env, cwd=work)

        run(
            vpy,
            "-c",
            """
import sys
from importlib.metadata import version
import assistvoxflow as avf

assert avf.__version__ == version("assistvoxflow") == sys.argv[1]
assert avf.capabilities().abi_version == sys.argv[2]
assert avf.ModelRegistry().list_models("stt")
with avf.Resampler():
    pass
session = avf.VoiceSession(stt_model=None, tts_model=None, vad_model=None, audio_io=False, aec3=False, agc2=False)
session.close()
assert session.closed
""",
            python_version(release),
            abi_version(),
            env=clean_env,
            cwd=work,
        )

        node_dir = work / "node_consumer"
        node_dir.mkdir()
        # Keep npm from installing into an ancestor checkout when TMPDIR is inside it.
        (node_dir / "package.json").write_text('{"private":true}\n', encoding="utf-8")
        npm = "npm.cmd" if sys.platform == "win32" else "npm"
        tgzs = [str(main_tgz), str(plat_tgzs[0])]
        if cuda_tgzs:
            tgzs.append(str(cuda_tgzs[0]))
        run(npm, "install", "--no-audit", "--no-fund", "--offline", *tgzs, env=clean_env, cwd=node_dir)

        node = "node.exe" if sys.platform == "win32" else "node"
        run(
            node,
            "--input-type=module",
            "-e",
            """
import assert from 'node:assert/strict';
import { version, VoiceSession } from 'assistvoxflow';
import { capabilities, listDevices } from 'assistvoxflow/runtime';
import { ModelRegistry } from 'assistvoxflow/models';
import { Resampler } from 'assistvoxflow/audio';

assert.equal(version, process.argv[1]);
assert.equal(capabilities().abiVersion, process.argv[2]);
assert.ok(listDevices().length >= 1);
assert.ok(new ModelRegistry().listModels('stt').length > 0);
const resampler = new Resampler();
resampler.close();
const session = await VoiceSession.create({ sttModel: null, ttsModel: null, vadModel: null, audioIo: false, aec3: false, agc2: false });
await session.close();
assert.equal(session.closed, true);
""",
            release,
            abi_version(),
            env=clean_env,
            cwd=node_dir,
        )
    print(f"Zero-config consumer verification passed for {release}")


if __name__ == "__main__":
    main()
