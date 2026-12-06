#!/usr/bin/env python3
"""Verify the published package layout and native integration in a clean consumer directory."""

from __future__ import annotations

import argparse
import sys
import tarfile
import tempfile
from pathlib import Path

from ci_native import installed_env, run
from package_release import python_version, version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="Directory containing one native archive")
    parser.add_argument("sdk", type=Path, help="Directory containing the wheel and npm tarball")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter under test")
    args = parser.parse_args()
    release = version()
    native_archive, = args.native.glob("*.tar.gz")
    wheel, = args.sdk.resolve().glob("*.whl")
    npm_tarball, = args.sdk.resolve().glob("*.tgz")

    with tempfile.TemporaryDirectory(prefix="assistvoxflow-consumer-") as directory:
        work = Path(directory)
        with tarfile.open(native_archive) as archive:
            archive.extractall(work, filter="data")
        env = installed_env(work / f"assistvoxflow-{release}")
        consumer = work / "consumer"
        consumer.mkdir()
        npm = "npm.cmd" if sys.platform == "win32" else "npm"
        run(args.python, "-m", "pip", "install", str(wheel), cwd=consumer)
        run(npm, "install", "--no-audit", "--no-fund", str(npm_tarball), cwd=consumer)
        run(args.python, "-c", """
import sys
import ctypes
import os
from importlib.metadata import version
import assistvoxflow as avf
assert avf.__version__ == version("assistvoxflow") == sys.argv[1]
assert avf.capabilities().abi_version == sys.argv[2]
native = ctypes.CDLL(os.environ["ASSISTVOXFLOW_LIB"])
assert getattr(native, "avf_session_close", None) is None
assert native.avf_session_destroy
assert avf.ModelRegistry().list_models("stt")
with avf.Resampler():
    pass
session = avf.VoiceSession(stt_model=None, tts_model=None, vad_model=None, audio_io=False, aec3=False, agc2=False)
session.close()
assert session.closed
""", python_version(release), release.split("-", 1)[0], env=env, cwd=consumer)
        run("node", "--input-type=module", "-e", """
import assert from 'node:assert/strict';
import { version, VoiceSession } from 'assistvoxflow';
import { capabilities } from 'assistvoxflow/runtime';
import { ModelRegistry } from 'assistvoxflow/models';
import { Resampler } from 'assistvoxflow/audio';
assert.equal(version, process.argv[1]);
assert.equal(capabilities().abiVersion, version.split('-', 1)[0]);
assert.ok(new ModelRegistry().listModels('stt').length);
new Resampler().close();
const session = await VoiceSession.create({ sttModel: null, ttsModel: null, vadModel: null, audioIo: false, aec3: false, agc2: false });
await session.close();
assert.ok(session.closed);
""", release, env=env, cwd=consumer)


if __name__ == "__main__":
    main()
