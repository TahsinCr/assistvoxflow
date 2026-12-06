#!/usr/bin/env python3
"""Build version-matched SDK and native installation artifacts without publishing."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_match(relative: str, pattern: str) -> str:
    match = re.search(pattern, (ROOT / relative).read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"Could not read version from {relative}")
    return match.group(1)


def python_version(release: str) -> str:
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)(?:\.(\d+))?)?", release)
    if match is None:
        raise RuntimeError(f"Unsupported release version: {release}")
    base, stage, sequence = match.groups()
    if stage is None:
        return base
    suffix = {"alpha": "a", "beta": "b", "rc": "rc"}[stage]
    return f"{base}{suffix}{sequence or '0'}"


def version(*, published: bool = False) -> str:
    release = read_match("include/assistvoxflow/types.h", r'^#define AVF_VERSION_STRING "([^"]+)"$')
    numeric = release.split("-", 1)[0]
    pep440 = python_version(release)
    abi = ".".join(
        read_match("include/assistvoxflow/types.h", rf"^#define AVF_ABI_VERSION_{part} (\d+)$")
        for part in ("MAJOR", "MINOR", "PATCH")
    )
    versions = {
        "ABI": (abi, numeric),
        "CMake": (read_match("CMakeLists.txt", r"^project\(assistvoxflow VERSION ([\d.]+) "), numeric),
        "Python metadata": (read_match("pyproject.toml", r'^version = "([^"]+)"$'), pep440),
        "Python SDK": (read_match("bindings/python/src/__init__.py", r'^__version__(?:: str)? = "([^"]+)"$'), pep440),
    }
    latest = read_match("CHANGELOG.md", r"^## \[([0-9][^\]]*)\]")
    if published:
        versions["Changelog"] = (latest, release)
    for readme in ("README.md", "README-TR.md"):
        versions[f"{readme} release link"] = (
            read_match(readme, r"^\[version-url\]: \S+/releases/tag/v(\S+)$"), latest
        )
    for directory in ("", "tools/workbench/server/", "tools/workbench/web/"):
        metadata = directory + "package.json"
        versions[metadata] = (json.loads((ROOT / metadata).read_text(encoding="utf-8"))["version"], release)
        if directory:
            lock = directory + "package-lock.json"
            contents = json.loads((ROOT / lock).read_text(encoding="utf-8"))
            versions[lock] = (contents["version"], release)
            versions[f"{lock} root package"] = (contents["packages"][""]["version"], release)
    mismatches = {path: (actual, expected) for path, (actual, expected) in versions.items() if actual != expected}
    if mismatches:
        raise RuntimeError(f"Version mismatch (actual, expected): {mismatches}")
    return release


def run(*args: str, cwd: Path = ROOT) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def package(build: Path, output: Path, *, sdk_only: bool = False) -> None:
    release = version()
    output.mkdir(parents=True, exist_ok=True)
    catalog = (ROOT / "manifests/models.catalog.json").read_bytes()

    run(sys.executable, "-m", "build", "--outdir", str(output))
    pep440 = python_version(release)
    wheel = output / f"assistvoxflow-{pep440}-py3-none-any.whl"
    sdist = output / f"assistvoxflow-{pep440}.tar.gz"
    run(sys.executable, "-m", "twine", "check", "--strict", str(wheel), str(sdist))
    with zipfile.ZipFile(wheel) as archive:
        if archive.read("assistvoxflow/models.catalog.json") != catalog or "assistvoxflow/py.typed" not in archive.namelist():
            raise RuntimeError("Python wheel catalog or type marker is invalid")

    run("npm", "pack", "--pack-destination", str(output))
    npm = output / f"assistvoxflow-{release}.tgz"
    with tarfile.open(npm) as archive:
        pkg_file = archive.extractfile("package/package.json")
        catalog_file = archive.extractfile("package/manifests/models.catalog.json")
        if pkg_file is None or catalog_file is None or catalog_file.read() != catalog:
            raise RuntimeError("npm package catalog is invalid")
        metadata = json.load(pkg_file)
        for subpath, targets in metadata["exports"].items():
            for condition in ("import", "types"):
                if "package/" + targets[condition].removeprefix("./") not in archive.getnames():
                    raise RuntimeError(f"Missing {condition} for npm subpath {subpath}")

    artifacts = [wheel, sdist, npm]
    if not sdk_only:
        with tempfile.TemporaryDirectory(prefix="assistvoxflow-package-") as temp:
            stage = Path(temp) / f"assistvoxflow-{release}"
            run("cmake", "--install", str(build), "--prefix", str(stage))
            executables = list(stage.glob("bin/assistvoxflow")) + list(stage.glob("bin/assistvoxflow.exe"))
            if len(executables) != 1:
                raise RuntimeError("Build the native CLI before packaging")
            if not any(stage.rglob("assistvoxflow_node.node")):
                raise RuntimeError("Build the N-API addon before packaging")
            run(str(executables[0]), "info", cwd=Path(temp))
            machine = platform.machine().lower()
            system = platform.system().lower()
            native = output / f"assistvoxflow-{release}-native-{system}-{machine}.tar.gz"
            with tarfile.open(native, "w:gz") as archive:
                archive.add(stage, arcname=stage.name)
        artifacts.append(native)
    checksums = []
    for path in artifacts:
        digest = hashlib.sha256()
        with path.open("rb") as artifact:
            for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums.append(f"{digest.hexdigest()}  {path.name}\n")
    (output / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
    print(f"Verified {release} release artifacts in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-package")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--check-version", action="store_true")
    parser.add_argument("--release-tag", action="store_true", help="Require finalized release notes")
    parser.add_argument("--sdk-only", action="store_true")
    args = parser.parse_args()
    if args.check_version:
        print(version(published=args.release_tag))
    else:
        package(args.build_dir.resolve(), args.output_dir.resolve(), sdk_only=args.sdk_only)


if __name__ == "__main__":
    main()
