#!/usr/bin/env python3
"""Build version-matched SDK, platform Python wheels, npm optional packages, and native archives."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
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


def normalized_machine(raw: str | None = None) -> str:
    m = (raw or platform.machine()).lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(m, m)


def npm_platform_tuple() -> tuple[str, str]:
    sys_map = {"Linux": "linux", "Windows": "win32", "Darwin": "darwin"}
    arch_map = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
    p = sys_map.get(platform.system(), platform.system().lower())
    a = arch_map.get(platform.machine().lower(), platform.machine().lower())
    return p, a


def wheel_platform_tag() -> str:
    sys_name = platform.system()
    mach = normalized_machine()
    if sys_name == "Linux":
        return f"manylinux_2_28_{mach}"
    if sys_name == "Windows":
        return "win_amd64" if mach == "x86_64" else "win_arm64"
    if sys_name == "Darwin":
        return "macosx_14_0_arm64" if mach == "arm64" else f"macosx_13_0_{mach}"
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def abi_version() -> str:
    return ".".join(
        read_match("include/assistvoxflow/types.h", rf"^#define AVF_ABI_VERSION_{part} (\d+)$")
        for part in ("MAJOR", "MINOR", "PATCH")
    )


def version(*, published: bool = False) -> str:
    release = read_match("include/assistvoxflow/types.h", r'^#define AVF_VERSION_STRING "([^"]+)"$')
    numeric = release.split("-", 1)[0]
    pep440 = python_version(release)
    abi = abi_version()
    pkg_json = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    versions = {
        "Rust ABI": (".".join(
            read_match("bindings/rust/assistvoxflow/sys.rs", rf"^pub const AVF_ABI_VERSION_{part}: u32 = (\d+);$")
            for part in ("MAJOR", "MINOR", "PATCH")
        ), abi),
        "CMake": (read_match("CMakeLists.txt", r"^project\(assistvoxflow VERSION ([\d.]+) "), numeric),
        "Python metadata": (read_match("pyproject.toml", r'^version = "([^"]+)"$'), pep440),
        "CUDA metadata": (read_match("packaging/python-cuda/pyproject.toml", r'^version = "([^"]+)"$'), pep440),
        "Python SDK": (read_match("bindings/python/src/__init__.py", r'^__version__(?:: str)? = "([^"]+)"$'), pep440),
        "CUDA SDK": (
            read_match("packaging/python-cuda/src/assistvoxflow_cuda/__init__.py", r'^__version__(?:: str)? = "([^"]+)"$'),
            pep440,
        ),
        "package.json": (pkg_json["version"], release),
        "Rust crate": (read_match("bindings/rust/assistvoxflow/Cargo.toml", r'^version = "([^"]+)"$'), release),
        "Rust CUDA crate": (read_match("bindings/rust/assistvoxflow-cuda/Cargo.toml", r'^version = "([^"]+)"$'), release),
    }
    for opt_pkg, opt_ver in pkg_json.get("optionalDependencies", {}).items():
        versions[f"npm optDep {opt_pkg}"] = (opt_ver, release)
    latest = read_match("CHANGELOG.md", r"^## \[([0-9][^\]]*)\]")
    if published:
        versions["Changelog"] = (latest, release)
    for readme in ("README.md", "README-TR.md"):
        versions[f"{readme} release link"] = (
            read_match(readme, r"^\[version-url\]: \S+/releases/tag/v(\S+)$"),
            latest,
        )
    mismatches = {path: (actual, expected) for path, (actual, expected) in versions.items() if actual != expected}
    if mismatches:
        raise RuntimeError(f"Version mismatch (actual, expected): {mismatches}")
    return release


def run(*args: str, cwd: Path = ROOT) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def _strip_if_elf(path: Path) -> None:
    if platform.system() != "Linux":
        return
    strip_bin = shutil.which("strip")
    if not strip_bin:
        return
    args = [strip_bin]
    if ".so" in path.suffixes:
        args.append("--strip-unneeded")
    args.append(str(path))
    subprocess.run(args, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _copy_deref(src: Path, dst: Path, *, strip_binary: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.resolve(), dst)
    if strip_binary:
        _strip_if_elf(dst)


def _repack_platform_wheel(
    pure_wheel: Path,
    out_dir: Path,
    plat_tag: str,
    extra_files: list[tuple[str, Path]],
) -> Path:
    stem_parts = pure_wheel.stem.split("-")
    stem_parts[-1] = plat_tag
    target_wheel = out_dir / ("-".join(stem_parts) + ".whl")
    dist_info_prefix = f"{stem_parts[0]}-{stem_parts[1]}.dist-info/"
    wheel_meta_name = dist_info_prefix + "WHEEL"
    record_name = dist_info_prefix + "RECORD"

    entries: dict[str, tuple[bytes, int]] = {}
    with zipfile.ZipFile(pure_wheel, "r") as zin:
        for info in zin.infolist():
            if info.is_dir() or info.filename == record_name:
                continue
            data = zin.read(info.filename)
            if info.filename == wheel_meta_name:
                lines = []
                for line in data.decode("utf-8").splitlines():
                    if line.startswith("Root-Is-Purelib:"):
                        lines.append("Root-Is-Purelib: false")
                    elif line.startswith("Tag:"):
                        lines.append(f"Tag: py3-none-{plat_tag}")
                    else:
                        lines.append(line)
                entries[info.filename] = (("\n".join(lines) + "\n").encode("utf-8"), 0o644)
            else:
                mode = (info.external_attr >> 16) or 0o644
                entries[info.filename] = (data, mode)

    for rel_arc, src_path in extra_files:
        data = src_path.read_bytes()
        mode = 0o755 if os.access(src_path, os.X_OK) or src_path.suffix in (".so", ".dylib", ".dll") else 0o644
        entries[rel_arc] = (data, mode)

    record_buf = io.StringIO()
    writer = csv.writer(record_buf, lineterminator="\n")
    with zipfile.ZipFile(target_wheel, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for arcname, (data, mode) in sorted(entries.items()):
            zi = zipfile.ZipInfo(arcname)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (mode & 0xFFFF) << 16
            zout.writestr(zi, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            writer.writerow([arcname, f"sha256={digest}", str(len(data))])
        writer.writerow([record_name, "", ""])
        zout.writestr(record_name, record_buf.getvalue().encode("utf-8"))

    if importlib.util.find_spec("twine") is not None:
        run(sys.executable, "-m", "twine", "check", "--strict", str(target_wheel))
    return target_wheel


def _collect_shared_libs(stage: Path, *, include_cuda: bool, exclude_cuda: bool) -> list[Path]:
    found: list[Path] = []
    seen_targets: set[Path] = set()
    seen_names: set[str] = set()
    candidates: list[Path] = []
    for folder in (stage / "lib", stage / "bin"):
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir()):
            name = item.name
            is_lib = (
                ".so" in item.suffixes
                or name.endswith((".dylib", ".dll"))
            ) and "assistvoxflow_node" not in name
            if not is_lib:
                continue
            is_cuda = "ggml-cuda" in name
            if exclude_cuda and is_cuda:
                continue
            if include_cuda and not is_cuda:
                continue
            candidates.append(item)

    def _sort_key(p: Path) -> tuple[int, str]:
        if re.search(r"(\.so\.\d+(?:\.\d+)?|[^.\d]\.\d+(?:\.\d+)?\.dylib)$", p.name):
            return (0, p.name)
        if re.search(r"(\.so\.\d+\.\d+\.\d+|[^.\d]\.\d+\.\d+\.\d+\.dylib)$", p.name):
            return (2, p.name)
        if p.name.endswith(".so") or p.name.endswith(".dylib") or p.name.endswith(".dll"):
            return (1, p.name)
        return (2, p.name)

    for item in sorted(candidates, key=_sort_key):
        resolved = item.resolve()
        if resolved in seen_targets and not item.name.startswith("libassistvoxflow."):
            continue
        if re.search(r"(\.so\.\d+\.\d+\.\d+|[^.\d]\.\d+\.\d+\.\d+\.dylib)$", item.name) and resolved in seen_targets:
            continue
        if item.name not in seen_names:
            seen_names.add(item.name)
            seen_targets.add(resolved)
            found.append(item)
    return found


def _npm_pack_dir(src_dir: Path, output: Path) -> Path:
    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    before = set(output.glob("*.tgz"))
    run(npm_cmd, "pack", "--pack-destination", str(output), cwd=src_dir)
    created = set(output.glob("*.tgz")) - before
    if len(created) != 1:
        raise RuntimeError(f"Expected single npm tarball in {output}, got {sorted(p.name for p in created)}")
    return next(iter(created))


def _find_cuda_libs(root_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen_targets: set[Path] = set()
    seen_names: set[str] = set()
    candidates: list[Path] = []
    for base in (root_dir / "bin", root_dir / "lib", root_dir):
        if base.is_dir():
            for p in sorted(base.rglob("*ggml-cuda*")):
                if p.is_file() and (".so" in p.suffixes or p.name.endswith((".dylib", ".dll"))):
                    candidates.append(p)
    for item in candidates:
        resolved = item.resolve()
        if resolved in seen_targets or item.name in seen_names:
            continue
        seen_names.add(item.name)
        seen_targets.add(resolved)
        found.append(item)
    return found


def _build_npm_platform_pkg(
    stage: Path,
    output: Path,
    release: str,
    pkg_suffix: str,
    *,
    cuda_only: bool = False,
    cuda_libs: list[Path] | None = None,
) -> Path:
    npm_os, npm_arch = npm_platform_tuple()
    pkg_name = f"@tahsincr/{pkg_suffix}-{npm_os}-{npm_arch}"
    with tempfile.TemporaryDirectory(prefix="avf-npm-plat-") as tmp:
        pkg_dir = Path(tmp) / "pkg"
        pkg_dir.mkdir()
        if cuda_only:
            files_list = ["lib/*", "bin/*", "LICENSE", "NOTICE", "COPYRIGHT"]
            libs = cuda_libs if cuda_libs is not None else _collect_shared_libs(stage, include_cuda=True, exclude_cuda=False)
            if not libs:
                raise RuntimeError("No ggml-cuda backend found in stage for CUDA npm package")
            sub = "bin" if npm_os == "win32" else "lib"
            for lib_path in libs:
                _copy_deref(lib_path, pkg_dir / sub / lib_path.name, strip_binary=True)
            main_entry = f"./{sub}/{libs[0].name}"
        else:
            files_list = ["lib/**/*", "bin/*", "LICENSE", "NOTICE", "COPYRIGHT"]
            for lib_path in _collect_shared_libs(stage, include_cuda=False, exclude_cuda=True):
                sub = "bin" if lib_path.suffix == ".dll" else "lib"
                _copy_deref(lib_path, pkg_dir / sub / lib_path.name, strip_binary=True)
            addons = list(stage.rglob("assistvoxflow_node.node"))
            if len(addons) != 1:
                raise RuntimeError(f"Expected one assistvoxflow_node.node in {stage}, found {len(addons)}")
            addon_rel = "bin/assistvoxflow_node.node" if npm_os == "win32" else "lib/assistvoxflow/assistvoxflow_node.node"
            _copy_deref(addons[0], pkg_dir / addon_rel, strip_binary=True)
            for exe in ("assistvoxflow", "assistvoxflow.exe"):
                cand = stage / "bin" / exe
                if cand.is_file():
                    _copy_deref(cand, pkg_dir / "bin" / exe, strip_binary=True)
            main_entry = f"./{addon_rel}"

        for doc in ("LICENSE", "NOTICE", "COPYRIGHT"):
            shutil.copy2(ROOT / doc, pkg_dir / doc)

        meta = {
            "name": pkg_name,
            "version": release,
            "description": f"Native binaries for {pkg_name}",
            "license": "GPL-3.0-only",
            "os": [npm_os],
            "cpu": [npm_arch],
            "main": main_entry,
            "files": files_list,
            "repository": {
                "type": "git",
                "url": "https://github.com/TahsinCr/assistvoxflow.git",
            },
        }
        (pkg_dir / "package.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return _npm_pack_dir(pkg_dir, output)


def package(
    build: Path,
    output: Path,
    *,
    sdk_only: bool = False,
    cuda_only: bool = False,
    cuda_build: Path | None = None,
    backend_label: str | None = None,
) -> None:
    release = version()
    output.mkdir(parents=True, exist_ok=True)
    if cuda_only:
        plat_tag = wheel_platform_tag()
        cuda_root = cuda_build if cuda_build is not None else build
        cuda_libs = _find_cuda_libs(cuda_root)
        if not cuda_libs:
            raise RuntimeError(f"No ggml-cuda backend found in {cuda_root} for CUDA packaging")
        with tempfile.TemporaryDirectory(prefix="assistvoxflow-cuda-pkg-") as temp:
            cuda_build_cmd = [sys.executable, "-I", "-m", "build", "--wheel", "--outdir", str(temp)]
            if importlib.util.find_spec("wheel") is None:
                cuda_build_cmd.insert(5, "--no-isolation")
            run(*cuda_build_cmd, cwd=ROOT / "packaging" / "python-cuda")
            cuda_pure = next(Path(temp).glob("assistvoxflow_cuda-*.whl"))
            cuda_extra: list[tuple[str, Path]] = []
            wheel_stage = Path(temp) / "wheel_stage"
            for lib_path in cuda_libs:
                dst = wheel_stage / "cuda_libs" / lib_path.name
                _copy_deref(lib_path, dst, strip_binary=True)
                cuda_extra.append((f"assistvoxflow_cuda/_libs/{lib_path.name}", dst))
            cuda_wheel = _repack_platform_wheel(cuda_pure, output, plat_tag, cuda_extra)
            npm_cuda = _build_npm_platform_pkg(
                cuda_root, output, release, "assistvoxflow-cuda", cuda_only=True, cuda_libs=cuda_libs
            )
        artifacts = [cuda_wheel, npm_cuda]
        checksums = []
        for path in artifacts:
            digest = hashlib.sha256()
            with path.open("rb") as artifact:
                for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                    digest.update(chunk)
            checksums.append(f"{digest.hexdigest()}  {path.name}\n")
        (output / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
        print(f"Verified {release} CUDA artifacts in {output}")
        return
    catalog = (ROOT / "manifests/models.catalog.json").read_bytes()

    build_cmd = [sys.executable, "-I", "-m", "build", "--outdir", str(output)]
    if importlib.util.find_spec("wheel") is None:
        build_cmd.insert(4, "--no-isolation")
    run(*build_cmd)
    pep440 = python_version(release)
    pure_wheel = output / f"assistvoxflow-{pep440}-py3-none-any.whl"
    sdist = output / f"assistvoxflow-{pep440}.tar.gz"
    if importlib.util.find_spec("twine") is not None:
        run(sys.executable, "-m", "twine", "check", "--strict", str(pure_wheel), str(sdist))
    with zipfile.ZipFile(pure_wheel) as archive:
        if archive.read("assistvoxflow/models.catalog.json") != catalog or "assistvoxflow/py.typed" not in archive.namelist():
            raise RuntimeError("Python wheel catalog or type marker is invalid")

    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    run(npm_cmd, "pack", "--pack-destination", str(output))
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

    artifacts = [sdist, npm]
    if sdk_only:
        artifacts.insert(0, pure_wheel)
    else:
        plat_tag = wheel_platform_tag()
        with tempfile.TemporaryDirectory(prefix="assistvoxflow-package-") as temp:
            stage = Path(temp) / f"assistvoxflow-{release}"
            run("cmake", "--install", str(build), "--config", "Release", "--prefix", str(stage))
            executables = list(stage.glob("bin/assistvoxflow")) + list(stage.glob("bin/assistvoxflow.exe"))
            if len(executables) != 1:
                raise RuntimeError("Build the native CLI before packaging")
            if not any(stage.rglob("assistvoxflow_node.node")):
                raise RuntimeError("Build the N-API addon before packaging")
            run(str(executables[0]), "info", cwd=Path(temp))

            wheel_stage = Path(temp) / "wheel_stage"
            extra_files: list[tuple[str, Path]] = []
            for lib_path in _collect_shared_libs(stage, include_cuda=False, exclude_cuda=True):
                dst = wheel_stage / "_libs" / lib_path.name
                _copy_deref(lib_path, dst, strip_binary=True)
                extra_files.append((f"assistvoxflow/_libs/{lib_path.name}", dst))
            for exe in ("assistvoxflow", "assistvoxflow.exe"):
                cand = stage / "bin" / exe
                if cand.is_file():
                    dst = wheel_stage / "_bin" / exe
                    _copy_deref(cand, dst, strip_binary=True)
                    extra_files.append((f"assistvoxflow/_bin/{exe}", dst))
            plat_wheel = _repack_platform_wheel(pure_wheel, output, plat_tag, extra_files)
            pure_wheel.unlink(missing_ok=True)
            artifacts.insert(0, plat_wheel)

            npm_plat = _build_npm_platform_pkg(stage, output, release, "assistvoxflow", cuda_only=False)
            artifacts.append(npm_plat)

            cuda_libs = _find_cuda_libs(cuda_build) if cuda_build is not None else _collect_shared_libs(
                stage, include_cuda=True, exclude_cuda=False
            )
            if cuda_libs:
                cuda_build_cmd = [sys.executable, "-I", "-m", "build", "--wheel", "--outdir", str(temp)]
                if importlib.util.find_spec("wheel") is None:
                    cuda_build_cmd.insert(5, "--no-isolation")
                run(*cuda_build_cmd, cwd=ROOT / "packaging" / "python-cuda")
                cuda_pure = next(Path(temp).glob("assistvoxflow_cuda-*.whl"))
                cuda_extra: list[tuple[str, Path]] = []
                for lib_path in cuda_libs:
                    dst = wheel_stage / "cuda_libs" / lib_path.name
                    _copy_deref(lib_path, dst, strip_binary=True)
                    cuda_extra.append((f"assistvoxflow_cuda/_libs/{lib_path.name}", dst))
                cuda_wheel = _repack_platform_wheel(cuda_pure, output, plat_tag, cuda_extra)
                artifacts.append(cuda_wheel)
                npm_cuda = _build_npm_platform_pkg(
                    stage, output, release, "assistvoxflow-cuda", cuda_only=True, cuda_libs=cuda_libs
                )
                artifacts.append(npm_cuda)

            machine = normalized_machine()
            system = platform.system().lower()
            suffix = f"-{backend_label}" if backend_label else ""
            native = output / f"assistvoxflow-{release}-native-{system}-{machine}{suffix}.tar.gz"
            with tarfile.open(native, "w:gz", compresslevel=6) as archive:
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
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-package-vulkan")
    parser.add_argument("--cuda-build-dir", type=Path, help="Optional CUDA build dir providing libggml-cuda")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--backend-label", default="")
    parser.add_argument("--check-version", action="store_true")
    parser.add_argument("--release-tag", action="store_true", help="Require finalized release notes")
    parser.add_argument("--sdk-only", action="store_true")
    parser.add_argument("--cuda-only", action="store_true", help="Package only CUDA plugin wheel and npm tarball")
    args = parser.parse_args()
    if args.check_version:
        print(version(published=args.release_tag))
    else:
        package(
            args.build_dir.resolve(),
            args.output_dir.resolve(),
            sdk_only=args.sdk_only,
            cuda_only=args.cuda_only,
            cuda_build=args.cuda_build_dir.resolve() if args.cuda_build_dir else None,
            backend_label=args.backend_label or None,
        )


if __name__ == "__main__":
    main()
