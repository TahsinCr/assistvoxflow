#!/usr/bin/env python3
"""Stage a self-contained AssistVoxFlow Rust crate with C/C++ sources for crates.io packaging."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST_DIR = ROOT / "bindings" / "rust" / "assistvoxflow"
DEFAULT_OUT = ROOT / "dist" / "crates"


def _copy_tree(src: Path, dst: Path, *, ignore: object = None) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)


def _stage_vendor(vendor_dir: Path) -> None:
    vendor_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "CMakeLists.txt", vendor_dir / "CMakeLists.txt")
    _copy_tree(ROOT / "cmake", vendor_dir / "cmake")
    _copy_tree(ROOT / "include", vendor_dir / "include")
    _copy_tree(ROOT / "src", vendor_dir / "src")
    manifests_dir = vendor_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "manifests" / "models.catalog.json", manifests_dir / "models.catalog.json")


def _patch_cargo_toml(cargo_toml: Path) -> None:
    text = cargo_toml.read_text(encoding="utf-8")
    if 'readme = "README.md"' not in text:
        text = text.replace('build = "build.rs"', 'readme = "README.md"\nbuild = "build.rs"', 1)
    if "[workspace]" not in text:
        text = text.rstrip() + "\n\n[workspace]\n"
    cargo_toml.write_text(text, encoding="utf-8")


def stage_crate(out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage = out_dir / "assistvoxflow"
    _copy_tree(RUST_DIR, stage)
    for root_file in ("README.md", "LICENSE", "COPYRIGHT", "NOTICE"):
        shutil.copy2(ROOT / root_file, stage / root_file)
    _stage_vendor(stage / "vendor")
    _patch_cargo_toml(stage / "Cargo.toml")
    return stage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--package", action="store_true", help="Run cargo package in the staged crate")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify staged crate builds cleanly via CMake without ASSISTVOXFLOW_LIB_DIR",
    )
    args = parser.parse_args()

    stage = stage_crate(args.out_dir)
    print(f"Staged Rust crate at {stage}")

    if args.package:
        cmd = [
            "cargo",
            "package",
            "--manifest-path",
            str(stage / "Cargo.toml"),
            "--allow-dirty",
        ]
        if not args.verify:
            cmd.append("--no-verify")
        subprocess.run(cmd, check=True)
        print("Created assistvoxflow .crate archive successfully.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
