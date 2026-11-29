#!/usr/bin/env python3
"""Safe staged upstream updater for AssistVoxFlow vendored dependencies."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "manifests" / "upstream.lock.json"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def sync_miniaudio(repo_dir: Path, apply: bool) -> None:
    src = repo_dir / "miniaudio.h"
    dst = ROOT / "third_party" / "miniaudio" / "miniaudio.h"
    if not src.is_file():
        raise FileNotFoundError(f"Missing miniaudio.h in {repo_dir}")
    print(f"[miniaudio] {src} -> {dst}")
    if apply:
        shutil.copy2(src, dst)


def sync_qvac_ggml(repo_dir: Path, apply: bool) -> None:
    src = repo_dir / "ggml"
    dst = ROOT / "third_party" / "qvac-ggml"
    if not src.is_dir():
        raise FileNotFoundError(f"Missing ggml/ subtree in {repo_dir}")
    print(f"[qvac-ggml] sync {src} -> {dst} (preserving vendor/vma & LICENSE)")
    if apply:
        for sub in ("cmake", "include", "src", "CMakeLists.txt", "ggml.pc.in", "ggml-vector-index.pc.in"):
            s_path = src / sub
            d_path = dst / sub
            if s_path.is_dir():
                if d_path.exists():
                    shutil.rmtree(d_path)
                shutil.copytree(s_path, d_path)
            elif s_path.is_file():
                shutil.copy2(s_path, d_path)


def sync_whisper(repo_dir: Path, apply: bool) -> None:
    dst = ROOT / "third_party" / "whisper.cpp"
    print(f"[whisper.cpp] sync core cmake/include/src -> {dst} (preserving PATCHES.md & test Silero model)")
    if apply:
        for sub in ("cmake", "include", "src", "CMakeLists.txt", "LICENSE", "AUTHORS"):
            s_path = repo_dir / sub
            d_path = dst / sub
            if s_path.is_dir():
                if d_path.exists():
                    shutil.rmtree(d_path)
                shutil.copytree(s_path, d_path)
            elif s_path.is_file():
                shutil.copy2(s_path, d_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Staged upstream synchronization helper.")
    parser.add_argument("--name", required=True, choices=["miniaudio", "qvac-ggml", "whisper.cpp"])
    parser.add_argument("--ref", default="HEAD", help="Git branch, tag, or commit SHA to fetch.")
    parser.add_argument("--apply", action="store_true", help="Apply file updates (default is dry-run).")
    args = parser.parse_args()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    entry = lock["upstreams"][args.name]
    repo_url = entry["repository"]

    with tempfile.TemporaryDirectory(prefix=f"avf_sync_{args.name}_") as tmp:
        clone_dir = Path(tmp) / "repo"
        print(f"Fetching {repo_url} ({args.ref})...")
        run(["git", "clone", "--depth", "1", repo_url, str(clone_dir)])
        if args.ref != "HEAD":
            run(["git", "fetch", "--depth", "1", "origin", args.ref], cwd=clone_dir)
            run(["git", "checkout", "FETCH_HEAD"], cwd=clone_dir)
        new_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=clone_dir, text=True).strip()
        print(f"Candidate revision: {new_sha}")

        if args.name == "miniaudio":
            sync_miniaudio(clone_dir, args.apply)
        elif args.name == "qvac-ggml":
            sync_qvac_ggml(clone_dir, args.apply)
        elif args.name == "whisper.cpp":
            sync_whisper(clone_dir, args.apply)

        if args.apply:
            if "commit" in entry:
                entry["commit"] = new_sha
            if "upstream_pin" in entry:
                entry["upstream_pin"] = new_sha[:8]
            LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
            print(f"Updated {LOCK_PATH}. Next: run tools/e2e/validation_run_all.sh")
        else:
            print("Dry-run complete. Re-run with --apply to write changes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
