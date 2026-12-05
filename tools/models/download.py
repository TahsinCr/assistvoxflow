#!/usr/bin/env python3
"""Download AssistVoxFlow models from manifests/models.catalog.json into data/models/."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "manifests" / "models.catalog.json"
DEFAULT_OUT = ROOT / "data" / "models"

PROFILES = {
    "quick": [
        "ggml-small-q5_1.bin",
        "ggml-silero-v6.2.0.bin",
        "supertonic-3-q8_0.gguf",
        "gtcrn_streaming.safetensors",
    ],
    "full": [
        "ggml-small-q5_1.bin",
        "ggml-large-v3-turbo-q5_0.bin",
        "ggml-silero-v6.2.0.bin",
        "supertonic-3-q8_0.gguf",
        "supertonic-3-f16.gguf",
        "gtcrn_streaming.safetensors",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            print(f"[RE-DOWNLOAD] {dest.name} sha256 mismatch", flush=True)
        else:
            mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {dest.name} ({mb:.2f} MB, sha256={digest[:12]}...)", flush=True)
            return

    if url.startswith("hf-whisper://"):
        raise RuntimeError(f"Convert {url.removeprefix('hf-whisper://')} locally for {dest.name}")

    req = urllib.request.Request(url, headers={"User-Agent": "AssistVoxFlow-Downloader/0.1"})
    print(f"[GET ] {dest.name} <- {url}", flush=True)
    tmp = None
    sha256 = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tempfile.NamedTemporaryFile(
            dir=dest.parent, suffix=".part", delete=False
        ) as out:
            tmp = Path(out.name)
            content_length = resp.headers.get("Content-Length")
            total = int(content_length) if content_length is not None else None
            done = 0
            last_pct = -10
            for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                out.write(chunk)
                sha256.update(chunk)
                done += len(chunk)
                if total is not None and total > 0:
                    pct = (done * 100) // total
                    if pct >= last_pct + 20 or done == total:
                        print(f"       {dest.name}: {pct}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)", flush=True)
                        last_pct = pct
            if total is not None and done != total:
                raise RuntimeError(f"Incomplete download for {dest.name}: received {done} of {total} bytes")
        digest = sha256.hexdigest()
        if expected_sha256 and digest != expected_sha256.lower():
            raise RuntimeError(f"SHA256 mismatch for {dest.name}: {digest} != {expected_sha256}")
        tmp.replace(dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(f"[OK  ] {dest.name} (sha256={digest[:12]}...)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download AssistVoxFlow models into shared data/models/")
    parser.add_argument("--profile", choices=sorted(PROFILES.keys()), default="full",
                        help="Model set to download (default: full)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"Output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Optional specific filenames to download")
    args = parser.parse_args()

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["models"]
    by_name = {m["filename"]: m for m in catalog}
    targets = args.only if args.only else PROFILES[args.profile]

    for fn in targets:
        if fn not in by_name:
            print(f"[ERR ] Unknown model filename in catalog: {fn}", file=sys.stderr)
            return 2
        spec = by_name[fn]
        download_file(spec["url"], args.out / fn, spec.get("sha256"))

    print(f"All requested models ready in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
