#!/usr/bin/env python3
"""Check pinned revisions in manifests/upstream.lock.json against upstream remotes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "manifests" / "upstream.lock.json"


def git_ls_remote_head(repo_url: str, ref: str = "HEAD") -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "ls-remote", repo_url, ref],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        if not out:
            return None
        return out.split()[0]
    except (subprocess.SubprocessError, OSError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check AssistVoxFlow upstream revisions.")
    parser.add_argument("--offline", action="store_true", help="Print pinned manifest without querying remotes.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    upstreams: dict[str, dict] = lock.get("upstreams", {})
    rows: list[dict[str, str]] = []

    for name, info in upstreams.items():
        pinned = str(info.get("commit") or info.get("upstream_pin") or info.get("version") or "unknown")
        repo = str(info.get("repository", ""))
        latest = "offline"
        status = "pinned"
        if not args.offline and repo.startswith("http"):
            head_sha = git_ls_remote_head(repo, "HEAD")
            if head_sha is None:
                latest = "unreachable"
                status = "check_failed"
            else:
                latest = head_sha[:12]
                status = "up_to_date" if head_sha.startswith(pinned) or pinned.startswith(head_sha[:7]) else "update_available"

        rows.append({
            "name": name,
            "pinned": pinned[:12],
            "version": str(info.get("version", "-")),
            "latest": latest,
            "status": status,
            "target_path": str(info.get("target_path", "-")),
        })

    if args.as_json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'UPSTREAM':<26} {'VERSION':<10} {'PINNED':<14} {'REMOTE HEAD':<14} {'STATUS':<18} TARGET")
        print("-" * 105)
        for r in rows:
            print(
                f"{r['name']:<26} {r['version']:<10} {r['pinned']:<14} "
                f"{r['latest']:<14} {r['status']:<18} {r['target_path']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
