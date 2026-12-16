"""Optional CUDA GGML backend locator for AssistVoxFlow."""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "1.4.0"


def backend_path() -> str | None:
    libs_dir = Path(__file__).resolve().parent / "_libs"
    candidates = (
        ("qvac-ggml-cuda.dll", "libqvac-ggml-cuda.dll", "ggml-cuda.dll", "libggml-cuda.dll")
        if sys.platform == "win32"
        else ("libqvac-ggml-cuda.so", "libggml-cuda.so")
    )
    for name in candidates:
        cand = libs_dir / name
        if cand.is_file():
            return str(cand)
    return None


__all__ = ["__version__", "backend_path"]
