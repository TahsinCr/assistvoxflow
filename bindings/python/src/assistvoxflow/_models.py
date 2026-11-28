from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ._compat import DEVICE_TYPE_NAMES
from ._native import AvfDeviceInfo, check, get_lib


@dataclass(frozen=True)
class ModelSpec:
    kind: str  # "stt", "tts", "vad", "denoiser"
    name: str
    quant: str
    filename: str
    url: str
    min_vram_mb: int = 0
    min_ram_mb: int = 512
    sha256: str | None = None


def _load_default_catalog() -> tuple[ModelSpec, ...]:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[4] / "manifests" / "models.catalog.json",
        here.parent / "models.catalog.json",
    ]
    raw_text: str | None = None
    for path in candidates:
        if path.is_file():
            raw_text = path.read_text(encoding="utf-8")
            break
    if raw_text is None:
        res = resources.files("assistvoxflow").joinpath("models.catalog.json")
        raw_text = res.read_text(encoding="utf-8")

    payload = json.loads(raw_text)
    return tuple(
        ModelSpec(
            kind=item["kind"],
            name=item["name"],
            quant=item["quant"],
            filename=item["filename"],
            url=item["url"],
            min_vram_mb=int(item.get("min_vram_mb", 0)),
            min_ram_mb=int(item.get("min_ram_mb", 512)),
            sha256=item.get("sha256"),
        )
        for item in payload["models"]
    )


DEFAULT_CATALOG: tuple[ModelSpec, ...] = _load_default_catalog()


def _system_ram_mb() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int((pages * page_size) // (1024 * 1024))
    except (ValueError, OSError, AttributeError):
        return 4096


def _hardware_profile() -> dict[str, int | str]:
    lib = get_lib()
    count = os.sysconf("SC_NPROCESSORS_ONLN") if hasattr(os, "sysconf") else (os.cpu_count() or 4)
    c_count = AvfDeviceInfo._fields_  # noqa: F841
    import ctypes
    n_dev = ctypes.c_size_t(0)
    check(lib.avf_list_devices(None, 0, ctypes.byref(n_dev)))
    devs = (AvfDeviceInfo * max(1, n_dev.value))()
    if n_dev.value > 0:
        check(lib.avf_list_devices(devs, n_dev.value, ctypes.byref(n_dev)))

    best_type = "cpu"
    best_vram_mb = 0
    for i in range(n_dev.value):
        t_name = DEVICE_TYPE_NAMES.get(devs[i].type, "cpu")
        vram_mb = int(devs[i].total_memory_bytes // (1024 * 1024))
        if t_name in ("npu", "gpu") and best_type not in ("npu", "gpu"):
            best_type = t_name
            best_vram_mb = vram_mb
        elif t_name == "igpu" and best_type == "cpu":
            best_type = t_name
            best_vram_mb = vram_mb
        elif t_name == best_type and vram_mb > best_vram_mb:
            best_vram_mb = vram_mb

    return {
        "best_device": best_type,
        "vram_mb": best_vram_mb,
        "ram_mb": _system_ram_mb(),
        "cpu_cores": int(count or 4),
    }


class ModelRegistry:
    """Hardware-aware model selector, downloader, and local cache manager."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        env_cache = os.environ.get("ASSISTVOXFLOW_CACHE")
        if env_cache:
            default_dir = Path(env_cache)
        elif (Path.cwd() / "data" / "models").is_dir():
            default_dir = Path.cwd() / "data" / "models"
        else:
            default_dir = Path.home() / ".cache" / "assistvoxflow"
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_dir
        self._catalog: list[ModelSpec] = list(DEFAULT_CATALOG)

    def register(self, spec: ModelSpec) -> None:
        self._catalog.append(spec)

    def list_models(self, kind: str | None = None) -> list[ModelSpec]:
        if kind is None:
            return list(self._catalog)
        return [m for m in self._catalog if m.kind == kind]

    def recommend(self, kind: str, model: str = "auto", quant: str = "auto") -> ModelSpec:
        candidates = [m for m in self._catalog if m.kind == kind]
        if not candidates:
            raise ValueError(f"Unknown model kind: {kind}")

        if model != "auto":
            by_name = [m for m in candidates if m.name == model]
            if not by_name:
                raise ValueError(f"Unknown {kind} model '{model}'. Available: {[m.name for m in candidates]}")
            if quant != "auto":
                by_quant = [m for m in by_name if m.quant == quant]
                if not by_quant:
                    raise ValueError(f"Quant '{quant}' not found for {model}. Available: {[m.quant for m in by_name]}")
                return by_quant[0]
            return by_name[0]

        hw = _hardware_profile()
        dev = str(hw["best_device"])
        vram_mb = int(hw["vram_mb"])
        ram_mb = int(hw["ram_mb"])

        if kind == "stt":
            if dev in ("gpu", "npu") and (vram_mb == 0 or vram_mb >= 4096):
                target_name, target_quant = "large-v3-turbo", "q5_0"
            elif dev in ("gpu", "igpu", "npu") and ram_mb >= 4096:
                target_name, target_quant = "small", "q5_1"
            elif ram_mb >= 4096:
                target_name, target_quant = "base", "q5_1"
            else:
                target_name, target_quant = "tiny", "f16"
        elif kind == "tts":
            if dev in ("gpu", "npu") and (vram_mb == 0 or vram_mb >= 2048):
                target_name, target_quant = "supertonic-3", "f16"
            else:
                target_name, target_quant = "supertonic-3", "q8_0"
        elif kind == "vad":
            target_name, target_quant = "silero-v6.2.0", "f32"
        elif kind == "denoiser":
            target_name, target_quant = "gtcrn-streaming", "f32"
        else:
            return candidates[0]

        for c in candidates:
            if c.name == target_name and (quant == "auto" and c.quant == target_quant or c.quant == quant):
                return c
        return candidates[0]

    def resolve(
        self,
        kind: str,
        model_or_path: str | Path = "auto",
        quant: str = "auto",
        download: bool = True,
    ) -> Path:
        if isinstance(model_or_path, Path) or (
            isinstance(model_or_path, str) and model_or_path != "auto" and Path(model_or_path).exists()
        ):
            return Path(model_or_path)

        spec = self.recommend(kind, model=str(model_or_path), quant=quant)
        flat = self.cache_dir / spec.filename
        if flat.is_file():
            return flat
        dest = self.cache_dir / spec.kind / spec.filename
        if dest.is_file():
            return dest
        if not download:
            raise FileNotFoundError(f"Model {spec.filename} not found in {dest} and download=False")

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        urllib.request.urlretrieve(spec.url, tmp)
        if spec.sha256:
            h = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if h.lower() != spec.sha256.lower():
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {spec.filename}: got {h}, expected {spec.sha256}")
        tmp.replace(dest)
        return dest
