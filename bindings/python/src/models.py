from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ._typing import ModelKind
from ._native import AvfModelSpec, get_lib


@dataclass(frozen=True, slots=True)
class ModelSpec:
    kind: ModelKind  # "stt", "tts", "vad", "denoiser"
    name: str
    quant: str
    filename: str
    url: str
    min_vram_mb: int = 0
    min_ram_mb: int = 512
    sha256: str | None = None
    download_size_mb: float | None = None


def _load_default_catalog() -> tuple[ModelSpec, ...]:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "manifests" / "models.catalog.json",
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
            download_size_mb=item.get("download_size_mb"),
        )
        for item in payload["models"]
    )


DEFAULT_CATALOG: tuple[ModelSpec, ...] = _load_default_catalog()


def _fingerprint(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _matches_sha256(path: Path, expected: str) -> tuple[tuple[int, int, int, int, int], bool]:
    digest = hashlib.sha256()
    with path.open("rb") as model:
        before = _fingerprint(os.fstat(model.fileno()))
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
        after = _fingerprint(os.fstat(model.fileno()))
    if before != after or after != _fingerprint(path.stat()):
        raise RuntimeError(f"Model changed during verification: {path}")
    return after, digest.hexdigest() == expected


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
        self.cache_dir: Path = Path(cache_dir) if cache_dir is not None else default_dir
        self._catalog: list[ModelSpec] = list(DEFAULT_CATALOG)
        self._verified: dict[Path, tuple[tuple[int, int, int, int, int], str, bool]] = {}

    def register(self, spec: ModelSpec) -> None:
        """Add a model variant to this registry."""
        self._catalog.append(spec)

    def list_models(self, kind: ModelKind | None = None) -> list[ModelSpec]:
        """Return a snapshot of the available model variants."""
        if kind is None:
            return list(self._catalog)
        return [m for m in self._catalog if m.kind == kind]

    def recommend(self, kind: ModelKind, model: str = "auto", quant: str = "auto") -> ModelSpec:
        """Select a catalog variant using the requested model, quantization, and hardware."""
        candidates = [m for m in self._catalog if m.kind == kind]
        if not candidates:
            raise ValueError(f"Unknown model kind: {kind}")

        model_key, quant_key = model.lower(), quant.lower()
        explicit_pair = model_key not in ("", "auto") and quant_key not in ("", "auto")
        if explicit_pair:
            for candidate in candidates:
                if candidate.name.lower() == model_key and candidate.quant.lower() == quant_key:
                    return candidate
            raise ValueError(f"Unknown quant '{quant}' for {kind} model '{model}'")

        kind_map = {"stt": 0, "tts": 1, "vad": 2, "denoiser": 3}
        if kind in kind_map:
            import ctypes
            lib = get_lib()
            c_spec = AvfModelSpec()
            c_spec.struct_size = ctypes.sizeof(AvfModelSpec)
            rc = lib.avf_recommend_model(
                kind_map[kind],
                model.encode("utf-8"),
                quant.encode("utf-8"),
                ctypes.byref(c_spec),
            )
            if rc == 0:
                fn = c_spec.filename.decode("utf-8", errors="replace")
                nm = c_spec.name.decode("utf-8", errors="replace")
                qt = c_spec.quant.decode("utf-8", errors="replace")
                for c in candidates:
                    if c.filename == fn or (c.name == nm and c.quant == qt):
                        return c
                return ModelSpec(kind=kind, name=nm, quant=qt, filename=fn, url="")

        if model_key not in ("", "auto"):
            for candidate in candidates:
                if candidate.name.lower() == model_key:
                    return candidate
            raise ValueError(f"Unknown {kind} model '{model}'. Available: {[m.name for m in candidates]}")
        if quant_key not in ("", "auto"):
            raise ValueError(f"Quant '{quant}' is unavailable for the automatically selected {kind} model")
        return candidates[0]

    def resolve(
        self,
        kind: ModelKind,
        model_or_path: str | Path = "auto",
        quant: str = "auto",
        download: bool = True,
    ) -> Path:
        if isinstance(model_or_path, Path) or (
            isinstance(model_or_path, str) and model_or_path != "auto" and Path(model_or_path).exists()
        ):
            return Path(model_or_path)

        spec = self.recommend(kind, model=str(model_or_path), quant=quant)
        dest = self.cache_dir / spec.kind / spec.filename
        expected = spec.sha256.lower() if spec.sha256 else None
        invalid = None
        for cached in (self.cache_dir / spec.filename, dest):
            if not cached.is_file():
                continue
            if expected is None:
                return cached
            fingerprint = _fingerprint(cached.stat())
            entry = self._verified.get(cached)
            if entry is None or entry[:2] != (fingerprint, expected):
                fingerprint, matches = _matches_sha256(cached, expected)
                entry = (fingerprint, expected, matches)
                self._verified[cached] = entry
            if entry[2]:
                return cached
            invalid = cached
        if not download:
            if invalid is not None:
                raise RuntimeError(f"SHA-256 mismatch for cached model {invalid}")
            raise FileNotFoundError(f"Model {spec.filename} not found in {dest} and download=False")
        if spec.url.startswith("hf-whisper://"):
            raise FileNotFoundError(f"Convert {spec.url.removeprefix('hf-whisper://')} locally for {spec.filename}")

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as out:
                tmp = Path(out.name)
            urllib.request.urlretrieve(spec.url, tmp)
            if expected is not None and not _matches_sha256(tmp, expected)[1]:
                raise RuntimeError(f"SHA-256 mismatch for downloaded model {spec.filename}")
            tmp.replace(dest)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return dest


DEFAULT_REGISTRY = ModelRegistry()
