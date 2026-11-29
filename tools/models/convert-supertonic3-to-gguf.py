#!/usr/bin/env python3
"""Optimized Supertonic 3 GGUF converter & re-quantizer (F32 / F16 / Q8_0).

Fixes the F32 fallback bug for non-32-aligned Conv1D kernels in Q8_0 mode by:
  - Keeping 1D / tiny (<256) norm, bias, and scalar tensors in F32 for parity
  - Quantizing 2D+ tensors with innermost dim % 32 == 0 to true GGML Q8_0 (34B/32)
  - Storing 2D+ Conv1D tensors (e.g. K=3,5,7,11) as F16 instead of falling back to F32

Supports both:
  1) Fast zero-dependency re-quantization from an existing Supertonic GGUF:
       python3 tools/models/convert-supertonic3-to-gguf.py \\
         --from-gguf data/models/supertonic-3-f32.gguf --ftype q8_0 \\
         --out data/models/supertonic-3-q8_0.gguf --validate
  2) Direct ONNX -> GGUF conversion (requires `onnx` and optionally `huggingface_hub`):
       python3 tools/models/convert-supertonic3-to-gguf.py \\
         --onnx-dir /path/to/supertonic-3/onnx --ftype q8_0 \\
         --out data/models/supertonic-3-q8_0.gguf --validate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF value types
GV_UINT8 = 0
GV_INT8 = 1
GV_UINT16 = 2
GV_INT16 = 3
GV_UINT32 = 4
GV_INT32 = 5
GV_FLOAT32 = 6
GV_BOOL = 7
GV_STRING = 8
GV_ARRAY = 9
GV_UINT64 = 10
GV_INT64 = 11
GV_FLOAT64 = 12

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27

GGML_TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_I32: "I32",
    GGML_TYPE_I64: "I64",
}

Q8_0_BLOCK_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
QK8_0 = 32


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Vectorized GGML Q8_0 block quantization (32 weights -> float16 scale + 32 int8)."""
    if arr.shape[-1] % QK8_0 != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} is not divisible by {QK8_0}")
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.round(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    out = np.empty(blocks.shape[0], dtype=Q8_0_BLOCK_DTYPE)
    out["d"] = scales_f16
    out["qs"] = qs
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q8_0 bytes back to float32."""
    blocks = np.frombuffer(raw, dtype=Q8_0_BLOCK_DTYPE)
    f32 = blocks["d"].astype(np.float32)[:, None] * blocks["qs"].astype(np.float32)
    return f32.reshape(shape)


def prepare_weight_tensor(
    arr: np.ndarray, ftype: str
) -> tuple[bytes, int, str]:
    """Convert weight array to target storage bytes, GGML type ID, and dtype label."""
    if arr.dtype == np.int32:
        raw = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        return raw, GGML_TYPE_I32, "int32"
    if arr.dtype == np.int64:
        raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        return raw, GGML_TYPE_I64, "int64"

    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if ftype == "f32" or not np.issubdtype(arr.dtype, np.floating):
        return f32.tobytes(), GGML_TYPE_F32, "float32"

    # Keep 1D and small (<256) norm/bias/scalar tensors in F32 for full numerical parity.
    if f32.ndim < 2 or f32.size < 256:
        return f32.tobytes(), GGML_TYPE_F32, "float32"

    if ftype == "f16":
        f16 = np.ascontiguousarray(f32, dtype="<f2")
        return f16.tobytes(), GGML_TYPE_F16, "float16"

    if ftype == "q8_0":
        if f32.shape[-1] % QK8_0 == 0:
            return quantize_q8_0(f32), GGML_TYPE_Q8_0, "Q8_0"
        # Conv1D kernels (K=1,3,5,7,11) aren't divisible by 32; use F16 instead of F32!
        f16 = np.ascontiguousarray(f32, dtype="<f2")
        return f16.tobytes(), GGML_TYPE_F16, "float16"

    raise ValueError(f"Unsupported ftype: {ftype}")


# ---------------------------------------------------------------------------
# Minimal Zero-Dependency GGUF v3 Reader & Writer
# ---------------------------------------------------------------------------

_SCALAR_STRUCT = {
    GV_UINT8: struct.Struct("<B"),
    GV_INT8: struct.Struct("<b"),
    GV_UINT16: struct.Struct("<H"),
    GV_INT16: struct.Struct("<h"),
    GV_UINT32: struct.Struct("<I"),
    GV_INT32: struct.Struct("<i"),
    GV_FLOAT32: struct.Struct("<f"),
    GV_BOOL: struct.Struct("<?"),
    GV_UINT64: struct.Struct("<Q"),
    GV_INT64: struct.Struct("<q"),
    GV_FLOAT64: struct.Struct("<d"),
}


def _read_str(fh: Any) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n).decode("utf-8")


def _read_kv_val(fh: Any, vtype: int) -> Any:
    if vtype == GV_STRING:
        return _read_str(fh)
    if vtype == GV_ARRAY:
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        return (elem_type, [_read_kv_val(fh, elem_type) for _ in range(count)])
    st = _SCALAR_STRUCT.get(vtype)
    if st is None:
        raise ValueError(f"Unsupported GGUF KV type: {vtype}")
    return st.unpack(fh.read(st.size))[0]


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _write_kv_val(buf: bytearray, vtype: int, val: Any) -> None:
    if vtype == GV_STRING:
        _write_str(buf, str(val))
    elif vtype == GV_ARRAY:
        elem_type, items = val
        buf.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            _write_kv_val(buf, elem_type, item)
    else:
        buf.extend(_SCALAR_STRUCT[vtype].pack(val))


def _tensor_nbytes(ggml_type: int, ne: tuple[int, ...]) -> int:
    numel = 1
    for d in ne:
        numel *= d
    if ggml_type == GGML_TYPE_F32 or ggml_type == GGML_TYPE_I32:
        return numel * 4
    if ggml_type == GGML_TYPE_I64:
        return numel * 8
    if ggml_type == GGML_TYPE_F16:
        return numel * 2
    if ggml_type == GGML_TYPE_Q8_0:
        assert numel % QK8_0 == 0
        return (numel // QK8_0) * 34
    raise ValueError(f"Unsupported GGML tensor type: {ggml_type}")


def read_gguf(path: Path) -> tuple[list[tuple[str, int, Any]], list[dict[str, Any]], int]:
    """Read a GGUF v3 file -> (metadata_kvs, tensor_records, data_start_offset)."""
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if version < 2:
            raise ValueError(f"Unsupported GGUF version: {version}")

        kvs: list[tuple[str, int, Any]] = []
        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = _read_str(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            val = _read_kv_val(fh, vtype)
            if key == "general.alignment":
                alignment = int(val)
            kvs.append((key, vtype, val))

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_str(fh)
            (n_dims,) = struct.unpack("<I", fh.read(4))
            ne = struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", fh.read(12))
            tensors.append({
                "name": name,
                "ne": ne,  # GGML order (innermost first)
                "type": ggml_type,
                "offset": offset,
                "nbytes": _tensor_nbytes(ggml_type, ne),
            })

        pos = fh.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        return kvs, tensors, data_start


def write_gguf(
    out_path: Path,
    kvs: list[tuple[str, int, Any]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> None:
    """Write GGUF v3 file with 32-byte aligned tensor data."""
    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))

    for key, vtype, val in kvs:
        _write_str(hdr, key)
        hdr.extend(struct.pack("<I", vtype))
        _write_kv_val(hdr, vtype, val)

    offset = 0
    for name, ne, ggml_type, raw in tensors:
        _write_str(hdr, name)
        hdr.extend(struct.pack("<I", len(ne)))
        hdr.extend(struct.pack(f"<{len(ne)}Q", *ne))
        hdr.extend(struct.pack("<IQ", ggml_type, offset))
        aligned_len = ((len(raw) + alignment - 1) // alignment) * alignment
        offset += aligned_len

    pad_hdr = ((len(hdr) + alignment - 1) // alignment) * alignment - len(hdr)
    if pad_hdr > 0:
        hdr.extend(b"\x00" * pad_hdr)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp_path.open("wb") as fh:
        fh.write(hdr)
        for _name, _ne, _ggml_type, raw in tensors:
            fh.write(raw)
            pad = ((len(raw) + alignment - 1) // alignment) * alignment - len(raw)
            if pad > 0:
                fh.write(b"\x00" * pad)
    tmp_path.replace(out_path)


def requantize_from_gguf(src_path: Path, out_path: Path, ftype: str, validate: bool) -> int:
    kvs, src_tensors, data_start = read_gguf(src_path)
    out_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    dtype_labels: list[str] = []
    hashes: list[str] = []
    stats = {GGML_TYPE_F32: 0, GGML_TYPE_F16: 0, GGML_TYPE_Q8_0: 0, GGML_TYPE_I32: 0, GGML_TYPE_I64: 0}

    with src_path.open("rb") as fh:
        for rec in src_tensors:
            fh.seek(data_start + rec["offset"])
            raw_in = fh.read(rec["nbytes"])
            name = rec["name"]
            ne = rec["ne"]
            # GGML ne is [innermost, ..., outermost]; NumPy shape is reversed.
            np_shape = tuple(reversed(ne))
            src_type = rec["type"]

            # Keep unicode_indexer & voices untouched (F32 / I32)
            if name == "supertonic/unicode_indexer" or name.startswith("supertonic/voices/"):
                out_tensors.append((name, ne, src_type, raw_in))
                stats[src_type] = stats.get(src_type, 0) + 1
                continue

            if src_type == GGML_TYPE_I32:
                arr = np.frombuffer(raw_in, dtype="<i4").reshape(np_shape)
            elif src_type == GGML_TYPE_I64:
                arr = np.frombuffer(raw_in, dtype="<i8").reshape(np_shape)
            elif src_type == GGML_TYPE_F32:
                arr = np.frombuffer(raw_in, dtype="<f4").reshape(np_shape)
            elif src_type == GGML_TYPE_F16:
                arr = np.frombuffer(raw_in, dtype="<f2").astype(np.float32).reshape(np_shape)
            elif src_type == GGML_TYPE_Q8_0:
                arr = dequantize_q8_0(raw_in, np_shape)
            else:
                raise ValueError(f"Unsupported source tensor type {src_type} for {name}")

            raw_out, dst_type, label = prepare_weight_tensor(arr, ftype)
            out_tensors.append((name, ne, dst_type, raw_out))
            stats[dst_type] = stats.get(dst_type, 0) + 1
            dtype_labels.append(label)
            hashes.append(hashlib.sha256(raw_out).hexdigest())

    new_kvs: list[tuple[str, int, Any]] = []
    for key, vtype, val in kvs:
        if key == "supertonic.ftype":
            new_kvs.append((key, GV_STRING, ftype))
        elif key == "supertonic.tensor_dtypes":
            new_kvs.append((key, GV_ARRAY, (GV_STRING, dtype_labels)))
        elif key == "supertonic.tensor_sha256":
            new_kvs.append((key, GV_ARRAY, (GV_STRING, hashes)))
        else:
            new_kvs.append((key, vtype, val))

    write_gguf(out_path, new_kvs, out_tensors)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Converted {src_path.name} -> {out_path} ({size_mb:.2f} MB, ftype={ftype})")
    print(
        f"  tensors: Q8_0={stats[GGML_TYPE_Q8_0]}, F16={stats[GGML_TYPE_F16]}, "
        f"F32={stats[GGML_TYPE_F32]}, I32={stats[GGML_TYPE_I32]}, I64={stats[GGML_TYPE_I64]}"
    )

    if validate:
        vkvs, vtensors, _ = read_gguf(out_path)
        assert len(vtensors) == len(out_tensors), f"tensor count mismatch: {len(vtensors)} != {len(out_tensors)}"
        assert len(vkvs) == len(new_kvs), f"kv count mismatch: {len(vkvs)} != {len(new_kvs)}"
        print(f"Validation OK: {len(vtensors)} tensors, {len(vkvs)} metadata keys")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimized Supertonic 3 GGUF converter (F32 / F16 / Q8_0).")
    p.add_argument("--from-gguf", type=Path, default=None,
                   help="Re-quantize directly from an existing Supertonic 3 GGUF (no ONNX/HF needed).")
    p.add_argument("--onnx-dir", type=Path, default=None,
                   help="Directory containing Supertonic 3 ONNX files + tts.json.")
    p.add_argument("--assets-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="Output .gguf path.")
    p.add_argument("--ftype", choices=("f32", "f16", "q8_0"), default="q8_0")
    p.add_argument("--validate", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.from_gguf is not None:
        return requantize_from_gguf(args.from_gguf.resolve(), args.out.resolve(), args.ftype, args.validate)

    # Fallback to ONNX pipeline via convert-supertonic2-to-gguf.py with patched prepare_weight_tensor
    tools_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(tools_dir))
    import importlib.util
    spec = importlib.util.spec_from_file_location("_s2conv", tools_dir / "convert-supertonic2-to-gguf.py")
    if not spec or not spec.loader:
        raise RuntimeError("Missing convert-supertonic2-to-gguf.py")
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)

    def _patched_prepare(arr: np.ndarray, ftype: str):
        if ftype == "q8_0" and np.issubdtype(arr.dtype, np.floating) and arr.ndim >= 2 and arr.size >= 256:
            try:
                import gguf
                qtype = gguf.GGMLQuantizationType.Q8_0
                q = gguf.quantize(np.ascontiguousarray(arr.astype(np.float32)), qtype)
                return q, None, qtype
            except Exception:
                return np.ascontiguousarray(arr.astype(np.float16)), None, None
        return s2.prepare_weight_tensor(arr, ftype)

    s2.prepare_weight_tensor = _patched_prepare
    argv = ["--arch", "supertonic3", "--ftype", args.ftype, "--out", str(args.out)]
    if args.onnx_dir is not None:
        argv.extend(["--onnx-dir", str(args.onnx_dir)])
    if args.assets_dir is not None:
        argv.extend(["--assets-dir", str(args.assets_dir)])
    if args.validate:
        argv.append("--validate")
    sys.argv = [sys.argv[0], *argv]
    return s2.main()


if __name__ == "__main__":
    raise SystemExit(main())
