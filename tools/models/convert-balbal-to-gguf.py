#!/usr/bin/env python3
"""Convert balbal-v2 / balbal-v2-manas ONNX (model-plain.onnx) into a standalone GGUF file (f32 / f16 / q8_0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import gguf
import numpy as np
import onnx
from onnx import numpy_helper
from onnx.external_data_helper import load_external_data_for_model
import sentencepiece as spm


def _node_to_weight_name(node_name: str) -> str:
    s = node_name.lstrip("/")
    if s.startswith("model/"):
        s = s[6:]
    parts = s.split("/")
    leaf = parts[-1] if parts else ""
    parent = parts[-2] if len(parts) >= 2 else ""
    if parent == "conv":
        if leaf.startswith("MatMul_1"):
            return ".".join(parts[:-1] + ["pointwise_conv2", "weight"])
        return ".".join(parts[:-1] + ["pointwise_conv1", "weight"])
    if parent in ("self_attn", "multihead_attn"):
        if leaf.startswith("MatMul_1"):
            return ".".join(parts[:-1] + ["k_proj", "weight"])
        if leaf.startswith("MatMul_2"):
            return ".".join(parts[:-1] + ["v_proj", "weight"])
        return ".".join(parts[:-1] + ["q_proj", "weight"])
    if leaf.startswith("MatMul"):
        parts[-1] = "weight"
    return ".".join(parts)


def _clean_tensor_name(name: str) -> str:
    if name.startswith("model."):
        name = name[6:]
    return name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert_balbal_to_gguf(model_dir: Path, out_path: Path, ftype: str = "q8_0") -> None:
    onnx_path = model_dir / "onnx" / "model-plain.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing {onnx_path}")

    config_path = model_dir / "model.json"
    if not config_path.is_file():
        config_path = model_dir / "config.json"
    family = json.loads(config_path.read_text(encoding="utf-8")).get("model")
    if family not in {"balbal-v2", "balbal-v2-manas"}:
        raise ValueError(f"Unsupported Balbal export family: {family}")

    sp_path = model_dir / "tokenizer" / "tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab_size = sp.vocab_size()
    tokens = [sp.id_to_piece(i) for i in range(vocab_size)]

    model = onnx.load(str(onnx_path), load_external_data=False)
    locations = sorted({entry.value for init in model.graph.initializer
                        for entry in init.external_data if entry.key == "location"})
    source_files = [onnx_path, sp_path, *(onnx_path.parent / location for location in locations)]
    source_hashes = {str(source.relative_to(model_dir)): _sha256(source) for source in source_files}
    load_external_data_for_model(model, str(onnx_path.parent))
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    tensors: dict[str, np.ndarray] = {}

    def save(name: str, value: np.ndarray) -> None:
        previous = tensors.get(name)
        if previous is None:
            tensors[name] = value
        elif not np.array_equal(previous, value):
            raise ValueError(f"Conflicting ONNX weights mapped to {name}")

    # 1. Extract linear weights from MatMulInteger (INT8) or MatMul (FP32) -> [out_features, in_features]
    used_quant_inits: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "MatMulInteger":
            w_name = node.input[1]
            zp_name = node.input[3] if len(node.input) > 3 else ""
            if not w_name.endswith("_quantized"):
                raise ValueError(f"Unsupported Balbal quantized weight name: {w_name}")
            scale_name = w_name.removesuffix("_quantized") + "_scale"
            deq = inits[w_name].astype(np.float32)
            zp_arr = inits[zp_name].astype(np.float32) if zp_name in inits else np.float32(0.0)
            sc_arr = inits[scale_name].astype(np.float32)
            if not np.all(np.isfinite(sc_arr) & (sc_arr > 0)):
                raise ValueError(f"Invalid quantization scale for {w_name}")
            deq -= zp_arr
            deq *= sc_arr
            used_quant_inits.update({w_name, zp_name, scale_name})
        elif node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in inits:
            w_name = node.input[1]
            deq = inits[w_name].astype(np.float32)
            used_quant_inits.add(w_name)
        else:
            continue
        if deq.ndim == 2:
            deq = np.ascontiguousarray(deq.T, dtype=np.float32)
        canonical = _node_to_weight_name(node.name)
        save(canonical, deq)

    # 2. Extract Conv folded weights/biases (depthwise_conv), PKM keys, per-pass query_norm inv_std, and inv_temp
    const_nodes = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in model.graph.node if n.op_type == "Constant" and n.attribute}
    for node in model.graph.node:
        if node.op_type == "Conv" and "depthwise_conv" in node.name:
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            if len(node.input) >= 2 and node.input[1] in inits:
                save(f"{base}.weight", np.ascontiguousarray(inits[node.input[1]], dtype=np.float32))
            if len(node.input) >= 3 and node.input[2] in inits:
                save(f"{base}.bias", np.ascontiguousarray(inits[node.input[2]], dtype=np.float32))
        elif node.op_type == "Add" and "/self_attn/Add" in node.name and "encoder/layers." in node.name:
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 3:
                    suffix = "pos_bias_v" if node.name.endswith("/Add_2") else "pos_bias_u"
                    save(f"{base}.{suffix}", np.ascontiguousarray(inits[inp].reshape(-1, inits[inp].shape[-1]), dtype=np.float32))
        elif node.op_type == "Add" and "ctc_extra/block/layers." in node.name and ("/self_attn/Add" in node.name or "/multihead_attn/Add" in node.name):
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 1:
                    suffix = "v_proj.bias" if node.name.endswith("/Add_2") else ("k_proj.bias" if node.name.endswith("/Add_1") else "q_proj.bias")
                    save(f"{base}.{suffix}", np.ascontiguousarray(inits[inp], dtype=np.float32))
        elif node.name == "/model/ctc_extra/acoustic_memory/Div_1":
            tensors["ctc_extra.acoustic_memory.keys"] = np.ascontiguousarray(inits[node.input[0]], dtype=np.float32)
        elif node.name == "/model/ctc_extra/acoustic_memory/Mul":
            tensors["ctc_extra.acoustic_memory.query_norm.0.inv_std"] = np.ascontiguousarray(inits[node.input[1]], dtype=np.float32)
        elif node.name == "/model/ctc_extra/acoustic_memory_1/Mul":
            tensors["ctc_extra.acoustic_memory.query_norm.1.inv_std"] = np.ascontiguousarray(inits[node.input[1]], dtype=np.float32)
        elif node.name == "/model/ctc_extra/acoustic_memory_2/Mul":
            tensors["ctc_extra.acoustic_memory.query_norm.2.inv_std"] = np.ascontiguousarray(inits[node.input[1]], dtype=np.float32)
        elif node.name == "/model/ctc_extra/acoustic_memory/Mul_2":
            inv_t = const_nodes.get(node.input[1])
            if inv_t is not None:
                tensors["ctc_extra.acoustic_memory.inv_temp"] = np.ascontiguousarray(inv_t.reshape(-1), dtype=np.float32)

    # 3. Collect all remaining non-temporary float initializers
    for name, arr in inits.items():
        if name in used_quant_inits or name.startswith("onnx::") or name.endswith("_zero_point") or name.endswith("_scale"):
            continue
        if arr.dtype.kind not in ("f", "i", "u"):
            continue
        clean = _clean_tensor_name(name)
        if arr.ndim == 3 and clean == "decoder.decoder_layers.0.weight":
            # [vocab+1, d_model, 1] -> [vocab+1, d_model]
            arr = arr[:, :, 0]
        save(clean, np.ascontiguousarray(arr, dtype=np.float32))

    # The native refiner shares its weights across the unrolled ONNX passes.
    for duplicate in [key for key in tensors if key.startswith("ctc_extra.") and re.search(r"_[12]\.", key)]:
        base = re.sub(r"_[12](?=\.)", "", duplicate)
        if base not in tensors or not np.array_equal(tensors[base], tensors[duplicate]):
            raise ValueError(f"Unrolled refiner weight {duplicate} differs from {base}")
        del tensors[duplicate]

    # Infer architecture parameters from the plain exporter graph.
    d_model = int(tensors["encoder.pre_encode.out.bias"].shape[0])
    n_layers = sum(k.startswith("encoder.layers.") and k.endswith(".norm_self_att.weight") for k in tensors)
    attention_shapes = {tensors[f"encoder.layers.{i}.self_attn.pos_bias_u"].shape for i in range(n_layers)}
    if len(attention_shapes) != 1:
        raise ValueError("Inconsistent Balbal encoder attention head shapes")
    n_heads, head_width = attention_shapes.pop()
    if n_heads * head_width != d_model:
        raise ValueError("Balbal encoder attention heads do not match the encoder width")
    nodes = {node.name: node for node in model.graph.node}
    refiner_layers = {int(match[1]) for key in tensors
                      if (match := re.fullmatch(r"ctc_extra\.block\.layers\.(\d+)\.self_attn\.q_proj\.weight", key))}
    loops = {int(match[1]) for key in tensors
             if (match := re.fullmatch(r"ctc_extra\.acoustic_memory\.query_norm\.(\d+)\.inv_std", key))}
    if not refiner_layers or refiner_layers != set(range(len(refiner_layers))) or loops != {0, 1, 2}:
        raise ValueError("Unsupported Balbal refiner layers or unrolled pass layout")
    refiner_heads = {int(const_nodes[nodes[f"/model/ctc_extra/block/layers.{i}/self_attn/Concat"].input[2]].item())
                    for i in refiner_layers}
    pkm_top_k = {int(const_nodes[node.input[1]].item()) for node in nodes.values()
                 if re.fullmatch(r"/model/ctc_extra/acoustic_memory(?:_\d+)?/TopK(?:_1)?", node.name)}
    if len(refiner_heads) != 1 or len(pkm_top_k) != 1:
        raise ValueError("Inconsistent Balbal refiner head count or acoustic memory top-k")
    n_mels, mel_bins = tensors["frontend.fb"].shape
    if mel_bins != 257:
        raise ValueError("Balbal frontend requires a 512-point FFT filterbank")
    pkm_keys = tensors["ctc_extra.acoustic_memory.keys"]
    pkm_vals = tensors["ctc_extra.acoustic_memory.values.weight"]
    pkm_heads, _, pkm_subkeys, pkm_key_dim = [int(x) for x in pkm_keys.shape]
    pkm_value_dim = int(pkm_vals.shape[1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    writer = gguf.GGUFWriter(str(tmp), "balbal")

    writer.add_name(family)
    writer.add_string("balbal.family", family)
    writer.add_uint32("balbal.converter_version", 1)
    writer.add_string("balbal.converter_sha256", _sha256(Path(__file__)))
    writer.add_string("balbal.converter_environment", json.dumps({
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "system": platform.system(),
        "packages": {name: version(name) for name in ("numpy", "onnx", "gguf", "sentencepiece")},
        "ftype": ftype,
    }, sort_keys=True))
    writer.add_string("balbal.source_precision", "int8-dequantized-mixed" if any(
        node.op_type == "MatMulInteger" for node in model.graph.node) else "floating-point")
    writer.add_string("balbal.source_sha256", json.dumps(source_hashes, sort_keys=True))
    writer.add_uint32("balbal.d_model", d_model)
    writer.add_uint32("balbal.n_layers", n_layers)
    writer.add_uint32("balbal.n_heads", n_heads)
    writer.add_uint32("balbal.vocab_size", vocab_size)
    writer.add_uint32("balbal.n_mels", n_mels)
    writer.add_uint32("balbal.refiner_width", int(tensors["ctc_extra.mix_logit"].shape[0]))
    writer.add_uint32("balbal.refiner_layers", len(refiner_layers))
    writer.add_uint32("balbal.refiner_heads", refiner_heads.pop())
    writer.add_uint32("balbal.refiner_loops", len(loops))
    writer.add_uint32("balbal.pkm_heads", pkm_heads)
    writer.add_uint32("balbal.pkm_subkeys", pkm_subkeys)
    writer.add_uint32("balbal.pkm_key_dim", pkm_key_dim)
    writer.add_uint32("balbal.pkm_value_dim", pkm_value_dim)
    writer.add_uint32("balbal.pkm_top_k", pkm_top_k.pop())
    writer.add_uint32("balbal.pkm_context_frames", 3)
    writer.add_uint32("general.file_type", 7 if ftype == "q8_0" else (1 if ftype == "f16" else 0))
    writer.add_array("balbal.tokens", tokens)

    q_type = (
        gguf.GGMLQuantizationType.Q8_0
        if ftype == "q8_0"
        else (gguf.GGMLQuantizationType.F16 if ftype == "f16" else gguf.GGMLQuantizationType.F32)
    )

    for name in sorted(tensors.keys()):
        arr = tensors[name]
        # Quantize 2D linear / embedding / PKM value weights; in q8_0 mode fall back to F16 when last dim % 32 != 0
        is_2d_weight = (
            arr.ndim == 2
            and name.endswith(".weight")
            and arr.shape[-1] >= 64
            and not name.startswith("frontend.")
        )
        if is_2d_weight and q_type == gguf.GGMLQuantizationType.Q8_0:
            if arr.shape[-1] % 32 == 0:
                qdata = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
                writer.add_tensor(name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            else:
                qdata = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.F16)
                writer.add_tensor(name, qdata, raw_dtype=gguf.GGMLQuantizationType.F16)
        elif is_2d_weight and q_type == gguf.GGMLQuantizationType.F16:
            qdata = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.F16)
            writer.add_tensor(name, qdata, raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(out_path)
    print(f"Wrote {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB, {len(tensors)} tensors, ftype={ftype})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ftype", default="q8_0", choices=("f32", "f16", "q8_0"))
    args = ap.parse_args()
    convert_balbal_to_gguf(Path(args.model_dir), Path(args.out), ftype=args.ftype)


if __name__ == "__main__":
    main()
