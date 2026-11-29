#!/usr/bin/env python3
"""Convert balbal-v2 / balbal-v2-manas ONNX (model-plain.onnx) into a standalone GGUF file (f32 / f16 / q8_0)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import onnx
from onnx import numpy_helper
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


def convert_balbal_to_gguf(model_dir: Path, out_path: Path, ftype: str = "q8_0") -> None:
    onnx_path = model_dir / "onnx" / "model-plain.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing {onnx_path}")

    info_json = json.loads((model_dir / "model.json").read_text(encoding="utf-8")) if (model_dir / "model.json").is_file() else {}
    family = str(info_json.get("model") or "balbal-v2-manas")

    sp_path = model_dir / "tokenizer" / "tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab_size = sp.vocab_size()
    tokens = [sp.id_to_piece(i) for i in range(vocab_size)]

    model = onnx.load(str(onnx_path), load_external_data=True)
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    tensors: dict[str, np.ndarray] = {}

    # 1. Extract linear weights from MatMulInteger (INT8) or MatMul (FP32) -> [out_features, in_features]
    used_quant_inits: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "MatMulInteger":
            w_name = node.input[1]
            zp_name = node.input[3] if len(node.input) > 3 else ""
            scale_name = w_name.replace("_quantized", "_scale")
            w_arr = inits[w_name].astype(np.float32)
            zp_arr = inits[zp_name].astype(np.float32) if zp_name in inits else np.float32(0.0)
            sc_arr = inits[scale_name].astype(np.float32)
            deq = (w_arr - zp_arr) * sc_arr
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
        tensors[canonical] = deq

    # 2. Extract Conv folded weights/biases (depthwise_conv), PKM keys, per-pass query_norm inv_std, and inv_temp
    const_nodes = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in model.graph.node if n.op_type == "Constant" and n.attribute}
    for node in model.graph.node:
        if node.op_type == "Conv" and "depthwise_conv" in node.name:
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            if len(node.input) >= 2 and node.input[1] in inits:
                tensors[f"{base}.weight"] = np.ascontiguousarray(inits[node.input[1]], dtype=np.float32)
            if len(node.input) >= 3 and node.input[2] in inits:
                tensors[f"{base}.bias"] = np.ascontiguousarray(inits[node.input[2]], dtype=np.float32)
        elif node.op_type == "Add" and "/self_attn/Add" in node.name and "encoder/layers." in node.name:
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 3:
                    suffix = "pos_bias_v" if node.name.endswith("/Add_2") else "pos_bias_u"
                    tensors[f"{base}.{suffix}"] = np.ascontiguousarray(inits[inp].reshape(-1, inits[inp].shape[-1]), dtype=np.float32)
        elif node.op_type == "Add" and "ctc_extra/block/layers." in node.name and ("/self_attn/Add" in node.name or "/multihead_attn/Add" in node.name):
            base = _clean_tensor_name(".".join(node.name.lstrip("/").split("/")[:-1]))
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 1:
                    suffix = "v_proj.bias" if node.name.endswith("/Add_2") else ("k_proj.bias" if node.name.endswith("/Add_1") else "q_proj.bias")
                    tensors[f"{base}.{suffix}"] = np.ascontiguousarray(inits[inp], dtype=np.float32)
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
        tensors[clean] = np.ascontiguousarray(arr, dtype=np.float32)

    # Deduplicate unrolled loop MatMul weights in ctc_extra (keep pass 0 canonical)
    for dup in [k for k in tensors if any(seg in k for seg in ("_1.", "_2.", "query_1.", "query_2.", "key_1.", "key_2.", "value_1.", "value_2.", "embedding_1.", "embedding_2.", "output_1.", "output_2."))]:
        tensors.pop(dup, None)

    # Infer architecture dims
    is_manas = family == "balbal-v2-manas"
    d_model = int(tensors["encoder.pre_encode.out.bias"].shape[0])
    n_layers = sum(1 for k in tensors if k.startswith("encoder.layers.") and k.endswith(".norm_self_att.weight"))
    n_heads = 8 if d_model == 512 else 4
    pkm_keys = tensors["ctc_extra.acoustic_memory.keys"]
    pkm_vals = tensors["ctc_extra.acoustic_memory.values.weight"]
    pkm_heads, _, pkm_subkeys, pkm_key_dim = [int(x) for x in pkm_keys.shape]
    pkm_value_dim = int(pkm_vals.shape[1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    writer = gguf.GGUFWriter(str(tmp), "balbal")

    writer.add_name(family)
    writer.add_string("balbal.family", family)
    writer.add_uint32("balbal.d_model", d_model)
    writer.add_uint32("balbal.n_layers", n_layers)
    writer.add_uint32("balbal.n_heads", n_heads)
    writer.add_uint32("balbal.vocab_size", vocab_size)
    writer.add_uint32("balbal.n_mels", 80)
    writer.add_uint32("balbal.refiner_width", int(tensors["ctc_extra.mix_logit"].shape[0]))
    writer.add_uint32("balbal.refiner_layers", 2)
    writer.add_uint32("balbal.refiner_heads", 4)
    writer.add_uint32("balbal.refiner_loops", 3)
    writer.add_uint32("balbal.pkm_heads", pkm_heads)
    writer.add_uint32("balbal.pkm_subkeys", pkm_subkeys)
    writer.add_uint32("balbal.pkm_key_dim", pkm_key_dim)
    writer.add_uint32("balbal.pkm_value_dim", pkm_value_dim)
    writer.add_uint32("balbal.pkm_top_k", 32 if is_manas else 16)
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
