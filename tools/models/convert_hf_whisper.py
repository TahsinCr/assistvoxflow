#!/usr/bin/env python3
"""Zero-torch HuggingFace Whisper (safetensors) -> whisper.cpp GGML (.bin) converter."""
from __future__ import annotations

import argparse
import json
import re
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _slaney_mel_filters(n_mels: int = 80, n_fft: int = 400, sr: int = 16000) -> np.ndarray:
    """Compute OpenAI Whisper / librosa Slaney mel filterbank [n_mels, n_fft//2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        arr = np.asarray(f, dtype=np.float64)
        mels = (arr - f_min) / f_sp
        mask = arr >= min_log_hz
        mels = np.where(mask, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)
        return mels

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        freqs = f_min + f_sp * m
        mask = m >= min_log_mel
        return np.where(mask, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)

    mel_pts = np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(sr / 2.0)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _map_hf_key(name: str) -> str | None:
    if name == "proj_out.weight":
        return None
    if name.startswith("model."):
        name = name[6:]
    direct = {
        "encoder.embed_positions.weight": "encoder.positional_embedding",
        "encoder.layer_norm.weight": "encoder.ln_post.weight",
        "encoder.layer_norm.bias": "encoder.ln_post.bias",
        "decoder.embed_positions.weight": "decoder.positional_embedding",
        "decoder.embed_tokens.weight": "decoder.token_embedding.weight",
        "decoder.layer_norm.weight": "decoder.ln.weight",
        "decoder.layer_norm.bias": "decoder.ln.bias",
    }
    if name in direct:
        return direct[name]
    if name.startswith("encoder.conv"):
        return name

    m = re.match(r"^(encoder|decoder)\.layers\.(\d+)\.(.+)$", name)
    if not m:
        return name
    side, idx, rest = m.group(1), m.group(2), m.group(3)
    sub = {
        "self_attn_layer_norm.weight": "attn_ln.weight",
        "self_attn_layer_norm.bias": "attn_ln.bias",
        "self_attn.q_proj.weight": "attn.query.weight",
        "self_attn.q_proj.bias": "attn.query.bias",
        "self_attn.k_proj.weight": "attn.key.weight",
        "self_attn.v_proj.weight": "attn.value.weight",
        "self_attn.v_proj.bias": "attn.value.bias",
        "self_attn.out_proj.weight": "attn.out.weight",
        "self_attn.out_proj.bias": "attn.out.bias",
        "encoder_attn_layer_norm.weight": "cross_attn_ln.weight",
        "encoder_attn_layer_norm.bias": "cross_attn_ln.bias",
        "encoder_attn.q_proj.weight": "cross_attn.query.weight",
        "encoder_attn.q_proj.bias": "cross_attn.query.bias",
        "encoder_attn.k_proj.weight": "cross_attn.key.weight",
        "encoder_attn.v_proj.weight": "cross_attn.value.weight",
        "encoder_attn.v_proj.bias": "cross_attn.value.bias",
        "encoder_attn.out_proj.weight": "cross_attn.out.weight",
        "encoder_attn.out_proj.bias": "cross_attn.out.bias",
        "final_layer_norm.weight": "mlp_ln.weight",
        "final_layer_norm.bias": "mlp_ln.bias",
        "fc1.weight": "mlp.0.weight",
        "fc1.bias": "mlp.0.bias",
        "fc2.weight": "mlp.2.weight",
        "fc2.bias": "mlp.2.bias",
    }.get(rest)
    if sub is None:
        return None
    return f"{side}.blocks.{idx}.{sub}"


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Vectorized GGML Q8_0 block quantization (32 floats -> 2B fp16 scale + 32B int8)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    qs = np.round(flat * inv_d[:, None]).clip(-127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    qs_u8 = qs.view(np.uint8).reshape(-1, 32)
    return np.hstack([d_f16, qs_u8]).tobytes()


def convert_hf_whisper(
    repo_id: str,
    out_path: Path,
    ftype: str = "f16",
    cache_dir: Path | None = None,
    revision: str | None = None,
) -> None:
    info = HfApi().model_info(repo_id, revision=revision)
    if not info.sha:
        raise ValueError(f"No immutable revision found for {repo_id}")
    files = {sibling.rfilename for sibling in info.siblings or ()}

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(repo_id, name, revision=info.sha, cache_dir=cache_dir))

    cfg = json.loads(fetch("config.json").read_text(encoding="utf-8"))
    vocab = json.loads(fetch("vocab.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "whisper" or cfg.get("tie_word_embeddings") is False:
        raise ValueError("Conversion requires a Whisper checkpoint with tied decoder embeddings")
    n_vocab = int(cfg["vocab_size"])
    multilingual = n_vocab >= 51865
    eot = 50257 if multilingual else 50256
    if (len(vocab) not in (eot, eot + 1)
        or (len(vocab) == eot + 1 and vocab.get("<|endoftext|>") != eot)
        or set(vocab.values()) != set(range(len(vocab)))
        or int(cfg.get("eos_token_id", eot)) != eot
        or int(cfg.get("decoder_start_token_id", eot + 1)) != eot + 1):
        raise ValueError("Whisper vocabulary or special-token IDs differ from the GGML layout")
    if "tokenizer.json" in files:
        tokenizer = json.loads(fetch("tokenizer.json").read_text(encoding="utf-8"))
        added_tokens = {item["content"]: item["id"] for item in tokenizer["added_tokens"]}
    elif "added_tokens.json" in files:
        added_tokens = json.loads(fetch("added_tokens.json").read_text(encoding="utf-8"))
    else:
        raise ValueError("Whisper checkpoint has no special-token metadata")
    shift = n_vocab - 51864 if multilingual else 0
    expected_tokens = {
        "<|startoftranscript|>": eot + 1,
        "<|translate|>": 50357 + shift,
        "<|transcribe|>": 50358 + shift,
        "<|notimestamps|>": 50362 + shift,
        "<|0.00|>": 50363 + shift,
        "<|30.00|>": 51863 + shift,
    }
    if multilingual:
        expected_tokens["<|en|>"] = eot + 2
        expected_tokens["<|zh|>"] = eot + 3
    if any(added_tokens.get(token, vocab.get(token)) != index for token, index in expected_tokens.items()):
        raise ValueError("Whisper task, language or timestamp tokens differ from the GGML layout")

    if "model.safetensors" in files:
        weights = None
        shards = ["model.safetensors"]
    elif "model.safetensors.index.json" in files:
        weights = json.loads(fetch("model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weights.values()))
        if not shards or any(name not in files or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Whisper safetensors index refers to missing or unsupported shards")
    else:
        raise ValueError("Whisper checkpoint has no safetensors weights")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, TemporaryDirectory(dir=out_path.parent) as temp:
        readers = {}
        for name in shards:
            shard = stack.enter_context(safe_open(fetch(name), framework="numpy"))
            for key in shard.keys():
                if key in readers or (weights is not None and weights.get(key) != name):
                    raise ValueError(f"Invalid or duplicate tensor {key} in shard {name}")
                readers[key] = shard
        if weights is not None and readers.keys() != weights.keys():
            raise ValueError("Whisper safetensors index lists missing tensors")

        embedding = "model.decoder.embed_tokens.weight"
        if embedding not in readers or readers[embedding].get_slice(embedding).get_shape() != [n_vocab, cfg["d_model"]]:
            raise ValueError("Missing or invalid Whisper decoder token embedding")
        projection = "proj_out.weight"
        if projection in readers and not np.array_equal(
            readers[projection].get_tensor(projection), readers[embedding].get_tensor(embedding)
        ):
            raise ValueError("Whisper output projection differs from its decoder embedding")

        tmp = Path(temp) / "model.bin"
        _write_ggml(tmp, cfg, vocab, readers, ftype)
        tmp.replace(out_path)
    print(f"Converted {repo_id}@{info.sha} to {out_path}", flush=True)


def _write_ggml(out_path: Path, cfg: dict, vocab_raw: dict[str, int], readers: dict, ftype: str) -> None:
    use_f16 = ftype == "f16"
    use_q8 = ftype == "q8_0"
    ftype_int = 2007 if use_q8 else (1 if use_f16 else 0)
    n_vocab = int(cfg["vocab_size"])
    n_audio_ctx = int(cfg["max_source_positions"])
    n_audio_state = int(cfg["d_model"])
    n_audio_head = int(cfg["encoder_attention_heads"])
    n_audio_layer = int(cfg["encoder_layers"])
    n_text_ctx = int(cfg["max_target_positions"])
    n_text_state = int(cfg["d_model"])
    n_text_head = int(cfg["decoder_attention_heads"])
    n_text_layer = int(cfg["decoder_layers"])
    n_mels = int(cfg.get("num_mel_bins", 80))

    byte_decoder = {v: k for k, v in _bytes_to_unicode().items()}
    id_to_tok = {idx: tok for tok, idx in vocab_raw.items()}
    n_vocab_base = len(vocab_raw)

    mel = _slaney_mel_filters(n_mels=n_mels)

    with out_path.open("wb") as f:
        f.write(struct.pack("<i", 0x67676D6C))
        for val in (
            n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer,
            n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype_int,
        ):
            f.write(struct.pack("<i", val))

        # Mel filters
        f.write(struct.pack("<ii", mel.shape[0], mel.shape[1]))
        f.write(np.ascontiguousarray(mel, dtype=np.float32).tobytes())

        # Base vocab tokens (whisper.cpp synthesizes special tokens >= n_vocab_base)
        f.write(struct.pack("<i", n_vocab_base))
        for i in range(n_vocab_base):
            tok_str = id_to_tok.get(i, "")
            tok_bytes = bytes([byte_decoder[ch] for ch in tok_str]) if tok_str else b""
            f.write(struct.pack("<I", len(tok_bytes)))
            f.write(tok_bytes)

        # Tensors
        written: set[str] = set()
        for hf_key, shard in readers.items():
            ggml_name = _map_hf_key(hf_key)
            if ggml_name is None:
                continue
            if ggml_name in written:
                raise ValueError(f"Duplicate GGML tensor {ggml_name}")
            written.add(ggml_name)
            data = np.asarray(shard.get_tensor(hf_key), dtype=np.float32)
            if ggml_name in ("encoder.conv1.bias", "encoder.conv2.bias"):
                data = data.reshape(-1, 1)
            n_dims = data.ndim
            keep_f32 = (
                ftype == "f32"
                or n_dims == 1
                or ggml_name in ("encoder.positional_embedding", "decoder.positional_embedding", "encoder.conv1.bias", "encoder.conv2.bias")
            )
            if keep_f32:
                ttype = 0
                out_arr = np.ascontiguousarray(data, dtype=np.float32)
                payload = out_arr.tobytes()
            elif use_q8 and n_dims == 2 and data.shape[-1] % 32 == 0:
                ttype = 8
                out_arr = np.ascontiguousarray(data, dtype=np.float32)
                payload = _quantize_q8_0(out_arr)
            else:
                ttype = 1
                out_arr = np.ascontiguousarray(data, dtype=np.float16)
                payload = out_arr.tobytes()
            name_b = ggml_name.encode("utf-8")
            f.write(struct.pack("<iii", n_dims, len(name_b), ttype))
            for d in reversed(out_arr.shape):
                f.write(struct.pack("<i", d))
            f.write(name_b)
            f.write(payload)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ftype", default="f16", choices=("f16", "f32", "q8_0"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--revision", help="Hugging Face revision to resolve to an immutable commit")
    args = ap.parse_args()
    convert_hf_whisper(
        args.repo_id,
        Path(args.out),
        ftype=args.ftype,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        revision=args.revision,
    )


if __name__ == "__main__":
    main()
