#!/usr/bin/env python3
"""Zero-torch HuggingFace Whisper (safetensors) -> whisper.cpp GGML (.bin) converter."""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file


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


def convert_hf_whisper(repo_id: str, out_path: Path, ftype: str = "f16", cache_dir: Path | None = None) -> None:
    kw = {"cache_dir": str(cache_dir)} if cache_dir else {}
    cfg_path = Path(hf_hub_download(repo_id, "config.json", **kw))
    vocab_path = Path(hf_hub_download(repo_id, "vocab.json", **kw))
    st_path = Path(hf_hub_download(repo_id, "model.safetensors", **kw))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vocab_raw: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
    tensors = load_file(str(st_path))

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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with tmp.open("wb") as f:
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
        for hf_key, arr in tensors.items():
            ggml_name = _map_hf_key(hf_key)
            if ggml_name is None:
                continue
            data = np.asarray(arr, dtype=np.float32)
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

    tmp.replace(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ftype", default="f16", choices=("f16", "f32", "q8_0"))
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()
    convert_hf_whisper(
        args.repo_id,
        Path(args.out),
        ftype=args.ftype,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
    )


if __name__ == "__main__":
    main()
