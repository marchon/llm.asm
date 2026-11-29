#!/usr/bin/env python3
"""
Export Qwen3-0.6B (BF16 safetensors + tokenizer.json) into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - v2 (--scale-dtype fp16, default): [K int8 weights][K/32 * 2B fp16 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1088, 2176, 3264} B.
    - v1 (--scale-dtype fp32):          [K int8 weights][K/32 * 4B fp32 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1152, 2304, 3456} B.
  Every row stride is an exact multiple of 64 bytes, ensuring 32-byte aligned AVX2 loads.
"""

import argparse
import json
import os
import struct
import time
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
VERSION_V3 = 3
FLAG_MOE = 8
FLAG_NORM_TOPK = 16
HEADER_SIZE = 128
HEADER_SIZE_V3 = 256
MAX_EXPERTS_USED = 32
Q8_MAX_K = 32768
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots for 151,387 merges (load factor ~0.289)
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    data_offset = 8 + hdr_len
    return hdr, data_offset


def read_tensor_f32(f, hdr, data_offset: int, name: str) -> np.ndarray:
    meta = hdr[name]
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    f.seek(data_offset + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(shape)
    elif dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    elif dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    else:
        raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)  # [M, K] int8
    # Pack each row contiguously: [K int8][nb*scale_bytes_per_block scale bytes]
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


def build_tokenizer_blob(tok_json_path: str, vocab_size: int) -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # 1. byte_to_tok[256]
    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype=np.uint32)

    # 2. Raw decoded UTF-8 byte string for every token ID 0..vocab_size-1
    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    # Entry layout (16 bytes): <Q key, <I merged_id, <I rank (0xFFFFFFFF = empty)
    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer: {len(merges)} merges in {HT_SIZE} slots "
        f"(load={len(merges)/HT_SIZE:.3f}, avg_probe={total_probes/len(merges):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    # Pack structured array for merge table
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


class TensorSource:
    """Lazy reader over one or many (sharded) safetensors files via np.memmap.

    Tensors are never fully materialized as FP32 unless asked: callers can pull
    row ranges, which keeps peak RAM small even for 151936 x 4096 embeddings or
    235B-A22B expert stacks on a 4 GB box.
    """

    def __init__(self, model_dir: str):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        self.files = {}
        self.where = {}
        if os.path.exists(idx):
            with open(idx, "r") as f:
                wm = json.load(f)["weight_map"]
            shards = sorted(set(wm.values()))
        else:
            shards = ["model.safetensors"]
        for sh in shards:
            path = os.path.join(model_dir, sh)
            hdr, data_offset = load_safetensors_header(path)
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self.files[sh] = (hdr, data_offset, mm)
            for name in hdr:
                if name != "__metadata__":
                    self.where[name] = sh

    def __contains__(self, name):
        return name in self.where

    def shape(self, name):
        hdr, _, _ = self.files[self.where[name]]
        return tuple(hdr[name]["shape"])

    def rows(self, name, r0=None, r1=None) -> np.ndarray:
        hdr, data_offset, mm = self.files[self.where[name]]
        meta = hdr[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        esz = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        if len(shape) == 1:
            r0, r1, row_elems = 0, 1, shape[0]
        else:
            row_elems = int(np.prod(shape[1:]))
            r0 = 0 if r0 is None else r0
            r1 = shape[0] if r1 is None else r1
        a = data_offset + start + r0 * row_elems * esz
        b = data_offset + start + r1 * row_elems * esz
        assert b <= data_offset + end
        raw = np.asarray(mm[a:b])
        if dtype == "BF16":
            f32 = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            f32 = raw.view(np.float16).astype(np.float32)
        else:
            f32 = raw.view(np.float32).copy()
        if len(shape) == 1:
            return f32.reshape(shape)
        return f32.reshape((r1 - r0,) + shape[1:])

    def full(self, name) -> np.ndarray:
        return self.rows(name)


def q8_row_stride(K: int, scale_dtype: str) -> int:
    return K + (K // 32) * (2 if scale_dtype == "fp16" else 4)


def write_q8_matrix(out, src: TensorSource, name: str, expected_shape, scale_dtype: str, chunk_rows: int = 4096):
    shp = src.shape(name)
    assert shp == tuple(expected_shape), f"{name}: got {shp}, expected {expected_shape}"
    M = shp[0]
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        out.write(quantize_matrix_q8_0_row_split(src.rows(name, r0, r1), scale_dtype=scale_dtype))


def export_model(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16"):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or dim // n_heads)
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"])
    rs_cfg = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    assert rs_cfg.get("rope_type", rs_cfg.get("type", "default")) == "default", f"rope scaling {rs_cfg} not supported"
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    # Qwen3-MoE: every layer is sparse when decoder_sparse_step == 1 and mlp_only_layers == []
    n_experts = int(cfg.get("num_experts") or cfg.get("num_local_experts") or 0)
    n_experts_used = int(cfg.get("num_experts_per_tok") or 0)
    norm_topk = bool(cfg.get("norm_topk_prob", False))
    is_moe = n_experts > 0
    if is_moe:
        step = int(cfg.get("decoder_sparse_step", 1))
        mlp_only = list(cfg.get("mlp_only_layers") or [])
        assert step == 1 and not mlp_only, "mixed dense/sparse layer stacks are not supported yet"
        assert not cfg.get("shared_expert_intermediate_size"), "shared experts (Qwen2-MoE style) not supported"
        assert 1 <= n_experts_used <= MAX_EXPERTS_USED
        hidden_dim = int(cfg["moe_intermediate_size"])
    else:
        hidden_dim = int(cfg["intermediate_size"])

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    for K in (dim, q_dim, hidden_dim):
        assert K % 32 == 0 and K <= Q8_MAX_K, f"K={K} unsupported (multiple of 32, <= {Q8_MAX_K})"
    assert head_dim % 16 == 0
    assert hidden_dim % 16 == 0, "gate/up activation buffers must stay contiguous"

    # v2 (128-byte header) for tied dense models keeps byte-for-byte compatibility;
    # v3 (256-byte header) adds untied lm_head + MoE fields.
    version = VERSION_V3 if (is_moe or not tie_emb) else (VERSION_V2 if use_fp16 else VERSION_V1)
    if version == VERSION_V3:
        assert use_fp16, "v3 requires fp16 scales"
    header_size = HEADER_SIZE_V3 if version == VERSION_V3 else HEADER_SIZE

    src = TensorSource(model_dir)
    tok_path = os.path.join(model_dir, "tokenizer.json")
    rs = lambda K: q8_row_stride(K, scale_dtype)

    # Fused-matmul contiguity: q|k|v and gate|up must be packed without padding
    for M, K in ((q_dim, dim), (kv_dim, dim), (hidden_dim, dim)):
        assert (M * rs(K)) % 64 == 0, f"[{M},{K}] block not 64B multiple"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size)

    with open(out_path, "wb") as out:
        out.write(b"\x00" * header_size)

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)

        # 2. Embeddings (also LM head when tied)
        off_embed = pad64(out)
        assert src.shape("model.embed_tokens.weight") == (vocab_size, dim)
        if tie_emb and "lm_head.weight" in src:
            for r0 in range(0, vocab_size, 8192):
                r1 = min(vocab_size, r0 + 8192)
                d = float(np.max(np.abs(src.rows("model.embed_tokens.weight", r0, r1) - src.rows("lm_head.weight", r0, r1))))
                assert d == 0.0, f"tie_word_embeddings=True but diff={d}"
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
        print(f"Quantizing embed_tokens ({vocab_size}, {dim}) -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
        write_q8_matrix(out, src, "model.embed_tokens.weight", (vocab_size, dim), scale_dtype)

        # 3. Transformer layers (fixed 64-byte aligned stride)
        off_layers = pad64(out)
        layer_stride = 0
        off_router_rel = 0
        off_experts_rel = 0
        expert_stride = 0
        for l in range(n_layers):
            layer_start = pad64(out)
            prefix = f"model.layers.{l}"

            # 4 FP32 norm vectors
            for nm, n in (("input_layernorm", dim), ("self_attn.q_norm", head_dim),
                          ("self_attn.k_norm", head_dim), ("post_attention_layernorm", dim)):
                v = src.full(f"{prefix}.{nm}.weight")
                assert v.shape == (n,), f"{nm}: {v.shape}"
                out.write(v.astype("<f4").tobytes())

            attn_specs = [
                (f"{prefix}.self_attn.q_proj.weight", (q_dim, dim)),
                (f"{prefix}.self_attn.k_proj.weight", (kv_dim, dim)),
                (f"{prefix}.self_attn.v_proj.weight", (kv_dim, dim)),
                (f"{prefix}.self_attn.o_proj.weight", (dim, q_dim)),
            ]
            for name, shp in attn_specs:
                pad64(out)
                write_q8_matrix(out, src, name, shp, scale_dtype)

            if not is_moe:
                for name, shp in [
                    (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim)),
                    (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim)),
                    (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim)),
                ]:
                    pad64(out)
                    write_q8_matrix(out, src, name, shp, scale_dtype)
            else:
                # Router kept in FP32 (tiny: n_experts x dim), routing decisions stay exact
                r = pad64(out) - layer_start
                router = src.full(f"{prefix}.mlp.gate.weight")
                assert router.shape == (n_experts, dim), f"router {router.shape}"
                out.write(router.astype("<f4").tobytes())
                e0 = pad64(out) - layer_start
                for e in range(n_experts):
                    es = pad64(out)
                    ep = f"{prefix}.mlp.experts.{e}"
                    write_q8_matrix(out, src, f"{ep}.gate_proj.weight", (hidden_dim, dim), scale_dtype)
                    write_q8_matrix(out, src, f"{ep}.up_proj.weight", (hidden_dim, dim), scale_dtype)
                    pad64(out)
                    write_q8_matrix(out, src, f"{ep}.down_proj.weight", (dim, hidden_dim), scale_dtype)
                    ee = pad64(out)
                    if e == 0:
                        this_es = ee - es
                    else:
                        assert ee - es == this_es
                if l == 0:
                    off_router_rel, off_experts_rel, expert_stride = r, e0, this_es
                else:
                    assert (r, e0, this_es) == (off_router_rel, off_experts_rel, expert_stride)

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

            if (l + 1) % 4 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B, {time.time() - t0:.0f}s)", flush=True)

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        final_norm = src.full("model.norm.weight")
        assert final_norm.shape == (dim,)
        out.write(final_norm.astype("<f4").tobytes())

        # 5. Untied LM head
        off_lm_head = 0
        if not tie_emb:
            off_lm_head = pad64(out)
            print(f"Quantizing untied lm_head ({vocab_size}, {dim}) -> Q8_0...")
            write_q8_matrix(out, src, "lm_head.weight", (vocab_size, dim), scale_dtype)
        file_size = pad64(out)

        flags = (FLAG_TIED_EMB if tie_emb else 0) | FLAG_QK_NORM | (FLAG_FP16_SCALES if use_fp16 else 0)
        if is_moe:
            flags |= FLAG_MOE
            if norm_topk:
                flags |= FLAG_NORM_TOPK
        eos_1 = 151645  # <|im_end|>
        eos_2 = 151643  # <|endoftext|>
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQ8s",
            MAGIC, version, dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size,
            max_seq_len, rms_norm_eps, rope_theta, eos_1, eos_2, HT_MASK, flags,
            off_tokenizer, off_embed, off_layers, layer_stride, off_final_norm, file_size,
            off_lm_head, b"\x00" * 8,
        )
        assert len(header) == HEADER_SIZE
        if version == VERSION_V3:
            header += struct.pack(
                "<IIIIQQQ",
                n_experts, n_experts_used, hidden_dim, 0,
                expert_stride, off_router_rel, off_experts_rel,
            )
            header += b"\x00" * (HEADER_SIZE_V3 - len(header))
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**3):.2f} GiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    if off_lm_head:
        print(f"  off_lm_head  : {off_lm_head:,}")
    if is_moe:
        print(f"  MoE          : {n_experts} experts, top-{n_experts_used}, moe_hidden={hidden_dim}, norm_topk={norm_topk}, expert_stride={expert_stride:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3 dense / Qwen3-MoE safetensors to .asmbin Q8_0")
    ap.add_argument("--model-dir", default="models/qwen3-0.6b-bf16", help="Directory containing Qwen3-0.6B config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--out", default="models/qwen3-0.6b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16", help="Per-block Q8_0 scale dtype (fp16 -> v2 compact, fp32 -> v1 legacy)")
    args = ap.parse_args()
    export_model(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype)


if __name__ == "__main__":
    main()
