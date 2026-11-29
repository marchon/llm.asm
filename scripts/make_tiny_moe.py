#!/usr/bin/env python3
"""Create a tiny randomly initialized Qwen3-MoE checkpoint (real Qwen3 tokenizer) for unit tests."""
import argparse, shutil, os, torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="models/qwen3-moe-tiny")
ap.add_argument("--tok-from", default="models/qwen3-0.6b-bf16")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--experts", type=int, default=16)
ap.add_argument("--topk", type=int, default=4)
ap.add_argument("--layers", type=int, default=3)
a = ap.parse_args()
torch.manual_seed(a.seed)
cfg = Qwen3MoeConfig(
    vocab_size=151936, hidden_size=256, intermediate_size=512, moe_intermediate_size=128,
    num_hidden_layers=a.layers, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
    num_experts=a.experts, num_experts_per_tok=a.topk, norm_topk_prob=True, decoder_sparse_step=1,
    mlp_only_layers=[], tie_word_embeddings=False, rope_theta=1000000.0, rms_norm_eps=1e-6,
    max_position_embeddings=4096, initializer_range=0.06, bos_token_id=151643, eos_token_id=151645,
)
m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
# make norms non-trivial so QK-norm / RMSNorm weights are actually exercised
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith("norm.weight"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
m.save_pretrained(a.out, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
    shutil.copy(os.path.join(a.tok_from, f), a.out)
print("saved", a.out, sum(p.numel() for p in m.parameters()) / 1e6, "M params")
