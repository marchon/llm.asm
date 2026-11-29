# Qwen3 family port (branch `qwen3-generalize`)

Goal: run all Qwen3 dense (0.6B..32B) and Qwen3-MoE (30B-A3B, 235B-A22B) models in the
Phase 1 Linux engine (`build/asm-llm`). The bare-metal OS (Phase 2) still maps only
0..4 GiB through Multiboot1, so it can only hold models up to about 3 GB.

## What changed
* `scripts/export_weights.py`
  * Reads sharded safetensors (`model.safetensors.index.json`) through np.memmap and
    quantizes in row chunks, so peak RAM stays low (235B-sized tensors are fine).
  * Tied dense models still produce a **v2** file that is byte-identical to upstream (verified on 0.6B).
  * Untied lm_head (8B/14B/32B/MoE) or MoE produces a **v3** file: 256-byte header,
    `off_lm_head` @112, and MoE fields @128 (n_experts, top_k, moe_hidden, expert_stride,
    router/expert offsets inside a layer).
  * MoE layer = 4 norms | q,k,v,o (Q8_0) | router FP32 [E, dim] | E x {gate|up (Q8_0) ALIGN64 down (Q8_0)}.
  * Accepts transformers-5 config keys (`rope_parameters`, `num_local_experts`). Rejects YaRN rope scaling.
* `shared/transformer.asm`: accepts v3, untied LM head pointer, and new `moe_ffn`
  (FP32 router -> softmax -> top-k -> norm_topk_prob -> per-expert fused gate|up matmul,
  SiLU*up, down matmul, weighted accumulate).
* `shared/matmul.asm`: `Q8_MAX_K` raised from 16384 to 32768. The 14B and 32B intermediate sizes (17408 and 25600)
  were over the old limit and would have overflowed the static activation buffer.
* `shared/constants.inc`: `MAX_THREADS` raised from 64 to 256 for dual-socket Gen10 boxes.
* `scripts/hf_stream_ref.py`: low-RAM FP32 reference straight from HF safetensors
  (dense + MoE). It matches transformers to within 3e-5 max abs on logits (cos 1.000000000), and it
  compares asm logits, greedy tokens, and teacher-forced steps.
* `scripts/make_tiny_moe.py`: builds a tiny random Qwen3-MoE checkpoint for unit tests.

## Verification (8-vCPU AVX-512 Xeon box, 15 GB RAM, -t 8)
| model | asm vs FP32 ref prefill cos | greedy match | teacher-forced | decode tok/s |
|---|---|---|---|---|
| 0.6B (v2, unchanged logits bit-for-bit) | 0.99939 | 31/32 | - | ~55 |
| 1.7B | 0.99967 | 25/32 | - | ~21 |
| 4B | 0.99832 | 24/24 | 6/6 top1, mean cos 0.99983 | ~8.5-9 |
| tiny dense untied (v3) | 0.99937 | 13/24 (random weights, near-ties) | - | - |
| tiny MoE 16e top4 | 0.99962 | 24/24 | - | - |
| tiny MoE 128e top8 | 0.99865 | 3/24 (random, near-ties) | 18/23, every flip at a ref gap <= 0.13 | - |
| **real Qwen3-30B-A3B weights, first 4 of 48 layers** | 0.99911 | 11/24 | 11/12, the one flip at a ref gap of 0.018 | 33.5 (4 layers) |

## Next steps
1. Batch all top-k experts into one thread-pool job per layer (today it does 16 dispatches per layer).
2. NUMA: run with `numactl --interleave=all` first, then consider splitting weights per socket.
3. Q4 experts (4.5 bpw) to bring 235B-A22B from about 250 GB to about 136 GB and speed up decode.
4. Streaming export (download shard, export, delete) for 235B, whose BF16 weights take about 470 GB of disk.

## Testing
The full procedure, exact commands, the results table, the box hardware and the untested items are in
[TESTING-QWEN3.md](TESTING-QWEN3.md).
