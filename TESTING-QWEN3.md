# Testing the Qwen3 dense + Qwen3-MoE port

This file covers how to reproduce every number in the results table below, and how to test the parts
that haven't been run yet (8B/14B/32B, full 30B-A3B, 235B-A22B) on a bigger host such as an HP DL360 Gen10.

## 1. Environment

The results below came from this box:

| item | value |
|---|---|
| CPU | 8 vCPU "Intel(R) Xeon(R) Processor" (KVM guest), 1 socket, 1 NUMA node |
| ISA | AVX2, FMA, F16C, AVX-512 F/BW/BF16 (the engine needs only AVX2+FMA+F16C) |
| RAM | 15 GB total (4 to 12 GB free while testing; other tenants share the box) |
| Disk | local ext4, ~40 GB free when testing started |
| OS / tools | Debian 13, NASM 2.16.03, GNU ld, Python 3.13.5 |
| Python | torch 2.15.0+cpu, transformers 5.24.1, safetensors, huggingface_hub, accelerate, numpy 2.x |

The box is shared and noisy, so expect tok/s to swing by about ±40% between runs. Correctness numbers
(cosine, token match) are deterministic.

```bash
sudo apt-get install -y nasm
python3 -m venv venv && . venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install transformers safetensors huggingface_hub accelerate numpy
make all                      # inference + test_math + bare-metal OS + trainer
python scripts/test_math.py   # SIMD kernel unit tests, must print "ALL ... PASSED"
```

## 2. Exporting models

`scripts/export_weights.py` takes any Qwen3 / Qwen3-MoE HF directory, sharded or not. It reads tensors
in row chunks through np.memmap, so peak RAM stays at a few GB even for 235B-sized tensors.

```bash
hf download Qwen/Qwen3-0.6B --include "*.json" --include "*.safetensors" --local-dir models/qwen3-0.6b-bf16
python scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin
# same pattern for Qwen3-1.7B, -4B, -8B, -14B, -32B, -30B-A3B, -235B-A22B
```

| model | header | Q8_0 .asmbin size (approx) | notes |
|---|---|---|---|
| 0.6B | v2 | 0.61 GiB | byte-identical to the upstream exporter |
| 1.7B | v2 | 1.8 GiB | tied embeddings |
| 4B | v2 | 4.0 GiB | tied embeddings |
| 8B / 14B / 32B | v3 | ~8.7 / ~15.7 / ~35 GB | untied lm_head (not yet run) |
| 30B-A3B | v3 + MoE | ~32.4 GB | 128 experts, top-8, moe_hidden 768 |
| 235B-A22B | v3 + MoE | ~249 GB | needs ~470 GB more disk for the BF16 source |

`--max-seq-len` (default 4096) sets the context length in the header. `-c` on the CLI can only lower it.

## 3. Regression check: 0.6B must be unchanged

```bash
# Export with the new exporter: the file must be byte-identical to upstream
python scripts/export_weights.py --out /tmp/new.asmbin && cmp /tmp/new.asmbin models/qwen3-0.6b-q8_0.asmbin
# Logits must be bit-identical between the upstream binary and this branch
git stash; make inference; cp build/asm-llm /tmp/asm-llm-orig; git stash pop; make inference
for b in /tmp/asm-llm-orig build/asm-llm; do
  $b -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 24 -t 8 --dump-logits /tmp/lg-$(basename $b).bin
done
cmp /tmp/lg-asm-llm-orig.bin /tmp/lg-asm-llm.bin && echo LOGITS_IDENTICAL
# The original repo harness still works
python scripts/verify_ref.py --ref-dir models/qwen3-0.6b-bf16 --compare-asm build/asm-llm --threads 8 --max-tokens 32
```
Result: the export is byte-identical and the logits are `LOGITS_IDENTICAL`.

## 4. FP32 reference comparisons (`scripts/hf_stream_ref.py`)

`hf_stream_ref.py` is an independent FP32 PyTorch implementation of Qwen3 and Qwen3-MoE. It reads HF
safetensors one layer at a time, so a 4B model fits in about 8 GB (BF16 cache) or much less with `--no-cache`.

* `--check-hf` also runs `transformers.AutoModelForCausalLM` in FP32 and compares against it. This
  validates the reference itself; use it on small models only.
* `--compare-asm build/asm-llm --asmbin X.asmbin` runs the assembly engine on the same chat-template token
  ids and reports logit cosine / max-abs, top-1 match and the greedy-token prefix match.
* `--teacher-forced N` re-runs the asm engine at N decode steps, fed the *reference* tokens, and reports
  per-step cosine and top-1. For any top-1 flip it prints the reference's top1-top2 logit gap, so you
  can tell quantization near-ties apart from real bugs.
* `--no-cache` streams weights from mmap on every step (use it for big models).

```bash
python scripts/hf_stream_ref.py --model-dir models/qwen3-0.6b-bf16 --asmbin models/qwen3-0.6b-q8_0.asmbin \
    --compare-asm build/asm-llm --check-hf --max-tokens 32
python scripts/hf_stream_ref.py --model-dir models/qwen3-1.7b-bf16 --asmbin models/qwen3-1.7b-q8_0.asmbin \
    --compare-asm build/asm-llm --max-tokens 32
python scripts/hf_stream_ref.py --model-dir models/qwen3-4b-bf16 --asmbin models/qwen3-4b-q8_0.asmbin \
    --compare-asm build/asm-llm --max-tokens 24 --no-cache --teacher-forced 6
```

## 5. MoE and untied-head unit tests on tiny random models

```bash
# 16 experts / top-4, and 128 experts / top-8 (the real routing shape), untied lm_head, random norms
python scripts/make_tiny_moe.py --out models/qwen3-moe-tiny
python scripts/make_tiny_moe.py --out models/qwen3-moe-tiny128 --experts 128 --topk 8 --layers 4 --seed 1
for m in qwen3-moe-tiny qwen3-moe-tiny128; do
  python scripts/export_weights.py --model-dir models/$m --out models/$m-q8_0.asmbin
  python scripts/hf_stream_ref.py --model-dir models/$m --asmbin models/$m-q8_0.asmbin \
      --compare-asm build/asm-llm --check-hf --max-tokens 24 --teacher-forced 23
done
```
To cover a tiny *dense untied* model as well, build a `Qwen3ForCausalLM` with `tie_word_embeddings=False`
(hidden 512, 3 layers, 8 heads / 2 kv heads, head_dim 128), save it with the Qwen3 tokenizer and run the same two commands.

### Real-weight MoE check without a big box (30B-A3B truncated to 4 layers)
```bash
D=models/qwen3-30b-a3b-4L
hf download Qwen/Qwen3-30B-A3B --include "*.json" --include model-00001-of-00016.safetensors \
   --include model-00002-of-00016.safetensors --include model-00016-of-00016.safetensors --local-dir $D
python - <<'PY'
import json,re
D='models/qwen3-30b-a3b-4L'
c=json.load(open(f'{D}/config.json')); c['num_hidden_layers']=4; json.dump(c,open(f'{D}/config.json','w'))
i=json.load(open(f'{D}/model.safetensors.index.json'))
i['weight_map']={k:v for k,v in i['weight_map'].items() if not re.match(r'model\.layers\.(\d+)\.',k) or int(k.split('.')[2])<4}
json.dump(i,open(f'{D}/model.safetensors.index.json','w'))
PY
python scripts/export_weights.py --model-dir $D --out models/qwen3-30b-a3b-4L-q8_0.asmbin
python scripts/hf_stream_ref.py --model-dir $D --asmbin models/qwen3-30b-a3b-4L-q8_0.asmbin \
    --compare-asm build/asm-llm --max-tokens 24 --teacher-forced 12
```
This uses real weights and real shapes (hidden 2048, 32 q / 4 kv heads, 128 experts, moe_hidden 768,
untied lm_head). The text it generates is gibberish because 44 of the 48 layers are missing, so only the numbers matter.

## 6. Results (measured on the box in §1, `-t 8`, Q8_0 with fp16 scales, FAST_Q8=1)

| model | asm vs FP32 ref: prefill logit cosine | greedy match | teacher-forced top-1 | decode tok/s |
|---|---|---|---|---|
| Qwen3-0.6B (logits bit-identical to upstream) | 0.9993875 | 31/32 | - | ~55 (range 36-90) |
| Qwen3-1.7B | 0.9996689 | 25/32 | - | ~21 (10.6-22) |
| Qwen3-4B | 0.9983207 | 24/24 | 6/6, mean cos 0.99983, min 0.99971 | ~8.5-9 |
| tiny dense, untied lm_head (v3) | 0.9993681 | 13/24 * | - | - |
| tiny MoE, 16 experts / top-4 | 0.9996247 | 24/24 | - | - |
| tiny MoE, 128 experts / top-8 | 0.9986525 | 3/24 * | 18/23, all flips at ref gap <= 0.134 | - |
| **real Qwen3-30B-A3B weights, layers 0-3 of 48** | 0.9991118 | 11/24 * | 11/12, the one flip at ref gap 0.018 | 33.5 (4 layers only) |

The reference itself checked against transformers FP32: 0.6B max-abs 3e-5, cosine 1.000000000, greedy 32/32.
Tiny MoE models: max-abs ≤ 5e-6, cosine 1.000000000, greedy 24/24.

\* Random or truncated models give nearly flat logits, so greedy decoding forks at near-ties. The
teacher-forced column shows every top-1 flip happened where the reference's own top-2 gap was smaller
than the Q8 activation-quantization error (max-abs ~0.2), which points to quantization noise rather than a routing bug.

`python scripts/test_math.py`: all kernel tests pass (matmul v1/v2 max-abs ≤ 9.5e-7).

## 7. Not tested yet, and how to test it on a Gen10

Not run: Qwen3-8B, 14B, 32B (dense, untied, and 14B/32B need the raised `Q8_MAX_K`), the full
Qwen3-30B-A3B, Qwen3-235B-A22B, multi-socket / NUMA behaviour, more than 8 threads, and the bare-metal OS with any model larger than 0.6B.

Steps on an AVX2 host with ≥ 384 GB RAM (e.g. DL360 Gen10):
```bash
lscpu | grep -E "Model name|Socket|NUMA"; grep -o -w -E 'avx2|fma|f16c|avx512f|avx512_vnni' /proc/cpuinfo | sort -u
make all && python scripts/test_math.py
# Dense untied models
for m in 8B 14B 32B; do
  hf download Qwen/Qwen3-$m --include "*.json" --include "*.safetensors" --local-dir models/qwen3-$m
  python scripts/export_weights.py --model-dir models/qwen3-$m --out models/qwen3-$m.asmbin
  python scripts/hf_stream_ref.py --model-dir models/qwen3-$m --asmbin models/qwen3-$m.asmbin \
      --compare-asm build/asm-llm --threads $(nproc) --max-tokens 24 --no-cache --teacher-forced 6
done
# MoE
hf download Qwen/Qwen3-30B-A3B --include "*.json" --include "*.safetensors" --local-dir models/qwen3-30b-a3b
python scripts/export_weights.py --model-dir models/qwen3-30b-a3b --out models/qwen3-30b-a3b.asmbin
python scripts/hf_stream_ref.py --model-dir models/qwen3-30b-a3b --asmbin models/qwen3-30b-a3b.asmbin \
    --compare-asm build/asm-llm --threads $(nproc) --max-tokens 16 --no-cache --teacher-forced 4
# 235B-A22B: ~470 GB of BF16 plus ~249 GB of Q8 .asmbin on disk; same commands
# Throughput: compare single-socket vs interleaved
numactl --cpunodebind=0 --membind=0 ./build/asm-llm -m M.asmbin -p "Hello" -n 128 -t <cores on node 0>
numactl --interleave=all ./build/asm-llm -m M.asmbin -p "Hello" -n 128 -t $(nproc)
```
Pass criteria (as above): prefill cosine ≥ 0.998 against the FP32 reference, plus teacher-forced top-1
flips only where the reference gap is small (< ~0.3).

Expected decode speed if the Gen10 delivers 60-100 GB/s of effective memory bandwidth (estimates, not measured):

| model | est. tok/s |
|---|---|
| 8B | 7-11 |
| 14B | 4-6 |
| 32B | 2-3 |
| 30B-A3B | 8-15, or 15-25 once experts are batched into one dispatch |
| 235B-A22B Q8 | 2.5-4 |
| 235B-A22B with 4-bit experts | 4-6 |

## 8. Known limits
* The bare-metal OS (Phase 2) identity-maps only 0-4 GiB and loads the model as a Multiboot1 module
  (32-bit addresses), so it can only run models up to ~3 GB. Use the Linux binary for anything bigger.
  That work is tracked separately.
* Unsupported: mixed dense/sparse layer stacks (`mlp_only_layers`, `decoder_sparse_step` > 1), shared
  experts (Qwen2-MoE style), and YaRN or other rope scaling. The exporter refuses these explicitly.
* MoE decode makes 2 thread-pool dispatches per routed expert (16 per layer), which costs speed on small
  experts. Batching all experts into one job per layer is the next optimization.
* The KV cache is FP32. No 4-bit weight format exists yet.
