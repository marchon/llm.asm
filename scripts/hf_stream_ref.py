#!/usr/bin/env python3
"""
Low-RAM FP32 reference for Qwen3 dense + Qwen3-MoE, straight from HF safetensors.

Weights are kept as BF16 (or memory-mapped) and upcast to FP32 one layer at a
time, so a 4B model needs ~8 GB instead of 16 GB and 30B-A3B only touches the
experts it routes to. Math mirrors transformers' Qwen3/Qwen3MoE modeling code.

Modes:
  --check-hf          : also run transformers AutoModelForCausalLM (FP32) and
                        compare (validates this reference; small models only)
  --compare-asm BIN   : run build/asm-llm on the .asmbin and compare logits +
                        greedy tokens against this reference
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import TensorSource  # noqa: E402

torch.set_grad_enabled(False)


class StreamQwen3:
    def __init__(self, model_dir, cache_bf16=True):
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        self.c = c
        self.src = TensorSource(model_dir)
        self.dim = c["hidden_size"]
        self.L = c["num_hidden_layers"]
        self.nh = c["num_attention_heads"]
        self.nkv = c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.dim // self.nh
        self.eps = c["rms_norm_eps"]
        self.theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        self.E = int(c.get("num_experts") or c.get("num_local_experts") or 0)
        self.topk = int(c.get("num_experts_per_tok") or 0)
        self.norm_topk = bool(c.get("norm_topk_prob", False))
        self.tied = bool(c.get("tie_word_embeddings", True))
        self.cache_bf16 = cache_bf16
        self._cache = {}

    def W(self, name):
        if name in self._cache:
            return self._cache[name].float()
        t = torch.from_numpy(self.src.full(name))
        if self.cache_bf16:
            self._cache[name] = t.to(torch.bfloat16)
        return t

    def rms(self, x, w):
        var = x.pow(2).mean(-1, keepdim=True)
        return w * (x * torch.rsqrt(var + self.eps))

    def rope(self, x, pos):
        # x: [T, H, hd]; positions pos: [T]
        inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, dtype=torch.int64).float() / self.hd))
        f = pos[:, None].float() * inv[None, :]
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
        h = self.hd // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], -1)
        return x * cos + rot * sin

    def moe(self, l, h):
        p = f"model.layers.{l}.mlp"
        logits = h @ self.W(f"{p}.gate.weight").T  # [T, E]
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        w, idx = torch.topk(probs, self.topk, dim=-1)
        if self.norm_topk:
            w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(h)
        for e in torch.unique(idx).tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            xe = h[rows]
            ep = f"{p}.experts.{e}"
            y = (torch.nn.functional.silu(xe @ self.W(f"{ep}.gate_proj.weight").T) * (xe @ self.W(f"{ep}.up_proj.weight").T)) @ self.W(f"{ep}.down_proj.weight").T
            out.index_add_(0, rows, y * w[rows, slot, None])
        return out

    def forward(self, ids, kv, start_pos, want_logits=True):
        T = len(ids)
        emb = np.stack([self.src.rows("model.embed_tokens.weight", i, i + 1)[0] for i in ids])
        x = torch.from_numpy(emb)
        pos = torch.arange(start_pos, start_pos + T)
        g = self.nh // self.nkv
        for l in range(self.L):
            p = f"model.layers.{l}"
            h = self.rms(x, self.W(f"{p}.input_layernorm.weight"))
            q = (h @ self.W(f"{p}.self_attn.q_proj.weight").T).view(T, self.nh, self.hd)
            k = (h @ self.W(f"{p}.self_attn.k_proj.weight").T).view(T, self.nkv, self.hd)
            v = (h @ self.W(f"{p}.self_attn.v_proj.weight").T).view(T, self.nkv, self.hd)
            q = self.rope(self.rms(q, self.W(f"{p}.self_attn.q_norm.weight")), pos)
            k = self.rope(self.rms(k, self.W(f"{p}.self_attn.k_norm.weight")), pos)
            if l not in kv:
                kv[l] = (k, v)
            else:
                kv[l] = (torch.cat([kv[l][0], k]), torch.cat([kv[l][1], v]))
            K, V = kv[l]
            S = K.shape[0]
            Kh = K.repeat_interleave(g, dim=1).transpose(0, 1)  # [H, S, hd]
            Vh = V.repeat_interleave(g, dim=1).transpose(0, 1)
            att = (q.transpose(0, 1) @ Kh.transpose(1, 2)) / math.sqrt(self.hd)  # [H, T, S]
            mask = torch.arange(S)[None, :] > (pos[:, None])
            att = att.masked_fill(mask[None], float("-inf")).softmax(-1)
            o = (att @ Vh).transpose(0, 1).reshape(T, self.nh * self.hd)
            x = x + o @ self.W(f"{p}.self_attn.o_proj.weight").T
            h = self.rms(x, self.W(f"{p}.post_attention_layernorm.weight"))
            if self.E:
                x = x + self.moe(l, h)
            else:
                x = x + (torch.nn.functional.silu(h @ self.W(f"{p}.mlp.gate_proj.weight").T) * (h @ self.W(f"{p}.mlp.up_proj.weight").T)) @ self.W(f"{p}.mlp.down_proj.weight").T
        if not want_logits:
            return None
        x = self.rms(x[-1:], self.W("model.norm.weight"))
        head = "model.embed_tokens.weight" if self.tied or "lm_head.weight" not in self.src else "lm_head.weight"
        out = []
        V = self.src.shape(head)[0]
        for r0 in range(0, V, 16384):
            r1 = min(V, r0 + 16384)
            out.append(x @ torch.from_numpy(self.src.rows(head, r0, r1)).T)
        return torch.cat(out, -1)[0].numpy()

    def greedy(self, ids, n, eos=(151645, 151643)):
        kv = {}
        lg = self.forward(ids, kv, 0)
        first = lg.copy()
        self.step_logits = [lg.copy()]
        gen = []
        pos = len(ids)
        for step in range(n):
            t = int(np.argmax(lg))
            if t in eos:
                break
            gen.append(t)
            if step == n - 1:
                break
            lg = self.forward([t], kv, pos)
            self.step_logits.append(lg.copy())
            pos += 1
        return first, gen


def chat_ids(model_dir, prompt, think=False):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=think)
    return tok, tok.encode(s, add_special_tokens=False)


def metrics(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.max(np.abs(a - b))), float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--asmbin")
    ap.add_argument("--compare-asm")
    ap.add_argument("--check-hf", action="store_true")
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", help="comma-separated raw token ids instead of chat prompt")
    ap.add_argument("--teacher-forced", type=int, default=0, help="also compare asm logits at N evenly spaced decode steps fed the reference tokens")
    ap.add_argument("--no-cache", action="store_true", help="do not keep BF16 weights in RAM (MoE / big models)")
    args = ap.parse_args()

    if args.tokens:
        ids = [int(x) for x in args.tokens.split(",")]
        tok = None
    else:
        tok, ids = chat_ids(args.model_dir, args.prompt)
    print(f"prompt tokens ({len(ids)}): {ids}")
    m = StreamQwen3(args.model_dir, cache_bf16=not args.no_cache)
    t0 = time.time()
    ref_lg, ref_gen = m.greedy(ids, args.max_tokens)
    print(f"[stream FP32 ref] {time.time() - t0:.1f}s gen={ref_gen}")
    if tok:
        print(f"  decoded: {tok.decode(ref_gen)!r}")

    if args.check_hf:
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
        hf.eval()
        inp = torch.tensor([ids])
        hf_lg = hf(inp).logits[0, -1].numpy()
        hf_gen = hf.generate(inp, max_new_tokens=args.max_tokens, do_sample=False, attention_mask=torch.ones_like(inp))[0, len(ids):].tolist()
        hf_gen = [t for t in hf_gen]
        for i, t in enumerate(hf_gen):
            if t in (151645, 151643):
                hf_gen = hf_gen[:i]
                break
        md, cos = metrics(ref_lg, hf_lg)
        print(f"[stream ref vs transformers FP32] max_abs={md:.6f} cos={cos:.9f} top1={int(np.argmax(ref_lg)) == int(np.argmax(hf_lg))} greedy_prefix={prefix(ref_gen, hf_gen)}/{min(len(ref_gen), len(hf_gen))}")
        del hf

    if args.compare_asm:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            dump = tf.name
        cmd = [args.compare_asm, "-m", args.asmbin, "-n", str(args.max_tokens), "-t", str(args.threads), "--dump-logits", dump, "--print-tokens", "--tokens", ",".join(map(str, ids))]
        t0 = time.time()
        pr = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        asm_lg = np.fromfile(dump, dtype="<f4")
        os.unlink(dump)
        gen = []
        for line in pr.stderr.splitlines():
            if line.startswith("GEN_TOKENS:"):
                gen = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]
        md, cos = metrics(asm_lg, ref_lg)
        print(f"[asm-llm vs stream FP32 ref] max_abs={md:.6f} cos={cos:.7f} top1={int(np.argmax(asm_lg)) == int(np.argmax(ref_lg))} greedy_prefix={prefix(gen, ref_gen)}/{min(len(gen), len(ref_gen))} ({time.time() - t0:.1f}s)")
        print(f"  asm gen={gen}")
        if tok:
            print(f"  asm decoded: {tok.decode(gen)!r}")
        for line in pr.stderr.splitlines():
            if line.startswith("[asm-llm]"):
                print("  " + line)
        if pr.returncode != 0:
            print(f"  asm exit code {pr.returncode}: {pr.stderr[-500:]}")

        if args.teacher_forced and len(ref_gen) > 1:
            steps = sorted(set(np.linspace(1, len(ref_gen) - 1, args.teacher_forced).astype(int).tolist()))
            coss, tops, flips = [], 0, []
            for st in steps:
                seq = ids + ref_gen[:st]
                with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
                    dump = tf.name
                subprocess.run([args.compare_asm, "-m", args.asmbin, "-n", "1", "-t", str(args.threads), "--dump-logits", dump, "--tokens", ",".join(map(str, seq))], capture_output=True)
                a = np.fromfile(dump, dtype="<f4"); os.unlink(dump)
                r = m.step_logits[st]
                _, c = metrics(a, r)
                coss.append(c)
                srt = np.sort(r)
                if int(np.argmax(a)) == int(np.argmax(r)):
                    tops += 1
                else:
                    flips.append((st, round(float(srt[-1] - srt[-2]), 4), round(float(r[int(np.argmax(r))] - r[int(np.argmax(a))]), 4)))
            print(f"[teacher-forced asm vs ref] steps={len(steps)} min_cos={min(coss):.7f} mean_cos={float(np.mean(coss)):.7f} top1={tops}/{len(steps)}")
            if flips:
                print(f"  top1 flips (step, ref top1-top2 gap, ref logit gap to asm pick): {flips}")


if __name__ == "__main__":
    main()
