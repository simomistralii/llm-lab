#!/usr/bin/env python3
"""Writes tiny random GGUF models that exercise every architecture and weight format of the engine.

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/make_models.py OUT_DIR
"""
import sys, os
import numpy as np
import gguf

T = gguf.GGMLQuantizationType


def vocab(w, n):
    vis = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, k = {}, 0
    for b in range(256):
        if b in vis:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + k)
            k += 1
    toks = [chars[b] for b in range(256)]
    merges = []
    for a in "ĠtheaiounTS":
        for b in "theaiounrs":
            if a + b not in toks:
                toks.append(a + b)
                merges.append(a + " " + b)
    toks = toks[: n - 1]
    merges = [m for m in merges if m.replace(" ", "") in toks]
    types = [1] * len(toks)
    while len(toks) < n - 1:
        toks.append(f"<unused{len(toks)}>")
        types.append(5)
    toks.append("<|end|>")
    types.append(3)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(n - 1)


def model(path, arch, quant, expert_quant=None, embd=256, ff=512, heads=4, kv=2, dim=64, layers=3, experts=0, used=0, n=512, ctx=4096, seed=1, tied=False):
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(path, arch)
    w.add_name(os.path.basename(path))
    w.add_context_length(ctx)
    w.add_embedding_length(embd)
    w.add_block_count(layers)
    w.add_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_key_length(dim)
    w.add_value_length(dim)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(150000.0 if arch == "gpt-oss" else 10000.0)
    if arch == "llama":
        w.add_rope_dimension_count(dim)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(used)
        w.add_expert_feed_forward_length(ff)
    if arch == "gpt-oss":
        w.add_sliding_window(24)
        w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        w.add_rope_scaling_factor(32.0)
        w.add_rope_scaling_orig_ctx_len(4096)
    vocab(w, n)

    def add(name, shape, q=T.F32, scale=None):
        x = (rng.standard_normal(shape) * (scale or 1.0 / np.sqrt(shape[-1]))).astype(np.float32)
        if q == T.MXFP4:
            # gguf-py can't round to this format: random blocks with ordinary exponents instead.
            blocks = int(np.prod(shape)) // 32
            raw = rng.integers(0, 256, (blocks, 17), dtype=np.uint8)
            raw[:, 0] = rng.integers(121, 124, blocks)
            raw = raw.reshape(*shape[:-1], shape[-1] // 32 * 17)
            w.add_tensor(name, raw, raw_dtype=q)
        elif q == T.F32:
            w.add_tensor(name, x)
        else:
            w.add_tensor(name, gguf.quants.quantize(x, q), raw_dtype=q)

    def ones(name, k):
        w.add_tensor(name, (1 + 0.1 * rng.standard_normal(k)).astype(np.float32))

    q = quant
    xq = expert_quant or quant
    add("token_embd.weight", (n, embd), q if q != T.MXFP4 else T.F16, 1.0)
    ones("output_norm.weight", embd)
    if not tied:
        add("output.weight", (n, embd), q if q != T.MXFP4 else T.Q8_0)
    for i in range(layers):
        b = f"blk.{i}."
        ones(b + "attn_norm.weight", embd)
        ones(b + ("post_attention_norm.weight" if arch == "gpt-oss" else "ffn_norm.weight"), embd)
        aq = q if q != T.MXFP4 else T.Q8_0
        add(b + "attn_q.weight", (heads * dim, embd), aq)
        add(b + "attn_k.weight", (kv * dim, embd), aq)
        add(b + "attn_v.weight", (kv * dim, embd), aq)
        add(b + "attn_output.weight", (embd, heads * dim), aq)
        if arch in ("qwen2", "gpt-oss"):
            for t, k in (("q", heads * dim), ("k", kv * dim), ("v", kv * dim)):
                add(b + f"attn_{t}.bias", (k,), T.F32, 0.1)
        if arch.startswith("qwen3"):
            ones(b + "attn_q_norm.weight", dim)
            ones(b + "attn_k_norm.weight", dim)
        if arch == "gpt-oss":
            add(b + "attn_output.bias", (embd,), T.F32, 0.1)
            add(b + "attn_sinks.weight", (heads,), T.F32, 1.0)
        if experts:
            add(b + "ffn_gate_inp.weight", (experts, embd), T.F32, 0.3)
            add(b + "ffn_gate_exps.weight", (experts, ff, embd), xq)
            add(b + "ffn_up_exps.weight", (experts, ff, embd), xq)
            add(b + "ffn_down_exps.weight", (experts, embd, ff), xq)
            if arch == "gpt-oss":
                add(b + "ffn_gate_inp.bias", (experts,), T.F32, 0.1)
                add(b + "ffn_gate_exps.bias", (experts, ff), T.F32, 0.1)
                add(b + "ffn_up_exps.bias", (experts, ff), T.F32, 0.1)
                add(b + "ffn_down_exps.bias", (experts, embd), T.F32, 0.1)
        else:
            add(b + "ffn_gate.weight", (ff, embd), q)
            add(b + "ffn_up.weight", (ff, embd), q)
            add(b + "ffn_down.weight", (embd, ff), q)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    p = lambda name: os.path.join(out, name + ".gguf")
    model(p("llama-f32"), "llama", T.F32)
    model(p("llama-q8_0"), "llama", T.Q8_0, tied=True)
    model(p("qwen2-q4_0"), "qwen2", T.Q4_0)
    model(p("qwen3-f16"), "qwen3", T.F16)
    model(p("qwen3moe-f32"), "qwen3moe", T.F32, experts=8, used=3)
    model(p("qwen3moe-q4_0"), "qwen3moe", T.Q4_0, experts=16, used=4)
    model(p("gpt-oss-mxfp4"), "gpt-oss", T.MXFP4, experts=8, used=4)
    model(p("gpt-oss-f32"), "gpt-oss", T.F32, experts=8, used=2)
