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


def model(path, arch, quant, expert_quant=None, embd=256, ff=512, heads=4, kv=2, dim=64, layers=3, experts=0, used=0, n=512, ctx=4096, seed=1, tied=False, far=False):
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
            w.add_tensor(name, quantize(x, q), raw_dtype=q)

    def ones(name, k):
        w.add_tensor(name, (1 + 0.1 * rng.standard_normal(k)).astype(np.float32))

    q = quant
    xq = expert_quant or quant
    add("token_embd.weight", (n, embd), q if q != T.MXFP4 else T.F16, 1.0)
    ones("output_norm.weight", embd)
    if far:
        # What Llama 3.1 does to its slower turns.
        w.add_tensor("rope_freqs.weight", np.linspace(1.0, 8.0, dim // 2, dtype=np.float32))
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


def qwen4(path, quant=T.F32, expert=T.F32, thin=T.F32, table=T.F32, merged=True, layers=8, seed=5, n=512, embd=256, budget=32, mtp=False, calm=0.0, split=0):
    """A small model of the qwen4exp kind: gated delta nets, sparse attention, several residual streams, and a table of word pairs.

    With `calm`, layers change little and the layer that guesses ahead starts like the model does, so that many of its guesses are right."""
    rng = np.random.default_rng(seed)
    arch = "qwen4exp"
    w = gguf.GGUFWriter(path, arch, split_max_tensors=split)
    streams, low, state, kh, vh, kern, heads, kv, dim, rot, idim = 4, 64, 32, 2, 4, 4, 4, 2, 64, 32, 32
    # With few heads the index often scores blocks 0, and which of those llama.cpp then takes is chance.
    ih = 8
    ff, shared, experts, used = 256, 256, 8, 3
    count = layers + (1 if mtp else 0)
    w.add_name(os.path.basename(path)), w.add_context_length(4096), w.add_embedding_length(embd), w.add_block_count(count)
    if mtp:
        w.add_nextn_predict_layers(1)
    w.add_feed_forward_length(ff), w.add_head_count(heads), w.add_head_count_kv(kv), w.add_key_length(dim), w.add_value_length(dim)
    w.add_layer_norm_rms_eps(1e-6), w.add_rope_freq_base(10000.0), w.add_rope_dimension_count(rot), w.add_rope_dimension_sections([6, 5, 5, 0])
    w.add_expert_count(experts), w.add_expert_used_count(used), w.add_expert_feed_forward_length(ff), w.add_expert_shared_feed_forward_length(shared)
    w.add_ssm_conv_kernel(kern), w.add_ssm_state_size(state), w.add_ssm_group_count(kh), w.add_ssm_time_step_rank(vh), w.add_ssm_inner_size(state * vh)
    w.add_hyper_connection_count(streams), w.add_hyper_connection_low_rank(low)
    linear = [i < layers and i % 4 != 3 for i in range(count)]
    w.add_full_attention_interval(4)
    w.add_indexer_head_count(ih), w.add_indexer_key_length(idim), w.add_indexer_top_k(budget)
    w.add_attention_compress_ratios([0 if x else 4 for x in linear])
    sizes = [1009, 1013, 1019, 1021]
    offsets = [0, 1009, 2022, 3041]
    w.add_ple_layers([1]), w.add_ple_ngram_size(3), w.add_ple_heads_per_ngram(2), w.add_ple_conv_kernel(3), w.add_ple_eos_token_id(n - 1)
    w.add_embedding_length_per_layer_input(embd // 4)
    w.add_ple_layer_multipliers([26339969870083, 18467463112347, 31415926535897]), w.add_ple_head_offsets(offsets), w.add_ple_head_vocab_sizes(sizes)
    vocab(w, n)

    def add(name, shape, q=quant, scale=1.0):
        x = (rng.standard_normal(shape) * scale / np.sqrt(shape[-1])).astype(np.float32)
        if calm and any(k in name for k in ("ssm_out", "attn_output", "ffn_down_", "ple_value")):
            x *= calm
        if name in kept:
            x = kept[name]
        if calm and ("hc_down" in name and "blk" not in name or "hc_up" in name and "blk" not in name):
            kept[f"blk.{layers}.nextn." + name.replace("output_hc", "hc_head")] = x
        if calm and "eh_proj" in name:
            x = np.concatenate([np.eye(embd), 0.1 * rng.standard_normal((embd, embd)) / 16], 1).astype(np.float32)
        w.add_tensor(name, x if q == T.F32 else quantize(x, q), raw_dtype=q)

    kept = {}

    def one(name, k, by=0.1):
        by = by * calm if calm else by
        w.add_tensor(name, (1 + by * rng.standard_normal(k)).astype(np.float32))

    def both(a, b, joint, rows_a, rows_b, cols, scale=1.0):
        if merged:
            add(joint, (rows_a + rows_b, cols), scale=scale)
        else:
            add(a, (rows_a, cols), scale=scale), add(b, (rows_b, cols), T.BF16, scale)

    def mixer(b, down, up, norm, inject):
        one(b + norm, embd * streams)
        if inject:
            both(b + down + ".weight", b + inject + ".weight", b + down + "_inject.weight", low, streams, embd * streams, 2.0)
        else:
            add(b + down + ".weight", (low, embd * streams), scale=2.0)
        add(b + up + ".weight", (embd * streams, low), thin, 4.0)

    add("token_embd.weight", (n, embd), scale=16.0)
    add("output.weight", (n, embd), scale=4.0)
    mixer("output_", "hc_down", "hc_up", "hc_norm.weight", None)
    add("per_layer_token_embd.weight", (4096, embd // 4), table, 8.0)
    for i in range(count):
        b = f"blk.{i}."
        mixer(b, "hc_attn_down", "hc_attn_up", "hc_attn_norm.weight", "hc_attn_inject")
        mixer(b, "hc_ffn_down", "hc_ffn_up", "hc_ffn_norm.weight", "hc_ffn_inject")
        if linear[i]:
            keys, values = state * kh, state * vh
            both(b + "attn_qkv.weight", b + "attn_gate.weight", b + "attn_qkv_gate.weight", keys * 2 + values, values, embd)
            w.add_tensor(b + "ssm_conv1d.weight", (0.3 + 0.2 * rng.standard_normal((keys * 2 + values, kern))).astype(np.float32))
            w.add_tensor(b + "ssm_dt.bias", rng.standard_normal(vh).astype(np.float32))
            w.add_tensor(b + "ssm_a", (-np.exp(rng.uniform(-3, 0, vh))).astype(np.float32))
            both(b + "ssm_beta.weight", b + "ssm_alpha.weight", b + "ssm_beta_alpha.weight", vh, vh, embd)
            one(b + "ssm_norm.weight", state)
            add(b + "ssm_out.weight", (embd, values))
        else:
            add(b + "attn_q.weight", (heads * dim * 2, embd))
            add(b + "attn_k.weight", (kv * dim, embd))
            add(b + "attn_v.weight", (kv * dim, embd))
            add(b + "attn_output.weight", (embd, heads * dim))
            one(b + "attn_q_norm.weight", dim), one(b + "attn_k_norm.weight", dim)
            add(b + "indexer.q_proj.weight", (ih * idim, embd)), add(b + "indexer.k_proj.weight", (idim, embd))
            one(b + "indexer.q_norm.weight", idim), one(b + "indexer.k_norm.weight", idim)
        if i == 1:
            add(b + "ple_key.weight", (embd * streams, embd)), add(b + "ple_value.weight", (embd, embd))
            for x in ("key", "query", "conv"):
                one(b + f"ple_norm_{x}.weight", embd * streams)
            w.add_tensor(b + "ple_conv1d.weight", (0.3 * rng.standard_normal((embd * streams, 3))).astype(np.float32))
        add(b + "ffn_gate_inp.weight", (experts, embd), thin, 2.0)
        add(b + "ffn_gate_exps.weight", (experts, ff, embd), expert), add(b + "ffn_up_exps.weight", (experts, ff, embd), expert)
        add(b + "ffn_down_exps.weight", (experts, embd, ff), expert)
        w.add_tensor(b + "ffn_gate_inp_shexp.weight", (rng.standard_normal(embd) / 16).astype(np.float32))
        add(b + "ffn_gate_shexp.weight", (shared, embd)), add(b + "ffn_up_shexp.weight", (shared, embd)), add(b + "ffn_down_shexp.weight", (embd, shared))
        if i >= layers:
            add(b + "nextn.eh_proj.weight", (embd, 2 * embd))
            one(b + "nextn.enorm.weight", embd), one(b + "nextn.hnorm.weight", embd * streams)
            mixer(b + "nextn.", "hc_head_down", "hc_head_up", "hc_head_norm.weight", None)
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()


def quantize(x, q):
    if q in (T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.IQ4_XS, T.IQ4_NL, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS, T.IQ3_S):
        # gguf-py can't round to these: random blocks whose scales are ordinary numbers.
        size = gguf.GGML_QUANT_SIZES[q][1]
        blocks = x.size // gguf.GGML_QUANT_SIZES[q][0]
        raw = np.random.default_rng(int(abs(x.flat[0]) * 1e6)).integers(0, 256, (blocks, size), dtype=np.uint8)
        for at, v in {T.Q4_K: ((0, 2.5e-4), (2, 2.0e-3)), T.Q5_K: ((0, 1.2e-4), (2, 2.0e-3)), T.Q3_K: ((108, 1.2e-3),), T.Q2_K: ((80, 5e-3), (82, 7e-3)),
                      T.IQ4_XS: ((0, 6e-5),), T.IQ4_NL: ((0, 1.5e-2),), T.IQ2_XXS: ((0, 1.5e-3),), T.IQ2_XS: ((0, 1.5e-3),),
                      T.IQ2_S: ((0, 1.5e-3),), T.IQ3_XXS: ((0, 6e-4),), T.IQ3_S: ((0, 1.5e-4),)}[q]:
            raw[:, at:at + 2] = np.frombuffer(np.float16(v).tobytes(), np.uint8)
        return raw.reshape(*x.shape[:-1], -1)
    return gguf.quants.quantize(x, q)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    p = lambda name: os.path.join(out, name + ".gguf")
    model(p("llama-f32"), "llama", T.F32)
    model(p("llama-q8_0"), "llama", T.Q8_0, tied=True)
    model(p("llama-f32-far"), "llama", T.F32, far=True)
    model(p("qwen2-q4_0"), "qwen2", T.Q4_0)
    model(p("qwen3-f16"), "qwen3", T.F16)
    model(p("qwen3moe-f32"), "qwen3moe", T.F32, experts=8, used=3)
    model(p("qwen3moe-q4_0"), "qwen3moe", T.Q4_0, experts=16, used=4)
    model(p("gpt-oss-mxfp4"), "gpt-oss", T.MXFP4, experts=8, used=4)
    model(p("gpt-oss-f32"), "gpt-oss", T.F32, experts=8, used=2)
    for name, q in (("q2_k", T.Q2_K), ("q3_k", T.Q3_K), ("q4_k", T.Q4_K), ("q5_k", T.Q5_K), ("iq4_xs", T.IQ4_XS),
                    ("iq2_xxs", T.IQ2_XXS), ("iq2_xs", T.IQ2_XS), ("iq2_s", T.IQ2_S), ("iq3_xxs", T.IQ3_XXS), ("iq3_s", T.IQ3_S)):
        model(p("qwen3moe-" + name), "qwen3moe", T.Q8_0, q, experts=8, used=3)
    qwen4(p("qwen4exp-f32"))
    qwen4(p("qwen4exp-f32-ahead"), mtp=True)
    qwen4(p("qwen4exp-f32-calm"), mtp=True, calm=0.3)
    qwen4(p("qwen4exp-f16-apart"), T.F16, T.BF16, T.BF16, T.F16, merged=False)
    qwen4(p("qwen4exp-q4_k"), T.Q8_0, T.Q4_K, T.BF16, T.IQ4_NL)
    os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    qwen4(os.path.join(out, "parts", "m.gguf"), T.Q8_0, T.Q4_K, T.BF16, T.IQ4_NL, split=100)
