#!/usr/bin/env python3
"""Writes a large qwen3moe model with random weights, to measure speed and memory without a download.

Its shape is that of Qwen3-30B-A3B in Q4_K_M, with fewer layers if you ask for them. Random routers choose all experts about
equally often, which is the worst case for a cache: real models have favourites.

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/make_large.py VOCAB.gguf OUT.gguf [LAYERS]
"""
import sys
import numpy as np
import gguf

T = gguf.GGMLQuantizationType
source, out = sys.argv[1:3]
layers = int(sys.argv[3]) if len(sys.argv) > 3 else 48
EMBD, FF, EXPERTS, USED, HEADS, KV, DIM = 2048, 768, 128, 8, 32, 4, 128
rng = np.random.default_rng(1)
r = gguf.GGUFReader(source)
f = lambda k: r.fields["tokenizer.ggml." + k]
toks = [bytes(f("tokens").parts[i]) for i in f("tokens").data]
w = gguf.GGUFWriter(out, "qwen3moe", use_temp_file=False)
w.add_name("random-moe")
w.add_context_length(40960), w.add_embedding_length(EMBD), w.add_block_count(layers), w.add_feed_forward_length(FF)
w.add_head_count(HEADS), w.add_head_count_kv(KV), w.add_key_length(DIM), w.add_value_length(DIM)
w.add_layer_norm_rms_eps(1e-6), w.add_rope_freq_base(1000000.0)
w.add_expert_count(EXPERTS), w.add_expert_used_count(USED), w.add_expert_feed_forward_length(FF)
w.add_tokenizer_model("gpt2"), w.add_tokenizer_pre("qwen2"), w.add_token_list(toks)
w.add_token_types([int(f("token_type").parts[i][0]) for i in f("token_type").data])
w.add_token_merges([bytes(f("merges").parts[i]) for i in f("merges").data])


def blocks(shape):
    """Random Q4_K blocks: 144 bytes for 256 weights whose mean is near 0."""
    n = int(np.prod(shape)) // 256
    b = np.frombuffer(bytearray(rng.bytes(n * 144)), np.uint8).reshape(n, 144)
    scale = np.float16(1.0 / np.sqrt(shape[-1]) / 32 / 4.6)
    b[:, 0:2] = np.frombuffer(scale.tobytes(), np.uint8)
    b[:, 2:4] = np.frombuffer(np.float16(scale * 7.5).tobytes(), np.uint8)
    b[:, 4:8] = 32 | b[:, 4:8] & 31  # The first scales and minimums are 32 to 63, and close to each other.
    b[:, 8:12] = b[:, 4:8]
    b[:, 12:16] = (b[:, 12:16] & 15) * 17
    return b.reshape(*shape[:-1], shape[-1] // 256 * 144)


names = [("token_embd.weight", (len(toks), EMBD)), ("output.weight", (len(toks), EMBD)), ("output_norm.weight", (EMBD,))]
for i in range(layers):
    names += [(f"blk.{i}.{k}.weight", s) for k, s in (
        ("attn_norm", (EMBD,)), ("ffn_norm", (EMBD,)), ("attn_q_norm", (DIM,)), ("attn_k_norm", (DIM,)),
        ("attn_q", (HEADS * DIM, EMBD)), ("attn_k", (KV * DIM, EMBD)), ("attn_v", (KV * DIM, EMBD)), ("attn_output", (EMBD, HEADS * DIM)),
        ("ffn_gate_inp", (EXPERTS, EMBD)),
        ("ffn_gate_exps", (EXPERTS, FF, EMBD)), ("ffn_up_exps", (EXPERTS, FF, EMBD)), ("ffn_down_exps", (EXPERTS, EMBD, FF)))]
for name, s in names:
    if len(s) == 1 or "gate_inp" in name:
        w.add_tensor_info(name, s, np.dtype(np.float32), int(np.prod(s)) * 4)
    else:
        w.add_tensor_info(name, s[:-1] + (s[-1] // 256 * 144,), np.dtype(np.uint8), int(np.prod(s)) // 256 * 144, raw_dtype=T.Q4_K)
w.write_header_to_file(), w.write_kv_data_to_file(), w.write_ti_data_to_file()
for name, s in names:
    x = np.ones(s, np.float32) if len(s) == 1 else (rng.standard_normal(s) * 0.05).astype(np.float32) if "gate_inp" in name else blocks(s)
    w.write_tensor_data(x)
w.close()
