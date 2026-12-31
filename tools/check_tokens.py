#!/usr/bin/env python3
"""Compares the engine's tokens with llama.cpp's, on the vocabularies that llama.cpp comes with.

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/check_tokens.py LLM_LAB LLAMA_CPP WORK_DIR REF_TOKENS
"""
import os, random, subprocess, sys
import numpy as np
import gguf

lab, llama, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
random.seed(3)


def vocab_model(source, pre, path):
    r = gguf.GGUFReader(source)
    f = lambda k: r.fields["tokenizer.ggml." + k]
    toks = [bytes(f("tokens").parts[i]) for i in f("tokens").data]
    merges = [bytes(f("merges").parts[i]) for i in f("merges").data]
    types = [int(f("token_type").parts[i][0]) for i in f("token_type").data]
    w = gguf.GGUFWriter(path, "llama")
    for add, v in ((w.add_context_length, 128), (w.add_embedding_length, 32), (w.add_block_count, 1), (w.add_feed_forward_length, 32),
                   (w.add_head_count, 1), (w.add_rope_dimension_count, 32), (w.add_layer_norm_rms_eps, 1e-5)):
        add(v)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    n = len(toks)
    t = lambda name, *shape: w.add_tensor(name, np.ones(shape, np.float16 if len(shape) > 1 else np.float32))
    t("token_embd.weight", n, 32), t("output_norm.weight", 32)
    for x in ("attn_norm", "ffn_norm"):
        t(f"blk.0.{x}.weight", 32)
    for x in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        t(f"blk.0.{x}.weight", 32, 32)
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()


ALPHABETS = ["abcdefghij ABCDEFG", "0123456789 .,", " \n\r\t  ", "'stremvlLDRE ", "éàüñçßÉÀ œ", "العربية مرحبا ٠١٢", "日本語中文한국어", "🚀🦙👩‍👩‍👧é̀", "/\\{}()[]<>=+-*&^%$#@!~`|;:\"", "ǅʰⅣ½²ªſ"]


def random_text():
    out = ""
    for _ in range(random.randint(1, 12)):
        a = random.choice(ALPHABETS)
        out += "".join(random.choice(a) for _ in range(random.randint(1, 9)))
    return out


bad = 0
for source, pre in (("gpt-2", "gpt-2"), ("llama-bpe", "llama-bpe"), ("qwen2", "qwen2"), ("qwen35", "qwen35"), ("qwen35", "qwen4"), ("gpt-2", "gpt-4o")):
    base = os.path.join(llama, "models", f"ggml-vocab-{source}.gguf")
    path = os.path.join(work, f"vocab-{pre}.gguf")
    vocab_model(base, pre, path)
    subprocess.run([lab, "pack", path, path[:-5] + ".llm"], check=True)
    texts = open(base + ".inp", encoding="utf-8").read().split("\n__ggml_vocab_test__\n")
    texts += [random_text() for _ in range(3000)]
    texts += [open(os.path.join(llama, p), encoding="utf-8").read() for p in ("README.md", "src/llama-vocab.cpp", "docs/moe-cache.md")]
    texts = [t for t in texts if t and "\0" not in t]

    mine = subprocess.run([lab, "tokens", path[:-5] + ".llm"], input="\0".join(texts).encode(), stdout=subprocess.PIPE, check=True).stdout.decode().split("\n")
    theirs = subprocess.run([sys.argv[4], path], input="\0".join(texts).encode(), stdout=subprocess.PIPE, check=True).stdout.decode().split("\n")
    wrong = [i for i in range(len(texts)) if mine[i].split() != theirs[i].split()]
    bad += len(wrong)
    print(f"{pre}: {len(texts) - len(wrong)} of {len(texts)} texts have the same tokens")
    for i in wrong[:3]:
        print("  ", repr(texts[i][:80]), mine[i][:80], "|", theirs[i][:80])
sys.exit(bad > 0)
