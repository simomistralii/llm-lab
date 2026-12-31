#!/usr/bin/env python3
"""Trains a small mixture of experts (the qwen3moe architecture) on a text file and writes it as GGUF.

It is a test model: it learns to write lines that look like its text, so that tests can use a model whose
router and context mean something. Needs jax, numpy and llama.cpp's gguf-py.

usage: python3 tools/train_tiny.py TEXT OUT.gguf [STEPS]
"""
import collections, re, sys, time
import jax, jax.numpy as jnp
import numpy as np
import gguf

VOCAB, EMBD, HEADS, KV, DIM, LAYERS, EXPERTS, USED, FF, CTX = 1024, 256, 4, 2, 64, 4, 16, 4, 256, 128
text = open(sys.argv[1], encoding="ascii").read()
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500


def byte_names():
    vis = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out, k = {}, 0
    for b in range(256):
        out[b] = chr(b) if b in vis else chr(256 + k)
        k += b not in vis
    return out


# Byte-level BPE with the word rules of Qwen, which for ASCII are these.
WORDS = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
names = byte_names()
words = collections.Counter(WORDS.findall(text))
split = {w: [names[b] for b in w.encode()] for w in words}
tokens = [names[b] for b in range(256)]
merges = []
while len(tokens) < VOCAB - 1:
    pairs = collections.Counter()
    for w, n in words.items():
        s = split[w]
        for a, b in zip(s, s[1:]):
            pairs[a, b] += n
    (a, b), _ = max(pairs.items(), key=lambda x: (x[1], x[0]))
    merges.append(f"{a} {b}")
    tokens.append(a + b)
    for w in split:
        s, i = split[w], 0
        while i < len(s) - 1:
            if s[i] == a and s[i + 1] == b:
                s[i:i + 2] = [a + b]
            i += 1
tokens.append("<|endoftext|>")
index = {t: i for i, t in enumerate(tokens)}
data = np.array([index[t] for w in WORDS.findall(text) for t in split[w]], np.int32)
print(len(data), "tokens")
train, held = data[: int(len(data) * 0.95)], data[int(len(data) * 0.95):]

rng = np.random.default_rng(0)
mat = lambda *s: jnp.asarray(rng.standard_normal(s) / np.sqrt(s[-1]), jnp.float32)
params = {
    "embd": mat(VOCAB, EMBD) * 1.0, "norm": jnp.ones(EMBD), "out": mat(VOCAB, EMBD),
    "layers": [{
        "an": jnp.ones(EMBD), "fn": jnp.ones(EMBD), "qn": jnp.ones(DIM), "kn": jnp.ones(DIM),
        "q": mat(HEADS * DIM, EMBD), "k": mat(KV * DIM, EMBD), "v": mat(KV * DIM, EMBD), "o": mat(EMBD, HEADS * DIM) * 0.3,
        "r": mat(EXPERTS, EMBD), "g": mat(EXPERTS, FF, EMBD), "u": mat(EXPERTS, FF, EMBD), "d": mat(EXPERTS, EMBD, FF) * 0.3,
    } for _ in range(LAYERS)],
}
turns = 10000.0 ** (-np.arange(0, DIM, 2) / DIM)
norm = lambda x, w: x * w / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def rope(x):
    a = jnp.arange(x.shape[1])[:, None] * turns
    c, s = jnp.cos(a)[None, :, None], jnp.sin(a)[None, :, None]
    p, q = x[..., : DIM // 2], x[..., DIM // 2:]
    return jnp.concatenate([p * c - q * s, p * s + q * c], -1)


def forward(p, t):
    h = p["embd"][t]
    b, n = t.shape
    mask = jnp.where(jnp.tril(jnp.ones((n, n), bool)), 0.0, -1e9)
    balance = 0.0
    for l in p["layers"]:
        x = norm(h, l["an"])
        q = rope(norm((x @ l["q"].T).reshape(b, n, HEADS, DIM), l["qn"]))
        k = rope(norm((x @ l["k"].T).reshape(b, n, KV, DIM), l["kn"])).repeat(HEADS // KV, 2)
        v = (x @ l["v"].T).reshape(b, n, KV, DIM).repeat(HEADS // KV, 2)
        a = jax.nn.softmax(jnp.einsum("bihd,bjhd->bhij", q, k) / np.sqrt(DIM) + mask)
        h = h + jnp.einsum("bhij,bjhd->bihd", a, v).reshape(b, n, HEADS * DIM) @ l["o"].T
        x = norm(h, l["fn"])
        probs = jax.nn.softmax(x @ l["r"].T)
        least = jax.lax.top_k(probs, USED)[0][..., -1:]
        w = jnp.where(probs >= least, probs, 0.0)
        balance += EXPERTS * jnp.sum(probs.mean((0, 1)) * (w > 0).mean((0, 1)))
        w = w / w.sum(-1, keepdims=True)
        y = jax.nn.silu(jnp.einsum("bne,xfe->bnxf", x, l["g"])) * jnp.einsum("bne,xfe->bnxf", x, l["u"])
        h = h + jnp.einsum("bnxf,xef,bnx->bne", y, l["d"], w)
    return norm(h, p["norm"]) @ p["out"].T, balance


def loss(p, t):
    y, balance = forward(p, t[:, :-1])
    return -jnp.take_along_axis(jax.nn.log_softmax(y), t[:, 1:, None], -1).mean() + 0.002 * balance


@jax.jit
def step(p, m, v, i, t):
    l, g = jax.value_and_grad(loss)(p, t)
    lr = 2e-3 * jnp.minimum(1.0, i / 50) * (0.5 + 0.5 * jnp.cos(jnp.pi * i / steps)) + 1e-5
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree.map(lambda a, b: 0.99 * a + 0.01 * b * b, v, g)
    c1, c2 = 1 - 0.9 ** i, 1 - 0.99 ** i
    p = jax.tree.map(lambda x, a, b: x - lr * (a / c1 / (jnp.sqrt(b / c2) + 1e-8) + 0.02 * x), p, m, v)
    return p, m, v, l


batch = lambda d, n: np.stack([d[i:i + CTX + 1] for i in rng.integers(0, len(d) - CTX - 1, n)])
m = jax.tree.map(jnp.zeros_like, params)
v = jax.tree.map(jnp.zeros_like, params)
began = time.time()
for i in range(1, steps + 1):
    params, m, v, l = step(params, m, v, i, batch(train, 8))
    if i % 100 == 0 or i == 1:
        print(i, f"{float(l):.3f}", f"{time.time() - began:.0f} s", flush=True)
print("held out", np.mean([float(loss(params, batch(held, 8))) for _ in range(8)]))

w = gguf.GGUFWriter(sys.argv[2], "qwen3moe")
w.add_name("tiny-shakespeare-moe")
w.add_context_length(4096), w.add_embedding_length(EMBD), w.add_block_count(LAYERS), w.add_feed_forward_length(FF)
w.add_head_count(HEADS), w.add_head_count_kv(KV), w.add_key_length(DIM), w.add_value_length(DIM)
w.add_layer_norm_rms_eps(1e-6), w.add_rope_freq_base(10000.0)
w.add_expert_count(EXPERTS), w.add_expert_used_count(USED), w.add_expert_feed_forward_length(FF)
w.add_tokenizer_model("gpt2"), w.add_tokenizer_pre("qwen2"), w.add_token_list(tokens)
w.add_token_types([1] * (VOCAB - 1) + [3]), w.add_token_merges(merges), w.add_eos_token_id(VOCAB - 1)
put = lambda name, x: w.add_tensor(name, np.asarray(x, np.float32 if x.ndim == 1 else np.float16))
put("token_embd.weight", params["embd"]), put("output_norm.weight", params["norm"]), put("output.weight", params["out"])
for i, l in enumerate(params["layers"]):
    for a, b in (("an", "attn_norm"), ("fn", "ffn_norm"), ("qn", "attn_q_norm"), ("kn", "attn_k_norm"), ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"),
                 ("o", "attn_output"), ("g", "ffn_gate_exps"), ("u", "ffn_up_exps"), ("d", "ffn_down_exps")):
        put(f"blk.{i}.{b}.weight", l[a])
    w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", np.asarray(l["r"], np.float32))
w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
