#!/usr/bin/env python3
"""Compares what the GPU part computes with llama.cpp, on the models of make_models.py and with a pretended GPU (gpu/fake_cuda.c).

Also checks that a model runs the same from its GGUF file, from several files and from a packed one, and that guesses don't change a reply.

usage: LD_LIBRARY_PATH=folder of the pretended GPU python3 tools/compare_gpu.py LLM_LAB REF_LOGITS REF_AHEAD MODEL_DIR
"""
import glob, os, subprocess, sys
import numpy as np

lab, ref, ref_ahead, folder = sys.argv[1:5]
rng = np.random.default_rng(11)
N = 150
ids = ",".join(str(x) for x in rng.integers(0, 500, N))
bad = 0


def out(*command, env=None):
    r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, **(env or {})})
    if r.returncode:
        raise SystemExit(f"{' '.join(command)[:300]}\n{r.stderr.decode(errors='replace')[-600:]}")
    return r.stdout


def judge(what, fine):
    global bad
    bad += not fine
    print(what + ("" if fine else "  WRONG"))


def scores(raw):
    return np.frombuffer(raw, np.float32).reshape(N, -1)


def error(got, want):
    return float(np.sqrt(((got - want) ** 2).mean() / want.var()))


for path in sorted(glob.glob(os.path.join(folder, "*.gguf"))):
    name, packed = os.path.basename(path)[:-5], path[:-5] + ".llm"
    if not os.path.exists(packed):
        continue
    want = scores(out(ref, path, ids, "one"))
    exact = ("f32" in name or "f16" in name) and "apart" not in name
    line = name.ljust(20)
    fine = True
    for how, more, env in (("alone", ["--batch", "1"], {}), ("together", [], {}), ("other order", [], {"FAKE_CUDA_BACKWARD": "1"})):
        got = scores(out(lab, "logits", packed, "--tokens", ids, "--gpu", "--context", "1024", *more, env=env))
        err, same = error(got, want), (got.argmax(1) == want.argmax(1)).mean()
        line += f"  {how}: error {err:.1e}, same best token {same:.0%}"
        fine = fine and err <= (2e-3 if exact else 8e-2) and same >= (1 if exact else 0.85 if "iq" in name else 0.9)
    judge(line, fine)
    for where in ([], ["--gpu", "--context", "1024"]):
        args = ["--tokens", ids, *where]
        judge(f"  from the GGUF file{' on the GPU' if where else ''}", out(lab, "logits", path, *args) == out(lab, "logits", packed, *args))

for path in sorted(glob.glob(os.path.join(folder, "qwen4exp-*-ahead.gguf")) + glob.glob(os.path.join(folder, "qwen4exp-*-calm.gguf"))):
    want = scores(out(ref_ahead, path, ids))
    got = scores(out(lab, "logits", path, "--tokens", ids, "--gpu", "--ahead", "--context", "1024"))
    judge(f"{os.path.basename(path)}: the layer that guesses ahead has error {error(got, want):.1e}", error(got, want) < 2e-3)
    for heat in ("0", "0.7"):
        said = {out(lab, "run", path, "--raw", "-p", "hello there", "-n", "200", "--temp", heat, "--gpu", "--context", "1024", "--guess", str(g)) for g in (0, 1, 3, 7)}
        judge(f"  0, 1, 3 and 7 guesses give {len(said)} text at --temp {heat}", len(said) == 1)

parts = sorted(glob.glob(os.path.join(folder, "parts", "*.gguf")))
if parts:
    whole = out(lab, "logits", os.path.join(folder, "qwen4exp-q4_k.gguf"), "--tokens", ids)
    judge(f"a model in {len(parts)} files", out(lab, "logits", parts[0], "--tokens", ids) == whole)
sys.exit(bad > 0)
