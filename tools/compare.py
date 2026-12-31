#!/usr/bin/env python3
"""Compares the engine's logits with llama.cpp's on the models of make_models.py.

llama.cpp rounds vectors to 8 bits where weights have few bits, and is then up to a tenth off itself. So for such models the reference is
what llama.cpp computes from the same weights as F32 (tools/widen.py). Fails when scores are further off than 16 bits explain. A single
token may be: when two experts are almost equally good, the smallest difference decides which one it gets.

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/compare.py LLM_LAB REF_LOGITS MODEL_DIR [OPTIONS OF LLM_LAB]
"""
import glob, os, subprocess, sys
import numpy as np


def distance(got, want):
    """How far the scores of the middle token are off, for a deviation of 1 of its scores, and how often the best token is the same."""
    return float(np.median(np.sqrt(((got - want) ** 2).mean(1) / want.var(1)))), float((got.argmax(1) == want.argmax(1)).mean())


def fine(err, same):
    return err <= 1.5e-3 and same >= 0.95


def exact_twin(path):
    """The same model with weights of 32 bits."""
    name = os.path.basename(path)
    if "f32" in name:
        return path
    twin = os.path.join(os.path.dirname(path), "exact", name)
    if not os.path.exists(twin):
        os.makedirs(os.path.dirname(twin), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "widen.py"), path, twin + ".part"], check=True, stdout=subprocess.DEVNULL)
        os.replace(twin + ".part", twin)
    return twin


def reference(ref, path, ids):
    raw = subprocess.run([ref, path, ids, "one"], check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.float32).reshape(ids.count(",") + 1, -1)


if __name__ == "__main__":
    lab, ref, folder = sys.argv[1:4]
    extra = sys.argv[4:]
    rng = np.random.default_rng(7)
    bad = 0
    for path in sorted(glob.glob(os.path.join(folder, "*.gguf"))):
        packed = path[:-5] + ".llm"
        subprocess.run([lab, "pack", path, packed], check=True, stderr=subprocess.DEVNULL)
        ids = ",".join(str(x) for x in rng.integers(0, 500, 90))
        twin = exact_twin(path)
        want = reference(ref, twin, ids)
        line = os.path.basename(path)[:-5].ljust(26)
        for name, args in (("one by one", ["--batch", "1"]), ("batches of 37", ["--batch", "37"])):
            r = subprocess.run([lab, "logits", packed, "--tokens", ids, "--context-bits", "16", "--ram", "64", *args, *extra], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode:
                line += f"  {name}: {r.stderr.decode().strip()}"
                bad += 1
                continue
            err, same = distance(np.frombuffer(r.stdout, np.float32).reshape(want.shape), want)
            line += f"  {name}: error {err:.1e}, same best token {same:.0%}"
            if not fine(err, same):
                bad += 1
                line += " TOO FAR"
        if twin != path:
            err, same = distance(reference(ref, path, ids), want)
            line += f"  (llama.cpp itself: {err:.1e}, {same:.0%})"
        print(line, flush=True)
    sys.exit(bad > 0)
