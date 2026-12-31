#!/usr/bin/env python3
"""Compares the engine's logits with llama.cpp's on the models of make_models.py.

Fails when a score is further off than rounding explains, or when the best token differs more often than rounding explains.

usage: python3 tools/compare.py LLM_LAB REF_LOGITS MODEL_DIR [OPTIONS OF LLM_LAB]
"""
import glob, os, subprocess, sys
import numpy as np

lab, ref, folder = sys.argv[1:4]
extra = sys.argv[4:]
rng = np.random.default_rng(7)
bad = 0
for path in sorted(glob.glob(os.path.join(folder, "*.gguf"))):
    packed = path[:-5] + ".llm"
    subprocess.run([lab, "pack", path, packed], check=True, stderr=subprocess.DEVNULL)
    ids = ",".join(str(x) for x in rng.integers(0, 500, 90))
    want = np.frombuffer(subprocess.run([ref, path, ids, "one"], check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout, np.float32).reshape(90, -1)
    line = os.path.basename(path)[:-5].ljust(16)
    for name, args in (("one by one", ["--batch", "1"]), ("batches of 37", ["--batch", "37"])):
        r = subprocess.run([lab, "logits", packed, "--tokens", ids, "--context-bits", "16", "--ram", "64", *args, *extra], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode:
            line += f"  {name}: {r.stderr.decode().strip()}"
            bad += 1
            continue
        got = np.frombuffer(r.stdout, np.float32).reshape(want.shape)
        err = np.sqrt(((got - want) ** 2).mean() / want.var())
        same = (got.argmax(1) == want.argmax(1)).mean()
        line += f"  {name}: error {err:.1e}, same best token {same:.0%}"
        # llama.cpp rounds the context to 8 bits for rounded weights, and everything to 16 bits for BF16. This engine rounds less.
        # With the IQ formats it is llama.cpp that is off: against the same weights as f32 its best token is the same for 86 to 98%, ours for 94 to 99%.
        exact = ("f32" in path or "f16" in path) and "apart" not in path
        if not (err <= (2e-3 if exact else 8e-2) and same >= (1 if exact else 0.85 if "iq" in path else 0.9)):
            bad += 1
            line += " TOO FAR"
    print(line)
sys.exit(bad > 0)
