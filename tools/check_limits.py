#!/usr/bin/env python3
"""Checks that memory limits change the speed and never the numbers.

usage: python3 tools/check_limits.py LLM_LAB PACKED_MODEL [WORK_FILE]
"""
import subprocess, sys
import numpy as np

lab, model = sys.argv[1:3]
work = sys.argv[3] if len(sys.argv) > 3 else "/tmp/llm-lab-context"
ids = ",".join(str(x) for x in np.random.default_rng(5).integers(0, 500, 900))


def logits(*args):
    r = subprocess.run([lab, "logits", model, "--tokens", ids, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        sys.exit(r.stderr.decode())
    return r.stdout, r.stderr.decode().strip()


full, note = logits("--ram", "4096", "--batch", "100")
print("everything in memory:", note)
bad = 0
for name, args in (
    ("few experts", ["--ram", "4", "--batch", "100"]),
    ("old context on disk", ["--ram", "4096", "--batch", "100", "--context-ram", "0", "--context-file", work]),
    ("both", ["--ram", "4", "--batch", "100", "--context-ram", "0", "--context-file", work]),
):
    out, note = logits(*args)
    same = out == full
    bad += not same
    print(f"{name}: {'the same bytes' if same else 'DIFFERENT'}: {note}")
sys.exit(bad > 0)
