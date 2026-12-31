#!/usr/bin/env python3
"""Times the engine and llama.cpp on the same tokens while Linux gives each only so much memory.

Every token is given, so both do the same work. The page cache counts as memory here, and is emptied before each run.
Needs root and version 1 of the memory controller.

usage: compare_memory.py LLM_LAB REF_LOGITS MODEL.gguf MODEL.llm TOKENS.txt LIMIT_MB [EXPERT_MB ...]
"""
import os, subprocess, sys, time

lab, ref, gguf, packed, tokens, limit = sys.argv[1:7]
ids = open(tokens).read().strip()
group = "/sys/fs/cgroup/memory/llm-lab-compare"
os.makedirs(group, exist_ok=True)


def run(name, command, mb):
    subprocess.run(["sync"])
    open("/proc/sys/vm/drop_caches", "w").write("3")
    open(group + "/memory.limit_in_bytes", "w").write(str(mb << 20))
    open(group + "/memory.max_usage_in_bytes", "w").write("0")
    start = time.time()
    p = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, preexec_fn=lambda: open(group + "/cgroup.procs", "w").write(str(os.getpid())))
    lines = [l for l in p.stderr.decode().split("\n") if "tokens in" in l or "experts:" in l]
    io = open(group + "/memory.max_usage_in_bytes").read().strip()
    print(f"{name:34} {'failed' if p.returncode else ''} {'; '.join(lines)}; {time.time() - start:.1f} s with loading; {int(io) >> 20} MB at most", flush=True)


limit = int(limit)
run("llama.cpp, weights mapped", [ref, gguf, ids, "one", "mapped"], limit)
for mb in sys.argv[7:]:
    run(f"llm-lab, {mb} MB of experts", [lab, "logits", packed, "--batch", "1", "--tokens", ids, "--ram", mb, "--context-ram", "64"], limit)
os.rmdir(group)
