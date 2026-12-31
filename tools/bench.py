#!/usr/bin/env python3
"""Times llm-lab and llama.cpp on the same tokens, one after the other, with the same limits on memory.

Every token is given, so both do the same work. For each run it says how long a token took (median, 95th percentile, slowest),
how many experts were found in memory, and how much memory was used. With --limit Linux gives the program only so many MB, page
cache included; that needs root. The page cache is emptied before each run if that is allowed.

usage: python3 tools/bench.py LLM_LAB REF_LOGITS MODEL.gguf [--tokens N] [--ram MB ...] [--limit MB ...] [--runs N]
REF_LOGITS is built by tools/against_llama.sh.
"""
import argparse, os, platform, random, subprocess, sys, time

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("lab"), p.add_argument("ref"), p.add_argument("model")
p.add_argument("--tokens", type=int, default=40, help="tokens to give (40)")
p.add_argument("--ram", type=int, nargs="+", default=[4096], help="MB for llm-lab's experts (4096)")
p.add_argument("--limit", type=int, nargs="+", default=[0], help="MB that Linux allows each program (0: no limit)")
p.add_argument("--runs", type=int, default=1, help="how often to repeat everything (1)")
a = p.parse_args()
packed = os.path.splitext(a.model)[0] + ".llm"
if not os.path.exists(packed):
    subprocess.run([a.lab, "pack", a.model, packed], check=True)
rng = random.Random(1)
ids = ",".join(str(rng.randrange(500)) for _ in range(a.tokens))


class Group:
    """A control group of Linux, in version 1 or 2, whichever has the memory controller."""

    def __init__(self):
        v1 = os.path.isdir("/sys/fs/cgroup/memory")
        self.dir = "/sys/fs/cgroup/memory/llm-lab-bench" if v1 else "/sys/fs/cgroup/llm-lab-bench"
        self.max, self.stat = ("memory.limit_in_bytes", "memory.max_usage_in_bytes") if v1 else ("memory.max", "memory.peak")
        if not v1:
            try:
                open("/sys/fs/cgroup/cgroup.subtree_control", "w").write("+memory")
            except OSError:
                pass  # Already on, or the next step says why not.

    def __enter__(self):
        os.makedirs(self.dir, exist_ok=True)
        return self

    def __exit__(self, *_):
        os.rmdir(self.dir)

    def limit(self, mb):
        open(f"{self.dir}/{self.max}", "w").write(str(mb << 20))

    def peak(self):
        try:
            return f"{int(open(f'{self.dir}/{self.stat}').read()) >> 20} MB with the page cache"
        except (OSError, ValueError):
            return "unknown"

    def join(self):
        open(f"{self.dir}/cgroup.procs", "w").write(str(os.getpid()))


def run(name, command, mb):
    subprocess.run(["sync"])
    try:
        open("/proc/sys/vm/drop_caches", "w").write("3")
    except OSError:
        name += " (page cache kept)"

    def go(join=None):
        start = time.time()
        r = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, preexec_fn=join)
        err = r.stderr.read().decode()
        _, status, use = os.wait4(r.pid, 0)
        r.returncode = status
        print(f"\n{name}" + (f", at most {mb} MB" if mb else ""))
        if status:
            print("  failed:", err.strip()[-300:] or f"status {status}")
        for line in err.split("\n"):
            if "tokens in" in line or "experts:" in line:
                print("  " + line)
        print(f"  {time.time() - start:.1f} s with loading, {use.ru_maxrss >> 10} MB in the process at most")

    if mb:
        with Group() as g:
            g.limit(mb)
            go(g.join)
            print("  " + g.peak())
    else:
        go()
    sys.stdout.flush()


cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.machine())
print(f"{cpu}, {os.cpu_count()} threads, {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') >> 20} MB of RAM; {a.tokens} tokens one at a time; {os.path.basename(a.model)}, {os.path.getsize(a.model) >> 20} MB")
for _ in range(a.runs):
    for mb in a.limit:
        run("llama.cpp, weights mapped" if mb else "llama.cpp", [a.ref, a.model, ids, "one"] + (["mapped"] if mb else []), mb)
        for ram in a.ram:
            run(f"llm-lab, --ram {ram}", [a.lab, "logits", packed, "--batch", "1", "--tokens", ids, "--ram", str(ram), "--context-ram", "64"], mb)
