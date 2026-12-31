#!/usr/bin/env python3
"""Damages a small model in many ways and checks that the program answers each with a message or a reply, never with a crash.

Files are cut off, bytes and numbers in the first part are changed, and the sizes in the header of a packed model are replaced.
A file that is still accepted is also run, because the damage may only matter there.

usage: python3 tools/fuzz.py LLM_LAB MODEL.gguf [ROUNDS] [SEED] [SAVE_DIR]
"""
import collections, json, os, random, re, subprocess, sys, tempfile

lab, model = os.path.abspath(sys.argv[1]), sys.argv[2]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 300
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
save = sys.argv[5] if len(sys.argv) > 5 else None
ODD = [0, 1, 2, 3, 7, 255, 256, 2**31 - 1, 2**31, 2**32 - 1, 2**40, 2**63 - 1, 2**63, 2**64 - 1]
work = tempfile.mkdtemp()
seen, bad = collections.Counter(), 0


def run(*args):
    try:
        r = subprocess.run([lab, *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60)
    except subprocess.TimeoutExpired:
        return "hangs", ""
    text = r.stderr.decode(errors="replace").strip()
    if r.returncode == 0:
        return "accepted", text
    if r.returncode == 1 and text.split("\n")[-1].startswith("llm-lab: "):
        return "refused with a message", text
    return f"CRASH, code {r.returncode}", text


def cut(b):
    return b[:rng.choice([0, 1, 7, 8, 15, 16, 24, rng.randrange(len(b)), rng.randrange(min(len(b), 60000)), len(b) - 1])]


def scribble(b, part):
    b = bytearray(b)
    for _ in range(rng.choice([1, 1, 1, 2, 5])):
        at = rng.randrange(min(part, len(b) - 8))
        if rng.random() < 0.5:
            b[at] = rng.randrange(256)
        else:
            size = rng.choice([4, 8])
            b[at:at + size] = (rng.choice(ODD) % 2 ** (8 * size)).to_bytes(size, "little")
    return bytes(b)


def rewrite(b):
    """Changes numbers in the JSON of a packed model's header, which stays valid JSON."""
    n = int.from_bytes(b[8:16], "little")
    text = b[16:16 + n].decode()
    spots = [m for m in re.finditer(r"(?<=[:\[,])-?\d+(\.\d+)?(e-?\d+)?(?=[,}\]])", text)]
    for m in sorted(rng.sample(spots, rng.choice([1, 1, 2])), key=lambda m: -m.start()):
        old = float(m.group())
        new = rng.choice([str(rng.choice(ODD)), str(int(old) + 1), str(int(old) - 1), str(int(old) * 2), str(int(old) // 2), "-1", "0.0", "1e300"])
        text = text[:m.start()] + new + text[m.end():]
    json.loads(text)
    raw = text.encode()
    return b[:8] + len(raw).to_bytes(8, "little") + raw + b[16 + n + len(raw) - n:]


def judge(name, data, *answers):
    global bad
    for how, text in answers:
        seen[f"{name}: {how}"] += 1
        if how not in ("accepted", "refused with a message"):
            bad += 1
            print(f"{name}: {how}: {text[-300:]}")
            if save:
                os.makedirs(save, exist_ok=True)
                open(os.path.join(save, f"{name}-{bad}"), "wb").write(data)


gguf = open(model, "rb").read()
f, out = os.path.join(work, "m"), os.path.join(work, "o")
how, text = run("pack", model, out)
assert how == "accepted", text
packed = open(out, "rb").read()
RUN = ("--raw", "-p", "ROMEO:", "-n", "3", "--ram", "2")
for i in range(rounds):
    kind = i % 4
    data = [lambda: cut(gguf), lambda: scribble(gguf, 3000), lambda: scribble(gguf, 60000), lambda: scribble(gguf, len(gguf))][kind]()
    open(f, "wb").write(data)
    if os.path.exists(out):
        os.remove(out)
    first = run("pack", f, out)
    judge("GGUF", data, first)
    if first[0] == "accepted":
        judge("GGUF that was accepted", data, run("run", out, *RUN))
    if os.path.exists(out + ".part"):
        bad += 1
        print("half a model was left behind")
    data = [lambda: cut(packed), lambda: scribble(packed, 8000), lambda: rewrite(packed), lambda: rewrite(packed)][kind]()
    if rng.random() < 0.1:
        data = scribble(packed, len(packed))
    open(f, "wb").write(data)
    judge("packed model", data, run("run", f, *RUN))
for name, n in sorted(seen.items()):
    print(f"{n:6} {name}")
sys.exit(bad > 0)
