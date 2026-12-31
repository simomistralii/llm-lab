#!/usr/bin/env python3
"""Checks that mistakes on the command line, missing files and too little room end with a message that says what is wrong.

usage: python3 tools/check_messages.py LLM_LAB MODEL.gguf
"""
import os, shutil, subprocess, sys, tempfile

lab, gguf = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.chdir(tempfile.mkdtemp())
subprocess.run([lab, "pack", gguf, "m.llm"], check=True, stderr=subprocess.DEVNULL)
shutil.copy(gguf, "part-00001-of-00002.gguf")
run = ["run", "m.llm", "-p", "hi", "-n", "3"]
CASES = [  # What to run, and what the message has to contain.
    (["fly"], "no command fly"),
    (["run"], "usage:"),
    (["pack", "m.llm"], "usage:"),
    (["run", "m.llm"], "-p or -f"),
    (["run", "m.llm", "-p"], "-p needs a value"),
    (run + ["--rma", "12"], "no option --rma"),
    (run + ["--ram"], "--ram needs a value"),
    (run + ["--ram", "much"], "--ram needs a number"),
    (run + ["--ram", "-5"], "--ram must be from 1"),
    (run + ["--ram", "nan"], "--ram"),
    (run + ["--ram", "0.5"], "--ram must be from 1"),
    (run + ["--ram", "4", "--ram", "5"], "given twice"),
    (run + ["--batch", "0"], "--batch must be from 1"),
    (run + ["--temp", "-1"], "--temp must be from 0"),
    (run + ["--context-bits", "12"], "must be 8 or 16"),
    (run + ["--context", "4096"], "does nothing without --gpu"),
    (run + ["--gpu", "--context-ram", "5"], "does nothing with --gpu"),
    (run + ["--context-ram", "0"], "--context-file"),
    (run + ["--context-file", "m.llm"], "would be overwritten"),
    (run + ["--context-file", "none/x"], "none/x: "),
    (["pack", "m.llm", "m.llm"], "would be overwritten"),
    (["pack", "m.llm", "x.llm"], "not a valid GGUF file"),
    (["pack", "none.gguf", "x.llm"], "none.gguf: "),
    (["pack", gguf, "none/x.llm"], "none/x.llm.part: "),
    (["run", "none.llm", "-p", "hi"], "none.llm: "),
    (["run", "none.gguf", "-p", "hi"], "none.gguf: "),
    (["run", "part-00001-of-00002.gguf", "-p", "hi"], "part-00002-of-00002.gguf"),
    (["trial", "a.gguf", "b.gguf"], "usage: llm-lab trial"),
    (["find", "a.gguf"], "usage: llm-lab find"),
    (["logits", "m.llm", "--tokens", "1,x"], "x isn't a token number"),
    (["logits", "m.llm", "--tokens", "99999"], "no token 99999"),
    (["check", "m.llm", "--raw"], "check doesn't take --raw"),
]
bad = 0
for args, want in CASES:
    r = subprocess.run([lab, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    said = r.stderr.decode(errors="replace").strip()
    ok = r.returncode == 1 and said.startswith("llm-lab: ") and want in said
    bad += not ok
    if not ok:
        print(f"{' '.join(args)}\n  gave {r.returncode}: {said[-300:]}\n  but should have said: {want}")
left = [f for f in os.listdir(".") if f not in ("m.llm", "part-00001-of-00002.gguf")]
if left:
    bad += 1
    print("left behind:", left)
print(f"{len(CASES) - bad} of {len(CASES)} mistakes get the right message")
sys.exit(bad > 0)
