#!/usr/bin/env python3
"""Writes a PTX file as a constant of llmlab.ptx, without comments. usage: embed_ptx.py FILE.ptx > src/ptx.blood"""
import re, sys

lines = []
for line in open(sys.argv[1]):
    line = " ".join(re.sub(r"//.*", "", line).split())
    if line:
        lines.append(line)
names = re.findall(r"\.visible \.entry (\w+)\(", "\n".join(lines))
quoted = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$") + '\\n"'
print("/// The GPU's programs: gpu/kernels.c compiled to PTX. Written by gpu/build.sh.\nnamespace llmlab.ptx\n")
print("pub const NAMES: [str; %d] = [%s]\n" % (len(names), ", ".join('"%s"' % n for n in names)))
print("pub const TEXT: [str; %d] = [" % ((len(lines) + 39) // 40))
for i in range(0, len(lines), 40):
    print("    " + quoted("\n".join(lines[i:i + 40])).replace("\n", "\\n") + ",")
print("]")
