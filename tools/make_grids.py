#!/usr/bin/env python3
"""Writes src/grids.blood: the tables of llama.cpp's IQ2 and IQ3 formats, as its gguf-py package has them (MIT license).

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/make_grids.py > src/grids.blood
"""
import numpy as np
from gguf import quants as q

print('/// The tables of the IQ2 and IQ3 formats, made by tools/make_grids.py from the gguf-py package of llama.cpp (MIT license).')
print('/// Each number has the levels of 8 weights in 2 bits each, or of 4 weights in 3 bits each, the first in the lowest bits.')
print('namespace llmlab.grids')
for name, c, bits in (("IQ2_XXS", q.IQ2_XXS, 2), ("IQ2_XS", q.IQ2_XS, 2), ("IQ2_S", q.IQ2_S, 2), ("IQ3_XXS", q.IQ3_XXS, 3), ("IQ3_S", q.IQ3_S, 3)):
    c.init_grid()
    grid = c.grid.reshape(c.grid_shape).astype(int)
    level = {v: i for i, v in enumerate(c.grid_map)}
    rows = [sum(level[int(v)] << (bits * i) for i, v in enumerate(row)) for row in grid]
    print(f"\npub const {name}: [u16; {len(rows)}] = [")
    for i in range(0, len(rows), 16):
        print("    " + ", ".join(str(x) for x in rows[i:i + 16]) + ",")
    print("]")
