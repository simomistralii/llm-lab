#!/usr/bin/env python3
"""Writes a copy of a GGUF model whose quantized weights are F32, to see how far an engine is from exact arithmetic.

usage: PYTHONPATH=llama.cpp/gguf-py python3 tools/widen.py MODEL.gguf OUT.gguf
"""
import sys
import numpy as np
import gguf

r = gguf.GGUFReader(sys.argv[1])
arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
w = gguf.GGUFWriter(sys.argv[2], arch)
for name, f in r.fields.items():
    if name.startswith("GGUF.") or name in ("general.architecture", "general.file_type", "general.quantization_version"):
        continue
    kind = f.types[0]
    if kind == gguf.GGUFValueType.ARRAY:
        w.add_key_value(name, f.contents(), kind, sub_type=f.types[-1])
    else:
        w.add_key_value(name, f.contents(), kind)
for t in r.tensors:
    x = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    w.add_tensor(t.name, x.reshape([int(n) for n in reversed(t.shape)]))
w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file()
w.close()
