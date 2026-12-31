#!/bin/sh
# Compiles kernels.c to PTX and puts it into src/ptx.blood. Needs Clang 18 with the NVPTX target; NVIDIA's tools aren't needed.
set -e
cd "$(dirname "$0")/.."
"${CLANG:-clang}" --target=nvptx64-nvidia-cuda -march=sm_80 -Xclang -target-feature -Xclang +ptx75 -O3 -ffp-contract=off -S -o "${1:-/tmp/kernels.ptx}" gpu/kernels.c
python3 -I tools/embed_ptx.py "${1:-/tmp/kernels.ptx}" > src/ptx.blood
