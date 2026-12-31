#!/bin/sh
# Checks llm-lab's scores and tokens against llama.cpp's. Continuous integration runs this for every change.
# Gets and builds the version of llama.cpp that the checks were written for, unless LLAMA_CPP names a folder that has it.
# Needs git, cmake, a C++ compiler, and Python with numpy. Uses about 1 GB of disk.
#
# usage: sh tools/against_llama.sh [LLM_LAB] [WORK_DIR]
set -eu
VERSION=9bee005774b5366bc7c2c1202785b70b9169ec28
LAB=${1:-./llm-lab}
WORK=${2:-build/against-llama}
mkdir -p "$WORK/models"
LLAMA=${LLAMA_CPP:-$WORK/llama.cpp}
if [ ! -d "$LLAMA" ]; then
    git init -q "$LLAMA"
    git -C "$LLAMA" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$VERSION"
    git -C "$LLAMA" checkout -q FETCH_HEAD
fi
if [ ! -x "$WORK/ref-logits" ] || [ ! -x "$WORK/ref-tokens" ] || [ ! -x "$WORK/ref-ahead" ]; then
    cmake -S "$LLAMA" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
        -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF >"$WORK/cmake.txt"
    cmake --build "$WORK/build" --target llama -j "$(nproc)" >"$WORK/build.txt" || { tail -40 "$WORK/build.txt"; exit 1; }
    for name in logits tokens ahead; do
        c++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$LLAMA/include" -I"$LLAMA/ggml/include" "tools/reference/$name.cpp" -o "$WORK/ref-$name" \
            "$WORK/build/src/libllama.a" "$WORK/build/ggml/src/libggml.a" "$WORK/build/ggml/src/libggml-cpu.a" "$WORK/build/ggml/src/libggml-base.a" -lpthread -ldl -lm
    done
fi
export PYTHONPATH="$LLAMA/gguf-py"
python3 tools/make_models.py "$WORK/models"
cp models/tiny-shakespeare-moe-Q4_0.gguf "$WORK/models/"
echo "Scores:"
python3 tools/compare.py "$LAB" "$WORK/ref-logits" "$WORK/models"
echo "The GPU part, on a pretended GPU:"
mkdir -p "$WORK/fake"
cc -O2 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC -w -o "$WORK/fake/libcuda.so.1" gpu/fake_cuda.c -lm
LD_LIBRARY_PATH="$WORK/fake" python3 tools/compare_gpu.py "$LAB" "$WORK/ref-logits" "$WORK/ref-ahead" "$WORK/models"
echo "Tokens:"
python3 tools/check_tokens.py "$LAB" "$LLAMA" "$WORK/vocab" "$WORK/ref-tokens"
echo "Memory limits:"
python3 tools/check_limits.py "$LAB" "$WORK/models/qwen3moe-q4_0.llm" "$WORK/context.tmp"
