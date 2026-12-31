# llm-lab

Runs large language models that don't fit in memory. It is written from scratch in [Blood](https://github.com/anomalyco/blood), reads the same GGUF files as [llama.cpp](https://github.com/ggml-org/llama.cpp) and gives the same answers.

A mixture-of-experts model only uses a few of its experts for each token. llm-lab keeps the ones that are used most on the graphics card, the next ones in as much RAM as you allow, and reads the others from the SSD while it computes.

This is an early version. **The GPU part has never run on a real card**: its programs were compiled by NVIDIA's compiler for the RTX 50 series and give the right numbers on a pretended card, but its speed is unknown. On the processor alone, llama.cpp is faster if a model fits in memory.

## Compared with llama.cpp

The same 40 tokens with a model of 8.2 GiB, on 4 cores, when Linux gives each program only so much memory:

| Memory | llama.cpp | llm-lab |
| ---: | ---: | ---: |
| 4,000 MB | 5.1 s | 4.5 s |
| 2,500 MB | 5.7 s | **4.8 s** |
| 1,500 MB | 10.7 s | **6.7 s** |
| 1,000 MB | 42.1 s | **14.5 s** |
| All in memory, reply | **17 to 21 tokens/s** | 14 to 16 tokens/s |
| All in memory, long prompt | **69 tokens/s** | 46 to 52 tokens/s |

The model has random weights in the shape of a real one, because no real one could be downloaded there. [docs/design.md](docs/design.md) says how this was measured, what is calculated for a laptop with 32 GB of RAM, and what 100 tokens per second would take.

## Use it

You need Linux or Windows, a processor with AVX2, and [Blood 0.0.28](https://github.com/anomalyco/blood/releases). For the GPU, an NVIDIA card (RTX 30 or newer) with its usual driver is enough: no CUDA toolkit.

```sh
blood build --lto=thin -o llm-lab
./llm-lab pack model.gguf model.llm
./llm-lab run model.llm -p "Why is the sky blue?" --ram 20000
```

`pack` moves the weights into an order that suits the processor and the SSD, without changing their values. It needs as much disk space as the model. `--lto=thin` matters: without it the kernels are half as fast.

| Option | Meaning |
| --- | --- |
| `-p TEXT`, `-f FILE` | The prompt |
| `--raw` | Continue the prompt instead of answering it |
| `-n N` | Tokens to write at most (256) |
| `--temp T`, `--seed N` | Randomness (0: always the most likely token) |
| `--ram MB` | Memory for experts (4096) |
| `--warm` | Fill that memory before the first token |
| `--gpu` | Use the NVIDIA card |
| `--gpu-ram MB` | Memory to use on it (nearly all that is free) |
| `--context N` | Tokens that the context on the GPU can hold (8192) |
| `--context-ram MB` | Memory for the context without a GPU (2048) |
| `--context-file FILE` | Where older parts of the context go when they need more than that |
| `--context-bits 8` or `16` | Precision of the context (8) |
| `--guess N` | Try up to N words that followed the same words earlier; good for code and quotes (0) |
| `--times` | Say where the time went |

`./llm-lab check model.llm` compares your GPU with your processor on any packed model, such as the small one in `models`.

### Try it on Windows

Every green run under [Actions](https://github.com/simomistralii/llm-lab/actions) has `llm-lab-windows` at the bottom of its page: a zip with the program and `essai.bat`, which checks the card, downloads a real model, and writes the speed to `resultat.txt`.

### WSL2

WSL2 gets half of the computer's RAM unless you raise `memory` in `.wslconfig`. Keep the model inside WSL's own disk, since `/mnt/c` is slow.

## What it reads

| | |
| --- | --- |
| Models | gpt-oss, Qwen3-MoE, Qwen3, Qwen2 and 2.5, Llama 3.0 |
| Weights | F32, F16, BF16, Q8_0, Q6_K, Q4_K, Q4_0, MXFP4 |

Other files are refused with a reason.

## Limits

- A long context works with little RAM, but no context is endless: every token looks at all earlier ones, so each gets slower to write, and a model gets worse beyond the length it was trained for.
- With `--gpu` the context stays on the card, and ends when `--context` is full.
- With some experts on the GPU and others on the processor, the last digits depend on which is where, because the processor rounds to 8 bits. The GPU doesn't round.
- Dense models must fit the card with `--gpu`.
- Models with experts gain from a small memory. Dense models have to fit in RAM.
- An SSD wears from writing, not reading. Only `--context-file` writes to it.

## How it is checked

- `blood test --engine native`: kernels, cache and context against slow and simple versions.
- `tools/compare.py`: scores against llama.cpp's on eight small models. With F32 and F16 they differ by less than 0.1%, and the best token is always the same. With 4 and 8 bits they differ by 1 to 3%, since both engines round differently, and the best token is the same for 96 to 100%.
- `gpu/fake_cuda.c` stands in for NVIDIA's driver and runs the GPU's programs on the processor. There, the GPU part is within 0.02% of exact arithmetic (`tools/widen.py` makes the exact model), in any order of the threads.
- `tools/check_tokens.py`: 12,192 texts are split exactly like llama.cpp does it.
- `tools/check_limits.py`: little memory gives the same bytes as a lot of it.

The comments at the top of each tool say how to run it.

## Credits

llama.cpp and ggml by Georgi Gerganov and contributors (MIT) defined GGUF, the weight formats and the tokenizer rules that this program follows, and it is the reference for all checks. No code was copied from them. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## License

[MIT](LICENSE)
