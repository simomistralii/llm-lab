# llm-lab

Runs large language models that don't fit in memory. It is written from scratch in [Blood](https://github.com/anomalyco/blood), without FFI or `unsafe`, reads the same GGUF files as [llama.cpp](https://github.com/ggml-org/llama.cpp) and gives the same answers.

A mixture-of-experts model only uses a few of its experts for each token. llm-lab keeps the ones that are used most in as much RAM as you allow, and reads the others from the SSD while it computes.

This is an early version. **It has no GPU support yet**, so if a model fits in your memory, llama.cpp is faster.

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

You need Linux, or Windows with WSL2, a processor with AVX2, and [Blood 0.0.28](https://github.com/anomalyco/blood/releases). Native Windows and macOS are untested.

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
| `--context-ram MB` | Memory for the context (2048) |
| `--context-file FILE` | Where older parts of the context go when they need more than that |
| `--context-bits 8` or `16` | Precision of the context (8) |
| `--guess N` | Try up to N words that followed the same words earlier; good for code and quotes (0) |
| `--times` | Say where the time went |

WSL2 gets half of the computer's RAM unless you raise `memory` in `.wslconfig`. Keep the model inside WSL's own disk, since `/mnt/c` is slow.

## What it reads

| | |
| --- | --- |
| Models | gpt-oss, Qwen3-MoE, Qwen3, Qwen2 and 2.5, Llama 3.0 |
| Weights | F32, F16, BF16, Q8_0, Q6_K, Q4_K, Q4_0, MXFP4 |

Other files are refused with a reason.

## Limits

- A long context works with little RAM, but no context is endless: every token looks at all earlier ones, so each gets slower to write, and a model gets worse beyond the length it was trained for.
- Models with experts gain from a small memory. Dense models have to fit in RAM.
- An SSD wears from writing, not reading. Only `--context-file` writes to it.

## How it is checked

- `blood test --engine native`: kernels, cache and context against slow and simple versions.
- `tools/compare.py`: scores against llama.cpp's on eight small models. With F32 and F16 they differ by less than 0.1%, and the best token is always the same. With 4 and 8 bits they differ by 1 to 3%, since both engines round differently, and the best token is the same for 96 to 100%.
- `tools/check_tokens.py`: 12,192 texts are split exactly like llama.cpp does it.
- `tools/check_limits.py`: little memory gives the same bytes as a lot of it.

The comments at the top of each tool say how to run it.

## Credits

llama.cpp and ggml by Georgi Gerganov and contributors (MIT) defined GGUF, the weight formats and the tokenizer rules that this program follows, and it is the reference for all checks. No code was copied from them. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## License

[MIT](LICENSE)
