# Design

What this engine is for: running a mixture-of-experts model that is several times larger than memory, on one gaming laptop. This page says what was found before writing it, what was chosen, what was measured, and what is only calculated.

## The machine it is meant for

An MSI Vector 17 HX AI A2XWJG: Core Ultra 9 275HX (24 cores, AVX2 and AVX-VNNI, no AVX-512), 2 × 16 GB of DDR5 (up to 6400, at most 96 GB), a GeForce RTX 5090 Laptop with 24 GB, one PCIe Gen4 SSD and a second slot for a Gen5 one [1].

Nothing on this page was measured on that laptop.

## What exists already

- **llama.cpp** maps the model file, so it can already open a model larger than memory. Its master branch at `9bee005` also keeps experts in video memory (`--moe-cache-mib`) with a second level in RAM (`--moe-cache-host-mib`) and reads the rest from the SSD without the page cache [2]. That cache needs a GPU. So "a model that llama.cpp can't run" isn't the goal here. The goals are fewer reads from the SSD, less RAM, a faster start and a long context.
- **llama.blood** is a wide port of llama.cpp to Blood with 178 architectures and CUDA [3]. It reads the whole model into RAM, so it doesn't help with a model larger than that.
- **BigMoeOnEdge** streams gpt-oss-120b on a phone with 12 GB of RAM at 1.3 tokens per second with all four experts, and finds it 25 times faster than mapping the file [4].
- **Cache policies**: experts are used unevenly, and a cache that looks at both how often and how recently an expert was used beats one that looks at only one of them [5] [6]. How uneven it is depends on the model [7].

## Choices

**No preparation.** A GGUF file runs as it is, and its experts are moved into the engine's order while they are read. On 4 cores that opens a 2.6 GiB model in 3.3 s instead of 1.3 s for a packed one.

**One file, laid out for reading.** `pack` turns a GGUF into a file where all three matrices of an expert are side by side and start at a multiple of 4,096 bytes, so an expert is one read. Weights keep their exact values; only their order changes.

**Rows in groups of eight.** Each 32-bit lane of a vector register belongs to one row. A kernel reads the weights in one forward stream and never adds lanes together. The cost is that it only uses 16-bit multiply-adds, because Blood 0.0.28 has no exact 8-bit one for processors with AVX-VNNI but without AVX-512. That is why long prompts are read more slowly than by llama.cpp.

**A cache for experts with a fixed size.** Every expert has a heat that halves every 256 tokens unless it is used. A new expert replaces the coldest one only if it is hotter, so a long prompt doesn't push out what every token needs.

**Reading while computing.** Experts that are in memory are computed while the missing ones are read, eight at a time.

**Results that don't depend on memory.** Every expert's output is kept apart and added in a fixed order, and a token gets the same bits alone and in a batch. The same prompt gives the same bytes with 1 MB for experts or with all of them, and with guesses or without.

**Context in pieces.** Keys and values are stored in 8 or 16 bits, in pieces of 256 tokens. When they pass the limit, the oldest move to a file and are read back for every token. This makes a long context possible with little RAM, but not free: each token still looks at all earlier ones, so the time per token grows with the context. No engine has an endless context, and a model is only trained up to a certain length (131,072 tokens for gpt-oss).

**Guesses from the text.** With `--guess`, the words that followed the same words earlier are tried as a batch. It helps with code and quotes, and costs time elsewhere, so it is off by default.

**Guesses from the model.** Qwen4 comes with a layer that says what follows the token that was just written. On the card it guesses three tokens, which are then checked in one pass; only what the model itself would have written stays, so the text is the same as without. A pass over four tokens reads the weights that they share once.

## The GPU

**No toolkit.** `gpu/kernels.c` is compiled by Clang to PTX, which is part of the program. NVIDIA's driver compiles it for the card. The driver is looked for when `--gpu` is given, and is the only foreign code that is called.

**The same bytes everywhere.** The card gets the packed weights as they are in the file, so an expert moves between SSD, RAM and card without any work. A thread computes one row, and asks for 256 columns of weights before it needs the first, because the card's memory takes long to answer.

**A source that also runs on a processor.** Everything can be tested without a card, barriers and shared memory included: `gpu/fake_cuda.c` has the driver's functions, ends the program when a thread leaves its memory, fills new memory with values that aren't numbers, and can run threads backwards.

**Three places for experts.** The card starts with the same number of experts of each layer. In a layer that has all of its experts there, nothing waits. Otherwise the processor reads which experts were picked, computes the missing ones from RAM or the SSD while the card computes its own, and sends back one sum. After that, the hottest missing expert changes places with the coldest one on the card if it was used twice as much.

**Not rounded.** The card multiplies with 32-bit vectors and the processor with 16-bit ones. Both are closer to exact arithmetic than the 8-bit vectors of llama.cpp's processor code, and with `--context-bits 16` their scores differ by less than 0.1%. In the checks both are 10 to 100 times closer to exact arithmetic than llama.cpp on the processor.

What is known: NVIDIA's `ptxas` 12.9 accepts all programs for the RTX 50 series (`sm_120`), and on the pretended card the scores are within 0.02% of what llama.cpp computes from the same weights as F32, for every format. What isn't: whether it runs on a real card, and how fast.

## Measured

All of this was measured on a cloud machine with 4 virtual cores of a 2.3 GHz Xeon, 15 GB of RAM and a disk that reads 3.7 to 4.1 GB/s, with a 24-layer model in the shape of Qwen3-30B-A3B with random weights (Q4_K, 8.2 GiB) made by `tools/make_large.py`. llama.cpp is `9bee005`, built for the same machine. The machine is shared and its speed varies by a fifth between runs.

Little memory, 40 given tokens one at a time. The limit is the kernel's and includes the page cache. llama.cpp uses the weights where they are mapped, since a rearranged copy wouldn't fit. Made with the script that `tools/bench.py` replaced, which measures the same way:

| Memory | llama.cpp | llm-lab | Difference |
| ---: | ---: | ---: | --- |
| 4,000 MB | 5.14 s | 4.46 s | 1.2 times faster (none in an earlier run) |
| 2,500 MB | 5.69 s | 4.79 s | 1.2 times faster |
| 1,500 MB | 10.65 s | 6.70 s | 1.6 times faster |
| 1,000 MB | 42.11 s | 14.50 s | 2.9 times faster |

Loading took about 5 s more for llama.cpp and 0.3 s for llm-lab.

Everything in memory, where llama.cpp is faster:

| | llama.cpp | llm-lab |
| --- | ---: | ---: |
| Reply, tokens per second | 17 to 21 | 14 to 16 |
| Prompt of 298 tokens, tokens per second | 69 | 46 to 52 |

A model with random weights has no real favourites among its experts, so hit rates here say nothing about real models.

## Calculated for the laptop

`tools/speed_model.py` only counts the time to read weights: 896 GB/s for video memory, 75 GB/s for RAM, and an **assumed** 5 GB/s for the SSD. gpt-oss-120b has about 61 GB of experts and a token reads about 1.9 GB of them.

| gpt-oss-120b | Experts equally likely | 90% of reads without the SSD |
| --- | ---: | ---: |
| Processor only, 27 GB of RAM for experts | 4.5 tokens/s | 16 tokens/s |
| With `--gpu`: 19 GB of video memory and 22 GB of RAM | 7.5 tokens/s | 21 tokens/s |
| The same with 96 GB of RAM | 55 tokens/s | 88 tokens/s if 60% hit video memory |

These are upper limits. GLM-5.2 with 744 billion weights in 2 bits stays at 1 token per second or less.

### Qwen4 35B-A3B on the card

Also only calculated. In Q4_K_M a token reads about 3.1 GB of weights, which takes 3.5 ms at 896 GB/s: 285 tokens per second at most, if nothing else took time. But the model has many small steps, about 970 launches of a program for each token, and those take an **assumed** 2 to 3 ms. With three guesses and a pass over four tokens, a round would take 9 to 10 ms and give 2.5 tokens if 70% of the guesses are right. How many are right on real text isn't known here. `llm-lab trial` measures all of it.

Q4_K_M needs about 20.6 GiB of the card with 8,192 tokens of context. Q5_K_M and larger files don't fit as a whole, and some experts are then computed by the processor.

### What 100 tokens per second would take

| Lever | What it does for a 120B model | What it costs |
| --- | --- | --- |
| Fit in video memory | A mixture of about 30B in 4 bits fits in 24 GB and can pass 100 tokens/s on this GPU with llama.cpp today | A smaller model |
| More RAM (96 GB) | No SSD reads: 7.5 becomes 55 when experts are equally likely | Money |
| A Gen5 SSD at 10 GB/s | 7.5 becomes 14 | Money |
| Favourites among experts | 7.5 becomes 21 at 90% | Nothing, but it depends on the model and the text |
| Guessing ahead | Fewer passes on code and quotes, near nothing on new prose. Not measured on a real model | Nothing in quality |
| Smaller weights (3 bits) | A quarter fewer bytes to read, and more experts in memory | Some quality. Not measured |
| Fewer experts per token | Reads fall in proportion | Quality. Not offered here |

With 32 GB of RAM, 100 tokens per second with a 120B model is out of reach: 2.5% of the reads from the SSD already take 9.5 ms of the 10 ms that a token would have.

## Not done yet

- **A run on a real GPU**, and the tuning that follows from it.
- Real models. Hugging Face couldn't be reached from there, so all comparisons use small models with random weights and one small model trained for this repository.
- Kernels that read IQ2 and IQ3 weights from their tables, which would need less memory and fewer reads. Architectures other than those in the README.
- A kernel for AVX-VNNI. It needs an exact 8-bit multiply-add, which Blood 0.0.28 only has for AVX-512, and a way to choose kernels while the program runs, which Blood doesn't have. Until then the build decides: AVX2 by default, or any x86-64 processor with `BLOOD_CPU=x86-64`.

## Ideas set aside

| Idea | Why not now |
| --- | --- |
| A server with an HTTP interface | Useful, but it makes nothing faster, and one conversation at a time is what this engine is built for. After the first runs on real cards |
| Reading experts before they are needed | It pays off when one layer's experts tell something about the next layer's. Models with random weights have no such pattern, so nothing could be measured here. The trial reports how often experts were in memory and how long the disk was waited for, which says whether it is worth trying |
| Rounding experts in the cache to fewer bits | It would change the text depending on the memory. Results that don't depend on memory are a rule here |
| Forgetting parts of a long context | It changes what the model says. Models that were trained for it do it themselves: gpt-oss has its window and Qwen4 chooses the blocks it looks at, and both work |
| Choosing kernels while the program runs | Blood 0.0.28 can't. There is a build for older processors |
| Tests with real models in continuous integration | The smallest useful one is several GB for each run. The checks compare every architecture and format with llama.cpp on small models instead |

## Sources

1. [MSI specification sheet](https://storage-asset.msi.com/specSheet/pl/nb/Vector%2017%20HX%20AI%20A2XWJG-089XPL.pdf), [NVIDIA laptop GPUs](https://www.nvidia.com/en-eu/geforce/laptops/50-series/)
2. [llama.cpp](https://github.com/ggml-org/llama.cpp), `docs/moe-cache.md`
3. [llama.blood](https://github.com/Traves-Theberge/llama.blood)
4. [BigMoeOnEdge, gpt-oss benchmarks](https://github.com/Helldez/BigMoeOnEdge/blob/master/docs/benchmarks-gpt-oss.md)
5. [In-depth Analysis on Caching and Pre-fetching in Mixture of Experts Offloading](https://arxiv.org/abs/2511.05814)
6. [FlashMoE](https://arxiv.org/abs/2601.17063)
7. [Not All Models Suit Expert Offloading](https://arxiv.org/abs/2505.16056)
