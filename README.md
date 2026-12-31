# llm-lab

Runs large language models that don't fit in memory. It is written from scratch in [Blood](https://github.com/anomalyco/blood), runs the same GGUF files as [llama.cpp](https://github.com/ggml-org/llama.cpp) and gives the same answers.

A mixture-of-experts model only uses a few of its experts for each token. llm-lab keeps the ones that are used most on the graphics card, the next ones in as much RAM as you allow, and reads the others from the SSD while it computes.

## State

| Part | State |
| --- | --- |
| Processor, Linux and Windows | Works. Checked against llama.cpp for every change |
| NVIDIA card (`--gpu`) | **Experimental: it has never run on a real card.** NVIDIA's compiler accepts its programs for the RTX 50 series and they give the right numbers on a pretended card. Whether they run on yours, and how fast, is unknown |
| Large real models | Not tried yet. The checks use small models and one of 8.2 GiB with random weights |
| Qwen4 35B-A3B | Its architecture is checked against llama.cpp on small models, and its own layer for guessing ahead too. The real model hasn't been tried |

This is an early version, written in a language that is itself early. If a model fits in your memory, llama.cpp is faster today.

## Compared with llama.cpp

Measured with version 0.2. The same 40 tokens with a model of 8.2 GiB, on 4 cores, when Linux gives each program only so much memory:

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

| | What you need |
| --- | --- |
| System | Linux or Windows, 64 bits |
| Processor | x86-64 with AVX2, FMA and F16C: Intel from 2013 (Haswell), AMD from 2017 (Zen). Older ones work with a slower build, see below |
| RAM | The weights that every token uses, plus `--ram` for experts and `--context-ram` for the context. A dense model has to fit whole. `run` stops with a message if weights and experts together are more than the computer has |
| Disk | Nothing more than the GGUF file. An NVMe SSD if the model is larger than your RAM |
| GPU | Not needed. For `--gpu`: an NVIDIA card, RTX 30 or newer, with its usual driver. No CUDA toolkit |
| To build | [Blood 0.0.28](https://github.com/anomalyco/blood/releases), that version exactly. See [the version of Blood](CONTRIBUTING.md#the-version-of-blood) |

Get the right version of Blood, then build:

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/v0.0.28/tools/install/install.sh -o install.sh
sh install.sh --version 0.0.28
blood build --lto=thin -o llm-lab
```

`--lto=thin` matters: without it the kernels are half as fast. For a processor without AVX2, put `BLOOD_CPU=x86-64` in front. That build gives the same text, slower.

A first try with a small real model, Qwen3 0.6B (639 MB):

```sh
curl -LO https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
./llm-lab run Qwen3-0.6B-Q8_0.gguf -p "Why is the sky blue?" --times
```

Without a download, `models` has a tiny model that writes nonsense in the style of Shakespeare. The checks use it:

```sh
./llm-lab run models/tiny-shakespeare-moe-Q4_0.gguf --raw -p "ROMEO:" -n 60
```

A mixture of experts, larger than memory, is what llm-lab is for. Give it the RAM that you can spare:

```sh
./llm-lab run gpt-oss-120b-MXFP4.gguf -p "Why is the sky blue?" --ram 20000 --warm
```

With an NVIDIA card:

```sh
./llm-lab run Qwen4-35B-A3B-Q4_K_M.gguf --gpu --context 16384 -p "Why is the sky blue?" --times
```

A model in several files (`…-00001-of-00003.gguf`) runs too: keep the files together and name the first. `llm-lab find` lists the models that it finds on your computer.

### Packing, for a model larger than the RAM

Nothing has to be prepared. But a GGUF file has the three matrices of an expert in different places, and in an order that has to be changed for the processor. `pack` makes a copy where each expert is one read:

```sh
./llm-lab pack gpt-oss-120b-MXFP4.gguf gpt-oss-120b.llm
```

It gives the same text. It opens faster, and helps when experts keep coming from the SSD. It needs as much room again as the model.

| Option of `run` | Meaning | From, to (without it) |
| --- | --- | --- |
| `-p TEXT`, `-f FILE` | The prompt | |
| `--raw` | Continue the prompt instead of answering it | |
| `-n N` | Tokens to write at most | 1 or more (256) |
| `--temp T` | Randomness. 0: always the most likely token | 0 to 100 (0) |
| `--seed N` | Another number gives another text when `--temp` isn't 0 | 0 or more (1) |
| `--ram MB` | Memory for experts | 1 or more (4096) |
| `--warm` | Fill that memory before the first token | |
| `--half-life N` | Tokens after which a use of an expert counts half | above 0 (256) |
| `--batch N` | Tokens of the prompt to read at once | 1 or more (512) |
| `--guess N` | Try up to N tokens ahead, and keep the right ones. The text stays the same. Qwen4 has a layer of its own for that, used with `--gpu`; other models try what followed the same words earlier, which helps with code and quotes | 0 to 63 (3 for Qwen4 with `--gpu`, else 0) |
| `--times` | Say where the time and memory went, and how long tokens took: median, 95th percentile, slowest | |
| `--context-ram MB` | Memory for the context. Not with `--gpu` | 0 or more (2048) |
| `--context-file FILE` | Where older parts of the context go when they need more than that. Not with `--gpu` | |
| `--context-bits N` | Precision of the context. Not with `--gpu` | 8 or 16 (8) |
| `--gpu` | Use the NVIDIA card. **Experimental** | |
| `--gpu-ram MB` | Memory to use on it | 1 or more (nearly all that is free) |
| `--context N` | Tokens that the context on the card can hold | 64 or more (8192) |

A misspelt option, one given twice, a value out of range or an option that would do nothing stops the program with a message. `llm-lab --help` has the short version of this table. Until version 1.0 options may still change; each change is named in the message of its commit. Packed files carry the version of their layout: newer programs still read the older one, and a program that is too old for a file says so.

`./llm-lab check model.gguf` compares your GPU with your processor on any model, such as the small one in `models`.

### Try it on Windows or Linux

Every green run under [Actions](https://github.com/simomistralii/llm-lab/actions) has `llm-lab-windows` at the bottom of its page: a zip with the program and `essai.bat`. It checks the card, looks for GGUF models on the computer (or takes one dropped on it), and measures the one that you choose: on the card with and without guesses, with a long prompt, with only a third of it on the card, and without the card. If you have llama.cpp's `llama-bench`, it measures the same file with that too. It downloads and copies nothing. The numbers go to `resultat.txt`, with the model's name and no folder of yours. It speaks French for now.

`llm-lab-linux`, on the same page, has the program for Linux.

### WSL2

WSL2 gets half of the computer's RAM unless you raise `memory` in `.wslconfig`. Keep the model inside WSL's own disk, since `/mnt/c` is slow.

## When something goes wrong

| Message | What to do |
| --- | --- |
| `Illegal instruction`, or the program ends at once without a word | The processor has no AVX2. Build with `BLOOD_CPU=x86-64` in front |
| `the weight format … isn't supported yet` | Take another file of the same model, such as Q4_K_M, Q5_K_M, Q6_K or Q8_0 |
| `… is missing` for a model in several files | Put all of its files in one folder, with the names they had |
| `the architecture … isn't supported yet` | Only the models under [What it reads](#what-it-reads) work |
| `the model file is damaged` or `not a valid GGUF file` | The download or the packing didn't finish. Compare the size with the page you got it from, then download or pack again |
| `No space left on device` | Packing needs as much room as the GGUF has. What was written is removed again |
| `this needs … MB, but the computer has …` | Lower `--ram`. If the weights that every token needs are already too many, the model is too large for this computer |
| `the context needs more than … MB` | Raise `--context-ram`, or give `--context-file` so that older parts go to the disk |
| `there is no NVIDIA driver on this computer` | Install or update the card's driver, or leave out `--gpu` |
| `the context on the GPU is full` | Raise `--context`. It takes room from experts on the card |

If replies are strange, compare with llama.cpp on the same GGUF at `--temp 0`. Different text there is a bug worth an [issue](https://github.com/simomistralii/llm-lab/issues), with the name of the file and the prompt.

### Why is it slower than I expected?

- **The build has no `--lto=thin`.** The kernels are then half as fast.
- **Few experts are in memory.** `--times` says how many were, and how fast the disk was. Below 90%, the disk sets the speed: raise `--ram`, or close other programs. The first replies are slower; `--warm` helps.
- **The disk isn't an NVMe SSD**, or the model is under `/mnt/c` in WSL2.
- **The model fits in memory.** llama.cpp has faster kernels for that case: it uses 8-bit instructions that Blood 0.0.28 doesn't offer on processors without AVX-512.
- **The context is long.** Every token looks at all earlier ones.
- **The laptop runs on its battery**, or is hot.

## What it reads

| | |
| --- | --- |
| Models | Qwen4 (`qwen4exp`, text only), gpt-oss, Qwen3-MoE, Qwen3, Qwen2 and 2.5, Llama 3 to 3.3 (not 4) |
| Weights | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q4_0, MXFP4, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS |
| Files | One, or several parts |

Files such as Q4_K_M mix these formats, and work. IQ3 and IQ2 weights are taken out of their tables when they are read, so they take about 4.3 bits each in memory: as fast as IQ4_XS, but no smaller. Other files are refused with a reason, which names the format.

## Limits

- A long context works with little RAM, but no context is endless: every token looks at all earlier ones, so each gets slower to write, and a model gets worse beyond the length it was trained for.
- With `--gpu` the context stays on the card, and ends when `--context` is full.
- With some experts on the GPU and others on the processor, the last digits depend on which is where. The processor rounds vectors to 16 bits, which is far less than what 4-bit weights are off, and the GPU doesn't round.
- With `--gpu`, Qwen4 needs an RTX card with room for all weights but its experts and its table of word pairs, which stays on the disk.
- Dense models must fit the card with `--gpu`.
- Models with experts gain from a small memory. Dense models have to fit in RAM.
- An SSD wears from writing, not reading. Only `--context-file` writes to it.

## How it is checked

[Continuous integration](.github/workflows/ci.yml) does all of this on Linux for every change, and builds and runs the program on Windows:

- **Against llama.cpp**, at a fixed version (`tools/against_llama.sh`). The scores of 24 small models: with F32 and F16 they differ by less than 0.1%, and the best token is always the same. With 2 to 8 bits they differ by 1 to 7%, because llama.cpp rounds vectors to 8 bits where this engine keeps 16, and the best token is the same for 86 to 100%. The weights of these models are random, which makes such differences larger. More than 18,000 texts are split into exactly the same tokens.
- **Damaged files** (`tools/fuzz.py`): hundreds of GGUF and packed files that were cut off or changed have to give a message or a reply, never a crash.
- **Little memory** gives the same bytes as a lot of it (`tools/check_limits.py`).
- **Kernels, cache and context** against slow and simple versions (`blood test --engine native`).
- **The GPU's programs** on a pretended card: `gpu/fake_cuda.c` stands in for NVIDIA's driver and runs them on the processor. Their scores are compared with llama.cpp's too, in any order of the threads (`tools/compare_gpu.py`), and with exact arithmetic (`tools/widen.py` makes the exact model). This says nothing about a real card's speed.

To compare the speed with llama.cpp on your computer:

```sh
sh tools/against_llama.sh
python3 tools/bench.py ./llm-lab build/against-llama/ref-logits model.gguf --ram 4000 8000
```

It builds llama.cpp for the processor, gives both programs the same tokens, and says how long each took, how many experts were in memory and how much memory was used. `--limit 2500`, as root on Linux, gives each only that many MB.

## More

- [docs/architecture.md](docs/architecture.md): how a token goes through the program
- [docs/design.md](docs/design.md): what was measured, what is calculated, and why things are as they are
- [SECURITY.md](SECURITY.md): what the program trusts, and how to report a problem
- [CONTRIBUTING.md](CONTRIBUTING.md): how to change it

## Credits

llama.cpp and ggml by Georgi Gerganov and contributors (MIT) defined GGUF, the weight formats and the tokenizer rules that this program follows, and it is the reference for all checks. No code was copied from them, only the tables of the IQ2 and IQ3 formats. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## License

[MIT](LICENSE)
