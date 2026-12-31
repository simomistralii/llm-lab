# Contributing

Reports with a file name, a command and what came out are as welcome as code. The most useful thing right now is a run with `--gpu` on a real NVIDIA card: `llm-lab check model.gguf`, and the last lines of `--times`.

## Before you send a change

```sh
blood check
blood test --engine native
blood build --lto=thin -o llm-lab
python3 tools/fuzz.py ./llm-lab models/tiny-shakespeare-moe-Q4_0.gguf
sh tools/against_llama.sh
```

The last one builds a fixed version of llama.cpp and compares scores and tokens with it. It needs git, cmake, a C++ compiler and Python with numpy.

## What to keep

- **The same bytes.** A reply doesn't depend on `--ram`, `--batch`, `--context-ram` or `--guess`. If your change alters `models/tiny-shakespeare-reply.txt`, say why.
- **Numbers with their origin.** Say of each speed whether it was measured, on what, or calculated.
- **No crash on a bad file.** New fields of a file get a check in `Header.check` (`src/pack.blood`).
- **No copied code.** llama.cpp is the reference for results. What comes from elsewhere goes into `THIRD-PARTY-NOTICES.md`.
- `src/ptx.blood` and `src/unicode.blood` are made by `gpu/build.sh` and `tools/make_unicode.py`: change those instead.

## The version of Blood

Blood is young and changes its language between releases, so this project is built with exactly one: 0.0.28. The number stands in `.github/workflows/ci.yml` and in the README, and both install it with the script that belongs to that release. If that release ever disappears, its source is the tag `v0.0.28` of [anomalyco/blood](https://github.com/anomalyco/blood).

To move to a newer one: change the number, run `blood check`, fix what it names, and let continuous integration pass. It compares every score with llama.cpp, the text with `models/tiny-shakespeare-reply.txt` byte for byte, and the build without AVX2 too. Run `tools/bench.py` before and after, because a compiler can also make the kernels slower.

By sending a change you agree that it is published under the [MIT license](LICENSE).
