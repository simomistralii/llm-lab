# Contributing

Reports with a file name, a command and what came out are as welcome as code. The most useful thing right now is a run with `--gpu` on a real NVIDIA card: `llm-lab check model.llm`, and the last lines of `--times`.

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

By sending a change you agree that it is published under the [MIT license](LICENSE).
