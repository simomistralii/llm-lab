# Architecture

How a token goes through the program, and where to look in the source. [design.md](design.md) says why it is like this and what was measured.

## The parts

| File | What it does |
| --- | --- |
| `src/main.blood` | Commands, options, the loop that writes a reply |
| `src/pack.blood` | GGUF files, in one or several parts; the packed file, its header and its checks; `Store`, which reads weights from either |
| `src/repack.blood` | The new order of weights for each format |
| `src/tokenizer.blood`, `src/unicode.blood` | Text to tokens and back |
| `src/model.blood` | Layers: attention, dense networks, mixtures of experts, reading of experts |
| `src/qwen4.blood` | Qwen4's layers on the processor: delta nets, sparse attention, residual streams, the table of word pairs |
| `src/cache.blood` | Which experts stay in RAM |
| `src/kv.blood` | The context: keys and values in pieces, and their move to a file |
| `src/kern.blood`, `src/math.blood` | Kernels for the processor |
| `src/gpu.blood` | The same layers on an NVIDIA card, and which experts stay there |
| `src/gpu4.blood` | Qwen4's layers on the card, and its layer that guesses ahead |
| `src/cuda.blood` | NVIDIA's driver: finding it, and its functions |
| `src/trial.blood` | `find` and `trial`: looks for models, measures one in several ways |
| `gpu/kernels.c`, `src/ptx.blood` | The card's programs: source, and what Clang made of it |

## The packed file

```
"LLMLAB02" | length of the header | header (JSON) | … | piece | piece | piece …
```

Every piece starts at a multiple of 4,096 bytes. The header has the settings (`Config`), the vocabulary's tables (`Vocab`), one `Matrix` for each matrix that every token needs, and one `Experts` for each layer. All experts of a layer have the same size and distance (`stride`), so expert `i` is at `at + i * stride`: gate and up projection as one matrix, then the down projection. One expert is one read.

`Header.check` compares all of it with the file's size and with the shapes that the settings ask for, before anything else is read.

The two digits after `LLMLAB` are the version of this layout. Version 2 added Qwen4; files of version 1 are still read.

## A GGUF file without packing

`pack.describe` makes the same header from a GGUF file, with each matrix as a promise: where its parts are, and how to move them into the new order. `pack` fulfils all of them into a file. `Store` fulfils each when it is asked for: the weights that every token needs at the start, an expert when it is read. That costs some processor time for each expert and three reads instead of one, so a packed file is better when experts keep coming from the SSD. The weights that arrive are the same bytes.

## The way of a token

```mermaid
flowchart TD
    A[token] --> B[embedding, read from the file]
    B --> C[attention: looks at the pieces of the context]
    C --> D{mixture of experts?}
    D -- no --> E[dense network]
    D -- yes --> F[router picks a few experts]
    F --> G{on the card?}
    G -- yes --> H[the card computes it]
    G -- no --> I{in RAM?}
    I -- yes --> J[the processor computes it]
    I -- no --> K[read from the SSD, eight at a time, while others are computed]
    K --> J
    H --> L[sum]
    J --> L
    E --> M{last layer?}
    L --> M
    M -- no --> C
    M -- yes --> N[scores, next token]
```

Without `--gpu` the question about the card falls away. A dense model with `--gpu` is on the card as a whole.

With `--gpu`, the card computes its experts at the same time as the processor computes the others. The processor's part goes to the card as one sum for each token. In a layer whose experts are all on the card, the processor isn't asked, and nothing waits.

## Which experts stay where

**In RAM** (`Cache`). Each expert of each layer has a heat, kept as its base-2 logarithm:

- When `u` tokens of a batch use an expert, `Cache.notice` adds `u` to its heat.
- The heat halves every `--half-life` tokens. Nothing is updated for that: the clock that new uses are measured with goes up by `1 / half_life` for each token (`Cache.tick`), so old uses count less.
- An expert that was read from the SSD is offered to the cache (`Cache.offer`). It gets a free slot if there is one. Otherwise it replaces the coldest expert, but only if it is hotter.

`--ram` is the memory for all slots together with the buffers that experts are read into.

**On the card** (`Gpu`). At the start each layer gets the same number of experts. After a layer, `Gpu.swap` looks at the hottest expert that was missing and is in RAM, and at the coldest one on the card. They change places if the missing one is at least twice as hot, and the one that leaves goes into its place in RAM, so nothing is read again.

## The context

`Kv` keeps the keys and values of each layer in pieces of 256 tokens (`SEG`), rounded to 8 or 16 bits with one scale for each token and head. When all pieces need more than `--context-ram`, `Kv.spill` writes the oldest full ones to `--context-file` and frees their memory. Attention reads them back piece by piece, and throws them away again. The newest 64 tokens (`REGRET`) never leave before they are certain, because `--guess` may take tokens back. Without a file the program stops when the limit is passed.

With `--gpu` the context is a fixed table on the card, for `--context` tokens.

## Threads

Blood's tasks share the processor's cores. There are two ways to divide a mixture:

- Many experts are needed: each thread computes whole ones.
- Few are needed: threads share the rows of each.

One more task reads from the SSD meanwhile. Each result has a place of its own in `parts`, and they are added in a fixed order at the end. That is why the text doesn't depend on which experts were in memory.

## Main structures

| Structure | Lives as long as | Has |
| --- | --- | --- |
| `Model` | the program | The open file, the header, the weights that every token needs. Never changes after `open` |
| `Session` | a conversation | The context (`Kv`), the experts in RAM (`Cache`), buffers, times |
| `Gpu` | a conversation | The weights, context and experts on the card |
| `Tokenizer` | the program | The vocabulary's tables, as they are in the file |

Errors come in four kinds: `Usage` (the command line), `Problem` (the model, the memory or the card), `Unsupported` (a weight format) and Blood's `IoError` (a file). `main` turns each into one line and exit code 1. Any other end of the program is a bug.
