# Security

llm-lab is an early program in an early language ([Blood](https://github.com/anomalyco/blood) 0.0.28, not yet stable). Don't run it as a service for people you don't know, and be careful with model files from strangers.

## What it does and doesn't do

- It reads the model that you name, writes the packed model and the context file that you name, and prints text.
- It never opens a network connection and never runs what a model writes. Only the trial for Windows, `windows/essai.bat`, downloads something: a model, from Hugging Face, with Windows' own `curl`.
- It has no server and needs no special rights.

## What it trusts

| Input | How it is treated |
| --- | --- |
| GGUF files | Not trusted. Blood's own GGUF reader checks the structure; then sizes, shapes and formats are checked before anything is computed |
| Packed files (`.llm`) | Not trusted. The header is checked against the size of the file, and the vocabulary's tables against each other |
| The prompt | Special tokens in it count as plain text, except with `--raw` |
| NVIDIA's driver (`--gpu`) | Trusted. It is found by name (`libcuda.so.1` or `nvcuda.dll`) by the system's usual search, which on Windows starts in the program's own folder. Don't put the program in a folder where others can write |

`tools/fuzz.py` damages files in many ways and runs in continuous integration. It has to end in a message or a reply every time.

## Where memory safety ends

Blood checks bounds and ownership, and a mistake stops the program instead of corrupting memory. The exception is `std.Unsafe`. The program asks for it once, in `main` (`src/main.blood`), because functions of NVIDIA's driver can only be called through it. Every foreign function is declared in `src/cuda.blood`. Without `--gpu` or `check` none is called, apart from one of Windows itself that says how much RAM there is. Programs that run on the card (`gpu/kernels.c`) are C, and have no such checks.

## Reporting a problem

Open the **Security** tab of this repository and choose **Report a vulnerability**. If that button isn't there, open an issue that only says you found a security problem, without the details, and wait for an answer.

Only the newest version on `main` gets fixes.
