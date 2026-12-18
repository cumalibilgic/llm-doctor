<h1 align="center">llm-doctor</h1>

<p align="center">
  <b>Your local LLM is slow. Find out why, measure it, and fix it, with one command.</b><br>
  For LM Studio and Ollama. No dependencies, nothing to configure.
</p>

```
npx github:cumalibilgic/llm-doctor
```

```
Machine
  RAM  14.1 GB of 15.7 GB in use
  GPU  NVIDIA GeForce RTX 4070 Laptop GPU, 7.6 GB of 8.0 GB VRAM in use
  Runtimes  LM Studio
  Loaded  qwen3.5-9b (Q4_K_M, 32768 ctx, ~8.4 GB VRAM estimated)

✖ qwen3.5-9b does not fit in VRAM at 32768 tokens of context
  LM Studio estimates 8.4 GB, but only about 7.6 GB of your 8.0 GB is free for it. The rest goes
  to shared memory or the CPU...
  → Load it with a context that fits: lms load qwen3.5-9b -c 16384 --gpu max

▲ Only 1.6 GB of 15.7 GB RAM is free
  ... Biggest users: llama-server 5.9 GB, chrome 1.5 GB, ...
```

## Why

The same model on the same laptop (RTX 4070, 8 GB) ran at **42 tokens/s** or at **13 tokens/s**.
The only difference was a setting nobody sees: how much of the model is on the GPU. Long context
lengths, other programs holding VRAM, and Windows quietly moving GPU memory into system RAM do the
same, and the runtime tells you none of it.

Tools like whichllm and llm-checker answer *"which model will fit?"* before you download.
llm-doctor answers *"why is the model I am running slow, and what do I change?"*, by looking at
the setup you actually have and measuring it.

## Commands

| Command | What it does |
|---|---|
| `llm-doctor` | Checks the machine and every loaded model, and says what to change |
| `llm-doctor bench` | Measures the loaded models: tokens/s (median and spread over 3 runs), time to first token |
| `llm-doctor tune [model]` | LM Studio: loads the model at several context lengths, measures each with a ~3,000-token prompt, recommends one and prints the command |

Add `--json` to any command for machine-readable output. `llm-doctor` exits with 1 when it finds a problem.

## What it checks

- A model that does not fit in VRAM at its context length, and the longest context that would
- Ollama models split between the GPU and the CPU
- Windows "sysmem fallback": GPU memory spilling into shared system RAM
- Other programs holding VRAM
- Low free RAM, with the programs using the most
- A runtime keeping a copy of a GPU model in RAM
- Very long contexts that cost memory and speed
- No GPU: what to expect on the CPU

## Install

Needs Node.js 20 or newer.

```
npx github:cumalibilgic/llm-doctor            # run without installing
npm install -g github:cumalibilgic/llm-doctor # or install it
```

LM Studio: the `lms` command must be on your PATH (run `lms bootstrap` once if it is not), and
`bench` and `tune` need its server: `lms server start`. Ollama: just have it running.

## Status and limits

This is v0.1. Be aware:

- Tested on Windows 11, NVIDIA RTX 4070 Laptop, LM Studio. **Ollama support is written but not yet
  tested on a real machine.** macOS, Linux memory details, AMD, Intel and Apple GPUs are not checked yet.
- Fit checks use LM Studio's own memory estimate, which tends to be cautious: a setting it calls
  "overflowing" may still run at full speed. `tune` measures, so trust its numbers over the estimate.
- `tune` measures speed, not answer quality. Comparing quality between quantizations on your own
  tasks is the next step on the roadmap.

## Roadmap

- v0.2: Ollama tested, Linux and macOS memory, AMD GPUs, CI on three platforms
- v0.3: `llm-doctor eval`: is Q4 as good as Q8 *on your tasks*? Quality, speed and memory side by side
- v0.4: a shareable before/after card

## Contributing

`npm test` runs the rule tests; they need no GPU and no runtime. A run of `llm-doctor --json` from
your machine, attached to an issue, is the most useful contribution right now.

MIT licensed.
