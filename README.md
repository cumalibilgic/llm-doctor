<h1 align="center">llm-doctor</h1>

<p align="center">
  <b>Your local LLM is slow. Find out why, measure it, and fix it, with one command.</b><br>
  For LM Studio, Ollama, and standalone <code>llama-server</code>. Zero dependencies, nothing to configure.
</p>

<p align="center">
  <a href="https://github.com/cumalibilgic/llm-doctor/actions/workflows/ci.yml"><img src="https://github.com/cumalibilgic/llm-doctor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/cumalibilgic/llm-doctor/releases/latest"><img src="https://img.shields.io/github/v/release/cumalibilgic/llm-doctor?label=release" alt="Release"></a>
  <img src="https://img.shields.io/badge/node-%3E%3D20-brightgreen" alt="Node >=20">
  <img src="https://img.shields.io/badge/dependencies-0-blue" alt="Zero dependencies">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/cumalibilgic/llm-doctor/main/docs/demo.gif" width="800" alt="A 9B model with 17 of its 33 layers on the GPU runs at 13 tokens/s. llm-doctor finds it and prints the command that fixes it. With all 33 layers on the GPU the same model runs at 42 tokens/s.">
</p>
<p align="center"><sub>Speeds measured on an RTX 4070 laptop (8 GB). Made with <a href="https://github.com/cumalibilgic/cinematic-3d-video">cinematic-3d-video</a>.</sub></p>

> **Early version.** So far it has been tried with real models on three Windows laptops, two with NVIDIA GPUs and one with AMD.
> If it gets your machine wrong, please [tell me what it said](https://github.com/cumalibilgic/llm-doctor/issues/new?template=report.yml).

```
npx local-llm-doctor
```

```
Machine
  RAM  10.7 GB of 15.7 GB in use
  GPU  NVIDIA GeForce RTX 4070 Laptop GPU, 5.0 GB of 8.0 GB VRAM in use
  Runtimes  LM Studio
  Loaded  qwen3.5-9b (Q4_K_M, 8192 ctx, 17/33 layers on GPU)

✖ qwen3.5-9b: only 17 of 33 layers are on the GPU
  The other layers run on the CPU, and every token has to wait for them...
  → Put all of it on the GPU: lms load qwen3.5-9b -c 8192 --gpu max

1 problem(s), 0 warning(s).
```

## Install

Needs Node.js 20 or newer.

```
npx local-llm-doctor              # run without installing
npm install -g local-llm-doctor   # or install it, then run "llm-doctor"
```

The npm package is called `local-llm-doctor`: `llm-doctor` on npm is a different project.
Without installing, put `npx local-llm-doctor` where this page says `llm-doctor`, for example `npx local-llm-doctor bench`.

LM Studio: the `lms` command must be on your PATH (run `lms bootstrap` once if it is not), and
`bench` and `tune` need its server: `lms server start`. Ollama: just have it running.

## Is my speed normal?

`llm-doctor bench` measures your loaded model and compares it with what your graphics card usually reaches with a model of that size:

```
qwen3.5-9b (LM Studio, 8192 ctx)
  16.4 tokens/s (16.0–16.5 over 3 runs), first token after 0.46 s, prompt 97 tokens/s
  ▲ Slow for this GPU: it usually reaches about 34 tokens/s with a model this size, you get 48% of that.
    → 48% of the model is on the CPU, and every token waits for it. Run "llm-doctor" to see what to change.
```

With all of it on the GPU, the same model ran at 37.2 tokens/s, and llm-doctor calls that normal.

The usual speed comes from [speeds llama.cpp users measured](https://github.com/ggml-org/llama.cpp/discussions/15013) on the same card,
scaled to the size of your model, or else from the card's memory bandwidth. It is a yardstick, not a promise. There is no verdict for
mixture-of-experts models, several GPUs, models under 2 GB, AMD cards, and cards sold with different memory under one name.

## Is my model ignoring half of what I send?

When a prompt does not fit in the context, Ollama shortens it and answers as if nothing happened. `llm-doctor` finds that in Ollama's log:

```
▲ Ollama cut off 3 prompts in the last 24 hours
  The longest had 7260 tokens, and the model only saw 2050 of them...
  → Use a context of at least 16384 tokens: the context length slider in the Ollama app's settings, or OLLAMA_CONTEXT_LENGTH=16384 and a restart of Ollama.
```

Measured with Ollama 0.40.24 and its default context of 4096 tokens on an 8 GB card. In long chats Ollama can also drop old messages without
logging it, and llm-doctor cannot see that.

## Commands

| Command | What it does |
|---|---|
| `llm-doctor` | Checks the machine and every loaded model, and says what to change |
| `llm-doctor fix` | Applies safe runtime fixes (add `--bench` to measure before/after speedup, `--card=md\|svg` to export it) |
| `llm-doctor bench` | Measures the loaded models and says if that is normal for your GPU: decode & prompt tokens/s (median and spread over 3 runs), TTFT, and GPU clock, power & temp |
| `llm-doctor bench --card` | Prints a shareable terminal box (`--card`), Markdown table (`--card=md`), or dark SVG card (`--card=svg`) |
| `llm-doctor tune [model]` | Loads the model at several context lengths, measures each with a ~3,000-token prompt, recommends one and says how to set it |
| `llm-doctor eval <a> <b>` | Compares two models or quantizations on the same prompts (or `--prompts file`) for speed, VRAM, and answers. The four built-in prompts are a quick check, not a benchmark: use your own to judge quality |
| `llm-doctor watch` | Monitors RAM, VRAM, shared-memory spill, GPU clock/power/temp, and loaded models live |
| `llm-doctor report` | Prints a report to paste in an issue, without the names of your other programs (add `--bench` to include the speed) |

Add `--json` to any command for machine-readable output. `llm-doctor` exits with 1 when it finds a problem.

### Shareable benchmark & before/after cards

Run `llm-doctor bench --card=svg`, `llm-doctor eval modelA modelB --card=svg`, or `llm-doctor fix --bench --card=svg` to generate dark-mode SVG cards ready for GitHub, Reddit, or X:

<p align="center">
  <img src="https://raw.githubusercontent.com/cumalibilgic/llm-doctor/main/docs/before-after-card.svg" width="700" alt="Real measured llm-doctor fix --bench --card=svg card showing 15.6 tok/s to 38.5 tok/s (2.47x speedup) on RTX 4070 Laptop GPU">
</p>

## Why

The same model on the same laptop (RTX 4070, 8 GB) ran at **42 tokens/s** or at **13 tokens/s**.
The only difference was how much of the model was on the GPU: all of it, or half. That setting is
easy to miss once the model is loaded. Very long contexts, other programs holding VRAM, and Windows
moving GPU memory into system RAM can slow a model down too.

Tools like [whichllm](https://github.com/Andyyyy64/whichllm), [llmfit](https://github.com/AlexsJones/llmfit), and
[llm-checker](https://github.com/signerless/llm-checker) answer *"which model will fit?"* before you download.
**llm-doctor** is `brew doctor` for local LLMs — it answers *"why is the model I am running slow, and what do I change?"*, by inspecting your live engine and hardware.

| Capability | Pre-download pickers (`whichllm` / `llmfit` / `llm-checker`) | `llm-doctor` |
|---|---|---|
| Suggests models before downloading | Yes | No |
| Says whether the speed you measure is normal for your GPU | No | **Yes** |
| Finds prompts that Ollama silently cut off | No | **Yes** |
| Inspects live `llama-server` layers, Flash Attention, KV cache & parallel slots | No | **Yes** |
| Detects Windows NVIDIA sysmem fallback, battery throttling, & orphan VRAM leaks | No | **Yes** |
| Applies safe fixes automatically (`fix`) & monitors live (`watch`) | No | **Yes** |
| Empirically tunes context (`tune`), benchmarks GPU load (`bench`), & compares quants (`eval`) | Partial | **Yes** |

## More

- [What it checks](docs/checks.md)
- [Status and limits](docs/limits.md): what it was tried on, and where it can be wrong
- [Two things worth trying in LM Studio](docs/lm-studio.md): less RAM, and a bit more speed
- [Changelog](CHANGELOG.md)

Next: the memory of any graphics card on Windows ([#4](https://github.com/cumalibilgic/llm-doctor/pull/4)).

## Contributing

`npm test` runs the tests; they need no GPU and no runtime, and CI runs them on Windows, Linux and macOS.

The most useful contribution right now is the output of `llm-doctor report` from your machine, in an
[issue](https://github.com/cumalibilgic/llm-doctor/issues/new?template=report.yml). Read it before you post it: it lists your models.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the rest.

MIT licensed.
