# Changelog

## 0.6.0

### Added
- `llm-doctor report` prints a report to paste in an issue: the usual output with the versions, without the names of your other programs. `--bench` adds the measured speed.
- The SVG bench card says whether the speed is normal for the graphics card, as the other cards already did.
- Cards show `npx local-llm-doctor`, so that whoever sees one can try it.
- A contributing guide, a security policy and a code of conduct.

### Changed
- The README is shorter. The list of checks, the limits and the LM Studio tips are in `docs/`.
- New versions are published to npm from GitHub, with provenance: npm shows which commit a version was built from.

### Fixed
- Without `nvidia-smi`, stopping the GPU monitor right after it failed to start could stop other processes too, with Node 20 on Linux.

## 0.5.1

### Added
- A standalone `llama-server` started with `-hf` is checked too. The model file and the context length come from the server itself.

### Changed
- `eval` asks what a line of JavaScript prints instead of asking for a function, and checks the answer. Results of the `code` question cannot be compared with earlier versions.

### Fixed
- `fix` offered to stop a `llama-server` you had started yourself when its model was in LM Studio's folder, and `fix --yes` stopped it without asking. The same could happen to engines in use when `lms ps` failed.
- A `llama-server` started without `-ngl`, or with `-ngl auto` or `-ngl all`, was not seen.
- `fix` shortened the context of a healthy model that was only a tight fit in VRAM.
- When `fix` could not load a model with its new settings, the model stayed unloaded. It is loaded with its old settings again.

## 0.5.0

### Added
- A warning when Ollama cut off prompts in the last 24 hours because they did not fit in the context, with the context length that would (`src/ollama-log.mjs`).

### Fixed
- A model in Ollama with `num_gpu` set was listed twice, the second time as a separate llama.cpp server with advice that does not apply to Ollama.

## 0.4.0

### Added
- `bench` says whether the measured speed is normal for your graphics card, and what explains it when it is not (`src/speed.mjs`). It compares with speeds llama.cpp users measured on the same card, or with its memory bandwidth.

### Changed
- On npm the package is called `local-llm-doctor`, because `llm-doctor` belongs to another project. The command is still `llm-doctor`.
- Checks that do not depend on each other run at the same time, and a line says that something is happening meanwhile.

### Fixed
- LM Studio's default of 4 parallel slots was reported as multiplying KV cache memory by 4, and `fix` reloaded healthy models because of it. With a unified KV cache the slots share one pool (measured: 4.77 GB with 1 slot, 4.84 GB with 4).
- `fix` keeps the number of parallel slots a model was loaded with.

## 0.3.0

### Added
- `llm-doctor eval <a> <b>` to compare models or quantizations side-by-side on speed, VRAM/GPU share, and answer quality, including `--prompts`, `--max-tokens`, `--full`, `--card=md|svg`, and `<think>` block stripping (`src/eval.mjs`).
- `llm-doctor fix --bench` with automated before/after speedup measurement and Markdown/SVG comparison cards (`src/card.mjs`, `bin/llm-doctor.mjs`).
- `llm-doctor watch [--interval <sec>]` for live monitoring of RAM, VRAM, shared-memory spill, GPU clock/power/temp, and loaded models (`src/watch.mjs`).
- Dark-mode SVG share cards (`--card=svg`, `--out <file>`) for `bench`, `eval`, and `fix --bench`.
- Multi-model VRAM conflict advice listing idle loaded models to unload (`src/rules.mjs`).

### Fixed
- Scan up to 16 MB of GGUF headers in `layersInFile()` when large tokenizer metadata precedes `.block_count` (`src/engine.mjs`).
- Default LM Studio URL to `127.0.0.1:1234` and retry `serverUp()` once so `fix --bench` does not report `(server off)` immediately after `lms load` (`src/runtimes.mjs`).

## 0.2.0

### Added
- Standalone `llama-server` (`llama.cpp`) detection, diagnostics, and benchmarking (`src/runtimes.mjs`, `src/doctor.mjs`, `src/rules.mjs`).
- `llm-doctor fix` command to safely apply runtime fixes with confirmation or `--yes` (`src/fix.mjs`).
- `llm-doctor bench --card` and `--card=md` for shareable terminal and Markdown benchmark cards (`src/card.mjs`).
- Deep diagnostics for Flash Attention (`-fa`), KV cache quantization (`-ctk`/`-ctv`), KV CPU offload (`--no-kv-offload`), LM Studio `--parallel > 1`, and orphan `llama-server` processes.
- Prefill (prompt processing) tokens/s and GPU temperature sampling (`nvidia-smi`) in `bench`.
- macOS Apple Silicon GPU/Metal unified memory limit + `pmset` battery checks, and Linux AMD GPU (`sysfs` / `rocm-smi`) + `power_supply` battery checks.
- Multi-GPU NVIDIA selection (largest VRAM primary), `--ctx=...` support, `--version`/`-v`, and `SIGINT` restore handling in `tune`.

### Fixed
- Count Linux `MemAvailable` from `/proc/meminfo` instead of raw `os.freemem()`.
- Batch Windows system metrics into a single PowerShell call for faster startup.

## 0.1.0

- Initial release with diagnostics, `bench`, and `tune` for LM Studio and Ollama.
