# Changelog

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
