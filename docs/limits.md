# Status and limits

This is an early version (see [CHANGELOG.md](../CHANGELOG.md)). Be aware:

- Primary hardware testing so far: Windows 11 (RTX 4070 Laptop, RTX 4050 Laptop, AMD RX 6550M) with LM Studio, Ollama, and standalone `llama-server`.
- Apple Silicon (Metal wired limit + `vm_stat`) and Linux AMD GPUs (`sysfs` / `rocm-smi`) are supported; Intel and Windows AMD/Intel discrete VRAM limits are tracked in [#4](https://github.com/cumalibilgic/llm-doctor/pull/4).
- `tune` tries context lengths only. In Ollama it cannot restore a GPU share you set by hand; it says so when that happens.
- `bench` uses a short prompt. With long texts a model is slower, most of all when part of it runs on the CPU.
- Fit checks use LM Studio's own memory estimate, which tends to be cautious. A "tight fit" can run at
  full speed in short chats. On the test laptop, 32K of context did, but with long texts its speed
  was uneven. `tune` measures with about 3,000 tokens, so it does not show that slowdown.
- The GPU share is read from the `llama-server` process. When that is not possible, llm-doctor
  says so instead of calling the model fine.
