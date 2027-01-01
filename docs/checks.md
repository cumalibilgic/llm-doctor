# What llm-doctor checks

- LM Studio and standalone `llama-server` (`llama.cpp`) models with only part of their layers on the GPU, read from the running engine
- A model that does not fit in VRAM at its context length, or only just, and a context that would
- Flash Attention disabled, KV cache left on CPU, or unquantized `f16` KV cache on tight/long contexts
- LM Studio parallel slots that do not share one KV cache (Unified KV Cache turned off)
- Unloaded orphan `llama-server` processes still holding VRAM
- Ollama models split between the GPU and the CPU, on any GPU
- Prompts that Ollama cut off because they did not fit in the context, which it only mentions in its log
- Windows "sysmem fallback": GPU memory spilling into shared system RAM
- A laptop running on battery (Windows, macOS, Linux), where the GPU gets less power
- Other programs holding VRAM
- Low free RAM (using `vm_stat` on macOS and `MemAvailable` on Linux), with the programs using the most
- A runtime keeping a copy of a GPU model in RAM
- Very long contexts that cost memory and speed
- No GPU: what to expect on the CPU
