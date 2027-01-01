# Security

## Supported versions

Only the latest release gets fixes. `npx local-llm-doctor@latest` always runs it.

## Reporting a problem

Please do not put the details of a vulnerability in a public issue. Use
["Report a vulnerability"](https://github.com/cumalibilgic/llm-doctor/security/advisories/new) on the Security tab.
If that is not available, open an issue that only says you found a security problem, without the details.
This is a project of one person, so an answer can take a few days.

## What llm-doctor does on your machine

- It runs programs that are already there, such as `nvidia-smi`, `lms`, PowerShell and `ps`, to read the state of the machine.
- It talks to LM Studio, Ollama and `llama-server` at their local addresses, or at the address you set in `LMSTUDIO_URL` or
  `OLLAMA_HOST`. It has no telemetry and sends nothing anywhere else.
- It reads the command lines of `llama-server` processes, the headers of model files, and Ollama's log.
- `tune` and `eval` unload your models, load the ones they measure, and then load yours again. They do not ask first.
- `fix` can load a model again with other settings, and stop leftover engines of LM Studio. It asks before each change, unless you pass `--yes`.
- It writes a file only when you ask for an SVG card.
- It has no dependencies, so installing it brings in no other package.
