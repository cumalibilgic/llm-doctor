# Contributing

Thank you for helping. Issues and pull requests are welcome in English or Turkish. / Türkçe de yazabilirsin.

## The most useful thing: a report from your machine

llm-doctor has been tried on few machines so far. Load your model, run `npx local-llm-doctor@latest report` and
[tell me what it said](https://github.com/cumalibilgic/llm-doctor/issues/new?template=report.yml), also when it was right.
Read the output before you post it: it lists your models. The names of your other programs are left out.

## Working on the code

You need Node.js 20 or newer. There is nothing to install: the project has no dependencies, and should stay that way.

```
git clone https://github.com/cumalibilgic/llm-doctor.git
cd llm-doctor
npm test
node bin/llm-doctor.mjs
```

The tests need no GPU and no runtime. CI runs them on Windows, Linux and macOS.

### Where things are

| File | What it does |
|---|---|
| `bin/llm-doctor.mjs` | The command line: reads the options, prints the results |
| `src/system.mjs` | RAM, GPU, battery and the biggest programs |
| `src/runtimes.mjs` | Talks to LM Studio, Ollama and `llama-server` |
| `src/engine.mjs` | Reads how a running `llama-server` process was started |
| `src/ollama-log.mjs` | Finds prompts that Ollama cut off |
| `src/doctor.mjs` | Collects all of that into one snapshot |
| `src/rules.mjs` | Turns a snapshot into findings. No input or output here |
| `src/fix.mjs`, `src/tune.mjs`, `src/eval.mjs`, `src/watch.mjs` | The commands with the same name; `bench` is in `tune.mjs` |
| `src/speed.mjs` | Says whether a speed is normal for a graphics card |
| `src/card.mjs` | Cards to share |
| `src/text.mjs` | What is printed about the machine, the findings and the speed |
| `src/report.mjs` | The report for an issue, without the names of other programs |

### Adding a check

1. If it needs something new from the machine, read it in `system.mjs`, `runtimes.mjs` or `engine.mjs`. Put the parsing in
   its own function, so that it can be tested with text from a real machine.
2. Add the rule to `src/rules.mjs`.
3. Test it in `test/rules.test.mjs`, also for a healthy machine where it must stay silent.

### What a finding must do

- **Be right, or say that it is not sure.** When a value cannot be read, use `null` and say so. Do not guess.
- **Say what to do**, preferably as a command that can be copied.
- **Come from a measurement.** Say in the pull request on which hardware, with which model, and what changed.
- `fix` may only do what can be undone, and must never stop a program that the user started.

## Pull requests

- One subject per pull request. Small ones are reviewed sooner.
- Titles start with `feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `ci:` or `chore:`, because the title becomes the commit.
- Say what you could not test. That is fine, as long as it is written down.
