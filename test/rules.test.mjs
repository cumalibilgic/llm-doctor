import { test } from 'node:test';
import assert from 'node:assert/strict';
import { diagnose, otherVramGB } from '../src/rules.mjs';
import { largestFittingCtx, classifyExtraEngines } from '../src/doctor.mjs';
import { pickBest, parseContexts, tuneBudgetGB } from '../src/tune.mjs';
import { parseEngine, parseProcess, blockCount, layersInFile, gpuShare, gpuRatio, engineFor, llamaServerUrl } from '../src/engine.mjs';
import { parseNum, parseCliArgs } from '../src/util.mjs';
import {
  parseGpuSamples, parseVmStat, parseProcMeminfo, parseNvidiaGpus,
  parseMacBattery, parseMacGpu, parseLinuxBattery, parseLinuxAmdSysfs, parseRocmSmi, ram,
} from '../src/system.mjs';

// A machine like the one this was first measured on: RTX 4070 Laptop (8 GB), 16 GB RAM.
const base = (over = {}) => ({
  platform: 'win32',
  ram: { totalGB: 15.7, freeGB: 6 },
  gpu: { vendor: 'nvidia', name: 'RTX 4070 Laptop', vramTotalGB: 8, vramUsedGB: 7.3 },
  sharedGpu: { usedGB: 0.15 },
  processes: [{ name: 'chrome', gb: 3.1 }],
  runtimes: { lmstudio: { cli: true, server: true }, ollama: { server: false } },
  models: [],
  ...over,
});
const FULL = { onGpu: 33, total: 33, percent: 100 };
const lm = (ctx, gpuGB, extra = {}) => ({ runtime: 'lmstudio', key: 'qwen-9b', ctx, est: { gpuGB, totalGB: gpuGB }, share: FULL, ...extra });
const levels = (f) => f.map((x) => `${x.level}:${x.title}`);

test('a model that fits gets an ok and nothing else', () => {
  const f = diagnose(base({ models: [lm(4096, 6.95)] }));
  assert.deepEqual(f.map((x) => x.level), ['ok']);
});

test('32K context on an 8 GB card is a warning, with a context that fits', () => {
  const f = diagnose(base({ gpu: { ...base().gpu, vramUsedGB: 7.5 }, models: [lm(32768, 8.39, { fitCtx: 8192 })] }));
  assert.equal(f[0].level, 'warn');
  assert.match(f[0].title, /tight fit/);
  assert.match(f[0].fix[0], /-c 8192 --gpu max/);
  assert.ok(!levels(f).some((l) => l.startsWith('info') && l.includes('32768')), 'no duplicate big-context note');
});

test('a model split between GPU and CPU is an error, even when all of it would fit', () => {
  const half = { onGpu: 17, total: 33, percent: 52 };
  const s = base({ gpu: { ...base().gpu, vramUsedGB: 5 }, models: [lm(8192, 7.16, { share: half, heldGB: 3.86 })] });
  const f = diagnose(s);
  assert.equal(f[0].level, 'error');
  assert.match(f[0].title, /only 17 of 33 layers are on the GPU/);
  assert.match(f[0].fix[0], /-c 8192 --gpu max/);
  assert.ok(!f.some((x) => x.level === 'ok'));
});

test('a split that cannot be read is never called fine', () => {
  const f = diagnose(base({ models: [lm(8192, 7.0, { share: null })] }));
  assert.ok(!f.some((x) => x.level === 'ok'));
  assert.match(f[0].title, /could not see how it was loaded/);
});

test('far over the VRAM is an error', () => {
  assert.equal(diagnose(base({ models: [lm(131072, 13, { fitCtx: 8192 })] }))[0].level, 'error');
});

test('engine settings from a llama-server command line', () => {
  const e = parseEngine('"C:\\Program Files\\x\\llama-server.exe" --model "C:\\My Models\\a\\m.gguf" --ctx-size 8192 --n-gpu-layers 17 --load-mode mmap+mlock');
  assert.deepEqual(e, { path: 'C:\\My Models\\a\\m.gguf', gpuLayers: 17, ctx: 8192, loadMode: 'mmap+mlock', locked: true });
});

test('layer count from a GGUF header, and the share on the GPU', () => {
  const n = Buffer.alloc(8); n.writeUInt32LE(4, 0); n.writeUInt32LE(32, 4);
  assert.equal(blockCount(Buffer.concat([Buffer.from('GGUF....qwen.block_count'), n])), 32);
  assert.equal(blockCount(Buffer.from('not a model')), null);
  assert.deepEqual(gpuShare(999999, 32), FULL);
  assert.equal(gpuRatio(FULL), 'max');
  assert.equal(gpuRatio(gpuShare(17, 32)), '0.515');
  assert.equal(gpuRatio(gpuShare(0, 32)), 'off');
  assert.equal(gpuRatio(null), null);
});

test('engineFor matches by file, and gives up when it cannot tell two apart', () => {
  const a = { path: 'C:\\m\\p\\x.gguf', ctx: 4096 }, b = { ...a, ctx: 8192 };
  assert.equal(engineFor([a], { path: 'p/x.gguf', ctx: 1 }), a);
  assert.equal(engineFor([a, b], { path: 'p/x.gguf', ctx: 8192 }), b);
  assert.equal(engineFor([a, { ...a }], { path: 'p/x.gguf', ctx: 4096 }), null);
});

test('OLLAMA_HOST in all the forms Ollama accepts', async () => {
  const { ollamaUrl } = await import('../src/runtimes.mjs');
  for (const [host, url] of [
    [undefined, 'http://127.0.0.1:11434'], ['0.0.0.0', 'http://127.0.0.1:11434'], ['0.0.0.0:11500', 'http://127.0.0.1:11500'],
    [':11500', 'http://127.0.0.1:11500'], ['localhost', 'http://localhost:11434'], ['http://localhost:11434/', 'http://localhost:11434'],
    ['https://example.com', 'https://example.com:443'], ['https://example.com/ollama', 'https://example.com:443/ollama'], ['[::1]:11434', 'http://[::1]:11434'],
  ]) assert.equal(ollamaUrl(host), url, String(host));
});

test('--ctx values are checked', () => {
  assert.deepEqual(parseContexts('4096, 8192,4096'), [4096, 8192]);
  for (const bad of ['abc', '', undefined, '4096,', '12', '-5', '4096.5']) assert.throws(() => parseContexts(bad), /--ctx needs/);
});

test('tune: on the test laptop 8K is roomy and 32K is a tight fit', () => {
  const budget = tuneBudgetGB({ vramTotalGB: 8, vramUsedGB: 0.9 });
  assert.ok(7.16 <= budget && 8.39 > budget);
});

test('no context fits: suggest a smaller quantization', () => {
  const f = diagnose(base({ models: [lm(4096, 12, { fitCtx: null })] }));
  assert.match(f[0].fix[0], /smaller quantization/);
});

test('Ollama split across CPU and GPU', () => {
  const m = { runtime: 'ollama', key: 'llama3:8b', sizeGB: 6, vramGB: 4, gpuPercent: 67, ctx: 8192 };
  const f = diagnose(base({ runtimes: { lmstudio: { cli: false }, ollama: { server: true } }, models: [m] }));
  assert.equal(f[0].level, 'error');
  assert.match(f[0].title, /33% of the model runs on the CPU/);
});

test('Ollama: the advice depends on whether the model would fit', () => {
  const on = (m, vramUsedGB) => diagnose(base({ gpu: { ...base().gpu, vramUsedGB }, models: [{ runtime: 'ollama', key: 'llama3.2:3b', ctx: 8192, ...m }] }))[0];
  const room = on({ sizeGB: 3.3, vramGB: 1.63, gpuPercent: 49 }, 2.26);
  assert.match(room.fix[0], /There is room.*ollama stop llama3\.2:3b/);
  const cpu = on({ sizeGB: 2.92, vramGB: 0, gpuPercent: 0 }, 0.53);
  assert.match(cpu.title, /entirely on the CPU/);
  const big = on({ sizeGB: 14, vramGB: 6.5, gpuPercent: 46 }, 7.2);
  assert.match(big.fix[0], /Lower the context/);
  assert.ok(!on({ sizeGB: 14, vramGB: 6.5, gpuPercent: 46, ctx: 4096 }, 7.2).fix.some((x) => x.includes('num_ctx')));
});

test('Ollama: a small split is a warning, without telling anyone to change the model', () => {
  const at = (gpuPercent, over) => diagnose(base({ gpu: null, models: [{ runtime: 'ollama', key: 'llama3.2:3b', ctx: 4096, sizeGB: 2.6, vramGB: 0.026 * gpuPercent, gpuPercent }], ...over }))[0];
  const text = (f) => [f.why, ...f.fix].join(' ');
  for (const p of [85, 95]) { // one of 29 layers on the CPU: 85% with CUDA, 95% with Vulkan
    assert.equal(at(p).level, 'warn');
    assert.match(text(at(p)), /leave it as it is/);
    assert.doesNotMatch(text(at(p)), /smaller model|to 31/);
  }
  assert.equal(at(84).level, 'error');
  assert.match(text(at(84)), /a smaller model/);
});

test('Ollama bench keeps the load settings and the time in memory', async () => {
  const { ollama, keepAlive, sameLoad } = await import('../src/runtimes.mjs');
  const now = Date.parse('2026-01-01T00:00:00Z');
  assert.equal(keepAlive('2026-01-01T00:20:00Z', now), 1200);
  assert.equal(keepAlive('2026-01-01T00:00:05Z', now), 300);
  assert.equal(keepAlive('2318-01-01T00:00:00Z', now), -1);
  assert.equal(keepAlive(undefined, now), undefined);
  const m = { id: 'x', ctx: 8192, gpuPercent: 49 };
  assert.ok(sameLoad(m, { ...m }) && !sameLoad(m, { ...m, gpuPercent: 100 }) && !sameLoad(m, undefined));
  const real = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, o) => { sent = JSON.parse(o.body); return { ok: true, json: async () => ({ eval_count: 10, eval_duration: 1e9 }) }; };
  try { assert.equal((await ollama.bench(m, 64)).tps, 10); } finally { globalThis.fetch = real; }
  assert.equal(sent.options.num_ctx, 8192);
});

test('running on battery is a warning; plugged in or unknown is not', () => {
  const on = (onBattery) => diagnose(base({ onBattery, models: [lm(4096, 6.95)] })).filter((f) => /battery/.test(f.title));
  assert.deepEqual(on(true).map((f) => f.level), ['warn']);
  assert.equal(on(false).length + on(null).length + on(undefined).length, 0);
});

test('GPU samples: medians, also with [N/A] and a line cut short', () => {
  assert.deepEqual(parseGpuSamples('465, 34.10, 35.00\r\n885, 35.00, 35.00\r\n700, 33.00, 35.00\r\n70'), { clockMHz: 700, powerW: 34.1, limitW: 35 });
  assert.deepEqual(parseGpuSamples('2565, 70.5, [N/A]\n'), { clockMHz: 2565, powerW: 70.5, limitW: null });
  assert.equal(parseGpuSamples(''), null);
});

test('a locked copy in RAM is a warning when RAM is low; Ollama gets no LM Studio advice', () => {
  const processes = [{ name: 'llama-server', gb: 6.2 }];
  const copy = (over) => diagnose(base({ processes, ...over })).find((f) => /also takes/.test(f.title));
  const locked = lm(8192, 7.16, { sizeGB: 5.3, locked: true });
  assert.equal(copy({ models: [locked] }).level, 'info');
  const low = copy({ models: [locked], ram: { totalGB: 15.7, freeGB: 0.6 } });
  assert.equal(low.level, 'warn');
  assert.match(low.fix[0], /"Keep Model in Memory" and "Try mmap\(\)"/);
  assert.equal(copy({ models: [{ ...locked, locked: false }], ram: { totalGB: 15.7, freeGB: 0.6 } }).level, 'info');
  assert.deepEqual(copy({ models: [{ runtime: 'ollama', key: 'x', ctx: 4096, sizeGB: 5, vramGB: 5, gpuPercent: 100 }] }).fix, []);
});

test('VRAM the engine holds itself is not blamed on other programs', () => {
  // Measured: no layer on the GPU, 2.35 GB of VRAM in use, 1.34 GB of it held by the engine.
  const f = diagnose(base({ gpu: { ...base().gpu, vramUsedGB: 2.35 },
    models: [lm(8192, 7.16, { share: { onGpu: 0, total: 33, percent: 0 }, heldGB: 1.34 })] }));
  assert.ok(!f.some((x) => /Other programs/.test(x.title)));
  assert.match(f[0].fix[0], /-c 8192 --gpu max/);
});

test('the process id is read with the command line', () => {
  const e = parseProcess('  4321 /opt/llama-server --model /m/a.gguf --n-gpu-layers 17');
  assert.equal(e.pid, 4321);
  assert.equal(e.gpuLayers, 17);
  assert.equal(parseProcess('4321 grep llama-server'), null);
});

test('macOS: file cache counts as available RAM', () => {
  const text = 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:    10000.\nPages active:  150000.\n' +
    'Pages inactive:  140000.\nPages speculative:  2000.\nPages wired down:  90000.\n';
  assert.equal(parseVmStat(text), 152000 * 16384);
  assert.equal(parseVmStat('something else'), null);
  assert.equal(parseVmStat(null), null);
});

test('RAM on this machine: some is free, and not more than there is', () => {
  const { totalGB, freeGB } = ram();
  assert.ok(freeGB > 0 && freeGB <= totalGB, `${freeGB} of ${totalGB}`);
});

test('the transfer buffer of a model loaded without mmap is not a spill', () => {
  const spill = (loadMode, usedGB) => diagnose(base({ sharedGpu: { usedGB }, gpu: { ...base().gpu, vramUsedGB: 7.8 }, models: [lm(8192, 7.16, { loadMode })] }))
    .some((f) => /shared RAM/.test(f.title));
  assert.ok(!spill('none', 0.67));
  assert.ok(spill('mmap', 0.67));
  assert.ok(spill('none', 1.2));
});

test('shared memory spill on Windows', () => {
  const f = diagnose(base({ gpu: { ...base().gpu, vramUsedGB: 7.9 }, sharedGpu: { usedGB: 1.2 }, models: [lm(8192, 7.4)] }));
  assert.ok(levels(f).some((l) => l.startsWith('warn') && l.includes('shared RAM')));
});

test('other programs holding VRAM', () => {
  const s = base({ gpu: { ...base().gpu, vramUsedGB: 7.8 }, models: [lm(4096, 5)] });
  assert.ok(Math.abs(otherVramGB(s) - 2.8) < 1e-9);
  assert.ok(levels(diagnose(s)).some((l) => l.includes('Other programs hold 2.8 GB')));
});

test('low RAM names the biggest programs', () => {
  const f = diagnose(base({ ram: { totalGB: 16, freeGB: 0.9 } }));
  const w = f.find((x) => x.title.includes('RAM is free'));
  assert.match(w.why, /chrome 3\.1 GB/);
});

test('a model on the GPU that also fills RAM', () => {
  const procs = [{ name: 'llama-server', gb: 6.1 }, { name: 'chrome', gb: 1.8 }];
  const f = diagnose(base({ processes: procs, models: [lm(8192, 7.0, { sizeGB: 6.1 })] }));
  assert.ok(levels(f).some((l) => l.includes('also takes 6.1 GB of RAM (llama-server)')));
  const small = diagnose(base({ processes: [{ name: 'llama-server', gb: 0.4 }], models: [lm(8192, 7.0, { sizeGB: 6.1 })] }));
  assert.ok(!levels(small).some((l) => l.includes('also takes')));
});

test('no runtime, no model, no GPU', () => {
  assert.equal(diagnose(base({ runtimes: { lmstudio: { cli: false }, ollama: { server: false } } }))[0].title, 'No local LLM runtime found');
  assert.ok(levels(diagnose(base())).some((l) => l.includes('No model is loaded')));
  const f = diagnose(base({ gpu: null, models: [{ runtime: 'ollama', key: 'x', gpuPercent: 0, ctx: 4096 }] }));
  assert.ok(levels(f).some((l) => l.includes('runs on the CPU')));
});

test('without an NVIDIA GPU, a model on another GPU is not said to run on the CPU', () => {
  // Measured on an AMD RX 6550M (4 GB) with Ollama: 54 tokens/s, 31 with 14 of 29 layers on the GPU, 20 on the CPU.
  const on = (m) => diagnose(base({ gpu: null, models: [m] }));
  const ol = (gpuPercent) => ({ runtime: 'ollama', key: 'llama3.2:3b', ctx: 4096, sizeGB: 2, vramGB: 0.02 * gpuPercent, gpuPercent });
  const onCpu = (f) => levels(f).some((l) => l.includes('found: the model runs on the CPU'));

  for (const m of [ol(100), lm(8192, 7)]) {
    const f = on(m);
    assert.ok(!onCpu(f));
    assert.deepEqual(f.map((x) => x.level), ['info']);
    assert.match(f[0].title, /could not check whether the model fits/);
  }

  const half = on(ol(67));
  assert.ok(!onCpu(half));
  assert.equal(half[0].level, 'error');
  assert.match(half[0].title, /33% of the model runs on the CPU/);
  assert.ok(half[0].fix.some((x) => x.includes('num_gpu')) && !half[0].fix.some((x) => x.includes('There is room')));

  const split = on(lm(8192, 7, { share: { onGpu: 17, total: 33, percent: 52 } }));
  assert.ok(!onCpu(split));
  assert.equal(split[0].level, 'error');
  assert.match(split[0].fix[0], /-c 8192 --gpu max/);
  assert.ok(!split[0].fix.some((x) => x.includes('does not seem to fit')), 'the VRAM is unknown');

  for (const m of [ol(0), lm(8192, 7, { share: { onGpu: 0, total: 33, percent: 0 } })]) {
    assert.ok(onCpu(on(m)));
    assert.equal(on(m)[0].level, 'warn', 'the summary must not say that nothing is slow');
  }

  const unknown = on(lm(8192, 7, { share: null }));
  assert.ok(!onCpu(unknown));
  assert.ok(levels(unknown).some((l) => l.includes('could not see how it was loaded')));
});

test('largestFittingCtx walks the ladder and stops at the first overflow', () => {
  const est = (ctx) => ({ gpuGB: 6.5 + ctx / 16384 });
  assert.equal(largestFittingCtx(est, 262144, 7.46), 8192);
  assert.equal(largestFittingCtx(est, 4096, 100), 4096);
  assert.equal(largestFittingCtx(() => ({ gpuGB: 20 }), 0, 7), null);
});

test('pickBest prefers the longest context within 10% of the fastest', () => {
  const r = [{ ctx: 4096, tps: 27 }, { ctx: 8192, tps: 25.5 }, { ctx: 16384, tps: 20 }, { ctx: 32768, error: 'x' }];
  assert.equal(pickBest(r).ctx, 8192);
  assert.equal(pickBest([{ ctx: 4096, error: 'x' }]), null);
});

test('pickBest only recommends a tight fit when nothing else ran, and then the shortest', () => {
  const r = [{ ctx: 8192, tps: 38 }, { ctx: 16384, tps: 37 }, { ctx: 32768, tps: 37.5, tight: true }];
  assert.equal(pickBest(r).ctx, 16384);
  assert.equal(pickBest([{ ctx: 8192, tps: 40, tight: true }, { ctx: 32768, tps: 40, tight: true }]).ctx, 8192);
});

test('longPrompt is about the size asked for, and unique per salt', async () => {
  const { longPrompt } = await import('../src/runtimes.mjs');
  const p = longPrompt(3000, 'a');
  assert.ok(p.split('\n').length > 130 && p.split('\n').length < 160);
  assert.notEqual(p, longPrompt(3000, 'b'));
});

test('parseNum reads both decimal styles', () => {
  assert.equal(parseNum('6.95'), 6.95);
  assert.equal(parseNum('6,95'), 6.95);
  assert.equal(parseNum('1,024.5'), 1024.5);
});

test('Linux: MemAvailable from /proc/meminfo counts reclaimable cache', () => {
  const meminfo = 'MemTotal:       32768000 kB\nMemFree:         1024000 kB\nMemAvailable:   24576000 kB\n';
  assert.equal(parseProcMeminfo(meminfo), 24576000 * 1024);
  assert.equal(parseProcMeminfo('MemFree: 1024 kB\n'), null);
  assert.equal(parseProcMeminfo(null), null);
});

test('multi-GPU: picks the NVIDIA GPU with the most VRAM and lists all', () => {
  const out = 'NVIDIA GeForce GTX 1650, 4096, 512\nNVIDIA GeForce RTX 4090, 24576, 1200\n';
  const parsed = parseNvidiaGpus(out);
  assert.equal(parsed.gpus.length, 2);
  assert.equal(parsed.primary.name, 'NVIDIA GeForce RTX 4090');
  assert.equal(parsed.primary.vramTotalGB, 24);
  assert.deepEqual(parseNvidiaGpus(''), { primary: null, gpus: [] });
});

test('parallel slots are only mentioned when they do not share one KV cache', () => {
  const found = (over) => diagnose(base({ models: [lm(4096, 6.95, over)] })).find((x) => /parallel slots/.test(x.title));
  assert.equal(found({ parallel: 4, kvUnified: true }), undefined);
  assert.equal(found({ parallel: 4 }), undefined); // unknown: better silent than wrong
  assert.equal(found({ parallel: 1, kvUnified: false }), undefined);
  assert.equal(found({ parallel: 4, kvUnified: false }).level, 'info');
});

test('parseEngine reads whether the KV cache is unified', () => {
  const unified = (flag) => parseEngine(`llama-server -m a.gguf -ngl 33 ${flag}`).kvUnified;
  assert.equal(unified('--kv-unified'), true);
  assert.equal(unified('--no-kv-unified'), false);
  assert.equal(unified(''), undefined);
});

test('runAsync gives the output, and null for a missing program or a failure', async () => {
  const { runAsync } = await import('../src/util.mjs');
  assert.equal(await runAsync(process.execPath, ['-e', 'process.stdout.write("hi")']), 'hi');
  assert.equal(await runAsync(process.execPath, ['-e', 'process.exit(3)']), null);
  assert.equal(await runAsync('llm-doctor-no-such-program', []), null);
});

test('modelAlsoInRam sums multiple matching engine processes', () => {
  const procs = [{ name: 'llama-server', gb: 2.5 }, { name: 'llama-server', gb: 2.0 }];
  const f = diagnose(base({ processes: procs, models: [lm(8192, 7.0, { sizeGB: 6.1 })] }));
  assert.ok(levels(f).some((l) => l.includes('also takes 4.5 GB of RAM')));
});

test('CLI arg parser supports --ctx=..., --ctx ..., --version and flags', () => {
  const a = parseCliArgs(['tune', 'qwen', '--ctx=4096,8192', '--json'], { flags: ['--json', '--version', '-v'], valueFlags: ['--ctx'] });
  assert.equal(a.cmd, 'tune');
  assert.deepEqual(a.positional, ['tune', 'qwen']);
  assert.equal(a.values['--ctx'], '4096,8192');
  assert.ok(a.flags.has('--json'));
  assert.equal(a.unknown, null);

  const b = parseCliArgs(['tune', '--ctx', '4096', '--bogus'], { flags: ['--json'], valueFlags: ['--ctx'] });
  assert.equal(b.values['--ctx'], '4096');
  assert.equal(b.unknown, '--bogus');
});

test('parseEngine extracts Flash Attention and KV cache flags', () => {
  const on = parseEngine('llama-server -m a.gguf -ngl 33 -fa -ctk q8_0 -ctv q8_0');
  assert.equal(on.flashAttn, true);
  assert.equal(on.kvTypeK, 'q8_0');
  assert.equal(on.kvTypeV, 'q8_0');
  assert.equal(on.kvOffload, undefined);

  const off = parseEngine('llama-server -m a.gguf -ngl 33 --flash-attn=off --no-kv-offload');
  assert.equal(off.flashAttn, false);
  assert.equal(off.kvOffload, false);
});

test('KV cache and Flash Attention diagnostics fire appropriately', () => {
  const noOff = diagnose(base({ models: [lm(4096, 6.0, { kvOffload: false })] })).find((x) => /KV cache on the CPU/.test(x.title));
  assert.equal(noOff.level, 'warn');

  const noFa = diagnose(base({ models: [lm(16384, 6.5, { flashAttn: false })] })).find((x) => /Flash Attention is disabled/.test(x.title));
  assert.equal(noFa.level, 'warn');

  const f16 = diagnose(base({ models: [lm(16384, 6.5)] })).find((x) => /f16 KV cache/.test(x.title));
  assert.equal(f16.level, 'info');

  const tuned = diagnose(base({ models: [lm(16384, 6.5, { flashAttn: true, kvTypeK: 'q8_0', kvTypeV: 'q8_0' })] }));
  assert.deepEqual(tuned.map((x) => x.level), ['ok']);
});

test('orphan llama-server processes holding VRAM are flagged without blaming other programs', () => {
  const f = diagnose(base({ gpu: { ...base().gpu, vramUsedGB: 3.5 }, orphanEngines: [{ pid: 9999, path: 'x.gguf', vramGB: 3.2 }] }));
  const orphan = f.find((x) => /PID 9999/.test(x.title));
  assert.equal(orphan.level, 'warn');
  assert.match(orphan.title, /PID 9999.*3\.2 GB/);
  assert.match(orphan.fix[0], /Stop-Process -Id 9999/);
  assert.ok(!f.some((x) => /Other programs/.test(x.title)));
});

test('parseGpuSamples reads 4-column temperature samples too', () => {
  assert.deepEqual(parseGpuSamples('2100, 110, 115, 86\n2100, 112, 115, 88\n'), {
    clockMHz: 2100, powerW: 111, limitW: 115, tempC: 87,
  });
});

test('bench returns promptTps when runtime provides prompt token timings', async () => {
  const { lmstudio, ollama } = await import('../src/runtimes.mjs');
  const real = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (url.includes('/api/generate')) {
      return { ok: true, json: async () => ({ eval_count: 50, eval_duration: 1e9, prompt_eval_count: 300, prompt_eval_duration: 5e8 }) };
    }
    return { ok: true, json: async () => ({ stats: { tokens_per_second: 42, time_to_first_token: 0.5 }, usage: { prompt_tokens: 200, completion_tokens: 50 } }) };
  };
  try {
    assert.equal((await ollama.bench({ id: 'x', ctx: 4096 })).promptTps, 600);
    assert.equal((await lmstudio.bench('x')).promptTps, 400);
  } finally {
    globalThis.fetch = real;
  }
});

test('macOS battery and Apple Silicon GPU limit parsing', () => {
  assert.equal(parseMacBattery("Now drawing from 'Battery Power'\n -InternalBattery-0 78%; discharging"), true);
  assert.equal(parseMacBattery("Now drawing from 'AC Power'\n -InternalBattery-0 100%; charged"), false);
  assert.equal(parseMacBattery(null), null);

  const profilerJson = JSON.stringify({ SPDisplaysDataType: [{ sppci_model: 'Apple M3 Max', spdisplays_vendor: 'sppci_vendor_Apple' }] });
  const vmStatText = 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down:  131072.\n';
  const def = parseMacGpu({ profilerJson, wiredLimitMB: '0', totalMemBytes: 64 * 2 ** 30, vmStatText });
  assert.equal(def.vendor, 'apple');
  assert.equal(def.unified, true);
  assert.equal(def.vramTotalGB, 48);
  assert.equal(def.vramUsedGB, 2);

  const custom = parseMacGpu({ profilerJson, wiredLimitMB: String(40 * 1024), totalMemBytes: 64 * 2 ** 30, vmStatText });
  assert.equal(custom.vramTotalGB, 40);

  const intel = parseMacGpu({ profilerJson: JSON.stringify({ SPDisplaysDataType: [{ sppci_model: 'Intel UHD', spdisplays_vendor: 'Intel' }] }), wiredLimitMB: '0', totalMemBytes: 16 * 2 ** 30, vmStatText });
  assert.equal(intel, null);
});

test('Linux battery and AMD GPU sysfs / rocm-smi parsing', () => {
  assert.equal(parseLinuxBattery(['Discharging\n']), true);
  assert.equal(parseLinuxBattery(['Charging\n']), false);
  assert.equal(parseLinuxBattery([]), null);

  const GiB = 2 ** 30;
  const sysfs = parseLinuxAmdSysfs([
    { vendor: '0x1002\n', vramTotalBytes: String(0.5 * GiB), vramUsedBytes: '1000', name: 'Radeon Graphics' },
    { vendor: '0x1002\n', vramTotalBytes: String(16 * GiB), vramUsedBytes: String(4 * GiB), name: 'AMD Radeon RX 7800 XT\n' },
  ]);
  assert.deepEqual(sysfs, { vendor: 'amd', name: 'AMD Radeon RX 7800 XT', vramTotalGB: 16, vramUsedGB: 4 });

  const rocm = parseRocmSmi(JSON.stringify({
    card0: { 'Card series': 'AMD Radeon RX 7900 XTX', 'VRAM Total Memory (B)': String(24 * GiB), 'VRAM Total Used Memory (B)': String(6 * GiB) },
  }));
  assert.deepEqual(rocm, { vendor: 'amd', name: 'AMD Radeon RX 7900 XTX', vramTotalGB: 24, vramUsedGB: 6 });
});

test('Apple Silicon unified memory skips discrete-VRAM warnings and checks Metal fit', () => {
  const mac = {
    platform: 'darwin',
    ram: { totalGB: 36, freeGB: 20 },
    gpu: { vendor: 'apple', unified: true, name: 'Apple M3 Pro', vramTotalGB: 27, vramUsedGB: 12 },
    sharedGpu: null,
    processes: [],
    runtimes: { lmstudio: { cli: true, server: true }, ollama: { server: false } },
    models: [lm(8192, 18)],
  };
  const f = diagnose(mac);
  assert.deepEqual(f.map((x) => x.level), ['ok']);
});

test('AMD GPU Ollama split does not promise reload fixes it', () => {
  const f = diagnose(base({
    gpu: { vendor: 'amd', name: 'RX 7800 XT', vramTotalGB: 16, vramUsedGB: 6 },
    models: [{ runtime: 'ollama', key: 'llama3:8b', ctx: 4096, sizeGB: 5, vramGB: 3, gpuPercent: 60 }],
  }));
  assert.equal(f[0].level, 'error');
  assert.ok(!f[0].fix.some((x) => x.includes('There is room')));
});

test('standalone llama-server parsing, classification, diagnostics, and bench timings', async () => {
  const e = parseEngine('llama-server -m /models/qwen.gguf -ngl 20 -c 16384 --host 0.0.0.0 --port 8081 --alias qwen-local');
  assert.equal(e.port, 8081);
  assert.equal(e.host, '0.0.0.0');
  assert.equal(e.alias, 'qwen-local');
  assert.equal(llamaServerUrl(e), 'http://127.0.0.1:8081');

  const f = diagnose(base({
    runtimes: { lmstudio: { cli: false, server: false }, ollama: { server: false }, llamacpp: { server: true } },
    models: [{ runtime: 'llamacpp', key: 'qwen-local', ctx: 16384, share: { onGpu: 20, total: 33, percent: 61 }, flashAttn: false }],
  }));
  assert.equal(f[0].level, 'error');
  assert.match(f[0].fix[0], /-ngl 99/);
  assert.ok(f.some((x) => /Flash Attention is disabled/.test(x.title) && /-fa on/.test(x.fix[0])));

  const { llamacpp } = await import('../src/runtimes.mjs');
  const real = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (url.endsWith('/health')) return { ok: true, json: async () => ({ status: 'ok' }) };
    if (url.endsWith('/v1/chat/completions')) {
      return {
        ok: true,
        json: async () => ({
          timings: { predicted_n: 64, predicted_per_second: 48.5, prompt_ms: 250, prompt_per_second: 720 },
        }),
      };
    }
    return { ok: false };
  };
  try {
    const running = [
      { pid: 10, path: '/home/u/.lmstudio/models/orphan.gguf', name: 'orphan', fromLmStudio: true, share: { onGpu: 33, total: 33, percent: 100 } },
      { pid: 20, path: '/models/qwen.gguf', name: 'qwen-local', port: 8081, sizeGB: 5, share: { onGpu: 33, total: 33, percent: 100 } },
    ];
    const classified = await classifyExtraEngines(running, [], true, { getProcessVram: () => 2.5 });
    assert.equal(classified.orphans.length, 1);
    assert.equal(classified.orphans[0].pid, 10);
    assert.equal(classified.orphans[0].vramGB, 2.5);
    assert.equal(classified.standalone.length, 1);
    assert.equal(classified.standalone[0].runtime, 'llamacpp');
    assert.equal(classified.standalone[0].baseUrl, 'http://127.0.0.1:8081');

    const b = await llamacpp.bench(classified.standalone[0]);
    assert.equal(b.tps, 48.5);
    assert.equal(b.ttft, 0.25);
    assert.equal(b.promptTps, 720);
  } finally {
    globalThis.fetch = real;
  }
});

test('a llama-server of your own is not an orphan, even with a model from LM Studio\'s folder', async () => {
  const model = 'C:\\Users\\Jane Doe\\.lmstudio\\models\\a\\m.gguf';
  const backends = 'C:\\Users\\Jane Doe\\.lmstudio\\extensions\\backends\\cuda12';
  const own = parseProcess(`1 C:\\llama.cpp\\llama-server.exe -m "${model}" -ngl 99`);
  const quoted = parseProcess(`2 "${backends}\\llama-server.exe" --model "${model}" --n-gpu-layers 99`);
  const unquoted = parseProcess(`3 ${backends}\\llama-server.exe --model "${model}" --n-gpu-layers 99`);
  assert.deepEqual([own, quoted, unquoted].map((e) => !!e.fromLmStudio), [false, true, true]);

  const real = globalThis.fetch;
  globalThis.fetch = async () => ({ ok: true, json: async () => ({ status: 'ok' }) });
  try {
    const { standalone, orphans } = await classifyExtraEngines([own, quoted], [], true, { getProcessVram: () => 5 });
    assert.equal(standalone.length, 1);
    assert.deepEqual(orphans.map((o) => o.pid), [2]);

    // "lms ps" failed: the engine may well be serving a loaded model.
    const unknown = await classifyExtraEngines([quoted], [], true, { getProcessVram: () => 5, listed: false });
    assert.deepEqual(unknown, { standalone: [], orphans: [] });
  } finally {
    globalThis.fetch = real;
  }
});

test('a llama-server that chooses its GPU layers itself is still seen', () => {
  const layers = (args) => parseEngine(`llama-server -m a.gguf ${args}`).gpuLayers;
  assert.equal(layers(''), null);
  assert.equal(layers('-ngl auto'), null);
  assert.equal(layers('-ngl 0'), 0);
  assert.deepEqual(gpuShare(layers('-ngl all'), 32), { onGpu: 33, total: 33, percent: 100 });
  assert.equal(gpuShare(null, 32), null);

  const f = diagnose(base({ models: [{ runtime: 'llamacpp', key: 'a', ctx: 4096, share: null }] }));
  assert.ok(f.some((x) => x.level === 'info' && /could not see how many layers/.test(x.title)));
});

test('a llama-server started with -hf says itself which file and context it uses', async () => {
  const e = parseProcess('7 llama-server -hf org/model-GGUF:Q4_K_M -ngl 99');
  assert.equal(e.path, undefined);
  assert.equal(e.repo, 'org/model-GGUF:Q4_K_M');
  assert.equal(engineFor([e], { path: 'a/m.gguf', ctx: 4096 }), null);

  const real = globalThis.fetch;
  globalThis.fetch = async (url) => ({ ok: true, json: async () => (url.endsWith('/props')
    ? { model_path: '/cache/model.gguf', default_generation_settings: { n_ctx: 8192 } }
    : { status: 'ok' }) });
  try {
    const { standalone: [m] } = await classifyExtraEngines([{ ...e, name: e.repo }], [], false, { getProcessVram: () => 5 });
    assert.equal(m.key, 'org/model-GGUF:Q4_K_M');
    assert.equal(m.path, '/cache/model.gguf');
    assert.equal(m.ctx, 8192);
  } finally {
    globalThis.fetch = real;
  }
});

test('programs that only mention llama-server are not taken for one', () => {
  assert.equal(parseEngine('sh -c llama-server -m a.gguf'), null);
  assert.equal(parseEngine('grep llama-server -m 1'), null);
  assert.ok(parseEngine('/opt/llama.cpp/build/bin/llama-server -m a.gguf'));
});

test('layersInFile finds block_count past 1 MB (large tokenizer metadata)', async () => {
  const { writeFileSync, rmSync } = await import('node:fs');
  const { join } = await import('node:path');
  const { tmpdir } = await import('node:os');
  const p = join(tmpdir(), `llm-doc-gguf-${Date.now()}.gguf`);
  try {
    const big = Buffer.alloc((1 << 20) + 512 * 1024);
    Buffer.from('GGUF').copy(big, 0);
    const key = Buffer.from('qwen3.block_count');
    const offset = (1 << 20) + 100;
    key.copy(big, offset);
    big.writeUInt32LE(4, offset + key.length);
    big.writeUInt32LE(40, offset + key.length + 4);
    writeFileSync(p, big);
    assert.equal(layersInFile(p), 40);
  } finally {
    rmSync(p, { force: true });
  }
});

test('multi-model VRAM conflict names other loaded models to unload', () => {
  const f = diagnose(base({
    gpu: { ...base().gpu, vramUsedGB: 7.5 },
    runtimes: { lmstudio: { cli: true, server: true }, ollama: { server: true } },
    models: [
      { runtime: 'ollama', key: 'qwen:7b', ctx: 4096, sizeGB: 5.5, vramGB: 3.0, gpuPercent: 55 },
      { runtime: 'ollama', key: 'llama3.2:3b', ctx: 4096, sizeGB: 2.5, vramGB: 2.5, gpuPercent: 100 },
    ],
  }));
  const split = f.find((x) => /qwen:7b/.test(x.title));
  assert.ok(split.fix.some((x) => /Unload other loaded model\(s\) holding 2\.5 GB.*ollama stop llama3\.2:3b/.test(x)));
});
