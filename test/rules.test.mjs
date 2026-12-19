import { test } from 'node:test';
import assert from 'node:assert/strict';
import { diagnose, otherVramGB } from '../src/rules.mjs';
import { largestFittingCtx } from '../src/doctor.mjs';
import { pickBest, parseContexts, tuneBudgetGB } from '../src/tune.mjs';
import { parseEngine, blockCount, gpuShare, gpuRatio, engineFor } from '../src/engine.mjs';
import { parseNum } from '../src/util.mjs';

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
  assert.deepEqual(e, { path: 'C:\\My Models\\a\\m.gguf', gpuLayers: 17, ctx: 8192, locked: true });
  assert.equal(parseEngine('llama-server --model a.gguf --n-gpu-layers auto'), null);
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
