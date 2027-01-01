import { test } from 'node:test';
import assert from 'node:assert/strict';
import { planFixes, applyFixes } from '../src/fix.mjs';
import { formatBenchCard, pairBenchResults, formatBeforeAfterCard, formatBeforeAfterSvg } from '../src/card.mjs';
import { parseCliArgs } from '../src/util.mjs';

const snapBase = (over = {}) => ({
  platform: 'win32',
  ram: { totalGB: 16, freeGB: 6 },
  gpu: { vendor: 'nvidia', name: 'RTX 4070 Laptop', vramTotalGB: 8, vramUsedGB: 5.5 },
  sharedGpu: { usedGB: 0.1 },
  processes: [],
  runtimes: { lmstudio: { cli: true, server: true }, ollama: { server: true } },
  models: [],
  ...over,
});

test('planFixes creates safe actions for split LM Studio, Ollama room, and orphans', () => {
  const snap = snapBase({
    orphanEngines: [{ pid: 4321, path: 'old.gguf', vramGB: 2.1 }],
    models: [
      {
        runtime: 'lmstudio',
        key: 'qwen3.5-9b',
        id: 'qwen3.5-9b',
        ctx: 8192,
        parallel: 4,
        share: { onGpu: 17, total: 33, percent: 52 },
        est: { gpuGB: 7.1, totalGB: 7.1 },
        heldGB: 3.8,
      },
      {
        runtime: 'ollama',
        key: 'llama3.2:3b',
        id: 'llama3.2:3b',
        ctx: 4096,
        sizeGB: 3.0,
        vramGB: 1.5,
        gpuPercent: 50,
      },
    ],
  });

  const actions = planFixes(snap);
  assert.equal(actions.length, 3);
  assert.equal(actions[0].kind, 'kill-orphan');
  assert.equal(actions[1].kind, 'lms-reload');
  assert.match(actions[1].command, /lms load qwen3\.5-9b -c 8192 --parallel 4 --gpu max/);
  assert.equal(actions[1].parallel, 4);
  assert.equal(actions[2].kind, 'ollama-reload');
});

test('planFixes leaves a healthy model alone, whatever its number of parallel slots', () => {
  const m = { runtime: 'lmstudio', key: 'q', id: 'q', ctx: 8192, parallel: 4, share: { onGpu: 33, total: 33, percent: 100 }, est: { gpuGB: 5, totalGB: 5 }, heldGB: 5 };
  assert.deepEqual(planFixes(snapBase({ models: [m] })), []);
});

test('planFixes does not shorten the context of a model that is only a tight fit', () => {
  // Measured: a 9B model with 4096 tokens of context, all of it on the GPU of an 8 GB card.
  const model = (gpuGB) => ({ runtime: 'lmstudio', key: 'q', id: 'q', ctx: 4096, fitCtx: 2048, share: { onGpu: 33, total: 33, percent: 100 }, est: { gpuGB, totalGB: gpuGB }, heldGB: gpuGB });
  const plan = (gpuGB) => planFixes(snapBase({ gpu: { ...snapBase().gpu, vramUsedGB: gpuGB }, models: [model(gpuGB)] }));
  assert.deepEqual(plan(7.8), []);
  assert.equal(plan(9.5)[0].ctx, 2048);
});

test('applyFixes respects confirmation, executes mocked runtimes, and captures failures', async () => {
  const calls = [];
  const actions = [
    { kind: 'kill-orphan', pid: 100, reason: 'stop 100', command: 'kill 100' },
    { kind: 'lms-reload', key: 'qwen', id: 'qwen', ctx: 8192, gpu: 'max', parallel: 1, reason: 'reload qwen', command: 'lms load qwen' },
    { kind: 'ollama-reload', key: 'llama', id: 'llama', ctx: 4096, reason: 'reload llama', command: 'ollama stop llama' },
  ];

  const skipped = await applyFixes(actions, { yes: false, confirm: async () => false });
  assert.ok(skipped.every((a) => a.status === 'skipped'));

  const applied = await applyFixes(actions, {
    yes: true,
    kill: (pid) => calls.push(['kill', pid]),
    lms: {
      unload: (id) => calls.push(['lms.unload', id]),
      load: (key, opts) => calls.push(['lms.load', key, opts]),
    },
    ol: {
      unload: async (id) => calls.push(['ol.unload', id]),
      load: async () => { throw new Error('boom'); },
    },
  });

  assert.deepEqual(applied.map((a) => a.status), ['applied', 'applied', 'failed']);
  assert.equal(applied[2].error, 'boom');
  assert.deepEqual(calls, [
    ['kill', 100],
    ['lms.unload', 'qwen'],
    ['lms.load', 'qwen', { ctx: 8192, gpu: 'max', id: 'qwen', parallel: 1 }],
    ['ol.unload', 'llama'],
  ]);
});

test('applyFixes loads the model the way it was when the new settings fail', async () => {
  const model = { runtime: 'lmstudio', key: 'q', id: 'mine', ctx: 8192, parallel: 2, share: { onGpu: 17, total: 33, percent: 52 }, est: { gpuGB: 5, totalGB: 5 }, heldGB: 3 };
  const actions = planFixes(snapBase({ models: [model] }));
  const run = async (load) => {
    const loads = [];
    const [r] = await applyFixes(actions, { yes: true, lms: { unload: () => {}, load: (key, o) => { loads.push(o); load(o); } } });
    return { r, loads };
  };

  const once = await run((o) => { if (o.gpu === 'max') throw new Error('out of memory'); });
  assert.equal(once.r.status, 'failed');
  assert.match(once.r.error, /out of memory\n.*old settings again/);
  assert.deepEqual(once.loads[1], { ctx: 8192, gpu: '0.515', id: 'mine', parallel: 2 });

  const never = await run(() => { throw new Error('out of memory'); });
  assert.match(never.r.error, /not loaded now/);
});

test('formatBenchCard renders both terminal box and Markdown table', () => {
  const snap = snapBase({
    models: [{ runtime: 'lmstudio', key: 'qwen3.5-9b', share: { onGpu: 33, total: 33, percent: 100 } }],
  });
  const results = [{
    runtime: 'LM Studio',
    model: 'qwen3.5-9b',
    ctx: 8192,
    tps: 42.4,
    tpsMin: 41.2,
    tpsMax: 43.1,
    ttft: 0.34,
    promptTps: 610,
    onBattery: false,
    gpuLoad: { clockMHz: 2450, powerW: 105, limitW: 115, tempC: 71 },
  }];

  const box = formatBenchCard(snap, results, { format: 'text' });
  assert.match(box, /llm-doctor benchmark/);
  assert.match(box, /42\.4 tok\/s/);
  assert.match(box, /33\/33 GPU layers/);

  const md = formatBenchCard(snap, results, { format: 'md' });
  assert.match(md, /\| Model \| Runtime \| Context \| Offload \| Decode \| Prefill \| TTFT \| GPU \|/);
  assert.match(md, /\| qwen3\.5-9b \| LM Studio \| 8192 \| 33\/33 GPU layers \| 42\.4 tok\/s \(41\.2–43\.1\) \| 610 tok\/s \| 0\.34 s \| 2450 MHz, 105 W\/115 W, 71 °C \|/);
});

test('CLI arg parser handles optional --card and --card=md', () => {
  const a = parseCliArgs(['bench', '--card'], { flags: ['--json'], optionalValueFlags: ['--card'] });
  assert.ok(a.flags.has('--card'));
  assert.equal(a.values['--card'], undefined);
  assert.equal(a.unknown, null);

  const b = parseCliArgs(['bench', '--card=md'], { flags: ['--json'], optionalValueFlags: ['--card'] });
  assert.ok(b.flags.has('--card'));
  assert.equal(b.values['--card'], 'md');

  const c = parseCliArgs(['bench', '--json=yes'], { flags: ['--json'], optionalValueFlags: ['--card'] });
  assert.equal(c.unknown, '--json=yes');
});

test('pairBenchResults and before/after formatters compute speedup and render cards', () => {
  const beforeSnap = snapBase({ models: [{ runtime: 'lmstudio', key: 'qwen3.5-9b', share: { onGpu: 17, total: 33, percent: 52 } }] });
  const afterSnap = snapBase({ models: [{ runtime: 'lmstudio', key: 'qwen3.5-9b', share: { onGpu: 33, total: 33, percent: 100 } }] });
  const beforeBench = [{ runtime: 'LM Studio', model: 'qwen3.5-9b', ctx: 4096, tps: 15.0 }];
  const afterBench = [{ runtime: 'LM Studio', model: 'qwen3.5-9b', ctx: 4096, tps: 42.0 }];

  const pairs = pairBenchResults(beforeSnap, beforeBench, afterSnap, afterBench);
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].speedup, 2.8);
  assert.equal(pairs[0].beforeShare, '17/33 GPU layers');
  assert.equal(pairs[0].afterShare, '33/33 GPU layers');

  const text = formatBeforeAfterCard(pairs, afterSnap, { format: 'text' });
  assert.match(text, /15\.0 → 42\.0 tok\/s \(2\.80×\)/);
  assert.match(text, /17\/33 GPU layers → 33\/33 GPU layers/);

  const md = formatBeforeAfterCard(pairs, afterSnap, { format: 'md' });
  assert.match(md, /\| Model \| Before \| After \| Speedup \|/);
  assert.match(md, /\*\*2\.80×\*\*/);

  const svg = formatBeforeAfterSvg(pairs, afterSnap);
  assert.match(svg, /llm-doctor fix · before → after/);
  assert.match(svg, /2\.80×/);
  assert.match(svg, /<\/svg>$/);
});
