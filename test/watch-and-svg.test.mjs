import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatBenchCard, formatBenchSvg, formatEvalSvg, formatBeforeAfterCard, formatBeforeAfterSvg } from '../src/card.mjs';
import { formatWatchFrame } from '../src/watch.mjs';

test('formatBenchSvg produces valid dark SVG and escapes XML characters', () => {
  const snap = {
    ram: { totalGB: 16, freeGB: 6 },
    gpu: { vendor: 'nvidia', name: 'RTX 4070 <Laptop>', vramTotalGB: 8, vramUsedGB: 6 },
    models: [{ runtime: 'lmstudio', key: 'qwen&9b', share: { onGpu: 33, total: 33, percent: 100 } }],
  };
  const results = [{
    runtime: 'LM Studio',
    model: 'qwen&9b',
    ctx: 8192,
    tps: 42.4,
    tpsMin: 41.0,
    tpsMax: 43.2,
    ttft: 0.31,
    promptTps: 590,
    gpuLoad: { clockMHz: 2400, powerW: 100, limitW: 115, tempC: 70 },
  }];
  const svg = formatBenchSvg(snap, results);
  assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.match(svg, /RTX 4070 &lt;Laptop&gt;/);
  assert.match(svg, /qwen&amp;9b/);
  assert.match(svg, /42\.4/);
  assert.match(svg, /<\/svg>$/);
});

test('formatEvalSvg renders comparison rows', () => {
  const report = {
    ctx: 4096,
    prompts: ['reasoning', 'json'],
    results: [
      { model: 'qwen-q4', runtime: 'LM Studio', vramGB: 5.4, gpuPercent: 100, tps: 44.0, ttft: 0.25, passed: 2, totalChecks: 2 },
      { model: 'qwen-q8', runtime: 'Ollama', vramGB: 7.2, gpuPercent: 80, tps: 18.2, ttft: 0.65, passed: 2, totalChecks: 2 },
    ],
  };
  const svg = formatEvalSvg(report);
  assert.match(svg, /llm-doctor eval/);
  assert.match(svg, /qwen-q4/);
  assert.match(svg, /2\/2 checks/);
  assert.match(svg, /<\/svg>$/);
});

test('formatWatchFrame renders RAM/VRAM bars, loaded models, and active alerts', () => {
  const snap = {
    ram: { totalGB: 16, freeGB: 4 },
    gpu: { vendor: 'nvidia', name: 'RTX 4070', vramTotalGB: 8, vramUsedGB: 7.2 },
    sharedGpu: { usedGB: 0.8 },
    models: [{ runtime: 'lmstudio', key: 'qwen-9b', ctx: 8192, share: { onGpu: 17, total: 33, percent: 52 } }],
  };
  const findings = [
    { level: 'error', title: 'qwen-9b: only 17 of 33 layers are on the GPU' },
    { level: 'info', title: 'Some info message' },
  ];
  const frame = formatWatchFrame(snap, findings, {
    liveGpu: { clockMHz: 2100, powerW: 95, tempC: 82 },
    time: '18:30:00',
  });
  assert.match(frame, /llm-doctor watch {2}\(18:30:00\)/);
  assert.match(frame, /RAM.*12\.0 GB \/ 16\.0 GB/);
  assert.match(frame, /VRAM.*7\.2 GB \/ 8\.0 GB.*2100 MHz, 95 W, 82 °C/);
  assert.match(frame, /Spill 0\.8 GB in shared system RAM/);
  assert.match(frame, /17\/33 GPU layers/);
  assert.match(frame, /✖ qwen-9b: only 17 of 33 layers/);
  assert.doesNotMatch(frame, /Some info message/);
});

test('every shared card says how to run llm-doctor', () => {
  const snap = { ram: { totalGB: 16 }, gpu: { name: 'RTX 4070', vramTotalGB: 8 }, models: [] };
  const bench = [{ runtime: 'Ollama', model: 'm', ctx: 4096, tps: 40, tpsMin: 39, tpsMax: 41, ttft: 0.2 }];
  const pairs = [{ model: 'm', beforeTps: 13, afterTps: 42, speedup: 3.23 }];
  const cards = [
    formatBenchCard(snap, bench), formatBenchCard(snap, bench, { format: 'md' }), formatBenchSvg(snap, bench),
    formatBeforeAfterCard(pairs, snap, { format: 'md' }), formatBeforeAfterSvg(pairs, snap),
    formatEvalSvg({ ctx: 4096, prompts: ['a'], results: [] }),
  ];
  for (const card of cards) assert.match(card, /npx local-llm-doctor/);
});

test('the SVG bench card says whether the speed is normal, only when that is known', () => {
  const snap = { ram: { totalGB: 16 }, gpu: null, models: [] };
  const card = (speed) => formatBenchSvg(snap, [{ runtime: 'Ollama', model: 'm', ctx: 4096, tps: 16, tpsMin: 15, tpsMax: 17, ttft: 0.2, speed }]);
  assert.match(card({ verdict: 'normal', ratio: 1.02, usualTps: 34 }), /normal for this GPU/);
  assert.match(card({ verdict: 'slow', ratio: 0.48, usualTps: 34 }), /48% of the usual speed/);
  assert.doesNotMatch(card(undefined), /usual speed|normal for/);
});
