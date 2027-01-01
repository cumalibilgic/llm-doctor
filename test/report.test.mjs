import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildReport, formatReport, withoutNames } from '../src/report.mjs';

const snap = (over) => ({
  platform: 'win32',
  ram: { totalGB: 16, freeGB: 0.8 }, // low, so that a finding lists the biggest programs
  gpu: { vendor: 'nvidia', name: 'RTX 4070', vramTotalGB: 8, vramUsedGB: 6 },
  sharedGpu: null,
  onBattery: false,
  processes: [{ name: 'SecretGame', gb: 4 }, { name: 'llama-server', gb: 2 }, { name: 'my-bank', gb: 1 }],
  runtimes: { lmstudio: { cli: true, server: true }, ollama: { server: false }, llamacpp: { server: false } },
  models: [{ runtime: 'lmstudio', key: 'qwen-9b', quant: 'Q4_K_M', ctx: 8192, sizeGB: 5, heldGB: 5,
    path: 'C:\\Users\\Someone\\models\\qwen-9b.gguf', share: { onGpu: 17, total: 33, percent: 52 } }],
  ...over,
});

test('a report names neither other programs nor folders, in the text and in the JSON', () => {
  const report = buildReport({ version: '1.2.3', snap: snap({ orphanEngines: [{ pid: 7, path: '/home/someone/m.gguf', vramGB: 1 }] }) });
  for (const out of [formatReport(report), JSON.stringify(report)]) {
    assert.doesNotMatch(out, /SecretGame|my-bank|someone/i);
    assert.match(out, /program 1 4\.0 GB, llama-server 2\.0 GB, program 3 1\.0 GB/);
  }
});

test('a report keeps what is needed to understand a problem', () => {
  const text = formatReport(buildReport({ version: '1.2.3', snap: snap() }));
  assert.match(text, /^llm-doctor 1\.2\.3, Node v\d+/);
  assert.match(text, /RTX 4070, 6\.0 GB of 8\.0 GB VRAM/);
  assert.match(text, /only 17 of 33 layers are on the GPU/);
  assert.doesNotMatch(text, /\x1b/);
});

test('a report includes the speed, or why it could not be measured', () => {
  const bench = [{ runtime: 'LM Studio', model: 'qwen-9b', ctx: 8192, tps: 16.4, tpsMin: 16, tpsMax: 16.5, ttft: 0.46 }];
  assert.match(formatReport(buildReport({ version: '1', snap: snap(), bench })), /16\.4 tokens\/s \(16\.0–16\.5 over 3 runs\)/);
  assert.match(formatReport(buildReport({ version: '1', snap: snap(), benchError: 'server off' })), /could not be measured: server off/);
});

test('removing names leaves the snapshot itself alone', () => {
  const s = snap();
  withoutNames(s);
  assert.equal(s.processes[0].name, 'SecretGame');
});
