import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseWindowsGpus } from '../src/system.mjs';
import { diagnose } from '../src/rules.mjs';

const GiB = 2 ** 30;

test('Windows: the card that is there now, not an old entry, the software renderer or integrated graphics', () => {
  const text = ['card|70001|4098|' + 4 * GiB + '|AMD Radeon RX 6550M', 'card|999|4318|' + 24 * GiB + '|A card that was removed',
    'card|70002|4098|' + 0.5 * GiB + '|AMD Radeon(TM) Graphics', 'card|98398|5140|0|Microsoft Basic Render Driver',
    'used|70001|' + 2 * GiB, 'used|70002|' + 0.4 * GiB, 'used|98398|0'].join('\r\n');
  assert.deepEqual(parseWindowsGpus(text), { vendor: 'amd', name: 'AMD Radeon RX 6550M', vramTotalGB: 4, vramUsedGB: 2 });
  assert.equal(parseWindowsGpus('card|70002|4098|' + 0.5 * GiB + '|AMD Radeon(TM) Graphics\nused|70002|1000'), null);
  assert.equal(parseWindowsGpus(''), null);
  assert.equal(parseWindowsGpus(null), null);
});

const amd = (m, over = {}) => diagnose({
  platform: 'win32', ram: { totalGB: 16, freeGB: 6 }, processes: [], sharedGpu: { usedGB: 0.1 },
  gpu: { vendor: 'amd', name: 'AMD Radeon RX 6550M', vramTotalGB: 4, vramUsedGB: 2.6 },
  runtimes: { lmstudio: { cli: false }, ollama: { server: true } },
  models: [{ runtime: 'ollama', key: 'llama3.2:3b', ctx: 4096, sizeGB: 2.4, ...m }], ...over,
});

test('AMD on Windows: a split model is found, without promising that a reload helps', () => {
  const f = amd({ vramGB: 1.6, gpuPercent: 67 });
  assert.equal(f[0].level, 'error');
  assert.match(f[0].fix[0], /num_gpu/);
  assert.ok(!f.some((x) => /No supported GPU/.test(x.title) || (x.fix || []).some((y) => /There is room/.test(y))));
  assert.match(amd({ vramGB: 0, gpuPercent: 0 })[0].title, /entirely on the CPU/);
});

test('AMD on Windows: no NVIDIA advice about shared memory', () => {
  const f = amd({ vramGB: 2.4, gpuPercent: 100 }, { sharedGpu: { usedGB: 1 }, gpu: { vendor: 'amd', name: 'x', vramTotalGB: 4, vramUsedGB: 3.9 } });
  assert.ok(!JSON.stringify(f).includes('NVIDIA'));
});
