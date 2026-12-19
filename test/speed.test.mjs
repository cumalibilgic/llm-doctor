import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync, rmSync, mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { CARDS, REF_MODEL_GB, usualTps, judgeSpeed, speedLine } from '../src/speed.mjs';
import { isMoeFile, layersInFile } from '../src/engine.mjs';

const laptop = { vendor: 'nvidia', name: 'NVIDIA GeForce RTX 4070 Laptop GPU' };
const nineB = 5627044224 / 2 ** 30; // the file the measurements below were made with

test('real measurements: fully on the GPU is normal, half on the CPU is slow', () => {
  const full = judgeSpeed({ tps: 36.2, weightsGB: nineB, gpu: laptop, gpuPercent: 100 });
  assert.equal(full.verdict, 'normal');
  assert.match(speedLine(full), /^Normal for this GPU/);
  const half = judgeSpeed({ tps: 15.3, weightsGB: nineB, gpu: laptop, gpuPercent: 52 });
  assert.equal(half.verdict, 'slow');
  assert.match(half.reasons[0], /48% of the model is on the CPU/);
});

test('every reference speed is possible with the bandwidth of its card', () => {
  for (const [name, [bandwidth, tps]] of Object.entries(CARDS)) {
    if (!tps) continue;
    const share = (tps * REF_MODEL_GB) / bandwidth;
    assert.ok(share > 0.45 && share < 0.95, `${name} would use ${Math.round(100 * share)}% of its bandwidth`);
  }
});

test('a desktop card, its Ti and its laptop version are not mixed up', () => {
  const at = (name) => usualTps({ vendor: 'nvidia', name: `NVIDIA GeForce ${name}` }, 5);
  assert.ok(at('RTX 4070 Laptop GPU') < at('RTX 4070') && at('RTX 4070') < at('RTX 4070 Ti SUPER'));
  assert.equal(at('RTX 3060'), null); // sold with two memory widths
  assert.equal(usualTps({ vendor: 'apple', name: 'Apple M3 Max' }, 5), null);
  assert.ok(usualTps({ vendor: 'apple', name: 'Apple M4 Pro' }, 5) > 0);
  assert.equal(usualTps(null, 5), null);
});

test('no verdict where the comparison would be wrong', () => {
  const ask = (over) => judgeSpeed({ tps: 10, weightsGB: 5, gpu: laptop, ...over });
  assert.equal(ask({}).verdict, 'slow');
  assert.equal(ask({ moe: true }), null);
  assert.equal(ask({ gpuCount: 2 }), null);
  assert.equal(ask({ weightsGB: 1 }), null);
  assert.equal(ask({ weightsGB: undefined }), null);
  assert.equal(ask({ tps: 500 }), null);
});

test('battery and heat explain a slow result, and an unknown cause is called that', () => {
  const ask = (over) => judgeSpeed({ tps: 10, weightsGB: 5, gpu: laptop, gpuPercent: 100, ...over }).reasons.join(' ');
  assert.match(ask({ onBattery: true }), /battery/);
  assert.match(ask({ tempC: 91 }), /91 °C/);
  assert.match(ask({}), /not visible/);
});

test('mixture-of-experts files are recognised', () => {
  const uint = (key, n) => {
    const b = Buffer.alloc(8);
    b.writeUInt32LE(4, 0); b.writeUInt32LE(n, 4);
    return Buffer.concat([Buffer.from(key), b]);
  };
  const dir = mkdtempSync(join(tmpdir(), 'llm-doctor-'));
  try {
    const dense = join(dir, 'dense.gguf'), moe = join(dir, 'moe.gguf');
    writeFileSync(dense, Buffer.concat([Buffer.from('GGUF'), uint('llama.block_count', 32)]));
    writeFileSync(moe, Buffer.concat([Buffer.from('GGUF'), uint('qwen3moe.block_count', 48), uint('qwen3moe.expert_count', 128)]));
    assert.equal(isMoeFile(dense), false);
    assert.equal(isMoeFile(moe), true);
    assert.equal(layersInFile(moe), 48);
  } finally { rmSync(dir, { recursive: true }); }
});
