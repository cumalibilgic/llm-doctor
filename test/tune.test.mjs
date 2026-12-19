import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chooseModel, ladderFor, pickBest } from '../src/tune.mjs';

const list = (...keys) => keys.map((key) => ({ key }));
const lm = { loaded: [], downloaded: list('qwen-9b', 'gemma') };
const ol = { loaded: [], downloaded: list('llama3.2:3b', 'phi:latest') };

test('tune: the model decides the runtime', () => {
  assert.deepEqual(chooseModel('gemma', { lmstudio: lm, ollama: ol }), { runtime: 'lmstudio', key: 'gemma' });
  assert.deepEqual(chooseModel('llama3.2:3b', { lmstudio: lm, ollama: ol }), { runtime: 'ollama', key: 'llama3.2:3b' });
  assert.deepEqual(chooseModel('phi', { lmstudio: null, ollama: ol }), { runtime: 'ollama', key: 'phi:latest' });
  assert.throws(() => chooseModel('nope', { lmstudio: lm, ollama: ol }), /No downloaded model is called "nope"/);
});

test('tune: without a name, the loaded model or the only one', () => {
  assert.equal(chooseModel(undefined, { lmstudio: lm, ollama: { ...ol, loaded: list('llama3.2:3b') } }).key, 'llama3.2:3b');
  assert.equal(chooseModel(undefined, { lmstudio: null, ollama: { loaded: [], downloaded: list('only') } }).key, 'only');
  assert.throws(() => chooseModel(undefined, { lmstudio: lm, ollama: ol }), /Say which model/);
});

test('tune: context lengths stay within what the model supports', () => {
  assert.deepEqual(ladderFor('m', undefined, 131072), [4096, 8192, 16384, 32768]);
  assert.deepEqual(ladderFor('m', undefined, 8192), [4096, 8192]);
  assert.deepEqual(ladderFor('m', undefined, 2048), [2048]);
  assert.deepEqual(ladderFor('m', undefined, undefined), [4096, 8192, 16384, 32768]);
  assert.deepEqual(ladderFor('m', [16384, 4096], 131072), [4096, 16384]);
  assert.throws(() => ladderFor('m', [16384], 8192), /at most 8192/);
});

test('tune: a context that pushes part of the model to the CPU is not recommended, even when it is about as fast', () => {
  const best = pickBest([{ ctx: 4096, tps: 90 }, { ctx: 16384, tps: 89 }, { ctx: 32768, tps: 85, gpuPercent: 96, tight: true }]);
  assert.equal(best.ctx, 16384);
});
