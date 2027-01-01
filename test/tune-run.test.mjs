// tune changes what the user has loaded, so these tests follow every load and unload it asks for.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tune } from '../src/tune.mjs';
import { lmstudio, ollama } from '../src/runtimes.mjs';

const machine = { gpu: () => ({ vendor: 'nvidia', vramTotalGB: 8, vramUsedGB: 0.5 }), engines: () => [], onBattery: () => false };
const speed = (tps) => ({ tps, ttft: 0.5 });

/** An LM Studio that only keeps a list of what it was asked to do. */
function fakeLmstudio(t, { loaded = [], estimates = {}, tps = () => 40, failAt = null, server = true, onLoad = () => {} } = {}) {
  const calls = [];
  let current = null;
  const set = (name, fn) => t.mock.method(lmstudio, name, fn);
  set('hasCli', () => true);
  set('serverUp', async () => server);
  set('loaded', () => loaded);
  set('downloaded', () => [{ key: 'qwen', maxCtx: 16384 }]);
  set('estimate', (key, ctx) => ({ gpuGB: estimates[ctx] ?? 5, totalGB: 6 }));
  set('unload', (id) => { calls.push(`unload ${id}`); });
  set('load', (key, o) => {
    calls.push(`load ${key} ${o.id} ${o.ctx}${o.gpu === undefined ? '' : ` gpu=${o.gpu}`}${o.parallel ? ` parallel=${o.parallel}` : ''}`);
    onLoad(o);
    if (o.ctx === failAt) throw new Error('out of memory\nlong details');
    current = o.ctx;
  });
  set('bench', async () => speed(tps(current)));
  t.mock.method(ollama, 'serverUp', async () => false);
  return calls;
}

test('tune in LM Studio: measures each context and loads the old model again the way it was', async (t) => {
  const calls = fakeLmstudio(t, { loaded: [{ key: 'gemma', id: 'my-gemma', ctx: 6000, parallel: 2 }] });
  const res = await tune({ model: 'qwen', machine });
  assert.deepEqual(res.results.map((r) => r.ctx), [4096, 8192, 16384]);
  assert.equal(res.best.ctx, 16384);
  assert.equal(res.command, 'lms load qwen -c 16384 --gpu max');
  assert.equal(calls[0], 'unload my-gemma');
  assert.match(calls.at(-1), /^load gemma my-gemma 6000 .*parallel=2$/);
  assert.equal(calls.filter((c) => c === 'unload llm-doctor-tune').length, 3);
});

test('tune in LM Studio: a context far beyond the VRAM is never loaded', async (t) => {
  const calls = fakeLmstudio(t, { estimates: { 16384: 30 } });
  const res = await tune({ model: 'qwen', machine });
  assert.ok(!calls.some((c) => c.includes('16384')));
  assert.equal(res.results.at(-1).skipped, true);
  assert.equal(res.best.ctx, 8192);
});

test('tune in LM Studio: a load that fails is reported, and the rest goes on', async (t) => {
  const calls = fakeLmstudio(t, { loaded: [{ key: 'gemma', id: 'g', ctx: 4096 }], failAt: 8192 });
  const res = await tune({ model: 'qwen', machine });
  assert.equal(res.results[1].error, 'out of memory');
  assert.equal(res.best.ctx, 16384);
  assert.match(calls.at(-1), /^load gemma g 4096/);
});

test('tune in LM Studio: with the server off nothing is unloaded', async (t) => {
  const calls = fakeLmstudio(t, { loaded: [{ key: 'gemma', id: 'g', ctx: 4096 }], server: false });
  await assert.rejects(tune({ model: 'qwen', machine }), /lms server start/);
  assert.deepEqual(calls, []);
});

test('tune: Ctrl+C stops measuring and still loads the old model again', async (t) => {
  const calls = fakeLmstudio(t, {
    loaded: [{ key: 'gemma', id: 'g', ctx: 4096 }],
    onLoad: (o) => { if (o.id === 'llm-doctor-tune') process.emit('SIGINT'); },
  });
  const res = await tune({ model: 'qwen', machine });
  assert.equal(res.results.length, 1);
  assert.match(calls.at(-1), /^load gemma g 4096/);
  assert.equal(process.listenerCount('SIGINT'), 0);
});

/** An Ollama where a model is fully on the GPU up to `fits` tokens of context. */
function fakeOllama(t, { loaded = [], fits = 8192 } = {}) {
  const calls = [];
  let now = [...loaded];
  const set = (name, fn) => t.mock.method(ollama, name, fn);
  t.mock.method(lmstudio, 'hasCli', () => false);
  set('serverUp', async () => true);
  set('loaded', async () => now);
  set('downloaded', async () => [{ key: 'phi:latest' }]);
  set('maxCtx', async () => 32768);
  set('unload', async (id) => { calls.push(`unload ${id}`); now = now.filter((m) => m.id !== id); });
  set('load', async (key, { ctx }) => {
    calls.push(`load ${key} ${ctx}`);
    const m = { key, id: key, ctx, gpuPercent: ctx <= fits ? 100 : 70 };
    now = [m];
    return m;
  });
  set('bench', async (m) => speed(m.gpuPercent === 100 ? 60 : 58));
  return calls;
}

test('tune in Ollama: stops once part of the model moves to the CPU, and does not recommend that', async (t) => {
  const calls = fakeOllama(t, { loaded: [{ key: 'old', id: 'old', ctx: 4096, gpuPercent: 100 }] });
  const res = await tune({ model: 'phi', machine });
  assert.equal(res.key, 'phi:latest');
  assert.equal(res.best.ctx, 8192);
  assert.equal(res.results.find((r) => r.ctx === 16384).tight, true);
  assert.equal(res.results.find((r) => r.ctx === 32768).skipped, true);
  assert.ok(!calls.includes('load phi:latest 32768'));
  assert.deepEqual(calls.slice(-2), ['unload phi:latest', 'load old 4096']);
});

test('tune without a runtime says what it needs', async (t) => {
  t.mock.method(lmstudio, 'hasCli', () => false);
  t.mock.method(ollama, 'serverUp', async () => false);
  await assert.rejects(tune({ machine }), /needs LM Studio .* or a running Ollama/);
});
