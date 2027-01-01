// The adapters against a small local server that answers like the real runtimes do.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { lmstudio, ollama, llamacpp } from '../src/runtimes.mjs';

/** `routes` maps a path to its answer, or to a function of the request body. Unknown paths give 404. */
async function serve(t, routes) {
  const requests = [];
  const server = createServer(async (req, res) => {
    let text = '';
    for await (const chunk of req) text += chunk;
    const body = text ? JSON.parse(text) : undefined;
    requests.push({ path: req.url, body });
    const answer = typeof routes[req.url] === 'function' ? routes[req.url](body) : routes[req.url];
    res.writeHead(answer === undefined ? 404 : 200, { 'content-type': 'application/json', connection: 'close' });
    res.end(JSON.stringify(answer ?? {}));
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  t.after(() => server.close());
  return { base: `http://127.0.0.1:${server.address().port}`, requests };
}

function useBase(t, runtime, base) {
  const before = runtime.base;
  runtime.base = base;
  t.after(() => { runtime.base = before; });
}

const GB = 2 ** 30;

test('ollama: a loaded model with its GPU share', async (t) => {
  const { base } = await serve(t, { '/api/version': { version: '0.40.24' }, '/api/ps': { models: [
    { name: 'llama3.2:3b', size: 4 * GB, size_vram: 3 * GB, context_length: 4096, details: { quantization_level: 'Q4_K_M' } }] } });
  useBase(t, ollama, base);
  assert.equal(await ollama.serverUp(), true);
  const [m] = await ollama.loaded();
  assert.deepEqual([m.key, m.gpuPercent, m.ctx, m.quant, m.sizeGB], ['llama3.2:3b', 75, 4096, 'Q4_K_M', 4]);
});

test('ollama: bench keeps the context the model was loaded with, or the speed is not the user\'s', async (t) => {
  const { base, requests } = await serve(t, { '/api/generate': {
    eval_count: 100, eval_duration: 2e9, prompt_eval_count: 50, prompt_eval_duration: 5e8, load_duration: 1e8 } });
  useBase(t, ollama, base);
  const r = await ollama.bench({ id: 'phi', ctx: 8192 }, 64, 'hello');
  assert.deepEqual([r.tps, r.promptTps, r.tokens], [50, 100, 100]);
  assert.ok(Math.abs(r.ttft - 0.6) < 1e-9);
  assert.equal(requests[0].body.options.num_ctx, 8192);
});

test('ollama: a mixture-of-experts model and its longest context are recognised', async (t) => {
  const { base } = await serve(t, { '/api/tags': { models: [{ name: 'mix', size: 5 * GB }] },
    '/api/show': { model_info: { 'general.architecture': 'qwenmoe', 'qwenmoe.expert_count': 8, 'qwenmoe.context_length': 32768 } } });
  useBase(t, ollama, base);
  assert.deepEqual(await ollama.weights('mix'), { weightsGB: 5, moe: true });
  assert.equal(await ollama.maxCtx('mix'), 32768);
});

test('ollama: unload waits until the model is gone', async (t) => {
  let asked = 0;
  const { base, requests } = await serve(t, { '/api/generate': {}, '/api/ps': () => ({ models: ++asked < 3 ? [{ name: 'phi', size: GB, size_vram: GB }] : [] }) });
  useBase(t, ollama, base);
  await ollama.unload('phi');
  assert.equal(asked, 3);
  assert.equal(requests[0].body.keep_alive, 0);
});

test('ollama: a model that does not load is an error, not a silent success', async (t) => {
  const { base } = await serve(t, { '/api/ps': { models: [] } });
  useBase(t, ollama, base);
  await assert.rejects(ollama.load('phi', { ctx: 4096 }), /could not load phi with 4096 tokens/);
  await assert.rejects(ollama.bench({ id: 'phi' }), /did not answer the benchmark request/);
});

test('LM Studio: the speed comes from its own statistics', async (t) => {
  const { base } = await serve(t, { '/api/v0/models': { data: [] }, '/api/v0/chat/completions': {
    stats: { tokens_per_second: 42, time_to_first_token: 0.5 }, usage: { prompt_tokens: 100, completion_tokens: 64 } } });
  useBase(t, lmstudio, base);
  assert.equal(await lmstudio.serverUp(), true);
  assert.deepEqual(await lmstudio.bench('qwen'), { tps: 42, ttft: 0.5, tokens: 64, promptTps: 200 });
});

test('LM Studio: output of "lms ps" that is not JSON gives no models', () => {
  assert.deepEqual(lmstudio.parseLoaded('Error: not running'), []);
  assert.deepEqual(lmstudio.parseLoaded(null), []);
});

test('llama-server: health, settings and speed', async (t) => {
  const { base } = await serve(t, { '/health': { status: 'ok' },
    '/props': { model_path: '/m/a.gguf', default_generation_settings: { n_ctx: 8192 } },
    '/v1/chat/completions': { timings: { predicted_n: 64, predicted_per_second: 30, prompt_ms: 250, prompt_per_second: 400 } } });
  assert.equal(await llamacpp.serverUp(base), true);
  assert.deepEqual(await llamacpp.props(base), { path: '/m/a.gguf', ctx: 8192 });
  assert.deepEqual(await llamacpp.bench({ key: 'a', baseUrl: base }), { tps: 30, ttft: 0.25, tokens: 64, promptTps: 400 });
});

test('llama-server: another program on the same port is not taken for one', async (t) => {
  const { base } = await serve(t, { '/health': { status: 'healthy' } });
  assert.equal(await llamacpp.serverUp(base), false);
});
