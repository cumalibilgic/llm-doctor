import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseTruncations } from '../src/ollama-log.mjs';
import { diagnose, contextFor } from '../src/rules.mjs';
import { classifyExtraEngines } from '../src/doctor.mjs';
import { ollama } from '../src/runtimes.mjs';

const now = Date.parse('2026-12-19T21:00:00+03:00');
// Lines as Ollama 0.40.24 writes them.
const cut = (time, prompt, kept) => `time=${time} level=WARN source=llama_server.go:350 msg="truncating input prompt" limit=${kept} prompt=${prompt} keep=4 new=${kept}`;
const log = [
  cut('2026-12-17T10:00:00.000+03:00', 90000, 2050),
  'slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 2048, n_keep = 4, task.n_tokens = 1026',
  cut('2026-12-19T20:21:03.396+03:00', 3660, 1026),
  cut('2026-12-19T20:21:13.137+03:00', 7260, 2050),
].join('\r\n');

test('cut prompts are counted for the last 24 hours, and the longest is reported', () => {
  assert.deepEqual(parseTruncations(log, now), { count: 2, lastAt: '2026-12-19T17:21:13.137Z', prompt: 7260, kept: 2050 });
  for (const none of ['', null, 'level=INFO msg="starting"', cut('not-a-time', 7260, 2050)]) assert.equal(parseTruncations(none, now), null);
});

const snap = (over) => ({
  platform: 'win32', ram: { totalGB: 16, freeGB: 8 }, processes: [], sharedGpu: null,
  gpu: { vendor: 'nvidia', name: 'x', vramTotalGB: 8, vramUsedGB: 3 },
  runtimes: { lmstudio: { cli: false }, ollama: { server: true } }, models: [],
  truncations: parseTruncations(log, now), ...over,
});
const found = (over) => diagnose(snap(over)).find((f) => /cut off/.test(f.title));
const model = (ctx) => ({ runtime: 'ollama', key: 'llama3.2:3b', ctx, sizeGB: 2.4, vramGB: 2.4, gpuPercent: 100 });

test('the advice names a context that holds the prompt and an answer', () => {
  assert.equal(contextFor(7260), 16384);
  assert.equal(contextFor(3000), 4096);
  const f = found({ models: [model(4096)] });
  assert.equal(f.level, 'warn');
  assert.match(f.why, /7260 tokens, and the model only saw 2050/);
  assert.match(f.fix[0], /OLLAMA_CONTEXT_LENGTH=16384/);
  assert.equal(found({}).level, 'warn'); // also when the model is no longer loaded
});

test('once the loaded context is long enough it is no longer a warning, and without cuts nothing is said', () => {
  assert.equal(found({ models: [model(16384)] }).level, 'info');
  assert.equal(found({ truncations: undefined }), undefined);
});

test("Ollama's own engine is not taken for a separate llama-server", async () => {
  const e = { pid: 7, path: 'C:\\Users\\me\\.ollama\\models\\blobs\\sha256-dde5aa3fc5ffc171', port: 1 };
  assert.deepEqual(await classifyExtraEngines([e], [], true, { getProcessVram: () => 1 }), { standalone: [], orphans: [] });
});

test('only the log of an Ollama on this machine is read', () => {
  const at = (base) => ollama.isLocal.call({ base });
  assert.ok(at('http://127.0.0.1:11434') && at('http://localhost:11434') && at('http://[::1]:11434'));
  assert.ok(!at('http://192.168.1.5:11434'));
});
