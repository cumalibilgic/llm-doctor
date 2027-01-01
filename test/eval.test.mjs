import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  DEFAULT_EVAL_PROMPTS, stripThinking, checkExpect, loadEvalPrompts, evaluateModels, formatEvalReport,
} from '../src/eval.mjs';

test('checkExpect validates RegExp, regex strings, substrings, and built-in checks', () => {
  assert.equal(checkExpect('There are 9 sheep left.', DEFAULT_EVAL_PROMPTS[0].expect), true);
  assert.equal(checkExpect('8 sheep', DEFAULT_EVAL_PROMPTS[0].expect), false);
  assert.equal(checkExpect('{"language":"JavaScript","year":1995}', DEFAULT_EVAL_PROMPTS[1].expect), true);
  assert.equal(checkExpect('```json\n{"language":"JavaScript","year":1995}\n```', DEFAULT_EVAL_PROMPTS[1].expect), true);
  assert.equal(checkExpect('not json', DEFAULT_EVAL_PROMPTS[1].expect), false);
  assert.equal(checkExpect('```\n1-10-9\n```', DEFAULT_EVAL_PROMPTS[2].expect), true);
  assert.equal(checkExpect('"1-10-9"', DEFAULT_EVAL_PROMPTS[2].expect), true);
  assert.equal(checkExpect('1-9-10', DEFAULT_EVAL_PROMPTS[2].expect), false);
  assert.equal(checkExpect('10-9-1', DEFAULT_EVAL_PROMPTS[2].expect), false);
  assert.equal(checkExpect('11, 13, 17', DEFAULT_EVAL_PROMPTS[3].expect), true);
  assert.equal(checkExpect('11, 12, 17', DEFAULT_EVAL_PROMPTS[3].expect), false);
  assert.equal(checkExpect('Hello World', '/hello/i'), true);
  assert.equal(checkExpect('Hello World', 'world'), true);
});

test('loadEvalPrompts reads .json and .txt prompt files', () => {
  const dir = tmpdir();
  const jsonPath = join(dir, `llm-doc-eval-${Date.now()}.json`);
  const txtPath = join(dir, `llm-doc-eval-${Date.now()}.txt`);
  try {
    writeFileSync(jsonPath, JSON.stringify([
      'Explain closures',
      { name: 'math', prompt: '2+2=?', expect: '4' },
    ]));
    const j = loadEvalPrompts(jsonPath);
    assert.equal(j.length, 2);
    assert.equal(j[1].name, 'math');
    assert.equal(j[1].expect, '4');

    writeFileSync(txtPath, 'First prompt\n---\nSecond prompt\n');
    const t = loadEvalPrompts(txtPath);
    assert.deepEqual(t.map((x) => x.prompt), ['First prompt', 'Second prompt']);
  } finally {
    rmSync(jsonPath, { force: true });
    rmSync(txtPath, { force: true });
  }
});

test('evaluateModels compares LM Studio and Ollama models and restores prior loads', async () => {
  const calls = [];
  const deps = {
    lm: {
      hasCli: () => true,
      serverUp: async () => true,
      loaded: () => [{ id: 'prev-lm', key: 'prev-lm', path: 'prev.gguf', ctx: 4096, parallel: 1 }],
      downloaded: () => [{ key: 'qwen-q4' }],
      estimate: () => ({ gpuGB: 5.4, totalGB: 5.4 }),
      load: (key, opts) => calls.push(['lm.load', key, opts]),
      unload: (id) => calls.push(['lm.unload', id]),
    },
    ol: {
      serverUp: async () => true,
      loaded: async () => [{ id: 'prev-ol', key: 'prev-ol', ctx: 4096, expiresAt: '2026-12-20T00:00:00Z' }],
      downloaded: async () => [{ key: 'qwen:q8_0' }],
      load: async (key, opts) => {
        calls.push(['ol.load', key, opts]);
        return { id: key, key, ctx: opts.ctx, vramGB: 6.8, gpuPercent: 85 };
      },
      unload: async (id) => calls.push(['ol.unload', id]),
    },
    getEngines: () => [{ path: 'prev.gguf', pid: 42, share: { onGpu: 33, total: 33, percent: 100 } }],
    getProcessVram: () => null,
    askLm: async (_id, prompt) => ({
      answer: prompt.includes('17 sheep') ? '9 sheep.' : '{"language":"JavaScript","year":1995}',
      tps: 44.0,
      ttft: 0.25,
      promptTps: 500,
    }),
    askOl: async (_m, prompt) => ({
      answer: prompt.includes('17 sheep') ? '9 sheep are left.' : '{"language":"JavaScript","year":1995}',
      tps: 19.5,
      ttft: 0.60,
      promptTps: 250,
    }),
  };

  const prompts = DEFAULT_EVAL_PROMPTS.slice(0, 2);
  const report = await evaluateModels({
    models: ['qwen-q4', 'qwen:q8_0'],
    ctx: 8192,
    prompts,
    deps,
  });

  assert.equal(report.results.length, 2);
  assert.equal(report.results[0].model, 'qwen-q4');
  assert.equal(report.results[0].tps, 44.0);
  assert.equal(report.results[0].passed, 2);
  assert.equal(report.results[1].model, 'qwen:q8_0');
  assert.equal(report.results[1].gpuPercent, 85);
  assert.equal(report.results[1].passed, 2);

  // Restored prior models
  assert.ok(calls.some((c) => c[0] === 'lm.load' && c[1] === 'prev-lm' && c[2].gpu === 'max'));
  assert.ok(calls.some((c) => c[0] === 'ol.load' && c[1] === 'prev-ol'));

  const text = formatEvalReport(report, { format: 'text' });
  assert.match(text, /qwen-q4 \(LM Studio, 5\.4 GB VRAM\)/);
  assert.match(text, /checks 2\/2/);

  const md = formatEvalReport(report, { format: 'md' });
  assert.match(md, /\| qwen-q4 \| LM Studio \| 8192 \| 5\.4 GB \| - \| 44\.0 tok\/s \| 0\.25 s \| 2\/2 \|/);
  assert.match(md, /\| qwen:q8_0 \| Ollama \| 8192 \| 6\.8 GB \| 85% \| 19\.5 tok\/s \| 0\.60 s \| 2\/2 \|/);
});

test('stripThinking removes <think> blocks before eval checks and display', () => {
  const raw = '<think>17 total, all but 9 run away, maybe 8? Wait no, 9 remain.</think>\nThere are 9 sheep left.';
  assert.equal(stripThinking(raw), 'There are 9 sheep left.');
  assert.equal(checkExpect(raw, DEFAULT_EVAL_PROMPTS[0].expect), true);

  const jsonRaw = '<think>Need JSON</think>\n{"language":"JavaScript","year":1995}';
  assert.equal(checkExpect(jsonRaw, DEFAULT_EVAL_PROMPTS[1].expect), true);

  const text = formatEvalReport({
    ctx: 4096,
    prompts: ['reasoning'],
    results: [{ model: 'qwen3.5', runtime: 'LM Studio', vramGB: 6, gpuPercent: 100, tps: 40, ttft: 0.3, passed: 1, totalChecks: 1, answers: [{ name: 'reasoning', answer: raw, pass: true }] }],
  });
  assert.doesNotMatch(text, /maybe 8/);
  assert.match(text, /There are 9 sheep left\./);
});
