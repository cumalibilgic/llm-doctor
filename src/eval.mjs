// eval: compare 2+ models/quantizations on the same prompts for speed, memory, and answer quality.
import { readFileSync } from 'node:fs';
import { lmstudio, ollama, keepAlive } from './runtimes.mjs';
import { engines, engineFor, gpuRatio } from './engine.mjs';
import { processVramGB } from './system.mjs';
import { chooseModel } from './tune.mjs';
import { getJSON, median, gb } from './util.mjs';

export const DEFAULT_EVAL_PROMPTS = [
  {
    name: 'reasoning',
    prompt: 'A farmer has 17 sheep. All but 9 run away. How many sheep are left? Answer in one short sentence.',
    expect: /\b9\b|\bnine\b/i,
  },
  {
    name: 'json',
    prompt: 'Return ONLY valid JSON with keys "language" set to "JavaScript" and "year" set to 1995. No markdown fences or extra text.',
    expect: (text) => {
      try {
        const clean = text.trim().replace(/^```(?:json)?\s*|\s*```$/g, '');
        const j = JSON.parse(clean);
        return j.language === 'JavaScript' && Number(j.year) === 1995;
      } catch {
        return false;
      }
    },
  },
  {
    name: 'code',
    // Asks for a result, not for code: checking code means running it, and a model's code is not to be trusted.
    // sort() compares numbers as text, so the answer that looks right (1-9-10) is wrong.
    prompt: 'What does this JavaScript print? console.log([10, 9, 1].sort().join("-")) Reply with only the output.',
    expect: /^\W*1-10-9\W*$/,
  },
  {
    name: 'constraints',
    prompt: 'List exactly 3 prime numbers greater than 10, separated by commas, with no other words.',
    expect: (text) => {
      const nums = text.trim().split(',').map((s) => Number(s.trim()));
      const isPrime = (n) => Number.isInteger(n) && n > 1 && Array.from({ length: Math.floor(Math.sqrt(n)) - 1 }, (_, i) => i + 2).every((d) => n % d !== 0);
      return nums.length === 3 && nums.every((n) => n > 10 && isPrime(n));
    },
  },
];

/** Strip `<think>...</think>` reasoning blocks emitted by thinking models (Qwen3, DeepSeek-R1, etc.). */
export function stripThinking(text) {
  const s = String(text || '');
  return s.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
}

/** Evaluate whether an answer matches an expectation (RegExp, /pattern/flags string, substring, or predicate). */
export function checkExpect(answer, expect) {
  if (!expect) return null;
  const text = stripThinking(answer);
  if (typeof expect === 'function') return !!expect(text);
  if (expect instanceof RegExp) return expect.test(text);
  if (typeof expect === 'string') {
    const rx = expect.match(/^\/(.+)\/([gimsuy]*)$/);
    if (rx) return new RegExp(rx[1], rx[2]).test(text);
    return text.toLowerCase().includes(expect.toLowerCase());
  }
  return null;
}

/** Load custom prompts from a `.json` or `.txt`/`.md` file. */
export function loadEvalPrompts(filePath) {
  const raw = readFileSync(filePath, 'utf8').trim();
  if (!raw) throw new Error(`Prompt file "${filePath}" is empty.`);
  if (/\.json$/i.test(filePath)) {
    const list = JSON.parse(raw);
    if (!Array.isArray(list) || !list.length) throw new Error(`"${filePath}" must contain a non-empty JSON array.`);
    return list.map((item, i) => typeof item === 'string'
      ? { name: `prompt-${i + 1}`, prompt: item }
      : { name: item.name || `prompt-${i + 1}`, prompt: item.prompt, ...(item.expect ? { expect: item.expect } : {}) });
  }
  const chunks = raw.includes('\n---')
    ? raw.split(/\r?\n---+\r?\n/).map((s) => s.trim()).filter(Boolean)
    : raw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  return chunks.map((prompt, i) => ({ name: `prompt-${i + 1}`, prompt }));
}

async function askLmstudio(id, prompt, maxTokens) {
  const res = await getJSON(`${lmstudio.base}/api/v0/chat/completions`, {
    method: 'POST', timeout: 600_000,
    body: { model: id, max_tokens: maxTokens, temperature: 0, stream: false, messages: [{ role: 'user', content: prompt }] },
  });
  if (!res?.stats) throw new Error(`LM Studio did not answer eval request for "${id}".`);
  const promptTps = res.usage?.prompt_tokens && res.stats.time_to_first_token > 0
    ? res.usage.prompt_tokens / res.stats.time_to_first_token
    : null;
  return {
    answer: (res.choices?.[0]?.message?.content || '').trim(),
    tps: res.stats.tokens_per_second,
    ttft: res.stats.time_to_first_token,
    ...(promptTps ? { promptTps } : {}),
  };
}

async function askOllama(model, prompt, maxTokens) {
  const res = await getJSON(`${ollama.base}/api/generate`, {
    method: 'POST', timeout: 600_000,
    body: {
      model: model.id, prompt, stream: false, keep_alive: keepAlive(model.expiresAt),
      options: { num_predict: maxTokens, temperature: 0, ...(model.ctx && { num_ctx: model.ctx }) },
    },
  });
  if (!res?.eval_count) throw new Error(`Ollama did not answer eval request for "${model.id}".`);
  const promptTps = res.prompt_eval_count && res.prompt_eval_duration > 0
    ? res.prompt_eval_count / (res.prompt_eval_duration / 1e9)
    : null;
  return {
    answer: (res.response || '').trim(),
    tps: res.eval_count / (res.eval_duration / 1e9),
    ttft: ((res.load_duration || 0) + (res.prompt_eval_duration || 0)) / 1e9,
    ...(promptTps ? { promptTps } : {}),
  };
}

function defaultDeps() {
  return {
    lm: lmstudio,
    ol: ollama,
    getEngines: engines,
    getProcessVram: processVramGB,
    askLm: askLmstudio,
    askOl: askOllama,
  };
}

/**
 * Compare 2 or more models side-by-side on the same prompt suite for speed, VRAM, and output quality.
 * Restores whatever models were previously loaded in LM Studio and Ollama when finished or interrupted.
 */
export async function evaluateModels({
  models,
  ctx = 4096,
  prompts = DEFAULT_EVAL_PROMPTS,
  maxTokens = 512,
  log = () => {},
  deps = defaultDeps(),
} = {}) {
  if (!Array.isArray(models) || models.length < 2) {
    throw new Error('Give at least two models to compare: llm-doctor eval <modelA> <modelB>');
  }
  const { lm, ol, getEngines, getProcessVram, askLm, askOl } = deps;
  const hasLm = lm.hasCli();
  const hasOl = await ol.serverUp();
  const runtimes = {
    lmstudio: hasLm ? { loaded: lm.loaded(), downloaded: lm.downloaded() } : null,
    ollama: hasOl ? { loaded: await ol.loaded(), downloaded: await ol.downloaded() } : null,
  };
  if (!runtimes.lmstudio && !runtimes.ollama) {
    throw new Error('eval needs LM Studio (its "lms" command) or a running Ollama.');
  }

  const targets = models.map((wanted) => chooseModel(wanted, runtimes));
  if (targets.some((t) => t.runtime === 'lmstudio') && !(await lm.serverUp())) {
    throw new Error('The LM Studio server is off. Start it, then try again: lms server start');
  }

  const lmBefore = (runtimes.lmstudio?.loaded || []).map((m) => ({
    ...m,
    share: engineFor(getEngines(), m)?.share,
  }));
  const olBefore = runtimes.ollama?.loaded || [];

  let aborted = false;
  const onSigint = () => {
    aborted = true;
    log('\nInterrupted: restoring previously loaded models...');
  };
  process.once('SIGINT', onSigint);

  const results = [];
  try {
    for (const m of lmBefore) lm.unload(m.id);
    for (const m of olBefore) await ol.unload(m.id);

    for (const t of targets) {
      if (aborted) break;
      log(`Loading ${t.key} (${t.runtime}, ${ctx} ctx)...`);
      if (t.runtime === 'lmstudio') {
        const evalId = 'llm-doctor-eval';
        try {
          lm.load(t.key, { ctx, id: evalId });
          const loadedInfo = lm.loaded().find((x) => x.id === evalId || x.key === t.key);
          const eng = loadedInfo ? engineFor(getEngines(), loadedInfo) : null;
          const vramGB = (eng && getProcessVram(eng.pid)) ?? lm.estimate(t.key, ctx)?.gpuGB ?? null;
          await askLm(evalId, 'Reply with OK.', 16); // warm-up
          const answers = [];
          for (const p of prompts) {
            if (aborted) break;
            log(`  Running "${p.name}" on ${t.key}...`);
            const r = await askLm(evalId, p.prompt, maxTokens);
            answers.push({ name: p.name, ...r, pass: checkExpect(r.answer, p.expect) });
          }
          results.push(summarizeTarget(t, ctx, vramGB, eng?.share?.percent ?? null, answers));
        } finally {
          lm.unload(evalId);
        }
      } else {
        try {
          const loaded = await ol.load(t.key, { ctx });
          await askOl(loaded, 'Reply with OK.', 16); // warm-up
          const answers = [];
          for (const p of prompts) {
            if (aborted) break;
            log(`  Running "${p.name}" on ${t.key}...`);
            const r = await askOl(loaded, p.prompt, maxTokens);
            answers.push({ name: p.name, ...r, pass: checkExpect(r.answer, p.expect) });
          }
          results.push(summarizeTarget(t, loaded.ctx, loaded.vramGB, loaded.gpuPercent, answers));
        } finally {
          await ol.unload(t.key);
        }
      }
    }
  } finally {
    process.off('SIGINT', onSigint);
    for (const m of lmBefore) {
      try { lm.load(m.key, { ctx: m.ctx, id: m.id, parallel: m.parallel, gpu: gpuRatio(m.share) }); } catch {}
    }
    for (const m of olBefore) {
      try { await ol.load(m.id, { ctx: m.ctx, keep: keepAlive(m.expiresAt) }); } catch {}
    }
  }

  return { ctx, prompts: prompts.map((p) => p.name), results };
}

function summarizeTarget(target, ctx, vramGB, gpuPercent, answers) {
  const speeds = answers.map((a) => a.tps).filter(Number.isFinite);
  const ttfts = answers.map((a) => a.ttft).filter(Number.isFinite);
  const promptSpeeds = answers.map((a) => a.promptTps).filter(Number.isFinite);
  const checked = answers.filter((a) => a.pass !== null);
  return {
    model: target.key,
    runtime: target.runtime === 'lmstudio' ? 'LM Studio' : 'Ollama',
    ctx,
    vramGB,
    gpuPercent,
    tps: speeds.length ? median(speeds) : null,
    ttft: ttfts.length ? median(ttfts) : null,
    promptTps: promptSpeeds.length ? median(promptSpeeds) : null,
    passed: checked.filter((a) => a.pass).length,
    totalChecks: checked.length,
    answers,
  };
}

/** Format side-by-side eval results as terminal text or a Markdown comparison table. */
export function formatEvalReport(report, { format = 'text', full = false } = {}) {
  const { results, prompts } = report;
  if (format === 'md') {
    const lines = [
      '### llm-doctor eval',
      '',
      '| Model | Runtime | Context | VRAM | GPU % | Decode | TTFT | Checks |',
      '|---|---|---:|---:|---:|---:|---:|---:|',
    ];
    for (const r of results) {
      const vram = r.vramGB != null ? gb(r.vramGB) : '-';
      const gpu = r.gpuPercent != null ? `${r.gpuPercent}%` : '-';
      const tps = r.tps != null ? `${r.tps.toFixed(1)} tok/s` : '-';
      const ttft = r.ttft != null ? `${r.ttft.toFixed(2)} s` : '-';
      const checks = r.totalChecks ? `${r.passed}/${r.totalChecks}` : '-';
      lines.push(`| ${r.model} | ${r.runtime} | ${r.ctx} | ${vram} | ${gpu} | ${tps} | ${ttft} | ${checks} |`);
    }
    return lines.join('\n');
  }

  const lines = [`Evaluation (${prompts.length} prompt(s), ${report.ctx} ctx)`];
  for (const r of results) {
    const vram = r.vramGB != null ? `, ${gb(r.vramGB)} VRAM` : '';
    const gpu = r.gpuPercent != null ? `, ${r.gpuPercent}% GPU` : '';
    const checks = r.totalChecks ? ` · checks ${r.passed}/${r.totalChecks}` : '';
    const tps = r.tps != null ? `${r.tps.toFixed(1)} tok/s` : '?';
    const ttft = r.ttft != null ? `${r.ttft.toFixed(2)} s TTFT` : '';
    lines.push(`\n${r.model} (${r.runtime}${vram}${gpu})`);
    lines.push(`  ${tps}${ttft ? ` · ${ttft}` : ''}${checks}`);
    for (const a of r.answers) {
      const badge = a.pass === true ? '✔' : a.pass === false ? '✖' : '•';
      const cleaned = stripThinking(a.answer) || a.answer;
      const body = full ? cleaned : cleaned.replace(/\s+/g, ' ').slice(0, 90);
      const ellipsis = !full && cleaned.replace(/\s+/g, ' ').length > 90 ? '…' : '';
      lines.push(`  ${badge} [${a.name}] ${body}${ellipsis}`);
    }
  }
  return lines.join('\n');
}
