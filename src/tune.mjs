// bench: how fast is what is loaded now. tune: try several settings for one model and keep the best.
import { lmstudio, ollama, longPrompt } from './runtimes.mjs';
import { gpu as readGpu } from './system.mjs';
import { median, gb } from './util.mjs';
import { VRAM_USABLE } from './rules.mjs';
import { CTX_LADDER } from './doctor.mjs';

/**
 * One warm-up, then `runs` measured generations. On a laptop one run can be off by half
 * (the GPU clock ramps up, other programs wake up), so report the median and the spread.
 */
async function measure(rt, id, runs = 3) {
  await rt.bench(id, 64);
  const results = [];
  for (let i = 0; i < runs; i++) results.push(await rt.bench(id));
  const tps = results.map((r) => r.tps);
  return { tps: median(tps), tpsMin: Math.min(...tps), tpsMax: Math.max(...tps), ttft: median(results.map((r) => r.ttft)) };
}

export async function bench({ log = () => {} } = {}) {
  const out = [];
  if (lmstudio.hasCli()) {
    for (const m of lmstudio.loaded()) {
      log(`Measuring ${m.key} in LM Studio...`);
      out.push({ runtime: 'LM Studio', model: m.key, ctx: m.ctx, ...(await measure(lmstudio, m.id)) });
    }
  }
  if (await ollama.serverUp()) {
    for (const m of await ollama.loaded()) {
      log(`Measuring ${m.key} in Ollama...`);
      out.push({ runtime: 'Ollama', model: m.key, ctx: m.ctx, gpuPercent: m.gpuPercent, ...(await measure(ollama, m.id)) });
    }
  }
  return out;
}

/** One warm-up, then `runs` measured generations (see measure()); `prompt` makes each run unique. */
async function measureWith(rt, id, makePrompt, runs = 3) {
  await rt.bench(id, 64, makePrompt('warm'));
  const results = [];
  for (let i = 0; i < runs; i++) results.push(await rt.bench(id, 256, makePrompt(i)));
  const tps = results.map((r) => r.tps);
  return { tps: median(tps), tpsMin: Math.min(...tps), tpsMax: Math.max(...tps), ttft: median(results.map((r) => r.ttft)) };
}

/**
 * Of the measured settings: the longest context that is still within `slack` of the fastest.
 * Settings that overflow VRAM are only chosen when nothing else worked.
 */
export function pickBest(results, slack = 0.9) {
  const ran = results.filter((r) => Number.isFinite(r.tps));
  const ok = ran.some((r) => !r.overflows) ? ran.filter((r) => !r.overflows) : ran;
  if (!ok.length) return null;
  const fastest = Math.max(...ok.map((r) => r.tps));
  return ok.filter((r) => r.tps >= fastest * slack).sort((a, b) => b.ctx - a.ctx)[0];
}

export const TUNE_DEPTH = 3000; // tokens of prompt: fits every context on the ladder, and fills enough to matter

/**
 * LM Studio only for now: load the model at each context length (full GPU offload), measure it with
 * a ~3,000-token prompt, and recommend one. Whatever was loaded before is loaded again afterwards.
 */
export async function tune({ model, contexts, log = () => {} } = {}) {
  if (!lmstudio.hasCli()) throw new Error('tune needs the LM Studio command line ("lms"). Ollama support is planned.');
  if (!(await lmstudio.serverUp())) throw new Error('Start the LM Studio server first: lms server start');
  const before = lmstudio.loaded();
  const downloaded = lmstudio.downloaded();
  const key = model || before[0]?.key || (downloaded.length === 1 ? downloaded[0].key : null);
  if (!key) throw new Error('Say which model to tune: llm-doctor tune <model-key>  (see "lms ls")');
  const info = downloaded.find((m) => m.key === key);
  if (!info) throw new Error(`LM Studio has no downloaded model called "${key}" (see "lms ls").`);

  const results = [];
  lmstudio.unload();
  try {
    // With nothing loaded, what is left in VRAM belongs to other programs.
    const g = readGpu();
    const budget = g ? g.vramTotalGB * VRAM_USABLE - g.vramUsedGB : Infinity;
    let ladder = contexts || CTX_LADDER.filter((c) => c >= 4096 && c <= 32768 && c <= (info.maxCtx || Infinity));
    const plan = [];
    for (const ctx of ladder) {
      const est = lmstudio.estimate(key, ctx);
      if (est && est.gpuGB > budget * 1.15) {
        log(`Skipping ${ctx} tokens: LM Studio expects ${gb(est.gpuGB)}, about ${gb(budget)} of VRAM is free.`);
        results.push({ ctx, estGB: est.gpuGB, overflows: true, skipped: true });
        continue;
      }
      plan.push({ ctx, estGB: est?.gpuGB, overflows: !!est && est.gpuGB > budget });
    }
    for (const p of plan) {
      log(`Loading ${key} with ${p.ctx} tokens of context${p.overflows ? ' (expected to overflow VRAM)' : ''}...`);
      try {
        lmstudio.load(key, { ctx: p.ctx, id: 'llm-doctor-tune' });
        const r = await measureWith(lmstudio, 'llm-doctor-tune', (i) => longPrompt(Math.min(TUNE_DEPTH, p.ctx - 600), `${p.ctx}-${i}-${Date.now()}`));
        results.push({ ...p, ...r });
        log(`  ${r.tps.toFixed(1)} tokens/s, first token after ${r.ttft.toFixed(2)} s`);
      } catch (e) {
        results.push({ ...p, error: e.message.split('\n')[0] });
        log(`  failed: ${e.message.split('\n')[0]}`);
      } finally {
        lmstudio.unload('llm-doctor-tune');
      }
    }
  } finally {
    for (const m of before) {
      try { lmstudio.load(m.key, { ctx: m.ctx, id: m.id, gpu: null }); } catch { log(`Could not load ${m.key} again.`); }
    }
  }
  results.sort((a, b) => a.ctx - b.ctx);
  const best = pickBest(results);
  return { key, depth: TUNE_DEPTH, results, best, command: best ? `lms load ${key} -c ${best.ctx} --gpu max` : null };
}
