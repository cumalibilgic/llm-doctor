// bench: how fast is what is loaded now. tune: try several settings for one model and keep the best.
import { lmstudio, ollama, longPrompt, sameLoad, BENCH_PROMPT } from './runtimes.mjs';
import { gpu as readGpu, onBattery, watchGpu } from './system.mjs';
import { median, gb } from './util.mjs';
import { engines, engineFor, gpuRatio } from './engine.mjs';
import { FAR_OVER, VRAM_USABLE_FREE } from './rules.mjs';
import { CTX_LADDER } from './doctor.mjs';

/**
 * One warm-up, then `runs` measured generations. On a laptop one run can be off by half
 * (the GPU clock ramps up, other programs wake up), so report the median and the spread.
 * `makePrompt` makes each run unique, so no run can reuse the cache of the one before.
 */
async function measure(rt, id, { makePrompt = (i) => `Run ${Date.now()}-${i}. ${BENCH_PROMPT}`, runs = 3 } = {}) {
  await rt.bench(id, 64, makePrompt('warm'));
  const results = [];
  const stop = watchGpu();
  let gpuLoad;
  try {
    for (let i = 0; i < runs; i++) results.push(await rt.bench(id, 256, makePrompt(i)));
  } finally { gpuLoad = stop(); }
  const tps = results.map((r) => r.tps);
  return { tps: median(tps), tpsMin: Math.min(...tps), tpsMax: Math.max(...tps), ttft: median(results.map((r) => r.ttft)), gpuLoad };
}

const SERVER_OFF = 'The LM Studio server is off. Start it, then try again: lms server start';

const ON_BATTERY = 'On battery: the graphics card gets less power, so these speeds are lower than plugged in.';

export async function bench({ log = () => {} } = {}) {
  const out = [];
  const battery = onBattery();
  if (battery) log(ON_BATTERY);
  if (lmstudio.hasCli()) {
    const loaded = lmstudio.loaded();
    if (loaded.length && !(await lmstudio.serverUp())) throw new Error(SERVER_OFF);
    for (const m of loaded) {
      log(`Measuring ${m.key} in LM Studio...`);
      out.push({ runtime: 'LM Studio', model: m.key, ctx: m.ctx, onBattery: battery, ...(await measure(lmstudio, m.id)) });
    }
  }
  if (await ollama.serverUp()) {
    for (const m of await ollama.loaded()) {
      log(`Measuring ${m.key} in Ollama...`);
      const speed = await measure(ollama, m);
      const after = (await ollama.loaded()).find((x) => x.id === m.id);
      if (!sameLoad(m, after)) {
        throw new Error(`Ollama loaded ${m.key} again with other settings while it was measured, so the result would be wrong. Load the model the way you use it, then try again.`);
      }
      out.push({ runtime: 'Ollama', model: m.key, ctx: m.ctx, gpuPercent: m.gpuPercent, onBattery: battery, ...speed });
    }
  }
  return out;
}

/**
 * Of the measured settings: the longest context that is still within `slack` of the fastest.
 * A tight fit can slow down once its context fills up, so it is only chosen when nothing else ran,
 * and then the shortest one.
 */
export function pickBest(results, slack = 0.9) {
  const ran = results.filter((r) => Number.isFinite(r.tps));
  const roomy = ran.filter((r) => !r.tight);
  const ok = roomy.length ? roomy : ran;
  if (!ok.length) return null;
  const fastest = Math.max(...ok.map((r) => r.tps));
  return ok.filter((r) => r.tps >= fastest * slack).sort((a, b) => (roomy.length ? b.ctx - a.ctx : a.ctx - b.ctx))[0];
}

/** What LM Studio's estimate may reach when no model is loaded (see vramBudgetGB). */
export const tuneBudgetGB = (gpu) => (gpu ? gpu.vramTotalGB * VRAM_USABLE_FREE - gpu.vramUsedGB : Infinity);

export const MIN_CTX = 1024;

/** "4096,8192" to numbers, or an error that says what is wrong. */
export function parseContexts(text) {
  const list = (text ?? '').split(',').map((s) => s.trim());
  if (list.some((s) => !/^\d+$/.test(s) || Number(s) < MIN_CTX)) {
    throw new Error(`--ctx needs context lengths of at least ${MIN_CTX}, for example: --ctx 4096,8192`);
  }
  return [...new Set(list.map(Number))];
}

export const TUNE_DEPTH = 3000; // tokens of prompt: fits every context on the ladder, and fills enough to matter

/**
 * LM Studio only for now: load the model at each context length (full GPU offload), measure it with
 * a ~3,000-token prompt, and recommend one. Whatever was loaded before is loaded again afterwards.
 */
export async function tune({ model, contexts, log = () => {} } = {}) {
  if (!lmstudio.hasCli()) throw new Error('tune needs the LM Studio command line ("lms"). Ollama support is planned.');
  if (!(await lmstudio.serverUp())) throw new Error(SERVER_OFF);
  const running = engines();
  const before = lmstudio.loaded().map((m) => ({ ...m, share: engineFor(running, m)?.share }));
  const downloaded = lmstudio.downloaded();
  const key = model || before[0]?.key || (downloaded.length === 1 ? downloaded[0].key : null);
  if (!key) throw new Error('Say which model to tune: llm-doctor tune <model-key>  (see "lms ls")');
  const info = downloaded.find((m) => m.key === key);
  if (!info) throw new Error(`LM Studio has no downloaded model called "${key}" (see "lms ls").`);

  const tooLong = contexts?.find((c) => info.maxCtx && c > info.maxCtx);
  if (tooLong) throw new Error(`${key} supports at most ${info.maxCtx} tokens of context, not ${tooLong}.`);

  if (onBattery()) log(ON_BATTERY);
  const results = [];
  try {
    for (const m of before) lmstudio.unload(m.id);
    const budget = tuneBudgetGB(readGpu()); // with no LLM loaded, the VRAM in use belongs to others
    const ladder = contexts || CTX_LADDER.filter((c) => c >= 4096 && c <= 32768 && c <= (info.maxCtx || Infinity));
    const plan = [];
    for (const ctx of ladder) {
      const est = lmstudio.estimate(key, ctx);
      if (est && est.gpuGB > budget * FAR_OVER) {
        log(`Skipping ${ctx} tokens: LM Studio expects ${gb(est.gpuGB)}, about ${gb(budget)} of VRAM is free.`);
        results.push({ ctx, estGB: est.gpuGB, tight: true, skipped: true });
        continue;
      }
      plan.push({ ctx, estGB: est?.gpuGB, tight: !!est && est.gpuGB > budget });
    }
    for (const p of plan) {
      log(`Loading ${key} with ${p.ctx} tokens of context${p.tight ? ' (a tight fit)' : ''}...`);
      try {
        lmstudio.load(key, { ctx: p.ctx, id: 'llm-doctor-tune' });
        const r = await measure(lmstudio, 'llm-doctor-tune', { makePrompt: (i) => longPrompt(Math.min(TUNE_DEPTH, p.ctx - 600), `${p.ctx}-${i}-${Date.now()}`) });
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
      // The same GPU share as before; when it could not be read, LM Studio chooses.
      try { lmstudio.load(m.key, { ctx: m.ctx, id: m.id, parallel: m.parallel, gpu: gpuRatio(m.share) }); } catch { log(`Could not load ${m.key} again.`); }
    }
  }
  results.sort((a, b) => a.ctx - b.ctx);
  const best = pickBest(results);
  return { key, depth: TUNE_DEPTH, results, best, command: best ? `lms load ${key} -c ${best.ctx} --gpu max` : null };
}
