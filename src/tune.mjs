// bench: how fast is what is loaded now. tune: try several settings for one model and keep the best.
import { lmstudio, ollama, llamacpp, longPrompt, sameLoad, keepAlive, BENCH_PROMPT } from './runtimes.mjs';
import { gpu as readGpu, nvidiaGpus, onBattery, watchGpu } from './system.mjs';
import { median, gb } from './util.mjs';
import { engines, engineFor, gpuRatio, isMoeFile } from './engine.mjs';
import { judgeSpeed } from './speed.mjs';
import { FAR_OVER, VRAM_USABLE_FREE } from './rules.mjs';
import { CTX_LADDER, classifyExtraEngines } from './doctor.mjs';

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
  const promptSpeeds = results.map((r) => r.promptTps).filter(Number.isFinite);
  return {
    tps: median(tps),
    tpsMin: Math.min(...tps),
    tpsMax: Math.max(...tps),
    ttft: median(results.map((r) => r.ttft)),
    ...(promptSpeeds.length ? { promptTps: median(promptSpeeds) } : {}),
    gpuLoad,
  };
}

const SERVER_OFF = 'The LM Studio server is off. Start it, then try again: lms server start';

const ON_BATTERY = 'On battery: the graphics card gets less power, so these speeds are lower than plugged in.';

export async function bench({ log = () => {} } = {}) {
  const out = [];
  const battery = onBattery();
  if (battery) log(ON_BATTERY);
  const gpu = readGpu(), gpuCount = nvidiaGpus().gpus.length || 1;
  const judged = (r, model) => {
    const speed = judgeSpeed({ tps: r.tps, gpu, gpuCount, onBattery: !!battery, tempC: r.gpuLoad?.tempC ?? null, ...model });
    return speed ? { ...r, speed } : r;
  };
  // The size of the weights alone: LM Studio's own number includes the image part of vision models.
  const weightsOf = (e) => (e ? { weightsGB: e.sizeGB, moe: isMoeFile(e.path), gpuPercent: e.share?.percent ?? null } : {});
  const hasLm = lmstudio.hasCli();
  const running = engines();
  const loadedLm = hasLm ? lmstudio.loaded() : [];
  if (hasLm) {
    if (loadedLm.length && !(await lmstudio.serverUp())) throw new Error(SERVER_OFF);
    for (const m of loadedLm) {
      log(`Measuring ${m.key} in LM Studio...`);
      out.push(judged({ runtime: 'LM Studio', model: m.key, ctx: m.ctx, onBattery: battery, ...(await measure(lmstudio, m.id)) }, weightsOf(engineFor(running, m))));
    }
  }
  const { standalone } = await classifyExtraEngines(running, loadedLm, hasLm);
  for (const m of standalone) {
    log(`Measuring ${m.key} in llama-server...`);
    out.push(judged({ runtime: 'llama-server', model: m.key, ctx: m.ctx, onBattery: battery, ...(await measure(llamacpp, m)) }, weightsOf(m)));
  }
  if (await ollama.serverUp()) {
    for (const m of await ollama.loaded()) {
      log(`Measuring ${m.key} in Ollama...`);
      const speed = await measure(ollama, m);
      const after = (await ollama.loaded()).find((x) => x.id === m.id);
      if (!sameLoad(m, after)) {
        throw new Error(`Ollama loaded ${m.key} again with other settings while it was measured, so the result would be wrong. Load the model the way you use it, then try again.`);
      }
      out.push(judged({ runtime: 'Ollama', model: m.key, ctx: m.ctx, gpuPercent: m.gpuPercent, onBattery: battery, ...speed },
        { ...(await ollama.weights(m.key)), gpuPercent: m.gpuPercent }));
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

/** The context lengths to try for a model that supports up to `maxCtx`. */
export function ladderFor(key, contexts, maxCtx) {
  const tooLong = contexts?.find((c) => maxCtx && c > maxCtx);
  if (tooLong) throw new Error(`${key} supports at most ${maxCtx} tokens of context, not ${tooLong}.`);
  if (contexts) return [...contexts].sort((a, b) => a - b);
  const ladder = CTX_LADDER.filter((c) => c >= 4096 && c <= 32768 && c <= (maxCtx || Infinity));
  return ladder.length ? ladder : [maxCtx];
}

/**
 * Which model to tune, and in which runtime: the one asked for, else the loaded one, else the only
 * one there is. Each runtime is { loaded, downloaded }, both lists of { key }.
 */
export function chooseModel(wanted, { lmstudio: lm, ollama: ol }) {
  const has = (rt, key) => rt?.downloaded.some((m) => m.key === key);
  if (wanted) {
    if (has(lm, wanted)) return { runtime: 'lmstudio', key: wanted };
    const name = [wanted, `${wanted}:latest`].find((k) => has(ol, k)); // Ollama's own short form
    if (name) return { runtime: 'ollama', key: name };
    throw new Error(`No downloaded model is called "${wanted}" (see "lms ls" or "ollama list").`);
  }
  if (lm?.loaded.length) return { runtime: 'lmstudio', key: lm.loaded[0].key };
  if (ol?.loaded.length) return { runtime: 'ollama', key: ol.loaded[0].key };
  const all = [...(lm?.downloaded || []).map((m) => ({ runtime: 'lmstudio', key: m.key })), ...(ol?.downloaded || []).map((m) => ({ runtime: 'ollama', key: m.key }))];
  if (all.length === 1) return all[0];
  throw new Error('Say which model to tune: llm-doctor tune <model>  (see "lms ls" or "ollama list")');
}

/**
 * Load the model at each context length, measure it with a ~3,000-token prompt, and recommend one.
 * Whatever the runtime had loaded before is loaded again afterwards.
 * `machine` is what tune asks about the computer itself; tests answer for it.
 */
export async function tune({ model, contexts, log = () => {}, machine = { gpu: readGpu, engines, onBattery } } = {}) {
  const runtimes = {
    lmstudio: lmstudio.hasCli() ? { loaded: lmstudio.loaded(), downloaded: lmstudio.downloaded() } : null,
    ollama: (await ollama.serverUp()) ? { loaded: await ollama.loaded(), downloaded: await ollama.downloaded() } : null,
  };
  if (!runtimes.lmstudio && !runtimes.ollama) throw new Error('tune needs LM Studio (its "lms" command) or a running Ollama.');
  const { runtime, key } = chooseModel(model, runtimes);
  const [name, other] = runtime === 'ollama' ? ['Ollama', runtimes.lmstudio] : ['LM Studio', runtimes.ollama];
  if (other?.loaded.length) log(`${runtime === 'ollama' ? 'LM Studio' : 'Ollama'} has ${other.loaded[0].key} loaded as well. If this one does not fit, unload that one and try again.`);
  if (machine.onBattery()) log(ON_BATTERY);
  const { loaded, downloaded } = runtimes[runtime];
  const results = runtime === 'ollama'
    ? await tuneOllama({ key, contexts, before: loaded, log })
    : await tuneLmstudio({ key, contexts, before: loaded, info: downloaded.find((m) => m.key === key), log, machine });
  results.sort((a, b) => a.ctx - b.ctx);
  const best = pickBest(results);
  return { runtime: name, key, depth: TUNE_DEPTH, results, best, command: best && runtime === 'lmstudio' ? `lms load ${key} -c ${best.ctx} --gpu max` : null };
}

const promptFor = (ctx) => ({ makePrompt: (i) => longPrompt(Math.min(TUNE_DEPTH, ctx - 600), `${ctx}-${i}-${Date.now()}`) });
const speedLine = (r) => `  ${r.tps.toFixed(1)} tokens/s, first token after ${r.ttft.toFixed(2)} s`;

function watchInterrupt(log) {
  let aborted = false;
  const onSigint = () => {
    aborted = true;
    log('\nInterrupted: restoring previously loaded models (press Ctrl+C again to quit immediately)...');
  };
  process.once('SIGINT', onSigint);
  return { isAborted: () => aborted, dispose: () => process.off('SIGINT', onSigint) };
}

/**
 * Ollama gives no estimate, but says how much of a loaded model is on the GPU. Once part of it has
 * to move to the CPU, a longer context only moves more, so the ladder stops there.
 */
async function tuneOllama({ key, contexts, before, log }) {
  const ladder = ladderFor(key, contexts, await ollama.maxCtx(key));
  const results = [];
  const sig = watchInterrupt(log);
  let split = false;
  try {
    for (const m of before) await ollama.unload(m.id);
    for (const ctx of ladder) {
      if (sig.isAborted()) break;
      if (split && !contexts) {
        results.push({ ctx, tight: true, skipped: true });
        continue;
      }
      log(`Loading ${key} with ${ctx} tokens of context...`);
      try {
        const m = await ollama.load(key, { ctx });
        if (m.ctx !== ctx) throw new Error(`Ollama loaded it with ${m.ctx} tokens of context instead`);
        split = m.gpuPercent > 0 && m.gpuPercent < 100;
        const r = await measure(ollama, m, promptFor(ctx));
        if (!sameLoad(m, (await ollama.loaded()).find((x) => x.id === key))) throw new Error('Ollama loaded it again with other settings meanwhile');
        results.push({ ctx, gpuPercent: m.gpuPercent, tight: split, ...r });
        log(`${speedLine(r)}${split ? `, ${100 - m.gpuPercent}% of it on the CPU` : ''}`);
      } catch (e) {
        results.push({ ctx, error: e.message.split('\n')[0] });
        log(`  failed: ${e.message.split('\n')[0]}`);
      }
    }
  } finally {
    sig.dispose();
    await ollama.unload(key);
    for (const m of before) {
      try {
        const now = await ollama.load(m.id, { ctx: m.ctx, keep: keepAlive(m.expiresAt) });
        if (!sameLoad(m, now)) log(`${m.key} is loaded again, but ${now.gpuPercent}% of it is on the GPU now; it was ${m.gpuPercent}%.`);
      } catch { log(`Could not load ${m.key} again.`); }
    }
  }
  return results;
}

async function tuneLmstudio({ key, contexts, before: loaded, info, log, machine }) {
  if (!(await lmstudio.serverUp())) throw new Error(SERVER_OFF);
  const running = machine.engines();
  const before = loaded.map((m) => ({ ...m, share: engineFor(running, m)?.share }));
  const ladder = ladderFor(key, contexts, info?.maxCtx);
  const results = [];
  const sig = watchInterrupt(log);
  try {
    for (const m of before) lmstudio.unload(m.id);
    const budget = tuneBudgetGB(machine.gpu()); // with no LLM loaded, the VRAM in use belongs to others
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
      if (sig.isAborted()) break;
      log(`Loading ${key} with ${p.ctx} tokens of context${p.tight ? ' (a tight fit)' : ''}...`);
      try {
        lmstudio.load(key, { ctx: p.ctx, id: 'llm-doctor-tune' });
        const r = await measure(lmstudio, 'llm-doctor-tune', promptFor(p.ctx));
        results.push({ ...p, ...r });
        log(speedLine(r));
      } catch (e) {
        results.push({ ...p, error: e.message.split('\n')[0] });
        log(`  failed: ${e.message.split('\n')[0]}`);
      } finally {
        lmstudio.unload('llm-doctor-tune');
      }
    }
  } finally {
    sig.dispose();
    for (const m of before) {
      // The same GPU share as before; when it could not be read, LM Studio chooses.
      try { lmstudio.load(m.key, { ctx: m.ctx, id: m.id, parallel: m.parallel, gpu: gpuRatio(m.share) }); } catch { log(`Could not load ${m.key} again.`); }
    }
  }
  return results;
}
