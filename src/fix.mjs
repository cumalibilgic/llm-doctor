// Plan and apply safe, reversible runtime fixes discovered by doctor().
import { createInterface } from 'node:readline/promises';
import { lmstudio, ollama } from './runtimes.mjs';
import { isSplit, vramBudgetGB, VRAM_USABLE } from './rules.mjs';

/** Build runnable fix actions from a system/model snapshot without side effects. */
export function planFixes(snap) {
  const actions = [];

  for (const o of snap.orphanEngines || []) {
    actions.push({
      kind: 'kill-orphan',
      pid: o.pid,
      reason: `Stop unloaded llama-server process (PID ${o.pid})`,
      command: snap.platform === 'win32' ? `Stop-Process -Id ${o.pid}` : `kill ${o.pid}`,
    });
  }

  for (const m of snap.models || []) {
    if (m.runtime === 'lmstudio') {
      const budget = snap.gpu ? vramBudgetGB(snap, m) : Infinity;
      const fitsAtCurrent = !snap.gpu || !m.est || m.est.gpuGB <= budget;
      const targetCtx = fitsAtCurrent ? m.ctx : m.fitCtx;
      const split = isSplit(m);
      const parallelTooHigh = m.parallel > 1;

      if ((split || !fitsAtCurrent) && targetCtx) {
        const dropParallel = parallelTooHigh ? 1 : undefined;
        actions.push({
          kind: 'lms-reload',
          key: m.key,
          id: m.id,
          ctx: targetCtx,
          gpu: 'max',
          ...(dropParallel ? { parallel: dropParallel } : {}),
          reason: split
            ? `Put all layers of ${m.key} on the GPU (${targetCtx} ctx)`
            : `Reload ${m.key} at ${targetCtx} ctx so it fits in VRAM`,
          command: `lms load ${m.key} -c ${targetCtx}${dropParallel ? ' --parallel 1' : ''} --gpu max`,
        });
      } else if (parallelTooHigh && m.ctx) {
        actions.push({
          kind: 'lms-reload',
          key: m.key,
          id: m.id,
          ctx: m.ctx,
          gpu: 'max',
          parallel: 1,
          reason: `Reduce parallel slots of ${m.key} from ${m.parallel} to 1 to free KV cache VRAM`,
          command: `lms load ${m.key} -c ${m.ctx} --parallel 1 --gpu max`,
        });
      }
    } else if (m.runtime === 'ollama' && m.gpuPercent < 100 && snap.gpu?.vendor === 'nvidia') {
      const room = snap.gpu.vramTotalGB * VRAM_USABLE - snap.gpu.vramUsedGB + (m.vramGB || 0);
      if (m.sizeGB <= room) {
        actions.push({
          kind: 'ollama-reload',
          key: m.key,
          id: m.id,
          ctx: m.ctx,
          reason: `Reload ${m.key} in Ollama so it uses free VRAM`,
          command: `ollama stop ${m.key}`,
        });
      }
    }
  }

  return actions;
}

async function promptConfirm(question) {
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  try {
    const ans = await rl.question(`${question} [y/N] `);
    return /^y(es)?$/i.test(ans.trim());
  } finally {
    rl.close();
  }
}

/** Execute planned actions, prompting per action unless `yes` is true. */
export async function applyFixes(actions, {
  yes = false,
  confirm = promptConfirm,
  log = () => {},
  kill = (pid) => process.kill(pid),
  lms = lmstudio,
  ol = ollama,
} = {}) {
  const applied = [];
  for (const a of actions) {
    const ok = yes || (await confirm(`Apply: ${a.reason}\n  → ${a.command}\nProceed?`));
    if (!ok) {
      applied.push({ ...a, status: 'skipped' });
      continue;
    }
    try {
      log(`Running: ${a.command}`);
      if (a.kind === 'kill-orphan') {
        kill(a.pid);
      } else if (a.kind === 'lms-reload') {
        if (a.id) lms.unload(a.id);
        lms.load(a.key, { ctx: a.ctx, gpu: a.gpu, id: a.id || a.key, parallel: a.parallel });
      } else if (a.kind === 'ollama-reload') {
        await ol.unload(a.id || a.key);
        await ol.load(a.key, { ctx: a.ctx });
      }
      applied.push({ ...a, status: 'applied' });
    } catch (e) {
      applied.push({ ...a, status: 'failed', error: e.message });
    }
  }
  return applied;
}
