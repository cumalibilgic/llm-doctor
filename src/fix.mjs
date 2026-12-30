// Plan and apply safe, reversible runtime fixes discovered by doctor().
import { createInterface } from 'node:readline/promises';
import { lmstudio, ollama } from './runtimes.mjs';
import { gpuRatio } from './engine.mjs';
import { isSplit, vramBudgetGB, FAR_OVER, VRAM_USABLE } from './rules.mjs';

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
      // A tight fit runs at full speed in short chats, so a shorter context is the user's choice, not a fix.
      const farOver = !fitsAtCurrent && m.est.gpuGB > budget * FAR_OVER;

      if ((split || farOver) && targetCtx) {
        actions.push({
          kind: 'lms-reload',
          key: m.key,
          id: m.id,
          ctx: targetCtx,
          gpu: 'max',
          before: { ctx: m.ctx, gpu: gpuRatio(m.share) },
          ...(m.parallel ? { parallel: m.parallel } : {}), // keep the user's own setting
          reason: split
            ? `Put all layers of ${m.key} on the GPU (${targetCtx} ctx)`
            : `Reload ${m.key} at ${targetCtx} ctx so it fits in VRAM`,
          command: `lms load ${m.key} -c ${targetCtx}${m.parallel ? ` --parallel ${m.parallel}` : ''} --gpu max`,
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

/** Load the model with its new settings. If that fails, load it the way it was, so that the user is not left without it. */
function reloadLmstudio(lms, { key, id = key, ctx, gpu, parallel, before }) {
  try {
    lms.load(key, { ctx, gpu, id, parallel });
  } catch (e) {
    if (!before) throw e;
    try { lms.load(key, { ...before, id, parallel }); } catch {
      throw new Error(`${e.message}\nIt could not be loaded with its old settings either, so it is not loaded now.`);
    }
    throw new Error(`${e.message}\nIt is loaded with its old settings again.`);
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
        reloadLmstudio(lms, a);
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
