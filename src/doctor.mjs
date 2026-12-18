// Gather a snapshot (the only part that touches the machine), then hand it to the rules.
import { snapshotSystem } from './system.mjs';
import { lmstudio, ollama } from './runtimes.mjs';
import { diagnose, vramBudgetGB } from './rules.mjs';

export const CTX_LADDER = [2048, 4096, 8192, 16384, 32768, 65536, 131072];

/** The longest context on the ladder whose estimate fits in `budgetGB`, or null. */
export function largestFittingCtx(estimate, maxCtx, budgetGB) {
  let best = null;
  for (const ctx of CTX_LADDER) {
    if (maxCtx && ctx > maxCtx) break;
    const e = estimate(ctx);
    if (!e || e.gpuGB > budgetGB) break;
    best = ctx;
  }
  return best;
}

export async function snapshot() {
  const sys = snapshotSystem();
  const runtimes = {
    lmstudio: { cli: lmstudio.hasCli(), server: await lmstudio.serverUp() },
    ollama: { server: await ollama.serverUp() },
  };
  const models = [];
  if (runtimes.lmstudio.cli) {
    for (const m of lmstudio.loaded()) models.push({ ...m, est: lmstudio.estimate(m.key, m.ctx) });
  }
  if (runtimes.ollama.server) models.push(...(await ollama.loaded()));
  const snap = { ...sys, runtimes, models };

  // Only for models that do not fit: find the context that would.
  if (snap.gpu) {
    const budget = vramBudgetGB(snap);
    for (const m of models) {
      if (m.runtime === 'lmstudio' && m.est && m.est.gpuGB > budget) {
        m.fitCtx = largestFittingCtx((c) => lmstudio.estimate(m.key, c), m.maxCtx, budget);
      }
    }
  }
  return snap;
}

export async function doctor() {
  const snap = await snapshot();
  return { snap, findings: diagnose(snap) };
}
