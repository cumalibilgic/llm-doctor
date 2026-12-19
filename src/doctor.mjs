// Gather a snapshot (the only part that touches the machine), then hand it to the rules.
import { snapshotSystem, processVramGB } from './system.mjs';
import { lmstudio, ollama } from './runtimes.mjs';
import { engines, engineFor, gpuRatio } from './engine.mjs';
import { diagnose, vramBudgetGB, isSplit } from './rules.mjs';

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
    const loaded = lmstudio.loaded();
    const running = loaded.length ? engines() : [];
    for (const m of loaded) {
      const e = engineFor(running, m);
      const share = e?.share ?? null;
      const est = lmstudio.estimate(m.key, m.ctx);
      // For a split model the estimate is too low: the engine holds 1.3 GB of VRAM with no layer on the GPU.
      const heldGB = isSplit({ share })
        ? processVramGB(e.pid) ?? lmstudio.estimate(m.key, m.ctx, gpuRatio(share))?.gpuGB
        : est?.gpuGB;
      models.push({ ...m, share, locked: e?.locked, loadMode: e?.loadMode, est, heldGB });
    }
  }
  if (runtimes.ollama.server) models.push(...(await ollama.loaded()));
  const snap = { ...sys, runtimes, models };

  // Only for models that do not fit: find the context that would.
  if (snap.gpu) {
    for (const m of models) {
      const budget = vramBudgetGB(snap, m);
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
