// Gather a snapshot (the only part that touches the machine), then hand it to the rules.
import { snapshotSystem, processVramGB } from './system.mjs';
import { lmstudio, ollama, llamacpp } from './runtimes.mjs';
import { enginesAsync, engineFor, fileFacts, gpuRatio, llamaServerUrl } from './engine.mjs';
import { ollamaTruncations } from './ollama-log.mjs';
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

const normPath = (p) => (p || '').replace(/\\/g, '/').toLowerCase();
/** Ollama runs llama-server too. Its models are already known from its own API, so they are not counted again. */
const isOllamaPath = (p) => /\/blobs\/sha256-[0-9a-f]+$/.test(normPath(p));

/**
 * Partition unmatched `llama-server` processes into standalone `llamacpp` servers vs LM Studio orphans.
 * Only an engine LM Studio started itself can be its orphan: people also point their own llama-server at
 * a model in LM Studio's folder, and `fix` stops orphans. For the same reason nothing is an orphan when
 * LM Studio did not say what is loaded (`listed` is false).
 */
export async function classifyExtraEngines(running, loadedLm, hasLmCli, { getProcessVram = processVramGB, listed = true } = {}) {
  const matchedPids = new Set();
  for (const m of loadedLm) {
    const e = engineFor(running, m);
    if (e) matchedPids.add(e.pid);
  }
  const standalone = [];
  const orphans = [];
  for (let e of running) {
    if (matchedPids.has(e.pid) || isOllamaPath(e.path)) continue;
    if (loadedLm.some((m) => m.path && normPath(e.path).endsWith(normPath(m.path)))) continue;
    if (hasLmCli && e.fromLmStudio) {
      if (listed) orphans.push({ pid: e.pid, path: e.path, vramGB: getProcessVram(e.pid) });
      continue;
    }
    const baseUrl = llamaServerUrl(e);
    if (await llamacpp.serverUp(baseUrl)) {
      if (!e.path || !e.ctx) {
        const props = await llamacpp.props(baseUrl);
        if (!e.path && props.path) e = { ...e, path: props.path, ...fileFacts({ ...e, path: props.path }) };
        if (!e.ctx && props.ctx) e = { ...e, ctx: props.ctx };
      }
      const vram = getProcessVram(e.pid) ?? (e.share && e.sizeGB ? (e.sizeGB * e.share.percent) / 100 : e.sizeGB);
      standalone.push({
        runtime: 'llamacpp',
        key: e.name,
        id: e.alias || e.name,
        path: e.path,
        baseUrl,
        ctx: e.ctx,
        sizeGB: e.sizeGB,
        share: e.share,
        locked: e.locked,
        loadMode: e.loadMode,
        ...(e.flashAttn !== undefined ? { flashAttn: e.flashAttn } : {}),
        ...(e.kvTypeK ? { kvTypeK: e.kvTypeK } : {}),
        ...(e.kvTypeV ? { kvTypeV: e.kvTypeV } : {}),
        ...(e.kvOffload === false ? { kvOffload: false } : {}),
        heldGB: vram,
      });
    }
  }
  return { standalone, orphans };
}

export async function snapshot() {
  const [sys, lm, ollamaUp, running] = await Promise.all([
    snapshotSystem(), lmstudio.status(), ollama.serverUp(), enginesAsync()]);
  const loadedLm = lm.loaded;
  const runtimes = {
    lmstudio: { cli: lm.cli, server: lm.server },
    ollama: { server: ollamaUp },
    llamacpp: { server: false },
  };
  const models = [];

  for (const m of loadedLm) {
    const e = engineFor(running, m);
    const share = e?.share ?? null;
    const est = lmstudio.estimate(m.key, m.ctx);
    // For a split model the estimate is too low: the engine holds 1.3 GB of VRAM with no layer on the GPU.
    const heldGB = isSplit({ share })
      ? processVramGB(e.pid) ?? lmstudio.estimate(m.key, m.ctx, gpuRatio(share))?.gpuGB
      : est?.gpuGB;
    models.push({
      ...m,
      share,
      locked: e?.locked,
      loadMode: e?.loadMode,
      ...(e?.flashAttn !== undefined ? { flashAttn: e.flashAttn } : {}),
      ...(e?.kvTypeK ? { kvTypeK: e.kvTypeK } : {}),
      ...(e?.kvTypeV ? { kvTypeV: e.kvTypeV } : {}),
      ...(e?.kvOffload === false ? { kvOffload: false } : {}),
      ...(e?.kvUnified !== undefined ? { kvUnified: e.kvUnified } : {}),
      est,
      heldGB,
    });
  }

  const { standalone, orphans: orphanEngines } = await classifyExtraEngines(running, loadedLm, runtimes.lmstudio.cli, { listed: lm.listed });
  if (standalone.length) {
    runtimes.llamacpp.server = true;
    models.push(...standalone);
  }

  if (runtimes.ollama.server) models.push(...(await ollama.loaded()));
  const truncations = runtimes.ollama.server && ollama.isLocal() ? await ollamaTruncations() : null;
  const snap = { ...sys, runtimes, models, ...(truncations ? { truncations } : {}), ...(orphanEngines.length ? { orphanEngines } : {}) };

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
