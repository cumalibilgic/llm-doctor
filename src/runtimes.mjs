// Adapters for the local runtimes. Each one answers: is it running, what is loaded and how,
// and how fast does it generate.
import { run, runOrThrow, getJSON, parseNum } from './util.mjs';

const BENCH_PROMPT = 'Explain how a hash map works, step by step, with a short JavaScript example.';

/**
 * A prompt of roughly `tokens` tokens (about 21 per line), for measuring with a context that is
 * actually in use: with a short prompt, every context length looks equally fast. `salt` goes first
 * so the runtime cannot reuse a cached prefix from the previous run.
 */
export function longPrompt(tokens, salt = Date.now()) {
  const lines = Math.max(1, Math.round(tokens / 21));
  const body = Array.from({ length: lines }, (_, i) => `Item ${i}: the quick brown fox jumps over the lazy dog near river ${i % 17}.`).join('\n');
  return `Run ${salt}.\n${body}\n\nIn two paragraphs, summarise what the list above contains.`;
}

// ---------- LM Studio ----------

export const lmstudio = {
  name: 'LM Studio',
  base: process.env.LMSTUDIO_URL || 'http://localhost:1234',

  hasCli() {
    return run('lms', ['version'], { timeout: 15_000 }) != null;
  },

  async serverUp() {
    return (await getJSON(`${this.base}/api/v0/models`)) != null;
  },

  /** Loaded models with their load settings, from `lms ps --json`. */
  loaded() {
    const out = run('lms', ['ps', '--json'], { timeout: 30_000 });
    if (!out) return [];
    let list;
    try { list = JSON.parse(out.slice(out.indexOf('['))); } catch { return []; }
    return list.filter((m) => m.type === 'llm').map((m) => ({
      runtime: 'lmstudio',
      key: m.modelKey,
      id: m.identifier,
      path: m.path,
      quant: m.quantization?.name,
      sizeGB: m.sizeBytes / 2 ** 30,
      ctx: m.contextLength,
      maxCtx: m.maxContextLength,
      parallel: m.parallel,
      vision: !!m.vision,
    }));
  },

  /** Downloaded LLMs, from `lms ls --json`. */
  downloaded() {
    const out = run('lms', ['ls', '--json'], { timeout: 30_000 });
    if (!out) return [];
    try {
      return JSON.parse(out.slice(out.indexOf('['))).filter((m) => m.type === 'llm')
        .map((m) => ({ key: m.modelKey, maxCtx: m.maxContextLength, sizeGB: m.sizeBytes / 2 ** 30 }));
    } catch { return []; }
  },

  /** LM Studio's own memory estimate for a load, without loading. */
  estimate(key, ctx, gpu = 'max') {
    const out = run('lms', ['load', key, '--estimate-only', '-y', '-c', String(ctx), '--gpu', gpu], { timeout: 60_000, withStderr: true });
    if (!out) return null;
    const num = (label) => parseNum(out.match(new RegExp(`${label}:\\s*([\\d.,]+)\\s*GiB`))?.[1]);
    const gpuGB = num('Estimated GPU Memory');
    const totalGB = num('Estimated Total Memory');
    return Number.isFinite(totalGB) ? { gpuGB: Number.isFinite(gpuGB) ? gpuGB : 0, totalGB } : null;
  },

  load(key, { ctx, gpu = 'max', id = 'llm-doctor', parallel } = {}) {
    const args = ['load', key, '-y', '--identifier', id];
    if (gpu) args.push('--gpu', gpu); // null: let LM Studio choose, as it did before we touched it
    if (ctx) args.push('-c', String(ctx));
    if (parallel) args.push('--parallel', String(parallel));
    runOrThrow('lms', args);
  },

  unload(id) {
    run('lms', ['unload', id], { timeout: 60_000 });
  },

  async bench(id, maxTokens = 256, prompt = BENCH_PROMPT) {
    const res = await getJSON(`${this.base}/api/v0/chat/completions`, {
      method: 'POST', timeout: 600_000,
      body: { model: id, max_tokens: maxTokens, temperature: 0, stream: false,
        messages: [{ role: 'user', content: prompt }] },
    });
    if (!res?.stats) throw new Error(`LM Studio did not answer the benchmark request for "${id}".`);
    return { tps: res.stats.tokens_per_second, ttft: res.stats.time_to_first_token, tokens: res.usage?.completion_tokens };
  },
};

// ---------- Ollama ----------

export const ollama = {
  name: 'Ollama',
  base: process.env.OLLAMA_HOST ? `http://${process.env.OLLAMA_HOST.replace(/^https?:\/\//, '')}` : 'http://localhost:11434',

  async serverUp() {
    return (await getJSON(`${this.base}/api/version`)) != null;
  },

  /** `size_vram` below `size` means part of the model runs on the CPU. */
  async loaded() {
    const ps = await getJSON(`${this.base}/api/ps`);
    return (ps?.models || []).map((m) => ({
      runtime: 'ollama',
      key: m.name,
      id: m.name,
      quant: m.details?.quantization_level,
      sizeGB: m.size / 2 ** 30,
      vramGB: m.size_vram / 2 ** 30,
      gpuPercent: m.size ? Math.round((100 * m.size_vram) / m.size) : 0,
      ctx: m.context_length,
    }));
  },

  async bench(id, maxTokens = 256, prompt = BENCH_PROMPT) {
    const res = await getJSON(`${this.base}/api/generate`, {
      method: 'POST', timeout: 600_000,
      body: { model: id, prompt, stream: false, options: { num_predict: maxTokens, temperature: 0 } },
    });
    if (!res?.eval_count) throw new Error(`Ollama did not answer the benchmark request for "${id}".`);
    return {
      tps: res.eval_count / (res.eval_duration / 1e9),
      ttft: ((res.load_duration || 0) + (res.prompt_eval_duration || 0)) / 1e9,
      tokens: res.eval_count,
    };
  },
};
