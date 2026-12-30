// Adapters for the local runtimes. Each one answers: is it running, what is loaded and how,
// and how fast does it generate.
import { run, runAsync, runOrThrow, getJSON, parseNum } from './util.mjs';

export const BENCH_PROMPT = 'Explain how a hash map works, step by step, with a short JavaScript example.';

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
  base: process.env.LMSTUDIO_URL || 'http://127.0.0.1:1234',

  hasCli() {
    return run('lms', ['version'], { timeout: 15_000 }) != null;
  },

  async serverUp() {
    if ((await getJSON(`${this.base}/api/v0/models`, { timeout: 5000 })) != null) return true;
    await new Promise((r) => setTimeout(r, 200));
    return (await getJSON(`${this.base}/api/v0/models`, { timeout: 5000 })) != null;
  },

  /** Loaded models with their load settings, from `lms ps --json`. */
  loaded() {
    return this.parseLoaded(run('lms', ['ps', '--json'], { timeout: 30_000 }));
  },

  /** hasCli(), serverUp() and loaded() at the same time. `listed` is false when the loaded models could not be read. */
  async status() {
    const [version, server, ps] = await Promise.all([
      runAsync('lms', ['version'], { timeout: 15_000 }), this.serverUp(), runAsync('lms', ['ps', '--json'], { timeout: 30_000 })]);
    const cli = version != null;
    return { cli, server, listed: ps != null, loaded: cli ? this.parseLoaded(ps) : [] };
  },

  parseLoaded(out) {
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
    const promptTps = res.usage?.prompt_tokens && res.stats.time_to_first_token > 0
      ? res.usage.prompt_tokens / res.stats.time_to_first_token
      : null;
    return { tps: res.stats.tokens_per_second, ttft: res.stats.time_to_first_token, tokens: res.usage?.completion_tokens, ...(promptTps ? { promptTps } : {}) };
  },
};

// ---------- Ollama ----------

/**
 * The address to reach Ollama at, from OLLAMA_HOST. It follows Ollama's own rules: the port is 11434
 * unless a scheme is given, and a server listening on every address (0.0.0.0) is reached locally.
 */
export function ollamaUrl(host) {
  const m = (host || '').trim().match(/^(?:(https?):\/\/)?(\[[^\]]*\]|[^:/]*)(?::(\d+))?(\/.*)?$/i);
  if (!m) return 'http://127.0.0.1:11434';
  const scheme = (m[1] || 'http').toLowerCase();
  const name = ['', '0.0.0.0', '[::]'].includes(m[2]) ? '127.0.0.1' : m[2];
  const port = m[3] || (!m[1] ? 11434 : scheme === 'https' ? 443 : 80);
  return `${scheme}://${name}:${port}${(m[4] || '').replace(/\/+$/, '')}`;
}

/** What is left of a model's time in memory, so that measuring does not shorten it. Below 0: forever. */
export function keepAlive(expiresAt, now = Date.now()) {
  const left = Math.ceil((Date.parse(expiresAt) - now) / 1000);
  if (!Number.isFinite(left)) return undefined;
  return left > 10 * 365 * 86400 ? -1 : Math.max(300, left);
}

/** Whether Ollama still has the model loaded the way it was. */
export const sameLoad = (a, b) => !!b && a.ctx === b.ctx && a.gpuPercent === b.gpuPercent;

export const ollama = {
  name: 'Ollama',
  base: ollamaUrl(process.env.OLLAMA_HOST),

  async serverUp() {
    return (await getJSON(`${this.base}/api/version`)) != null;
  },

  /** Whether the server is on this machine, so that its log is too. */
  isLocal() {
    return ['127.0.0.1', 'localhost', '[::1]'].includes(new URL(this.base).hostname);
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
      expiresAt: m.expires_at,
    }));
  },

  /** Downloaded models. */
  async downloaded() {
    return ((await getJSON(`${this.base}/api/tags`))?.models || []).map((m) => ({ key: m.name, sizeGB: m.size / 2 ** 30 }));
  },

  /** What the speed depends on: the size of the weights on disk, and whether each token reads all of them. */
  async weights(key) {
    const info = (await getJSON(`${this.base}/api/show`, { method: 'POST', body: { model: key }, timeout: 30_000 }))?.model_info;
    const weightsGB = (await this.downloaded()).find((m) => m.key === key)?.sizeGB;
    if (!info || !weightsGB) return {};
    return { weightsGB, moe: info[`${info['general.architecture']}.expert_count`] > 0 };
  },

  /** The longest context the model was made for, or undefined. */
  async maxCtx(key) {
    const info = (await getJSON(`${this.base}/api/show`, { method: 'POST', body: { model: key }, timeout: 30_000 }))?.model_info || {};
    return info[`${info['general.architecture']}.context_length`];
  },

  /** Load a model without asking it anything, and return it as loaded() shows it. */
  async load(key, { ctx, keep = 600 } = {}) {
    const res = await getJSON(`${this.base}/api/generate`, { method: 'POST', timeout: 600_000,
      body: { model: key, stream: false, keep_alive: keep, options: { ...(ctx && { num_ctx: ctx }) } } });
    const m = res && (await this.loaded()).find((x) => x.id === key);
    if (!m) throw new Error(`Ollama could not load ${key}${ctx ? ` with ${ctx} tokens of context` : ''}.`);
    return m;
  },

  /** Unload a model and wait until it is gone, so that its VRAM is free for the next one. */
  async unload(key) {
    await getJSON(`${this.base}/api/generate`, { method: 'POST', timeout: 60_000, body: { model: key, stream: false, keep_alive: 0 } });
    for (let i = 0; i < 100; i++) {
      if (!(await this.loaded()).some((m) => m.id === key)) return;
      await new Promise((r) => setTimeout(r, 100));
    }
  },

  /**
   * `model` is an entry from loaded(). Its context length goes with the request: without it, Ollama
   * loads the model again with default settings, and the speed measured is not the user's.
   */
  async bench(model, maxTokens = 256, prompt = BENCH_PROMPT) {
    const id = model.id;
    const res = await getJSON(`${this.base}/api/generate`, {
      method: 'POST', timeout: 600_000,
      body: { model: id, prompt, stream: false, keep_alive: keepAlive(model.expiresAt),
        options: { num_predict: maxTokens, temperature: 0, ...(model.ctx && { num_ctx: model.ctx }) } },
    });
    if (!res?.eval_count) throw new Error(`Ollama did not answer the benchmark request for "${id}".`);
    const promptTps = res.prompt_eval_count && res.prompt_eval_duration > 0
      ? res.prompt_eval_count / (res.prompt_eval_duration / 1e9)
      : null;
    return {
      tps: res.eval_count / (res.eval_duration / 1e9),
      ttft: ((res.load_duration || 0) + (res.prompt_eval_duration || 0)) / 1e9,
      tokens: res.eval_count,
      ...(promptTps ? { promptTps } : {}),
    };
  },
};

// ---------- Standalone llama.cpp (llama-server) ----------

export const llamacpp = {
  name: 'llama-server',

  async serverUp(baseUrl) {
    const health = await getJSON(`${baseUrl}/health`, { timeout: 1500 });
    if (health && (health.status === 'ok' || health.status === 'no slot available')) return true;
    const models = await getJSON(`${baseUrl}/v1/models`, { timeout: 1500 });
    return Array.isArray(models?.data);
  },

  /** What the command line may leave out: the model file (with -hf) and the context length. */
  async props(baseUrl) {
    const props = await getJSON(`${baseUrl}/props`, { timeout: 1500 });
    return { path: props?.model_path, ctx: props?.default_generation_settings?.n_ctx };
  },

  async bench(model, maxTokens = 256, prompt = BENCH_PROMPT) {
    const t0 = performance.now();
    const res = await getJSON(`${model.baseUrl}/v1/chat/completions`, {
      method: 'POST', timeout: 600_000,
      body: {
        ...(model.id ? { model: model.id } : {}),
        max_tokens: maxTokens,
        temperature: 0,
        stream: false,
        messages: [{ role: 'user', content: prompt }],
      },
    });
    const elapsed = (performance.now() - t0) / 1000;
    const tokens = res?.timings?.predicted_n ?? res?.usage?.completion_tokens;
    if (!tokens) throw new Error(`llama-server did not answer the benchmark request for "${model.key}".`);
    const tps = res.timings?.predicted_per_second || (elapsed > 0 ? tokens / elapsed : 0);
    const ttft = res.timings?.prompt_ms != null ? res.timings.prompt_ms / 1000 : elapsed;
    const promptTps = res.timings?.prompt_per_second || null;
    return { tps, ttft, tokens, ...(promptTps ? { promptTps } : {}) };
  },
};
