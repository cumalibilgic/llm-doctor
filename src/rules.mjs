// The diagnosis itself: pure functions from a snapshot of the machine to findings.
// Nothing here runs a program, so every rule can be tested with a made-up snapshot.
import { gb } from './util.mjs';

export const VRAM_USABLE = 0.95;     // the driver and the desktop need some headroom
export const SPILL_SHARED_GB = 0.35; // shared GPU memory above this, with VRAM nearly full, means spilling
export const STAGING_GB = 0.55;      // without mmap the engine keeps a transfer buffer there (measured: 0.54 GB)
export const VRAM_USABLE_FREE = 1.05;
export const FAR_OVER = 1.15;        // estimates this far over the budget are an error, below it a warning
export const SMALL_SPLIT = 85;       // % on the GPU from which a split costs little (measured: 10-18% of the speed)
export const OTHERS_VRAM_GB = 1.5;
export const RAM_LOW_FRACTION = 0.12;

/** VRAM held by things other than the loaded models (desktop, browser, games...). */
export function otherVramGB(snap) {
  if (!snap.gpu) return 0;
  // heldGB is for the share that is really on the GPU (measured on Windows, else estimated); est is for all of it.
  // Without LM Studio's estimate, the weights alone are a floor: better than counting the model as 0.
  const models = snap.models.reduce((s, m) => s + (m.runtime === 'ollama' ? m.vramGB || 0 : m.heldGB ?? m.est?.gpuGB ?? m.sizeGB ?? 0), 0);
  const orphans = (snap.orphanEngines || []).reduce((s, o) => s + (o.vramGB || 0), 0);
  return Math.max(0, snap.gpu.vramUsedGB - models - orphans);
}

/** Known to have nothing on the GPU. A model whose share could not be read is not counted. */
const isOnCpu = (m) => (m.runtime === 'ollama' ? m.gpuPercent === 0 : m.share?.onGpu === 0);

export const isSplit = (m) => !!m?.share && m.share.onGpu < m.share.total;

/**
 * The VRAM LM Studio's estimate for this model may reach, given what everything else holds.
 * The estimate for a fully loaded model is about 0.7 GB above its real use. With one loaded, that
 * hides what the desktop holds, so some headroom is kept; with a split model (or none) the
 * desktop's share is visible, so the estimate may go slightly over the total.
 */
export function vramBudgetGB(snap, model) {
  if (!snap.gpu) return 0;
  return snap.gpu.vramTotalGB * (isSplit(model) ? VRAM_USABLE_FREE : VRAM_USABLE) - otherVramGB(snap);
}

/** The next power of two that holds a prompt and leaves room for the answer. */
export const contextFor = (prompt) => 2 ** Math.ceil(Math.log2(prompt + 1024));

const ramIsLow = ({ ram: { totalGB, freeGB } }) => freeGB / totalGB < RAM_LOW_FRACTION || freeGB < 1.5;

/** Advice to unload other loaded models that are occupying significant VRAM. */
function otherLoadedModelsFix(s, current) {
  const others = (s.models || []).filter((x) => x !== current).map((x) => ({
    model: x,
    vram: x.runtime === 'ollama' ? (x.vramGB || 0) : (x.heldGB ?? x.est?.gpuGB ?? 0),
  })).filter((x) => x.vram >= 0.5);
  if (!others.length) return [];
  const total = others.reduce((sum, x) => sum + x.vram, 0);
  const cmds = others.map(({ model: x }) => x.runtime === 'ollama'
    ? `ollama stop ${x.key}`
    : x.runtime === 'lmstudio'
    ? `lms unload ${x.id || x.key}`
    : x.key);
  return [`Unload other loaded model(s) holding ${gb(total)} of VRAM: ${cmds.join(', ')}`];
}

const rules = [
  function noRuntime(s) {
    if (s.runtimes.lmstudio.cli || s.runtimes.ollama.server || s.runtimes.llamacpp?.server) return;
    return { level: 'error', title: 'No local LLM runtime found',
      why: 'Neither the LM Studio command line (lms), an Ollama server on port 11434, nor a running llama-server answered.',
      fix: ['LM Studio: install it, then run "lms bootstrap" once so "lms" is on your PATH.', 'Ollama: start it with "ollama serve".', 'llama.cpp: start "llama-server -m model.gguf -ngl 99".'] };
  },

  function noModel(s) {
    if (s.models.length || !(s.runtimes.lmstudio.cli || s.runtimes.ollama.server || s.runtimes.llamacpp?.server)) return;
    return { level: 'info', title: 'No model is loaded',
      why: 'The settings that make a model slow only show once it is loaded.',
      fix: ['Load the model you use, then run llm-doctor again.',
        'Or run "llm-doctor tune <model>" to find a good context length for a model you have downloaded.'] };
  },

  // What was really loaded comes first: a split model is slow even when all of it would fit.
  // Without an NVIDIA GPU the VRAM is unknown, but the split is not; noGpu covers models only on the CPU.
  function lmstudioSplit(s) {
    return s.models.filter((m) => m.runtime === 'lmstudio' && isSplit(m) && (s.gpu || !isOnCpu(m))).map((m) => {
      const fits = !s.gpu || (m.est && m.est.gpuGB <= vramBudgetGB(s, m));
      const ctx = fits ? m.ctx : m.fitCtx;
      return {
        level: 'error',
        title: `${m.key}: only ${m.share.onGpu} of ${m.share.total} layers are on the GPU`,
        why: 'The other layers run on the CPU, and every token has to wait for them. On an RTX 4070 laptop, ' +
          'a 9B model dropped from 42 tokens/s to 22 with about 80% on the GPU, and to 13 with half.',
        fix: ctx
          ? [`Put all of it on the GPU: lms load ${m.key} -c ${ctx} --gpu max`,
            'In the LM Studio app: set GPU Offload to the maximum in the model\'s load settings.',
            ...(s.gpu ? [] : ['If it does not fit: use a shorter context, a smaller quantization or a smaller model.'])]
          : ['All of it does not seem to fit in VRAM: pick a smaller quantization or a smaller model.', 'To be sure, measure it: llm-doctor tune', ...otherLoadedModelsFix(s, m)],
      };
    });
  },

  function llamacppSplit(s) {
    return s.models.filter((m) => m.runtime === 'llamacpp' && isSplit(m) && (s.gpu || !isOnCpu(m))).map((m) => ({
      level: 'error',
      title: `${m.key}: only ${m.share.onGpu} of ${m.share.total} layers are on the GPU`,
      why: 'The other layers run on the CPU, and every token has to wait for them.',
      fix: [
        'Put all layers on the GPU: restart llama-server with -ngl 99 (or --n-gpu-layers 99).',
        ...(m.ctx > 8192 ? ['If it does not fit in VRAM, lower -c (context size) or use a smaller quantization.'] : []),
      ],
    }));
  },

  // Without -ngl, llama-server decides by itself how much goes to the GPU, and its command line does not say.
  function llamacppUnknownSplit(s) {
    return s.models.filter((m) => m.runtime === 'llamacpp' && !m.share).map((m) => ({
      level: 'info',
      title: `${m.key}: llm-doctor could not see how many layers are on the GPU`,
      why: 'llama-server chose the number itself. If part of the model runs on the CPU, it is much slower than it could be.',
      fix: ['Look for "offloaded ... layers to GPU" in its output, or restart it with -ngl all to put everything on the GPU.'],
    }));
  },

  function lmstudioFit(s) {
    if (!s.gpu) return;
    const out = [];
    const budget = vramBudgetGB(s);
    for (const m of s.models) {
      if (m.runtime !== 'lmstudio' || isSplit(m)) continue;
      if (!m.est) {
        out.push({ level: 'info', title: `Could not check whether ${m.key} fits in VRAM`, why: 'LM Studio gave no memory estimate for it.' });
      } else if (m.est.gpuGB > budget) {
        const far = m.est.gpuGB > budget * FAR_OVER;
        const fix = m.fitCtx
          ? [`${far ? 'Load' : 'If you use long texts, load'} it with a context that fits: lms load ${m.key} -c ${m.fitCtx} --gpu max`]
          : ['Even a small context does not fit: pick a smaller quantization or a smaller model.'];
        fix.push(...otherLoadedModelsFix(s, m));
        fix.push('Or free VRAM: close games and browsers with hardware acceleration, or unload other models.');
        out.push({ level: far ? 'error' : 'warn',
          title: `${m.key} ${far ? 'does not fit' : 'is a tight fit'} in VRAM at ${m.ctx} tokens of context`,
          why: `LM Studio estimates ${gb(m.est.gpuGB)}; about ${gb(budget)} of your ${gb(s.gpu.vramTotalGB)} is free for it. ` +
            (far ? 'What does not fit goes to shared memory, which is much slower.'
              : 'Short chats can still run at full speed, but it may slow down once the context fills up.'),
          fix });
      } else if (!m.share) {
        out.push({ level: 'info', title: `${m.key} should fit in VRAM, but llm-doctor could not see how it was loaded`,
          why: 'If part of it runs on the CPU, it is much slower than it could be.',
          fix: ['Check that GPU Offload is at the maximum in the model\'s load settings in LM Studio.'] });
      } else {
        out.push({ level: 'ok', title: `${m.key} is fully on the GPU and fits in VRAM`,
          why: `All ${m.share.total} layers are on the GPU. LM Studio estimates ${gb(m.est.gpuGB)} at ${m.ctx} tokens of context; about ${gb(budget)} is free for it.` });
      }
    }
    return out;
  },

  function ollamaOnCpu(s) {
    return s.models.filter((m) => m.runtime === 'ollama' && m.gpuPercent < 100 && (s.gpu || !isOnCpu(m))).map((m) => {
      // ps reports the VRAM this model holds now, so what is free plus that is what it could have.
      const room = s.gpu ? s.gpu.vramTotalGB * VRAM_USABLE - s.gpu.vramUsedGB + m.vramGB : null;
      const all = m.gpuPercent === 0, small = m.gpuPercent >= SMALL_SPLIT;
      const smaller = [
        ...(m.ctx > 4096 ? ['Lower the context, e.g. /set parameter num_ctx 4096 in "ollama run", or OLLAMA_CONTEXT_LENGTH=4096.'] : []),
        small
          ? 'If it is fast enough for you, leave it as it is. A smaller quantization may fit completely, but can answer less well.'
          : 'Use a smaller quantization tag of the same model, or a smaller model.',
      ];
      return {
        level: small ? 'warn' : 'error',
        title: all ? `${m.key} runs entirely on the CPU` : `${m.key}: ${100 - m.gpuPercent}% of the model runs on the CPU`,
        why: (all ? 'None of it is in VRAM. ' : `Only ${gb(m.vramGB)} of ${gb(m.sizeGB)} is in VRAM, and every token has to wait for the CPU part. `) +
          (small
            ? 'With this little it costs some speed, not most of it: one of 29 layers of a 3B model made it about 10% slower with short texts and 18% with long ones.'
            : 'On an RTX 4070 laptop, a 3B model dropped from 92 tokens/s to 31 with half on the GPU, and to 17 on the CPU alone.'),
        // Elsewhere Ollama may leave a layer on the CPU on purpose, so do not promise that a reload helps.
        fix: room === null || (s.gpu.vendor !== 'nvidia' && m.sizeGB <= room)
          ? ['Look for a num_gpu setting in your app or Modelfile and remove it.', ...smaller]
          : m.sizeGB <= room
          ? [`There is room for all of it now (about ${gb(room)}). Load it again: ollama stop ${m.key}, then use it as usual.`,
            'If it happens again, look for a num_gpu setting in your app or Modelfile and remove it.']
          : [...smaller, ...otherLoadedModelsFix(s, m)],
      };
    });
  },

  // Measured with Ollama 0.40: of 7260 tokens in a 4096-token context the model got 2050, with a normal reply.
  function ollamaCutPrompts(s) {
    const t = s.truncations;
    if (!t) return;
    const needed = contextFor(t.prompt);
    const loaded = s.models.filter((m) => m.runtime === 'ollama');
    const fixed = loaded.length > 0 && loaded.every((m) => m.ctx >= needed);
    return {
      level: fixed ? 'info' : 'warn',
      title: `Ollama cut off ${t.count === 1 ? 'a prompt' : `${t.count} prompts`} in the last 24 hours`,
      why: `${t.count === 1 ? 'It' : 'The longest'} had ${t.prompt} tokens, and the model only saw ${t.kept} of them. Ollama does this when a prompt does not fit in the context, and tells neither you nor your app: the model just seems to forget or ignore things.`,
      fix: fixed
        ? [`The context loaded now is long enough for that prompt, so there is nothing to change.`]
        : [`Use a context of at least ${needed} tokens: the context length slider in the Ollama app's settings, or OLLAMA_CONTEXT_LENGTH=${needed} and a restart of Ollama.`,
          'Apps that use the OpenAI-compatible address (/v1) cannot set it themselves, so it has to be set in Ollama.',
          'A longer context needs more VRAM. To see what it costs: llm-doctor tune <model>'],
    };
  },

  function battery(s) {
    if (!s.onBattery) return;
    return { level: 'warn', title: 'The laptop is running on battery',
      why: 'Laptops give the graphics card less power on battery. How much that costs differs: an RTX 4050 laptop went from 62 tokens/s to 25, an RTX 4070 laptop from 43 to about 35.',
      fix: ['Plug in the charger, then compare with "llm-doctor bench".'] };
  },

  function sharedMemorySpill(s) {
    if (s.gpu?.vendor !== 'nvidia' || !s.sharedGpu) return;
    const full = s.gpu.vramUsedGB / s.gpu.vramTotalGB > 0.9;
    const staging = s.models.filter((m) => m.loadMode === 'none').length * STAGING_GB;
    if (!full || s.sharedGpu.usedGB < SPILL_SHARED_GB + staging) return;
    return { level: 'warn', title: `VRAM is full and ${gb(s.sharedGpu.usedGB)} of GPU memory is in shared RAM`,
      why: 'On Windows the NVIDIA driver moves what does not fit into system RAM instead of failing ("sysmem fallback"). It works, but much slower, and nothing tells you.',
      fix: ['Lower the context length or use a smaller quantization so the model fits.',
        'To get an error instead of a silent slowdown: NVIDIA Control Panel, Manage 3D settings, CUDA - Sysmem Fallback Policy, Prefer No Sysmem Fallback.'] };
  },

  function othersHoldVram(s) {
    const other = otherVramGB(s);
    if (!s.gpu || s.gpu.unified || other < OTHERS_VRAM_GB) return;
    return { level: 'warn', title: `Other programs hold ${gb(other)} of VRAM`,
      why: `That is ${Math.round((100 * other) / s.gpu.vramTotalGB)}% of your GPU memory that the model cannot use.`,
      fix: ['Close games, video editors and extra browser windows, or turn off hardware acceleration in the browser.',
        'Unload models you are not using.'] };
  },

  function lowRam(s) {
    if (!ramIsLow(s)) return;
    const { totalGB, freeGB } = s.ram;
    const top = s.processes.slice(0, 5).map((p) => `${p.name} ${gb(p.gb)}`).join(', ');
    return { level: 'warn', title: `Only ${gb(freeGB)} of ${gb(totalGB)} RAM is free`,
      why: 'When RAM runs out, Windows and macOS swap to disk and everything, the model included, slows to a crawl.' +
        (top ? ` Biggest users: ${top}.` : ''),
      fix: ['Close the programs at the top of that list, browsers first.', 'Use a smaller model or quantization.'] };
  },

  // Measured on LM Studio: llama-server kept 6.1 GB of RAM for a 6.1 GB model that was fully on the GPU.
  function modelAlsoInRam(s) {
    const engines = s.processes.filter((p) => /^(llama-server|ollama_llama_server|ollama)$/i.test(p.name));
    const engineGB = engines.reduce((t, p) => t + p.gb, 0);
    const engineName = [...new Set(engines.map((p) => p.name))].join(', ');
    const onGpu = s.models.filter((m) => (m.runtime === 'ollama' ? m.gpuPercent === 100 : m.share && m.share.onGpu === m.share.total));
    const weights = onGpu.reduce((t, m) => t + (m.sizeGB || 0), 0);
    if (!engines.length || !weights || engineGB < 0.6 * weights) return;
    const inStudio = onGpu.some((m) => m.runtime === 'lmstudio'), locked = onGpu.some((m) => m.locked);
    return { level: locked && ramIsLow(s) ? 'warn' : 'info', title: `The model also takes ${gb(engineGB)} of RAM (${engineName}), though it runs on the GPU`,
      why: locked
        ? 'The model was loaded with memory locking, so this RAM cannot be given to other programs while it is loaded.'
        : 'The runtime keeps the model file in RAM as well.',
      fix: inStudio ? ['LM Studio: in the model\'s load settings, turn off both "Keep Model in Memory" and "Try mmap()", then load it again.',
        'Measured with a 9B model fully on the GPU: 6.2 GB of RAM before, 1.5 GB after, at the same speed.'] : [] };
  },

  // With a unified KV cache (LM Studio's default) the slots share one pool, so more of them cost next to
  // nothing: 1 and 4 slots of a 9B model at 32K held 4.77 and 4.84 GB of VRAM. Only speak up when it is off.
  function parallelSlots(s) {
    return s.models.filter((m) => m.runtime === 'lmstudio' && m.parallel > 1 && m.kvUnified === false).map((m) => ({
      level: 'info',
      title: `${m.key} does not share its context memory between its ${m.parallel} parallel slots`,
      why: 'Unified KV Cache is off, so each slot gets its own fixed part of the memory, used or not.',
      fix: ['In the LM Studio app: turn on "Unified KV Cache" in the model\'s load settings, or set Max Concurrent Predictions to 1 if you run one chat at a time.'],
    }));
  },

  function orphanEngine(s) {
    return (s.orphanEngines || []).map((o) => {
      const vram = o.vramGB ? ` holding ${gb(o.vramGB)} of VRAM` : '';
      return {
        level: o.vramGB >= 0.5 ? 'warn' : 'info',
        title: `Unloaded llama-server process (PID ${o.pid}) is still running${vram}`,
        why: 'Leftover engine processes can keep VRAM and RAM locked even after a model was unloaded.',
        fix: [s.platform === 'win32' ? `Stop it if unused: Stop-Process -Id ${o.pid}` : `Stop it if unused: kill ${o.pid}`],
      };
    });
  },

  function kvNotOffloaded(s) {
    return s.models.filter((m) => (m.runtime === 'lmstudio' || m.runtime === 'llamacpp') && !isOnCpu(m) && m.kvOffload === false).map((m) => ({
      level: 'warn',
      title: `${m.key} keeps its KV cache on the CPU`,
      why: 'Even with model weights on the GPU, keeping the KV cache in system RAM forces every generated token to read conversation memory over PCIe.',
      fix: [m.runtime === 'llamacpp'
        ? 'Restart llama-server without --no-kv-offload (-nkvo).'
        : 'In LM Studio: enable "Offload KV Cache to GPU" in the model\'s load settings, then load it again.'],
    }));
  },

  function kvCacheOptimization(s) {
    return s.models.filter((m) => {
      if ((m.runtime !== 'lmstudio' && m.runtime !== 'llamacpp') || !m.share || isOnCpu(m)) return false;
      const over = !!(s.gpu && m.est && m.est.gpuGB > vramBudgetGB(s, m));
      const f16Kv = (!m.kvTypeK || /^f16$/i.test(m.kvTypeK)) || (!m.kvTypeV || /^f16$/i.test(m.kvTypeV));
      return m.flashAttn === false || ((over || m.ctx >= 16384) && f16Kv);
    }).map((m) => {
      const over = !!(s.gpu && m.est && m.est.gpuGB > vramBudgetGB(s, m));
      const isLlamaCpp = m.runtime === 'llamacpp';
      if (m.flashAttn === false) {
        return {
          level: over || m.ctx >= 16384 ? 'warn' : 'info',
          title: `Flash Attention is disabled on ${m.key}`,
          why: 'Without Flash Attention, prompt processing slows down on longer contexts and KV cache memory cannot be quantized.',
          fix: [isLlamaCpp
            ? 'Restart llama-server with -fa on (or --flash-attn).'
            : 'In LM Studio: turn on "Flash Attention" in the model\'s load settings, then load it again.'],
        };
      }
      return {
        level: 'info',
        title: `${m.key} uses unquantized f16 KV cache`,
        why: 'With long contexts or tight VRAM, f16 KV cache takes twice as much memory as Q8_0. Quantizing KV cache (with Flash Attention enabled) cuts context VRAM roughly in half.',
        fix: [isLlamaCpp
          ? 'Restart llama-server with -fa on -ctk q8_0 -ctv q8_0.'
          : 'In LM Studio: turn on "Flash Attention" and set K/V Cache Quantization to Q8_0 in the model\'s load settings.'],
      };
    });
  },

  function bigContext(s) {
    return s.models.filter((m) => m.ctx >= 32768 && !(m.est && s.gpu && m.est.gpuGB > vramBudgetGB(s))).map((m) => ({
      level: 'info', title: `${m.key} is loaded with ${m.ctx} tokens of context`,
      why: 'The memory for context is reserved up front, and long contexts also slow down every token. Most chats never use 32K.',
      fix: ['If you do not need long documents, 8192 is usually plenty.'],
    }));
  },

  function noGpu(s) {
    if (s.gpu || !s.models.length) return;
    const out = [];
    if (s.models.some(isOnCpu)) {
      out.push({ level: 'warn', title: 'No supported GPU found: the model runs on the CPU',
        why: 'On the CPU, speed is limited by RAM bandwidth, so model size matters most.',
        fix: ['Prefer models up to about 8B at Q4_K_M, or mixture-of-experts models with few active parameters.',
          'If this machine has another GPU, check the GPU settings of LM Studio or Ollama: it is not being used.'] });
    }
    if (s.models.some((m) => !isOnCpu(m))) {
      out.push({ level: 'info', title: 'No supported GPU found: could not check whether the model fits in VRAM',
        why: 'Memory limits for this GPU are not checked on this platform yet.' });
    }
    for (const m of s.models.filter((x) => x.runtime === 'lmstudio' && !x.share)) {
      out.push({ level: 'info', title: `${m.key}: llm-doctor could not see how it was loaded`,
        why: 'If part of it runs on the CPU, it is much slower than it could be.',
        fix: ['Check that GPU Offload is at the maximum in the model\'s load settings in LM Studio.'] });
    }
    return out;
  },
];

const ORDER = { error: 0, warn: 1, info: 2, ok: 3 };

export function diagnose(snap) {
  return rules.flatMap((rule) => [rule(snap)].flat().filter(Boolean))
    .sort((a, b) => ORDER[a.level] - ORDER[b.level]);
}
