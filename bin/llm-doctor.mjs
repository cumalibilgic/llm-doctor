#!/usr/bin/env node
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import { doctor, snapshot } from '../src/doctor.mjs';
import { bench, tune, parseContexts } from '../src/tune.mjs';
import { planFixes, applyFixes } from '../src/fix.mjs';
import { formatBenchCard, formatBenchSvg, formatEvalSvg, pairBenchResults, formatBeforeAfterCard, formatBeforeAfterSvg } from '../src/card.mjs';
import { evaluateModels, loadEvalPrompts, formatEvalReport, DEFAULT_EVAL_PROMPTS } from '../src/eval.mjs';
import { watch } from '../src/watch.mjs';
import { speedLine } from '../src/speed.mjs';
import { gb, parseCliArgs } from '../src/util.mjs';

const require = createRequire(import.meta.url);
const { version } = require('../package.json');

const color = process.stdout.isTTY && !process.env.NO_COLOR;
const c = (code) => (s) => (color ? `\x1b[${code}m${s}\x1b[0m` : s);
const red = c(31), yellow = c(33), green = c(32), cyan = c(36), dim = c(2), bold = c(1);
const ICON = { error: red('✖'), warn: yellow('▲'), info: cyan('ℹ'), ok: green('✔') };

const HELP = `llm-doctor: find out why your local LLM is slow, and fix it

Usage:
  llm-doctor              check the machine and the loaded models
  llm-doctor fix          apply safe runtime fixes (prompts before changing anything)
  llm-doctor bench        measure the loaded models and say if that is normal for your GPU
  llm-doctor tune [model] try context lengths for a model and recommend one
  llm-doctor tune [model] --ctx 4096,8192   try only these context lengths
  llm-doctor eval <a> <b> compare two models or quantizations side by side
  llm-doctor watch        monitor VRAM, RAM, GPU temp/clock, and loaded models live

Options:
  --prompts <file>  custom prompts (.json or .txt) for eval
  --max-tokens <n>  max completion tokens per prompt in eval (default: 512)
  --full            print full model answers in eval
  --card[=md|svg]   print a shareable card (terminal box, Markdown, or SVG file)
  --out <file>      output path when using --card=svg (default: llm-doctor-card.svg)
  --interval <sec>  refresh interval in seconds for watch (default: 2)
  --bench           measure before and after speed in fix
  --yes, -y         apply fixes without prompting
  --json            machine-readable output
  --version         show version
  --help            this text`;

const parsed = parseCliArgs(process.argv.slice(2), {
  flags: ['--json', '--help', '-h', '--version', '-v', '--yes', '-y', '--full', '--bench'],
  valueFlags: ['--ctx', '--prompts', '--out', '--interval', '--max-tokens'],
  optionalValueFlags: ['--card'],
});
const json = parsed.flags.has('--json');
const { cmd, positional, values, unknown } = parsed;
const model = positional[1];
const log = json ? () => {} : (s) => console.log(dim(s));

/** Run doctor(), showing that something is happening meanwhile. */
async function examine() {
  const show = !json && process.stderr.isTTY;
  if (show) process.stderr.write(dim('Checking this machine and the loaded models...'));
  try { return await doctor(); } finally { if (show) process.stderr.write('\r\x1b[K'); }
}

function printSystem(s) {
  const g = s.gpu
    ? s.gpu.unified
      ? `${s.gpu.name}, ${gb(s.gpu.vramUsedGB)} wired / ${gb(s.gpu.vramTotalGB)} Metal limit`
      : `${s.gpu.name}, ${gb(s.gpu.vramUsedGB)} of ${gb(s.gpu.vramTotalGB)} VRAM in use`
    : 'no supported GPU found';
  console.log(bold('Machine'));
  console.log(`  RAM  ${gb(s.ram.totalGB - s.ram.freeGB)} of ${gb(s.ram.totalGB)} in use`);
  console.log(`  GPU  ${g}`);
  for (const extra of (s.gpus || []).filter((x) => x !== s.gpu && x.name !== s.gpu?.name)) {
    console.log(`       ${extra.name}, ${gb(extra.vramUsedGB)} of ${gb(extra.vramTotalGB)} VRAM in use`);
  }
  const rt = [s.runtimes.lmstudio.cli && `LM Studio${s.runtimes.lmstudio.server ? '' : ' (server off)'}`,
    s.runtimes.ollama.server && 'Ollama',
    s.runtimes.llamacpp?.server && 'llama-server'].filter(Boolean);
  console.log(`  Runtimes  ${rt.join(', ') || 'none found'}`);
  for (const m of s.models) {
    const where = m.runtime === 'ollama' ? `, ${m.gpuPercent}% on GPU` : `${m.share ? `, ${m.share.onGpu}/${m.share.total} layers on GPU` : ''}`;
    console.log(`  Loaded  ${m.key} ${dim(`(${m.quant || '?'}, ${m.ctx ?? '?'} ctx${where})`)}`);
  }
  console.log();
}

function printFindings(findings, modelCount) {
  for (const f of findings) {
    console.log(`${ICON[f.level]} ${bold(f.title)}`);
    if (f.why) console.log(`  ${f.why}`);
    for (const x of f.fix || []) console.log(`  ${green('→')} ${x}`);
    console.log();
  }
  const n = (l) => findings.filter((f) => f.level === l).length;
  if (!modelCount && !n('error')) console.log('No loaded model was checked.');
  else if (!n('error') && !n('warn')) console.log(green('Nothing is slowing your local LLM down that llm-doctor can see.'));
  else console.log(`${n('error')} problem(s), ${n('warn')} warning(s).`);
}

try {
  if (parsed.flags.has('--version') || parsed.flags.has('-v')) {
    console.log(version);
  } else if (parsed.flags.has('--help') || parsed.flags.has('-h') || cmd === 'help') {
    console.log(HELP);
  } else if (unknown) {
    console.error(`Unknown option "${unknown}".\n\n${HELP}`);
    process.exitCode = 2;
  } else if (cmd === 'doctor') {
    const { snap, findings } = await examine();
    if (json) console.log(JSON.stringify({ snap, findings }, null, 2));
    else { printSystem(snap); printFindings(findings, snap.models.length); }
    process.exitCode = findings.some((f) => f.level === 'error') ? 1 : 0;
  } else if (cmd === 'fix') {
    const { snap, findings } = await examine();
    const actions = planFixes(snap);
    const doBench = parsed.flags.has('--bench');
    if (!actions.length) {
      if (json) console.log(JSON.stringify({ actions: [], applied: [], findings }, null, 2));
      else console.log(green('No automatic runtime fixes are needed right now.'));
    } else if (json && !parsed.flags.has('--yes') && !parsed.flags.has('-y')) {
      console.log(JSON.stringify({ actions, applied: [], findings }, null, 2));
    } else {
      const beforeBench = doBench ? await bench({ log }) : null;
      const applied = await applyFixes(actions, {
        yes: parsed.flags.has('--yes') || parsed.flags.has('-y'),
        log,
      });
      const anyApplied = applied.some((a) => a.status === 'applied');
      const after = anyApplied ? await examine() : null;
      const afterBench = doBench && anyApplied ? await bench({ log }) : null;
      const comparison = beforeBench && afterBench ? pairBenchResults(snap, beforeBench, after.snap, afterBench) : null;
      if (json) {
        console.log(JSON.stringify({ actions, applied, ...(after ? { after } : {}), ...(comparison ? { comparison } : {}) }, null, 2));
      } else {
        for (const a of applied) {
          const badge = a.status === 'applied' ? green('✔') : a.status === 'skipped' ? dim('–') : red('✖');
          console.log(`${badge} ${a.reason}${a.error ? ` (${a.error})` : ''}`);
        }
        if (after) {
          console.log();
          printSystem(after.snap);
          printFindings(after.findings, after.snap.models.length);
        }
        if (comparison?.length) {
          console.log();
          if (parsed.flags.has('--card') && values['--card'] === 'svg') {
            const outPath = values['--out'] || 'llm-doctor-before-after.svg';
            const svg = formatBeforeAfterSvg(comparison, after.snap);
            if (outPath === '-') console.log(svg);
            else { writeFileSync(outPath, svg, 'utf8'); console.log(green(`Saved before/after SVG card to ${outPath}`)); }
          } else {
            const fmt = values['--card'] === 'md' ? 'md' : 'text';
            console.log(formatBeforeAfterCard(comparison, after.snap, { format: fmt }));
          }
        }
      }
    }
  } else if (cmd === 'bench') {
    const res = await bench({ log });
    if (json) console.log(JSON.stringify(res, null, 2));
    else if (!res.length) console.log('No loaded model to measure. Load one in LM Studio or Ollama first.');
    else if (parsed.flags.has('--card')) {
      const snap = await snapshot();
      const fmt = values['--card'] || 'text';
      if (fmt === 'svg') {
        const outPath = values['--out'] || 'llm-doctor-card.svg';
        const svg = formatBenchSvg(snap, res);
        if (outPath === '-') console.log(svg);
        else { writeFileSync(outPath, svg, 'utf8'); console.log(green(`Saved SVG card to ${outPath}`)); }
      } else {
        console.log(formatBenchCard(snap, res, { format: fmt }));
      }
    } else for (const r of res) {
      console.log(`${bold(r.model)} ${dim(`(${r.runtime}, ${r.ctx ?? '?'} ctx)`)}`);
      const promptNote = r.promptTps ? `, prompt ${Math.round(r.promptTps)} tokens/s` : '';
      console.log(`  ${bold(r.tps.toFixed(1))} tokens/s ${dim(`(${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)} over 3 runs)`)}, first token after ${r.ttft.toFixed(2)} s${promptNote}`);
      const g = r.gpuLoad;
      const parts = g ? [g.clockMHz && `${Math.round(g.clockMHz)} MHz`,
        g.powerW && `${Math.round(g.powerW)} W${g.limitW ? ` of at most ${Math.round(g.limitW)} W` : ''}`,
        g.tempC != null && `${Math.round(g.tempC)} °C${g.tempC >= 85 ? ' (hot: may throttle)' : ''}`].filter(Boolean) : [];
      if (parts.length) console.log(dim(`  GPU while measuring: ${parts.join(', ')}${r.onBattery ? ' (on battery)' : ''}`));
      if (r.speed) {
        console.log(`  ${ICON[r.speed.verdict === 'normal' ? 'ok' : 'warn']} ${speedLine(r.speed)}.`);
        for (const x of r.speed.reasons) console.log(`    ${green('→')} ${x}`);
      }
    }
  } else if (cmd === 'tune') {
    const hasCtx = Object.hasOwn(values, '--ctx');
    const res = await tune({ model, contexts: hasCtx ? parseContexts(values['--ctx']) : undefined, log });
    if (json) console.log(JSON.stringify(res, null, 2));
    else {
      console.log(`\n${bold('Results for')} ${res.key} ${dim(`(measured with a ~${res.depth}-token prompt)`)}`);
      for (const r of res.results) {
        const ctx = `  ${String(r.ctx).padStart(6)} ctx  `;
        const over = r.gpuPercent < 100 ? yellow(` ${100 - r.gpuPercent}% on the CPU`) : r.tight ? yellow(' tight fit: may slow down with long texts') : '';
        if (r.skipped) console.log(`${ctx}${dim(r.estGB ? `skipped: does not fit in VRAM (needs ~${gb(r.estGB)})` : 'skipped: even more of it would run on the CPU')}`);
        else if (r.error) console.log(`${ctx}${red('failed')} ${dim(r.error)}`);
        else console.log(`${ctx}${r.tps.toFixed(1).padStart(6)} tokens/s ${dim(`(${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)})`)}${over}${r === res.best ? green(' ← recommended') : ''}`);
      }
      if (res.command) console.log(`\nLoad it like this:\n  ${cyan(res.command)}\n${dim('In the LM Studio app: set the same Context Length and GPU Offload to max in the model\'s load settings.')}`);
      else if (res.best) {
        console.log(`\nUse it like this:\n  ${cyan(`ollama run ${res.key}`)}, then ${cyan(`/set parameter num_ctx ${res.best.ctx}`)}`);
        console.log(dim(`In other apps: set the context length (num_ctx) to ${res.best.ctx}. For every model: the OLLAMA_CONTEXT_LENGTH variable.`));
      }
    }
  } else if (cmd === 'eval') {
    const ctxVal = Object.hasOwn(values, '--ctx') ? parseContexts(values['--ctx'])[0] : 4096;
    const maxTokens = Object.hasOwn(values, '--max-tokens') ? Number(values['--max-tokens']) : 512;
    if (!Number.isInteger(maxTokens) || maxTokens <= 0) throw new Error('--max-tokens must be a positive integer.');
    const prompts = values['--prompts'] ? loadEvalPrompts(values['--prompts']) : DEFAULT_EVAL_PROMPTS;
    const report = await evaluateModels({ models: positional.slice(1), ctx: ctxVal, maxTokens, prompts, log });
    if (json) console.log(JSON.stringify(report, null, 2));
    else if (parsed.flags.has('--card')) {
      if (values['--card'] === 'svg') {
        const outPath = values['--out'] || 'llm-doctor-eval.svg';
        const svg = formatEvalSvg(report);
        if (outPath === '-') console.log(svg);
        else { writeFileSync(outPath, svg, 'utf8'); console.log(green(`Saved SVG card to ${outPath}`)); }
      } else {
        console.log(formatEvalReport(report, { format: 'md' }));
      }
    } else console.log(formatEvalReport(report, { format: 'text', full: parsed.flags.has('--full') }));
  } else if (cmd === 'watch') {
    const sec = Object.hasOwn(values, '--interval') ? Number(values['--interval']) : 2;
    if (!Number.isFinite(sec) || sec <= 0) throw new Error('--interval must be a positive number of seconds.');
    await watch({ intervalSec: sec });
  } else {
    console.error(`Unknown command "${cmd}".\n\n${HELP}`);
    process.exitCode = 2;
  }
} catch (e) {
  console.error(red(e.message));
  process.exitCode = 1;
}
