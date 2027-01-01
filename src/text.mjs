// What llm-doctor prints about a machine, as lines of text. `paint` adds the colours of a terminal.
import { gb } from './util.mjs';
import { speedLine } from './speed.mjs';

const same = (s) => s;
export const PLAIN = { red: same, yellow: same, green: same, cyan: same, dim: same, bold: same };

export const icons = (p = PLAIN) => ({ error: p.red('✖'), warn: p.yellow('▲'), info: p.cyan('ℹ'), ok: p.green('✔') });

export function systemText(s, paint = PLAIN) {
  const g = s.gpu
    ? s.gpu.unified
      ? `${s.gpu.name}, ${gb(s.gpu.vramUsedGB)} wired / ${gb(s.gpu.vramTotalGB)} Metal limit`
      : `${s.gpu.name}, ${gb(s.gpu.vramUsedGB)} of ${gb(s.gpu.vramTotalGB)} VRAM in use`
    : 'no supported GPU found';
  const lines = [paint.bold('Machine'),
    `  RAM  ${gb(s.ram.totalGB - s.ram.freeGB)} of ${gb(s.ram.totalGB)} in use`,
    `  GPU  ${g}`];
  for (const extra of (s.gpus || []).filter((x) => x !== s.gpu && x.name !== s.gpu?.name)) {
    lines.push(`       ${extra.name}, ${gb(extra.vramUsedGB)} of ${gb(extra.vramTotalGB)} VRAM in use`);
  }
  const rt = [s.runtimes.lmstudio.cli && `LM Studio${s.runtimes.lmstudio.server ? '' : ' (server off)'}`,
    s.runtimes.ollama.server && 'Ollama',
    s.runtimes.llamacpp?.server && 'llama-server'].filter(Boolean);
  lines.push(`  Runtimes  ${rt.join(', ') || 'none found'}`);
  for (const m of s.models) {
    const where = m.runtime === 'ollama' ? `, ${m.gpuPercent}% on GPU` : `${m.share ? `, ${m.share.onGpu}/${m.share.total} layers on GPU` : ''}`;
    lines.push(`  Loaded  ${m.key} ${paint.dim(`(${m.quant || '?'}, ${m.ctx ?? '?'} ctx${where})`)}`);
  }
  return lines.join('\n');
}

export function findingsText(findings, modelCount, paint = PLAIN) {
  const icon = icons(paint);
  const lines = [];
  for (const f of findings) {
    lines.push(`${icon[f.level]} ${paint.bold(f.title)}`);
    if (f.why) lines.push(`  ${f.why}`);
    for (const x of f.fix || []) lines.push(`  ${paint.green('→')} ${x}`);
    lines.push('');
  }
  const n = (l) => findings.filter((f) => f.level === l).length;
  if (!modelCount && !n('error')) lines.push('No loaded model was checked.');
  else if (!n('error') && !n('warn')) lines.push(paint.green('Nothing is slowing your local LLM down that llm-doctor can see.'));
  else lines.push(`${n('error')} problem(s), ${n('warn')} warning(s).`);
  return lines.join('\n');
}

export function benchText(r, paint = PLAIN) {
  const icon = icons(paint);
  const promptNote = r.promptTps ? `, prompt ${Math.round(r.promptTps)} tokens/s` : '';
  const lines = [`${paint.bold(r.model)} ${paint.dim(`(${r.runtime}, ${r.ctx ?? '?'} ctx)`)}`,
    `  ${paint.bold(r.tps.toFixed(1))} tokens/s ${paint.dim(`(${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)} over 3 runs)`)}, first token after ${r.ttft.toFixed(2)} s${promptNote}`];
  const g = r.gpuLoad;
  const parts = g ? [g.clockMHz && `${Math.round(g.clockMHz)} MHz`,
    g.powerW && `${Math.round(g.powerW)} W${g.limitW ? ` of at most ${Math.round(g.limitW)} W` : ''}`,
    g.tempC != null && `${Math.round(g.tempC)} °C${g.tempC >= 85 ? ' (hot: may throttle)' : ''}`].filter(Boolean) : [];
  if (parts.length) lines.push(paint.dim(`  GPU while measuring: ${parts.join(', ')}${r.onBattery ? ' (on battery)' : ''}`));
  if (r.speed) {
    lines.push(`  ${icon[r.speed.verdict === 'normal' ? 'ok' : 'warn']} ${speedLine(r.speed)}.`);
    for (const x of r.speed.reasons) lines.push(`    ${paint.green('→')} ${x}`);
  }
  return lines.join('\n');
}
