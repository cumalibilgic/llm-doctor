// Shareable benchmark cards for terminal screenshots or Markdown posts.
import { gb } from './util.mjs';

function gpuSummary(snap) {
  if (!snap?.gpu) return 'CPU / unsupported GPU';
  return snap.gpu.unified
    ? `${snap.gpu.name} (${gb(snap.gpu.vramTotalGB)} Metal limit)`
    : `${snap.gpu.name} (${gb(snap.gpu.vramTotalGB)} VRAM)`;
}

function modelShareLabel(snap, r) {
  const m = (snap?.models || []).find((x) => x.key === r.model);
  if (!m) return '';
  if (m.runtime === 'ollama') return `${m.gpuPercent}% GPU`;
  if (m.share) return `${m.share.onGpu}/${m.share.total} GPU layers`;
  return '';
}

function gpuLoadLine(r) {
  const g = r.gpuLoad;
  if (!g) return r.onBattery ? 'on battery' : '';
  const parts = [
    g.clockMHz && `${Math.round(g.clockMHz)} MHz`,
    g.powerW && `${Math.round(g.powerW)} W${g.limitW ? `/${Math.round(g.limitW)} W` : ''}`,
    g.tempC != null && `${Math.round(g.tempC)} °C`,
  ].filter(Boolean);
  if (r.onBattery) parts.push('on battery');
  return parts.join(', ');
}

/** Format benchmark results as a shareable Markdown block or terminal box. */
export function formatBenchCard(snap, results, { format = 'text' } = {}) {
  const hardware = `${gpuSummary(snap)} · ${gb(snap?.ram?.totalGB || 0)} RAM`;

  if (format === 'md') {
    const lines = [
      '### llm-doctor benchmark',
      `**Machine:** ${hardware}`,
      '',
      '| Model | Runtime | Context | Offload | Decode | Prefill | TTFT | GPU |',
      '|---|---|---:|---|---:|---:|---:|---|',
    ];
    for (const r of results) {
      const share = modelShareLabel(snap, r) || '-';
      const decode = `${r.tps.toFixed(1)} tok/s (${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)})`;
      const prefill = r.promptTps ? `${Math.round(r.promptTps)} tok/s` : '-';
      const ttft = `${r.ttft.toFixed(2)} s`;
      const load = gpuLoadLine(r) || '-';
      lines.push(`| ${r.model} | ${r.runtime} | ${r.ctx ?? '?'} | ${share} | ${decode} | ${prefill} | ${ttft} | ${load} |`);
    }
    return lines.join('\n');
  }

  const rows = [`Machine: ${hardware}`];
  for (const r of results) {
    const share = modelShareLabel(snap, r);
    const meta = [r.runtime, `${r.ctx ?? '?'} ctx`, share].filter(Boolean).join(', ');
    const prefill = r.promptTps ? ` · prompt ${Math.round(r.promptTps)} tok/s` : '';
    const load = gpuLoadLine(r);
    rows.push('');
    rows.push(`${r.model} (${meta})`);
    rows.push(`  Decode: ${r.tps.toFixed(1)} tok/s (${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)}) · TTFT ${r.ttft.toFixed(2)} s${prefill}`);
    if (load) rows.push(`  GPU:    ${load}`);
  }
  const width = Math.min(88, Math.max(44, ...rows.map((l) => l.length), 'llm-doctor benchmark'.length));
  const bar = '─'.repeat(width + 2);
  const pad = (s) => `│ ${s.slice(0, width).padEnd(width)} │`;
  return [
    `┌${bar}┐`,
    pad('llm-doctor benchmark'),
    `├${bar}┤`,
    ...rows.map(pad),
    `└${bar}┘`,
  ].join('\n');
}
