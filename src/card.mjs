// Shareable benchmark cards for terminal screenshots or Markdown posts.
import { gb } from './util.mjs';
import { speedLine } from './speed.mjs';

/** On every card, so that whoever sees one can try it too. */
const TRY_IT = 'npx local-llm-doctor';
const REPO = 'github.com/cumalibilgic/llm-doctor';
const MD_FOOTER = `Measured with [\`${TRY_IT}\`](https://${REPO})`;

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
    for (const r of results.filter((x) => x.speed)) lines.push('', `**${r.model}:** ${speedLine(r.speed)}.`);
    lines.push('', MD_FOOTER);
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
    if (r.speed) rows.push(`  ${r.speed.verdict === 'normal' ? 'Normal' : 'Slow'}: ${Math.round(100 * r.speed.ratio)}% of the usual ~${Math.round(r.speed.usualTps)} tok/s for this GPU`);
  }
  const width = Math.min(88, Math.max(44, ...rows.map((l) => l.length), 'llm-doctor benchmark'.length));
  const bar = '─'.repeat(width + 2);
  const pad = (s) => `│ ${s.slice(0, width).padEnd(width)} │`;
  return [
    `┌${bar}┐`,
    pad('llm-doctor benchmark'),
    `├${bar}┤`,
    ...rows.map(pad),
    `├${bar}┤`,
    pad(TRY_IT),
    `└${bar}┘`,
  ].join('\n');
}

const esc = (s) => String(s ?? '')
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;');

const svgFooter = (width, height) => `  <text x="24" y="${height - 12}" fill="#8b949e" font-size="11" font-family="ui-monospace, Consolas, monospace">${TRY_IT}</text>
  <text x="${width - 24}" y="${height - 12}" text-anchor="end" fill="#6e7681" font-size="11">${REPO}</text>`;

/** Render a dark-mode shareable SVG card from benchmark results. */
export function formatBenchSvg(snap, results) {
  const rowH = 86;
  const headerH = 88;
  const footerH = 34;
  const width = 760;
  const height = headerH + Math.max(1, results.length) * rowH + footerH;
  const hardware = `${gpuSummary(snap)} · ${gb(snap?.ram?.totalGB || 0)} RAM`;

  const rows = results.map((r, i) => {
    const y = headerH + i * rowH;
    const share = modelShareLabel(snap, r);
    const meta = [r.runtime, `${r.ctx ?? '?'} ctx`, share].filter(Boolean).join(' · ');
    const prefill = r.promptTps ? `Prompt ${Math.round(r.promptTps)} tok/s · ` : '';
    const load = gpuLoadLine(r) || 'AC';
    const normal = r.speed?.verdict === 'normal';
    const verdict = r.speed
      ? `
  <text x="${width - 42}" y="${y + 68}" text-anchor="end" fill="${normal ? '#3fb950' : '#d29922'}" font-size="11.5">${normal ? 'normal for this GPU' : `${Math.round(100 * r.speed.ratio)}% of the usual speed`}</text>`
      : '';
    return `
  <rect x="24" y="${y}" width="${width - 48}" height="${rowH - 12}" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="42" y="${y + 27}" fill="#f0f6fc" font-size="16" font-weight="600">${esc(r.model)}</text>
  <text x="42" y="${y + 48}" fill="#8b949e" font-size="12.5">${esc(meta)}</text>
  <text x="42" y="${y + 66}" fill="#79c0ff" font-size="12">${esc(`${prefill}TTFT ${r.ttft.toFixed(2)} s · ${load}`)}</text>
  <text x="${width - 42}" y="${y + 36}" text-anchor="end" fill="#3fb950" font-size="24" font-weight="700">${r.tps.toFixed(1)} <tspan font-size="13" fill="#8b949e">tok/s</tspan></text>
  <text x="${width - 42}" y="${y + 52}" text-anchor="end" fill="#8b949e" font-size="11.5">${esc(`${r.tpsMin.toFixed(1)}–${r.tpsMax.toFixed(1)} range`)}</text>${verdict}`;
  }).join('');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">
  <rect width="${width}" height="${height}" rx="14" fill="#0d1117"/>
  <text x="24" y="38" fill="#f0f6fc" font-size="20" font-weight="700">llm-doctor benchmark</text>
  <text x="24" y="62" fill="#8b949e" font-size="13">${esc(hardware)}</text>
  <line x1="24" y1="76" x2="${width - 24}" y2="76" stroke="#21262d"/>${rows}
${svgFooter(width, height)}
</svg>`;
}

/** Render a dark-mode shareable SVG comparison card from `eval` results. */
export function formatEvalSvg(report) {
  const rowH = 74;
  const headerH = 88;
  const footerH = 34;
  const width = 760;
  const height = headerH + Math.max(1, report.results.length) * rowH + footerH;

  const rows = report.results.map((r, i) => {
    const y = headerH + i * rowH;
    const vram = r.vramGB != null ? gb(r.vramGB) : '-';
    const gpu = r.gpuPercent != null ? `${r.gpuPercent}% GPU` : 'GPU ?';
    const checks = r.totalChecks ? `${r.passed}/${r.totalChecks} checks` : 'no checks';
    const tps = r.tps != null ? r.tps.toFixed(1) : '?';
    const ttft = r.ttft != null ? `${r.ttft.toFixed(2)} s TTFT` : '';
    return `
  <rect x="24" y="${y}" width="${width - 48}" height="${rowH - 10}" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="42" y="${y + 26}" fill="#f0f6fc" font-size="16" font-weight="600">${esc(r.model)}</text>
  <text x="42" y="${y + 48}" fill="#8b949e" font-size="12.5">${esc(`${r.runtime} · ${vram} VRAM · ${gpu} · ${ttft}`)}</text>
  <text x="${width - 42}" y="${y + 30}" text-anchor="end" fill="#3fb950" font-size="22" font-weight="700">${esc(tps)} <tspan font-size="12" fill="#8b949e">tok/s</tspan></text>
  <text x="${width - 42}" y="${y + 50}" text-anchor="end" fill="#79c0ff" font-size="12">${esc(checks)}</text>`;
  }).join('');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">
  <rect width="${width}" height="${height}" rx="14" fill="#0d1117"/>
  <text x="24" y="38" fill="#f0f6fc" font-size="20" font-weight="700">llm-doctor eval</text>
  <text x="24" y="62" fill="#8b949e" font-size="13">${esc(`${report.prompts.length} prompt(s) · ${report.ctx} ctx`)}</text>
  <line x1="24" y1="76" x2="${width - 24}" y2="76" stroke="#21262d"/>${rows}
${svgFooter(width, height)}
</svg>`;
}

/** Pair before/after benchmark and snapshot results per model. */
export function pairBenchResults(beforeSnap, beforeBench, afterSnap, afterBench) {
  return (beforeBench || []).map((b) => {
    const a = (afterBench || []).find((x) => x.model === b.model && x.runtime === b.runtime)
      || (afterBench || []).find((x) => x.model === b.model);
    if (!a) return null;
    const speedup = b.tps > 0 ? a.tps / b.tps : null;
    return {
      model: b.model,
      runtime: b.runtime,
      beforeTps: b.tps,
      afterTps: a.tps,
      speedup,
      beforeCtx: b.ctx,
      afterCtx: a.ctx,
      beforeShare: modelShareLabel(beforeSnap, b),
      afterShare: modelShareLabel(afterSnap, a),
    };
  }).filter(Boolean);
}

/** Format before/after speed gains as terminal text or a Markdown table. */
export function formatBeforeAfterCard(pairs, snap, { format = 'text' } = {}) {
  const hardware = `${gpuSummary(snap)} · ${gb(snap?.ram?.totalGB || 0)} RAM`;
  if (format === 'md') {
    const lines = [
      '### llm-doctor before → after',
      `**Machine:** ${hardware}`,
      '',
      '| Model | Before | After | Speedup |',
      '|---|---|---|---:|',
    ];
    for (const p of pairs) {
      const bMeta = [p.beforeCtx && `${p.beforeCtx} ctx`, p.beforeShare].filter(Boolean).join(', ');
      const aMeta = [p.afterCtx && `${p.afterCtx} ctx`, p.afterShare].filter(Boolean).join(', ');
      const bStr = `${p.beforeTps.toFixed(1)} tok/s${bMeta ? ` (${bMeta})` : ''}`;
      const aStr = `${p.afterTps.toFixed(1)} tok/s${aMeta ? ` (${aMeta})` : ''}`;
      const gain = p.speedup ? `${p.speedup.toFixed(2)}×` : '-';
      lines.push(`| ${p.model} | ${bStr} | ${aStr} | **${gain}** |`);
    }
    lines.push('', MD_FOOTER);
    return lines.join('\n');
  }

  const lines = [`Before → After (${hardware})`];
  for (const p of pairs) {
    const gain = p.speedup ? ` (${p.speedup.toFixed(2)}×)` : '';
    const shareDiff = p.beforeShare && p.afterShare && p.beforeShare !== p.afterShare
      ? `  [${p.beforeShare} → ${p.afterShare}]`
      : '';
    lines.push(`  ${p.model}: ${p.beforeTps.toFixed(1)} → ${p.afterTps.toFixed(1)} tok/s${gain}${shareDiff}`);
  }
  return lines.join('\n');
}

/** Render a dark-mode SVG card highlighting before → after speedup. */
export function formatBeforeAfterSvg(pairs, snap) {
  const rowH = 82;
  const headerH = 88;
  const footerH = 34;
  const width = 760;
  const height = headerH + Math.max(1, pairs.length) * rowH + footerH;
  const hardware = `${gpuSummary(snap)} · ${gb(snap?.ram?.totalGB || 0)} RAM`;

  const rows = pairs.map((p, i) => {
    const y = headerH + i * rowH;
    const bMeta = [p.beforeCtx && `${p.beforeCtx} ctx`, p.beforeShare].filter(Boolean).join(' · ');
    const aMeta = [p.afterCtx && `${p.afterCtx} ctx`, p.afterShare].filter(Boolean).join(' · ');
    const gain = p.speedup ? `${p.speedup.toFixed(2)}×` : '';
    return `
  <rect x="24" y="${y}" width="${width - 48}" height="${rowH - 12}" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="42" y="${y + 25}" fill="#f0f6fc" font-size="16" font-weight="600">${esc(p.model)}</text>
  <text x="42" y="${y + 46}" fill="#f85149" font-size="13">${esc(`Before: ${p.beforeTps.toFixed(1)} tok/s${bMeta ? ` (${bMeta})` : ''}`)}</text>
  <text x="42" y="${y + 63}" fill="#3fb950" font-size="13">${esc(`After:  ${p.afterTps.toFixed(1)} tok/s${aMeta ? ` (${aMeta})` : ''}`)}</text>
  <text x="${width - 42}" y="${y + 44}" text-anchor="end" fill="#3fb950" font-size="24" font-weight="700">${esc(gain)}</text>`;
  }).join('');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">
  <rect width="${width}" height="${height}" rx="14" fill="#0d1117"/>
  <text x="24" y="38" fill="#f0f6fc" font-size="20" font-weight="700">llm-doctor fix · before → after</text>
  <text x="24" y="62" fill="#8b949e" font-size="13">${esc(hardware)}</text>
  <line x1="24" y1="76" x2="${width - 24}" y2="76" stroke="#21262d"/>${rows}
${svgFooter(width, height)}
</svg>`;
}
