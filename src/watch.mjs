// Live monitor: periodically snapshot machine & loaded models to catch mid-chat VRAM spill or throttling.
import { doctor } from './doctor.mjs';
import { run, parseNum, gb } from './util.mjs';

function bar(fraction, width = 20) {
  const clamped = Math.max(0, Math.min(1, fraction || 0));
  const filled = Math.round(clamped * width);
  return `[${'█'.repeat(filled)}${'░'.repeat(width - filled)}] ${Math.round(clamped * 100)}%`;
}

/** Read instantaneous NVIDIA clock, power, and temperature when available. */
export function liveNvidiaLoad() {
  const out = run('nvidia-smi', ['--id=0', '--query-gpu=clocks.gr,power.draw,temperature.gpu', '--format=csv,noheader,nounits'], { timeout: 2000 });
  if (!out) return null;
  const parts = out.trim().split(/\r?\n/)[0].split(',').map((s) => parseNum(s));
  if (parts.length < 3) return null;
  const [clockMHz, powerW, tempC] = parts;
  return {
    clockMHz: Number.isFinite(clockMHz) ? clockMHz : null,
    powerW: Number.isFinite(powerW) ? powerW : null,
    tempC: Number.isFinite(tempC) ? tempC : null,
  };
}

/** Render one live monitoring frame as plain text. */
export function formatWatchFrame(snap, findings, { liveGpu = null, time = new Date().toLocaleTimeString() } = {}) {
  const ramUsed = snap.ram.totalGB - snap.ram.freeGB;
  const lines = [
    `llm-doctor watch  (${time})  —  Ctrl+C to quit`,
    '',
    `RAM   ${bar(ramUsed / snap.ram.totalGB)}  ${gb(ramUsed)} / ${gb(snap.ram.totalGB)}`,
  ];

  if (snap.gpu) {
    const label = snap.gpu.unified ? 'Metal' : 'VRAM ';
    const vramStr = `${gb(snap.gpu.vramUsedGB)} / ${gb(snap.gpu.vramTotalGB)}`;
    const liveParts = liveGpu ? [
      liveGpu.clockMHz != null && `${Math.round(liveGpu.clockMHz)} MHz`,
      liveGpu.powerW != null && `${Math.round(liveGpu.powerW)} W`,
      liveGpu.tempC != null && `${Math.round(liveGpu.tempC)} °C`,
    ].filter(Boolean) : [];
    const suffix = liveParts.length ? `  (${liveParts.join(', ')})` : '';
    lines.push(`${label} ${bar(snap.gpu.vramUsedGB / snap.gpu.vramTotalGB)}  ${vramStr}  ${snap.gpu.name}${suffix}`);
    if (snap.sharedGpu?.usedGB > 0.25) {
      lines.push(`Spill ${gb(snap.sharedGpu.usedGB)} in shared system RAM`);
    }
  } else {
    lines.push('GPU   no supported GPU found');
  }

  lines.push('');
  if (!snap.models.length) {
    lines.push('Models: none loaded');
  } else {
    lines.push('Loaded models:');
    for (const m of snap.models) {
      const share = m.runtime === 'ollama'
        ? `${m.gpuPercent}% GPU`
        : m.share ? `${m.share.onGpu}/${m.share.total} GPU layers` : 'GPU share unknown';
      lines.push(`  • ${m.key} (${m.runtime}, ${m.ctx ?? '?'} ctx, ${share})`);
    }
  }

  const alerts = (findings || []).filter((f) => f.level === 'error' || f.level === 'warn');
  if (alerts.length) {
    lines.push('');
    for (const a of alerts) {
      lines.push(`${a.level === 'error' ? '✖' : '▲'} ${a.title}`);
    }
  } else if (snap.models.length) {
    lines.push('');
    lines.push('✔ No active slowdowns detected');
  }

  return lines.join('\n');
}

export async function watch({ intervalSec = 2, write = (s) => process.stdout.write(s), once = false } = {}) {
  let stopped = false;
  const onSigint = () => { stopped = true; };
  process.once('SIGINT', onSigint);
  try {
    while (!stopped) {
      const { snap, findings } = await doctor();
      const liveGpu = snap.gpu?.vendor === 'nvidia' ? liveNvidiaLoad() : null;
      const frame = formatWatchFrame(snap, findings, { liveGpu });
      write((process.stdout.isTTY ? '\x1b[2J\x1b[H' : '\n---\n') + frame + '\n');
      if (once || stopped) break;
      await new Promise((r) => setTimeout(r, Math.max(0.5, intervalSec) * 1000));
    }
  } finally {
    process.off('SIGINT', onSigint);
  }
}
