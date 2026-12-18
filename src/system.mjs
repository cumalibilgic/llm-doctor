// What the machine has and what is using it: RAM, the GPU, the biggest processes.
import os from 'node:os';
import { run, toGB, parseNum } from './util.mjs';

const isWin = process.platform === 'win32';

export function ram() {
  return { totalGB: toGB(os.totalmem()), freeGB: toGB(os.freemem()) };
}

/** NVIDIA GPU through nvidia-smi; null when there is none (or no driver tools). */
export function gpu() {
  const out = run('nvidia-smi', ['--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits']);
  if (!out) return null;
  const [name, total, used] = out.trim().split(/\r?\n/)[0].split(',').map((s) => s.trim());
  return { vendor: 'nvidia', name, vramTotalGB: parseNum(total) / 1024, vramUsedGB: parseNum(used) / 1024 };
}

/**
 * Windows only: how much GPU memory lives in shared system RAM. When a model does not fit in VRAM,
 * the NVIDIA driver can quietly move part of it there ("sysmem fallback"), which is much slower.
 */
export function sharedGpuMemory() {
  if (!isWin) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    "(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples | % { $_.CookedValue }"]);
  if (!out) return null;
  const values = out.trim().split(/\r?\n/).map(Number).filter(Number.isFinite);
  return values.length ? { usedGB: toGB(Math.max(...values)) } : null;
}

/** The programs using the most RAM, with the processes of one program (a browser's tabs) added up. */
export function topProcesses(n = 5) {
  const byName = new Map();
  if (isWin) {
    const out = run('powershell', ['-NoProfile', '-Command',
      'Get-Process | % { $_.ProcessName + "|" + $_.WorkingSet64 }']);
    for (const line of (out || '').split(/\r?\n/)) {
      const [name, bytes] = line.split('|');
      if (name && bytes) byName.set(name, (byName.get(name) || 0) + Number(bytes));
    }
  } else {
    const out = run('ps', ['-axo', 'rss=,comm=']);
    for (const line of (out || '').split('\n')) {
      const m = line.trim().match(/^(\d+)\s+(.+)$/);
      if (!m) continue;
      const name = m[2].split('/').pop();
      byName.set(name, (byName.get(name) || 0) + Number(m[1]) * 1024);
    }
  }
  return [...byName].map(([name, bytes]) => ({ name, gb: toGB(bytes) }))
    .sort((a, b) => b.gb - a.gb).slice(0, n);
}

export function snapshotSystem() {
  return { platform: process.platform, ram: ram(), gpu: gpu(), sharedGpu: sharedGpuMemory(), processes: topProcesses() };
}
