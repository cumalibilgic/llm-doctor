// What the machine has and what is using it: RAM, the GPU, the biggest processes.
import os from 'node:os';
import { spawn } from 'node:child_process';
import { run, toGB, parseNum, median } from './util.mjs';

const isWin = process.platform === 'win32';

/**
 * RAM macOS can hand out at once, from `vm_stat`, in bytes; null when it cannot be read. Pages count
 * as "inactive" when they hold files that were read earlier: they are given up when a program needs them.
 */
export function parseVmStat(text) {
  const pageSize = Number(text?.match(/page size of (\d+) bytes/)?.[1]);
  const pages = ['free', 'inactive', 'speculative'].map((k) => Number(text?.match(new RegExp(`^Pages ${k}:\\s+(\\d+)`, 'm'))?.[1]));
  const bytes = pageSize * pages.reduce((a, b) => a + b, 0);
  return Number.isFinite(bytes) ? bytes : null;
}

export function ram() {
  // On macOS os.freemem() counts only untouched pages, which is close to zero on a healthy Mac.
  const mac = process.platform === 'darwin' ? parseVmStat(run('vm_stat', [])) : null;
  return { totalGB: toGB(os.totalmem()), freeGB: toGB(mac ?? os.freemem()) };
}

/** NVIDIA GPU through nvidia-smi; null when there is none (or no driver tools). */
export function gpu() {
  const out = run('nvidia-smi', ['--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits']);
  if (!out) return null;
  const [name, total, used] = out.trim().split(/\r?\n/)[0].split(',').map((s) => s.trim());
  return { vendor: 'nvidia', name, vramTotalGB: parseNum(total) / 1024, vramUsedGB: parseNum(used) / 1024 };
}

/** Windows only: true when the laptop runs on its battery, false when plugged in, null when unknown. */
export function onBattery() {
  if (!isWin) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus']);
  return { Offline: true, Online: false }[out?.trim()] ?? null;
}

/** Lines of "clock, power draw, power limit" to the median of each; null where the driver says [N/A]. */
export function parseGpuSamples(text) {
  const rows = text.split(/\r?\n/).map((l) => l.split(',')).filter((r) => r.length === 3).map((r) => r.map(parseNum));
  const mid = (i) => { const xs = rows.map((r) => r[i]).filter(Number.isFinite); return xs.length ? median(xs) : null; };
  const load = { clockMHz: mid(0), powerW: mid(1), limitW: mid(2) };
  return load.clockMHz === null && load.powerW === null ? null : load;
}

/**
 * Watch the GPU while something else is measured. Its speed only means something under load: an idle
 * GPU always runs slowly. Returns a function that stops watching and gives the medians, or null.
 */
export function watchGpu() {
  const p = spawn('nvidia-smi', ['--id=0', '--query-gpu=clocks.gr,power.draw,enforced.power.limit',
    '--format=csv,noheader,nounits', '--loop-ms=500'], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  let text = '';
  p.on('error', () => {}); // no nvidia-smi: there is nothing to watch
  p.stdout.on('data', (d) => { text += d; });
  return () => { p.kill(); return parseGpuSamples(text); };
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

/** Windows only: the VRAM one process really holds, or null when it cannot be read. */
export function processVramGB(pid) {
  if (!isWin || !Number.isInteger(pid)) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    `(Get-Counter '\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage').CounterSamples | % { $_.CookedValue }`]);
  const values = (out || '').trim().split(/\r?\n/).filter(Boolean).map(Number).filter(Number.isFinite);
  return values.length ? toGB(values.reduce((a, b) => a + b, 0)) : null;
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
  return { platform: process.platform, ram: ram(), gpu: gpu(), sharedGpu: sharedGpuMemory(), onBattery: onBattery(), processes: topProcesses() };
}
