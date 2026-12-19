// What the machine has and what is using it: RAM, the GPU, the biggest processes.
import os from 'node:os';
import { readFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { run, toGB, parseNum, median } from './util.mjs';

const isWin = process.platform === 'win32';
const isLinux = process.platform === 'linux';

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

/**
 * Available RAM on Linux from `/proc/meminfo` (`MemAvailable`, in kB), in bytes; null if absent.
 * Unlike `os.freemem()`, `MemAvailable` includes reclaimable page cache so healthy caches do not look like low RAM.
 */
export function parseProcMeminfo(text) {
  const kb = Number(text?.match(/^MemAvailable:\s+(\d+)\s+kB/m)?.[1]);
  return Number.isFinite(kb) && kb > 0 ? kb * 1024 : null;
}

function linuxAvailableRam() {
  try {
    return parseProcMeminfo(readFileSync('/proc/meminfo', 'utf8'));
  } catch {
    return null;
  }
}

export function ram() {
  // On macOS and Linux os.freemem() counts only untouched pages, which is close to zero on a healthy machine.
  const avail = process.platform === 'darwin'
    ? parseVmStat(run('vm_stat', []))
    : isLinux ? linuxAvailableRam() : null;
  return { totalGB: toGB(os.totalmem()), freeGB: toGB(avail ?? os.freemem()) };
}

/** Parse CSV rows from `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits`. */
export function parseNvidiaGpus(text) {
  const gpus = (text || '').trim().split(/\r?\n/).filter(Boolean).map((line) => {
    const parts = line.split(',').map((s) => s.trim());
    if (parts.length < 3) return null;
    const total = parseNum(parts[1]), used = parseNum(parts[2]);
    if (!parts[0] || !Number.isFinite(total) || !Number.isFinite(used)) return null;
    return { vendor: 'nvidia', name: parts[0], vramTotalGB: total / 1024, vramUsedGB: used / 1024 };
  }).filter(Boolean);
  if (!gpus.length) return { primary: null, gpus: [] };
  const primary = [...gpus].sort((a, b) => b.vramTotalGB - a.vramTotalGB)[0];
  return { primary, gpus };
}

/** NVIDIA GPU(s) through nvidia-smi; null when there is none (or no driver tools). */
export function nvidiaGpus() {
  const out = run('nvidia-smi', ['--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits']);
  return parseNvidiaGpus(out);
}

export function gpu() {
  return nvidiaGpus().primary;
}

export function parseOnBattery(text) {
  return { Offline: true, Online: false }[text?.trim()] ?? null;
}

/** Windows only: true when the laptop runs on its battery, false when plugged in, null when unknown. */
export function onBattery() {
  if (!isWin) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus']);
  return parseOnBattery(out);
}

/** Lines of "clock, power draw, power limit[, temp C]" to the median of each; null where the driver says [N/A]. */
export function parseGpuSamples(text) {
  const rows = text.split(/\r?\n/).map((l) => l.split(',')).filter((r) => r.length === 3 || r.length === 4).map((r) => r.map(parseNum));
  const mid = (i) => { const xs = rows.map((r) => r[i]).filter(Number.isFinite); return xs.length ? median(xs) : null; };
  const tempC = mid(3);
  const load = { clockMHz: mid(0), powerW: mid(1), limitW: mid(2), ...(tempC !== null ? { tempC } : {}) };
  return load.clockMHz === null && load.powerW === null ? null : load;
}

/**
 * Watch the GPU while something else is measured. Its speed only means something under load: an idle
 * GPU always runs slowly. Returns a function that stops watching and gives the medians, or null.
 */
export function watchGpu() {
  const p = spawn('nvidia-smi', ['--id=0', '--query-gpu=clocks.gr,power.draw,enforced.power.limit,temperature.gpu',
    '--format=csv,noheader,nounits', '--loop-ms=500'], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  let text = '';
  p.on('error', () => {}); // no nvidia-smi: there is nothing to watch
  p.stdout.on('data', (d) => { text += d; });
  return () => { p.kill(); return parseGpuSamples(text); };
}

export function parseSharedGpu(out) {
  if (!out) return null;
  const values = out.trim().split(/\r?\n/).filter(Boolean).map(Number).filter(Number.isFinite);
  return values.length ? { usedGB: toGB(Math.max(...values)) } : null;
}

/**
 * Windows only: how much GPU memory lives in shared system RAM. When a model does not fit in VRAM,
 * the NVIDIA driver can quietly move part of it there ("sysmem fallback"), which is much slower.
 */
export function sharedGpuMemory() {
  if (!isWin) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    "(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -EA 0).CounterSamples | % { $_.CookedValue }"]);
  return parseSharedGpu(out);
}

/** Windows only: the VRAM one process really holds, or null when it cannot be read. */
export function processVramGB(pid) {
  if (!isWin || !Number.isInteger(pid)) return null;
  const out = run('powershell', ['-NoProfile', '-Command',
    `(Get-Counter '\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage' -EA 0).CounterSamples | % { $_.CookedValue }`]);
  const values = (out || '').trim().split(/\r?\n/).filter(Boolean).map(Number).filter(Number.isFinite);
  return values.length ? toGB(values.reduce((a, b) => a + b, 0)) : null;
}

function sumProcesses(lines, parseLine) {
  const byName = new Map();
  for (const line of lines) {
    const parsed = parseLine(line);
    if (parsed) byName.set(parsed.name, (byName.get(parsed.name) || 0) + parsed.bytes);
  }
  return [...byName].map(([name, bytes]) => ({ name, gb: toGB(bytes) }))
    .sort((a, b) => b.gb - a.gb);
}

function parseWinProcessLine(line) {
  const [name, bytes] = line.split('|');
  const num = Number(bytes);
  return name && Number.isFinite(num) ? { name, bytes: num } : null;
}

/** The programs using the most RAM, with the processes of one program (a browser's tabs) added up. */
export function topProcesses(n = 5) {
  if (isWin) {
    const out = run('powershell', ['-NoProfile', '-Command',
      'Get-Process | % { $_.ProcessName + "|" + $_.WorkingSet64 }']);
    return sumProcesses((out || '').split(/\r?\n/), parseWinProcessLine).slice(0, n);
  }
  const out = run('ps', ['-axo', 'rss=,comm=']);
  return sumProcesses((out || '').split('\n'), (line) => {
    const m = line.trim().match(/^(\d+)\s+(.+)$/);
    return m ? { name: m[2].split('/').pop(), bytes: Number(m[1]) * 1024 } : null;
  }).slice(0, n);
}

/** Collect battery, shared GPU usage and top processes in a single PowerShell invocation. */
function winSnapshotMetrics() {
  const out = run('powershell', ['-NoProfile', '-Command', `
    try { Add-Type -AssemblyName System.Windows.Forms; 'BAT|' + [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus } catch {}
    (Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -EA 0).CounterSamples | % { 'SHR|' + $_.CookedValue }
    Get-Process | % { 'PRC|' + $_.ProcessName + '|' + $_.WorkingSet64 }
  `]);
  if (!out) return { onBattery: null, sharedGpu: null, processes: [] };
  const batLine = out.split(/\r?\n/).find((l) => l.startsWith('BAT|'))?.slice(4);
  const sharedLines = out.split(/\r?\n/).filter((l) => l.startsWith('SHR|')).map((l) => l.slice(4)).join('\n');
  const procLines = out.split(/\r?\n/).filter((l) => l.startsWith('PRC|')).map((l) => l.slice(4));
  return {
    onBattery: parseOnBattery(batLine),
    sharedGpu: parseSharedGpu(sharedLines),
    processes: sumProcesses(procLines, parseWinProcessLine).slice(0, 5),
  };
}

export function snapshotSystem() {
  const { primary, gpus } = nvidiaGpus();
  const extra = isWin ? winSnapshotMetrics() : { onBattery: null, sharedGpu: null, processes: topProcesses() };
  return {
    platform: process.platform,
    ram: ram(),
    gpu: primary,
    ...(gpus.length > 1 ? { gpus } : {}),
    sharedGpu: extra.sharedGpu,
    onBattery: extra.onBattery,
    processes: extra.processes,
  };
}
