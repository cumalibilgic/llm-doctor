// What the machine has and what is using it: RAM, the GPU, the biggest processes.
import os from 'node:os';
import { readFileSync, readdirSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { run, runAsync, toGB, parseNum, median } from './util.mjs';

const isWin = process.platform === 'win32';
const isMac = process.platform === 'darwin';
const isLinux = process.platform === 'linux';
const MIN_DISCRETE_VRAM_GB = 2;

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

const NVIDIA_QUERY = ['nvidia-smi', ['--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits']];

/** NVIDIA GPU(s) through nvidia-smi; null when there is none (or no driver tools). */
export const nvidiaGpus = () => parseNvidiaGpus(run(...NVIDIA_QUERY));

/** Parse `pmset -g batt` output on macOS. */
export function parseMacBattery(text) {
  if (!text) return null;
  if (/Battery Power/i.test(text)) return true;
  if (/AC Power/i.test(text)) return false;
  return null;
}

/** Parse `/sys/class/power_supply/BAT<n>/status` values on Linux. */
export function parseLinuxBattery(statuses) {
  const list = (statuses || []).map((s) => s.trim()).filter(Boolean);
  if (!list.length) return null;
  if (list.some((s) => /^Discharging$/i.test(s))) return true;
  if (list.some((s) => /^(Charging|Full|Not charging)$/i.test(s))) return false;
  return null;
}

function linuxBattery() {
  try {
    const entries = readdirSync('/sys/class/power_supply').filter((d) => /^BAT/i.test(d));
    const statuses = entries.map((d) => {
      try { return readFileSync(`/sys/class/power_supply/${d}/status`, 'utf8'); } catch { return ''; }
    });
    return parseLinuxBattery(statuses);
  } catch {
    return null;
  }
}

/** Parse Apple Silicon GPU & Metal unified memory limit from macOS tools. */
export function parseMacGpu({ profilerJson, wiredLimitMB, totalMemBytes, vmStatText }) {
  let displays = [];
  try { displays = JSON.parse(profilerJson || '{}').SPDisplaysDataType || []; } catch { return null; }
  const apple = displays.find((d) => /apple/i.test(d.spdisplays_vendor || '') || /apple/i.test(d.sppci_model || ''));
  if (!apple) return null;
  const totalGB = toGB(totalMemBytes || 0);
  if (!totalGB) return null;
  const limitMB = Number(wiredLimitMB);
  // macOS reserves ~67% of unified memory up to 32 GB and ~75% above 32 GB when iogpu.wired_limit_mb is 0/unset.
  const vramTotalGB = Number.isFinite(limitMB) && limitMB > 0
    ? limitMB / 1024
    : totalGB * (totalGB > 32 ? 0.75 : 0.67);
  const pageSize = Number(vmStatText?.match(/page size of (\d+) bytes/)?.[1]);
  const wiredPages = Number(vmStatText?.match(/^Pages wired down:\s+(\d+)/m)?.[1]);
  const wiredBytes = Number.isFinite(pageSize) && Number.isFinite(wiredPages) ? pageSize * wiredPages : 0;
  return {
    vendor: 'apple',
    unified: true,
    name: apple.sppci_model || 'Apple GPU',
    vramTotalGB,
    vramUsedGB: toGB(wiredBytes),
  };
}

function macGpu() {
  if (!isMac) return null;
  return parseMacGpu({
    profilerJson: run('system_profiler', ['SPDisplaysDataType', '-json'], { timeout: 10_000 }),
    wiredLimitMB: run('sysctl', ['-n', 'iogpu.wired_limit_mb']),
    totalMemBytes: os.totalmem(),
    vmStatText: run('vm_stat', []),
  });
}

/** Parse AMD GPU entries read from Linux `/sys/class/drm/card<n>/device`. */
export function parseLinuxAmdSysfs(cards) {
  const list = (cards || []).map((c) => {
    if (!/^0x1002$/i.test((c.vendor || '').trim())) return null;
    const total = Number(c.vramTotalBytes), used = Number(c.vramUsedBytes);
    if (!Number.isFinite(total) || !Number.isFinite(used)) return null;
    const vramTotalGB = toGB(total);
    if (vramTotalGB < MIN_DISCRETE_VRAM_GB) return null;
    return { vendor: 'amd', name: (c.name || '').trim() || 'AMD GPU', vramTotalGB, vramUsedGB: toGB(used) };
  }).filter(Boolean).sort((a, b) => b.vramTotalGB - a.vramTotalGB);
  return list[0] || null;
}

/** Parse `rocm-smi --showmeminfo vram --showproductname --json` fallback on Linux. */
export function parseRocmSmi(jsonText) {
  let data;
  try { data = JSON.parse(jsonText || '{}'); } catch { return null; }
  const gpus = Object.values(data).map((card) => {
    const total = Number(card['VRAM Total Memory (B)']);
    const used = Number(card['VRAM Total Used Memory (B)']);
    if (!Number.isFinite(total) || !Number.isFinite(used)) return null;
    const vramTotalGB = toGB(total);
    if (vramTotalGB < MIN_DISCRETE_VRAM_GB) return null;
    return { vendor: 'amd', name: card['Card series'] || card['Card model'] || 'AMD GPU', vramTotalGB, vramUsedGB: toGB(used) };
  }).filter(Boolean).sort((a, b) => b.vramTotalGB - a.vramTotalGB);
  return gpus[0] || null;
}

function linuxAmdGpu() {
  if (!isLinux) return null;
  try {
    const cards = readdirSync('/sys/class/drm').filter((d) => /^card\d+$/.test(d)).map((d) => {
      const read = (f) => { try { return readFileSync(`/sys/class/drm/${d}/device/${f}`, 'utf8'); } catch { return ''; } };
      return {
        vendor: read('vendor'),
        vramTotalBytes: read('mem_info_vram_total'),
        vramUsedBytes: read('mem_info_vram_used'),
        name: read('product_name') || read('marketing_name'),
      };
    });
    const found = parseLinuxAmdSysfs(cards);
    if (found) return found;
  } catch {}
  return parseRocmSmi(run('rocm-smi', ['--showmeminfo', 'vram', '--showproductname', '--json']));
}

const VENDORS = { 4318: 'nvidia', 4098: 'amd', 32902: 'intel' }; // PCI vendor ids 10DE, 1002, 8086

/**
 * Pick the graphics card from "card|id|vendor|VRAM|name" and "used|id|bytes" lines. Windows keeps
 * entries of older driver sessions, so only a card whose id also has a usage counter is there now.
 */
export function parseWindowsGpus(text) {
  const rows = (text || '').split(/\r?\n/).map((l) => l.trim().split('|'));
  const used = new Map(rows.filter((r) => r[0] === 'used').map((r) => [r[1], Number(r[2])]));
  return rows.filter((r) => r[0] === 'card' && used.has(r[1])).map(([, id, vendor, vram, ...name]) => ({
    vendor: VENDORS[vendor] || 'other', name: name.join('|'), vramTotalGB: toGB(Number(vram)), vramUsedGB: toGB(used.get(id)),
  })).filter((g) => g.vramTotalGB >= MIN_DISCRETE_VRAM_GB).sort((a, b) => b.vramTotalGB - a.vramTotalGB)[0] || null;
}

/** Any graphics card on Windows, from what the system itself knows about it. */
function windowsGpu() {
  if (!isWin) return null;
  return parseWindowsGpus(run('powershell', ['-NoProfile', '-Command', `
    [Console]::OutputEncoding = [Text.Encoding]::UTF8
    Get-ChildItem 'HKLM:\\SOFTWARE\\Microsoft\\DirectX' -EA 0 | % { $p = Get-ItemProperty $_.PSPath
      if ($p.AdapterLuid) { 'card|{0}|{1}|{2}|{3}' -f $p.AdapterLuid, $p.VendorId, $p.DedicatedVideoMemory, $p.Description } }
    (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -EA 0).CounterSamples | % {
      if ($_.InstanceName -match 'luid_0x([0-9a-f]+)_0x([0-9a-f]+)') {
        'used|{0}|{1}' -f ([Convert]::ToInt64($Matches[1], 16) * 4294967296 + [Convert]::ToInt64($Matches[2], 16)), [int64]$_.CookedValue } }
    exit 0`]));
}

export function gpu() {
  return nvidiaGpus().primary ?? macGpu() ?? linuxAmdGpu() ?? windowsGpu();
}

export function parseOnBattery(text) {
  return { Offline: true, Online: false }[text?.trim()] ?? null;
}

/** True when the laptop runs on its battery, false when plugged in, null when unknown. */
export function onBattery() {
  if (isWin) {
    const out = run('powershell', ['-NoProfile', '-Command',
      'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus']);
    return parseOnBattery(out);
  }
  if (isMac) return parseMacBattery(run('pmset', ['-g', 'batt']));
  if (isLinux) return linuxBattery();
  return null;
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
async function winSnapshotMetrics() {
  const out = await runAsync('powershell', ['-NoProfile', '-Command', `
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

export async function snapshotSystem() {
  const [nvidia, win] = await Promise.all([runAsync(...NVIDIA_QUERY), isWin ? winSnapshotMetrics() : null]);
  const nv = parseNvidiaGpus(nvidia);
  const primary = nv.primary ?? macGpu() ?? linuxAmdGpu() ?? windowsGpu();
  const extra = win ?? { onBattery: onBattery(), sharedGpu: null, processes: topProcesses() };
  return {
    platform: process.platform,
    ram: ram(),
    gpu: primary,
    ...(nv.gpus.length > 1 ? { gpus: nv.gpus } : {}),
    sharedGpu: extra.sharedGpu,
    onBattery: extra.onBattery,
    processes: extra.processes,
  };
}
