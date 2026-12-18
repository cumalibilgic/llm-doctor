import { spawnSync } from 'node:child_process';

const GiB = 2 ** 30;
export const toGB = (bytes) => bytes / GiB;
export const gb = (n) => `${n.toFixed(1)} GB`;

/**
 * Run a program without a shell. Returns stdout, or null if it is missing or fails.
 * withStderr: some CLIs (lms --estimate-only) print their answer on stderr when not on a terminal.
 */
export function run(cmd, args, { timeout = 60_000, withStderr = false } = {}) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', timeout, windowsHide: true });
  if (r.error || r.status !== 0) return null;
  return withStderr ? `${r.stdout}\n${r.stderr}` : r.stdout;
}

/** Like run(), but throws with the program's own message: for steps the user asked for. */
export function runOrThrow(cmd, args, { timeout = 300_000 } = {}) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', timeout, windowsHide: true });
  if (r.error) throw new Error(`${cmd} could not run: ${r.error.message}`);
  if (r.status !== 0) throw new Error(`${cmd} ${args.join(' ')} failed:\n${(r.stderr || r.stdout).trim().slice(-800)}`);
  return r.stdout;
}

export async function getJSON(url, { timeout = 3000, method = 'GET', body } = {}) {
  try {
    const res = await fetch(url, {
      method,
      headers: body ? { 'content-type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(timeout),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

/** Parse "6.95" or "6,95" (the CLI follows the system locale). */
export function parseNum(s) {
  if (s == null) return NaN;
  s = String(s).trim();
  if (s.includes(',') && !s.includes('.')) s = s.replace(',', '.');
  else s = s.replace(/,/g, '');
  return Number(s);
}

export const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
