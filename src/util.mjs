import { spawnSync, execFile } from 'node:child_process';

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

/** Like run(), but without blocking, so that independent questions can be asked at the same time. */
export function runAsync(cmd, args, { timeout = 60_000 } = {}) {
  return new Promise((resolve) => {
    execFile(cmd, args, { encoding: 'utf8', timeout, windowsHide: true, maxBuffer: 16 << 20 },
      (error, stdout) => resolve(error ? null : stdout));
  });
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

/**
 * Parse CLI flags and positional args. Supports both `--flag val` and `--flag=val`.
 * Returns `{ cmd, positional, flags, values, unknown }`.
 */
export function parseCliArgs(argv, { flags = [], valueFlags = [], optionalValueFlags = [] } = {}) {
  const flagSet = new Set(flags);
  const valueSet = new Set(valueFlags);
  const optionalSet = new Set(optionalValueFlags);
  const parsedFlags = new Set();
  const values = {};
  const positional = [];
  let unknown = null;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const eq = a.indexOf('=');
      const name = eq >= 0 ? a.slice(0, eq) : a;
      if (valueSet.has(name)) {
        values[name] = eq >= 0 ? a.slice(eq + 1) : argv[++i];
      } else if (optionalSet.has(name)) {
        parsedFlags.add(name);
        if (eq >= 0) values[name] = a.slice(eq + 1);
      } else if (flagSet.has(name) && eq < 0) {
        parsedFlags.add(name);
      } else {
        unknown = unknown || a;
      }
    } else if (a.startsWith('-') && a.length > 1) {
      if (flagSet.has(a)) parsedFlags.add(a);
      else unknown = unknown || a;
    } else {
      positional.push(a);
    }
  }
  return { cmd: positional[0] || 'doctor', positional, flags: parsedFlags, values, unknown };
}
