// Ollama shortens a prompt that does not fit in the context and answers as if nothing happened: the app gets
// a normal reply, and the only trace is a line in the server's log. Only those lines are read here.
import { openSync, readSync, closeSync, fstatSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { runAsync } from './util.mjs';

export const RECENT_MS = 24 * 3600 * 1000;
const TAIL_BYTES = 4 << 20;

/**
 * Prompts that were cut off since `now - RECENT_MS`: how many, when the last one was, and the longest of
 * them (its length, and what the model got of it, in tokens). Null when there were none.
 */
export function parseTruncations(text, now = Date.now()) {
  const cuts = [];
  for (const line of (text || '').split(/\r?\n/)) {
    if (!line.includes('truncating input prompt')) continue;
    const field = (name) => Number(line.match(new RegExp(`\\b${name}=(\\d+)`))?.[1]);
    const at = Date.parse(line.match(/\btime=(\S+)/)?.[1]);
    const prompt = field('prompt'), kept = field('new');
    if (at >= now - RECENT_MS && prompt > kept) cuts.push({ at, prompt, kept });
  }
  if (!cuts.length) return null;
  const longest = cuts.reduce((a, b) => (b.prompt > a.prompt ? b : a));
  return { count: cuts.length, lastAt: new Date(Math.max(...cuts.map((c) => c.at))).toISOString(), prompt: longest.prompt, kept: longest.kept };
}

/** The end of a file, which is all that matters in a log; null when it cannot be read. */
function tail(path) {
  let fd;
  try {
    fd = openSync(path, 'r');
    const { size } = fstatSync(fd);
    const buf = Buffer.alloc(Math.min(size, TAIL_BYTES));
    return buf.toString('utf8', 0, readSync(fd, buf, 0, buf.length, size - buf.length));
  } catch {
    return null;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

/** What a local Ollama cut off lately, or null when there was nothing or its log cannot be read. */
export async function ollamaTruncations() {
  if (process.platform === 'linux') { // the installer runs it as a service, which logs to the journal
    const journal = await runAsync('journalctl', ['-u', 'ollama', '--since', '24 hours ago', '--no-pager', '-o', 'cat', '-g', 'truncating input prompt'], { timeout: 5000 });
    if (journal) return parseTruncations(journal);
  }
  return parseTruncations(tail(process.platform === 'win32'
    ? join(process.env.LOCALAPPDATA || '', 'Ollama', 'server.log')
    : join(homedir(), '.ollama', 'logs', 'server.log')));
}
