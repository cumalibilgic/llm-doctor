// How a model is really loaded: read from the running llama-server process, not from an estimate.
// LM Studio's CLI reports the context length but not how many layers went to the GPU.
import { openSync, readSync, closeSync, statSync } from 'node:fs';
import { basename } from 'node:path';
import { run, runAsync } from './util.mjs';

/** Split a command line into arguments, honouring double quotes (paths with spaces). */
export function splitArgs(line) {
  return (line.match(/(?:"[^"]*"|[^\s"])+/g) || []).map((a) => a.replace(/"/g, ''));
}

/** LM Studio starts its own copy of llama-server, from this folder in its home. */
const LMSTUDIO_ENGINE = /\/(?:\.lmstudio|\.cache\/lm-studio)\/extensions\/backends\//i;

/** The program in a command line: everything before the first option, as its path may have spaces. */
const programOf = (line) => line.split(/\s+-/)[0].replace(/"/g, '').replace(/\\/g, '/').trim();

/** The value of -ngl. null when llama-server chooses by itself: with "auto", which is also its default. */
const layerCount = (value) => (value === 'all' ? Infinity : /^\d+$/.test(value ?? '') ? Number(value) : null);

/** The load settings in one llama-server command line, or null when it has none. */
export function parseEngine(line) {
  const args = splitArgs(line);
  const value = (...names) => {
    for (let i = 0; i < args.length; i++) {
      for (const n of names) {
        if (args[i] === n) return args[i + 1];
        if (args[i].startsWith(`${n}=`)) return args[i].slice(n.length + 1);
      }
    }
  };
  const layers = value('--n-gpu-layers', '--gpu-layers', '-ngl');
  const path = value('--model', '-m');
  const repo = value('--hf-repo', '-hf', '-hfr');
  if ((!path && !repo) || !/(?:^|\/)llama-server(?:\.exe)?$/i.test(programOf(line))) return null;
  const faVal = value('--flash-attn', '-fa');
  const hasFa = args.includes('--flash-attn') || args.includes('-fa') || args.some((a) => /^(--flash-attn|-fa)=/.test(a));
  const flashAttn = hasFa
    ? (faVal && /^(off|false|0)$/i.test(faVal) ? false : faVal && /^(auto)$/i.test(faVal) ? 'auto' : true)
    : undefined;
  const kvTypeK = value('--cache-type-k', '-ctk') || null;
  const kvTypeV = value('--cache-type-v', '-ctv') || null;
  const kvNoOffload = args.includes('--no-kv-offload') || args.includes('-nkvo');
  const kvUnified = args.includes('--kv-unified') || args.includes('-kvu') ? true
    : args.includes('--no-kv-unified') || args.includes('-no-kvu') ? false : undefined;
  const port = Number(value('--port')) || undefined;
  const host = value('--host') || undefined;
  const alias = value('--alias', '-a') || undefined;
  return {
    path,
    ...(path ? {} : { repo }), // the file is in a cache; the server knows where
    gpuLayers: layerCount(layers),
    ctx: Number(value('--ctx-size', '-c')) || undefined,
    loadMode: value('--load-mode') || null,
    ...(LMSTUDIO_ENGINE.test(programOf(line)) ? { fromLmStudio: true } : {}),
    locked: args.includes('--mlock') || /mlock/.test(value('--load-mode') || ''),
    ...(flashAttn !== undefined ? { flashAttn } : {}),
    ...(kvTypeK ? { kvTypeK } : {}),
    ...(kvTypeV ? { kvTypeV } : {}),
    ...(kvNoOffload ? { kvOffload: false } : {}),
    ...(kvUnified !== undefined ? { kvUnified } : {}),
    ...(port ? { port } : {}),
    ...(host ? { host } : {}),
    ...(alias ? { alias } : {}),
  };
}

function scanUint(buf, name) {
  const key = Buffer.from(name);
  const at = buf.indexOf(key);
  if (at < 0 || at + key.length + 8 > buf.length) return null;
  const type = buf.readUInt32LE(at + key.length);
  return type === 4 || type === 5 ? buf.readUInt32LE(at + key.length + 4) : null; // UINT32 or INT32
}

/** `<arch>.block_count` from the start of a GGUF file: the number of layers, without the output layer. */
export function blockCount(buf) {
  if (buf.toString('latin1', 0, 4) !== 'GGUF') return null;
  return scanUint(buf, '.block_count');
}

/** Read `<arch>.block_count` from a GGUF file. */
export const layersInFile = (path) => uintInFile(path, '.block_count');

/** Whether the file is a mixture-of-experts model, which reads only some of its weights for each token. */
export const isMoeFile = (path) => uintInFile(path, '.expert_count') > 0;

/** Read a number from a GGUF file's header, scanning up to 16 MB if a large tokenizer comes first. */
function uintInFile(path, name) {
  let fd;
  try {
    fd = openSync(path, 'r');
    const chunkSize = 1 << 20;
    const overlap = 32;
    const maxOffset = 16 << 20;
    const buf = Buffer.alloc(chunkSize);
    const firstRead = readSync(fd, buf, 0, chunkSize, 0);
    const firstSlice = buf.subarray(0, firstRead);
    if (firstSlice.toString('latin1', 0, 4) !== 'GGUF') return null;
    const hit = scanUint(firstSlice, name);
    if (hit !== null) return hit;

    for (let pos = chunkSize - overlap; pos < maxOffset; pos += chunkSize - overlap) {
      const n = readSync(fd, buf, 0, chunkSize, pos);
      if (n <= overlap) break;
      const found = scanUint(buf.subarray(0, n), name);
      if (found !== null) return found;
      if (n < chunkSize) break;
    }
    return null;
  } catch {
    return null;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

/** Add the output layer, which llama.cpp also offloads, and turn the counts into a percentage; null when either is unknown. */
export function gpuShare(gpuLayers, blocks) {
  if (!blocks || gpuLayers === null) return null;
  const total = blocks + 1;
  const onGpu = Math.min(gpuLayers, total);
  return { onGpu, total, percent: Math.round((100 * onGpu) / total) };
}

/** The --gpu value for `lms load` that gives this share again; null when it is unknown. */
export function gpuRatio(share) {
  if (!share) return null;
  if (share.onGpu === share.total) return 'max';
  return share.onGpu ? (share.onGpu / share.total).toFixed(3) : 'off';
}

/** "<pid> <command line>" to the engine's load settings and its process id. */
export function parseProcess(line) {
  const [, pid, command] = line.match(/^\s*(\d+)\s+(.*)$/) || [];
  const e = command && parseEngine(command);
  return e ? { ...e, pid: Number(pid) } : null;
}

function fileSizeGB(path) {
  try { return statSync(path).size / 2 ** 30; } catch { return null; }
}

/** Build a URL for a running llama-server process (defaults to 127.0.0.1:8080). */
export function llamaServerUrl(e) {
  const host = !e?.host || e.host === '0.0.0.0' || e.host === '::' ? '127.0.0.1' : e.host;
  return `http://${host}:${e?.port || 8080}`;
}

const LIST_ENGINES = process.platform === 'win32'
    ? ['powershell', ['-NoProfile', '-Command',
      "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | % { [string]$_.ProcessId + ' ' + $_.CommandLine }"]]
    : ['ps', ['-axo', 'pid=,args=']];

/** Every running llama-server, with its GPU share when the model file could be read. */
export const engines = () => parseEngines(run(...LIST_ENGINES));
export const enginesAsync = async () => parseEngines(await runAsync(...LIST_ENGINES));

function parseEngines(out) {
  return (out || '').split(/\r?\n/).filter((l) => l.includes('llama-server')).map(parseProcess).filter(Boolean)
    .map((e) => ({ ...e, name: e.alias || e.repo || basename(e.path).replace(/\.gguf$/i, ''), ...fileFacts(e) }));
}

/** What the model file adds to the command line: its size, and with that the share of layers on the GPU. */
export function fileFacts({ path, gpuLayers }) {
  const sizeGB = fileSizeGB(path);
  return { ...(sizeGB ? { sizeGB } : {}), share: gpuShare(gpuLayers, layersInFile(path)) };
}

/** The engine serving this model: same file, and the same context when that file is loaded twice. */
export function engineFor(list, model) {
  const norm = (p) => p.replace(/\\/g, '/').toLowerCase();
  if (!model.path) return null;
  const same = list.filter((e) => e.path && norm(e.path).endsWith(norm(model.path)));
  if (same.length < 2) return same[0] || null;
  const byCtx = same.filter((e) => e.ctx === model.ctx);
  return byCtx.length === 1 ? byCtx[0] : null; // cannot tell them apart: better unknown than wrong
}
