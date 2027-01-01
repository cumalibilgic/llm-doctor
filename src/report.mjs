// A report to paste in an issue: what llm-doctor prints, the versions, and no names of other programs.
import os from 'node:os';
import { diagnose } from './rules.mjs';
import { systemText, findingsText, benchText } from './text.mjs';

export const REPORT_URL = 'https://github.com/cumalibilgic/llm-doctor/issues/new?template=report.yml';

/** Programs that belong to the subject. Every other name says something about the user, not about the model. */
const KNOWN = /^(llama-server|ollama|ollama_llama_server|ollama app|LM Studio|lms)(\.exe)?$/i;

/** The snapshot without the names of other programs and without the folders of model files. */
export function withoutNames(snap) {
  const file = (p) => (p ? p.split(/[\\/]/).pop() : p);
  return {
    ...snap,
    processes: (snap.processes || []).map((p, i) => (KNOWN.test(p.name) ? p : { ...p, name: `program ${i + 1}` })),
    models: (snap.models || []).map((m) => (m.path ? { ...m, path: file(m.path) } : m)),
    ...(snap.orphanEngines ? { orphanEngines: snap.orphanEngines.map((o) => ({ ...o, path: file(o.path) })) } : {}),
  };
}

/** Everything in a report. The findings are made again, because their text can name programs. */
export function buildReport({ version, snap, bench = null, benchError = null }) {
  const clean = withoutNames(snap);
  return {
    versions: { llmDoctor: version, node: process.version, system: `${os.type()} ${os.release()} ${os.arch()}` },
    snap: clean,
    findings: diagnose(clean),
    ...(bench ? { bench } : {}),
    ...(benchError ? { benchError } : {}),
  };
}

export function formatReport({ versions, snap, findings, bench, benchError }) {
  const parts = [`llm-doctor ${versions.llmDoctor}, Node ${versions.node}, ${versions.system}`,
    systemText(snap), findingsText(findings, snap.models.length)];
  if (bench?.length) parts.push(...bench.map((r) => benchText(r)));
  if (benchError) parts.push(`The speed could not be measured: ${benchError}`);
  return parts.join('\n\n');
}
