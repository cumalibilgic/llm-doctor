// Reads the machine the tests run on. CI does this on Windows, Linux and macOS, where nobody looks at the numbers.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { snapshotSystem } from '../src/system.mjs';

test('the snapshot of this machine makes sense', async () => {
  const s = await snapshotSystem();
  assert.ok(s.ram.totalGB > 0.5);
  assert.ok(s.ram.freeGB > 0 && s.ram.freeGB <= s.ram.totalGB, `free RAM ${s.ram.freeGB} of ${s.ram.totalGB}`);
  assert.ok(s.processes.length > 0 && s.processes.length <= 5);
  for (let i = 1; i < s.processes.length; i++) assert.ok(s.processes[i - 1].gb >= s.processes[i].gb);
  assert.ok([true, false, null].includes(s.onBattery));
  if (s.gpu) assert.ok(s.gpu.name && s.gpu.vramTotalGB > 0 && s.gpu.vramUsedGB <= s.gpu.vramTotalGB);
});
