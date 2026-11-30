#!/usr/bin/env node
// Sample the active Studio process tree while the existing single model server runs.
// The summed task footprints are a conservative stack upper bound; shared pages can
// be charged to more than one process. KV subtraction uses Splash's active bytes,
// never allocated capacity or free/reclaimable pages.
import { execFileSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';

const STATUS_URL = 'http://127.0.0.1:9321/status';
const DEFAULT_INTERVAL_MS = 1000;

export function parsePs(output) {
  return output.trim().split('\n').filter(Boolean).map((line) => {
    const m = line.trim().match(/^(\d+)\s+(\d+)\s+(.+)$/);
    return m ? { pid: Number(m[1]), ppid: Number(m[2]), command: m[3] } : null;
  }).filter(Boolean);
}

export function findStackPids(processes) {
  const serverParent = processes.find((p) => p.command.includes('server.server') && p.command.includes('--port 9321'));
  if (!serverParent) throw new Error('Could not find the Splash API process on port 9321');
  const ids = new Set([serverParent.pid]);
  const pending = [serverParent.pid];
  while (pending.length) {
    const parent = pending.pop();
    for (const child of processes.filter((p) => p.ppid === parent)) {
      if (!ids.has(child.pid)) {
        ids.add(child.pid);
        pending.push(child.pid);
      }
    }
  }
  for (const p of processes) {
    if (p.command.includes('lockf') && p.command.includes('server.server') && p.command.includes('--port 9321')) ids.add(p.pid);
    if (p.command.includes('server.studio_gateway') && p.command.includes('--backend http://127.0.0.1:9321')) ids.add(p.pid);
    if (p.command.includes('/bin/splash-studio')) ids.add(p.pid);
  }
  return [...ids].sort((a, b) => a - b).map((pid) => processes.find((p) => p.pid === pid));
}

export function parseFootprints(output) {
  const found = {};
  for (const m of output.matchAll(/\[(\d+)\]:[\s\S]*?Footprint:\s*([\d,]+)\s+B/g)) {
    found[Number(m[1])] = Number(m[2].replaceAll(',', ''));
  }
  return found;
}

export function makeSample({ startedAt, endedAt, processes, footprints, status }) {
  const processFootprints = Object.fromEntries(processes.map((p) => [p.pid, {
    command: p.command,
    footprint_bytes: footprints[p.pid] ?? null,
  }]));
  const total = Object.values(processFootprints).reduce((n, p) => n + (p.footprint_bytes ?? 0), 0);
  const kv = status.kv?.active_bytes;
  if (!Number.isSafeInteger(kv) || kv < 0) throw new Error('Splash /status has no valid kv.active_bytes');
  return {
    timestamp: new Date(endedAt).toISOString(),
    sample_window_ms: endedAt - startedAt,
    process_footprints_bytes: processFootprints,
    stack_footprint_sum_bytes: total,
    kv_active_bytes: kv,
    stack_non_kv_upper_bound_bytes: Math.max(0, total - kv),
    kv_allocated_bytes_not_subtracted: status.kv?.allocated_bytes ?? null,
    kv_pages_active: status.kv?.pages_active ?? null,
    weights_released: status.weights?.released ?? null,
    maximum_context_tokens: status.maximum_context_tokens ?? null,
    expert_memory_cap_bytes: status.streamed_experts?.cap_bytes ?? null,
    kv_format: status.memory_plan?.model?.memory?.kv_format ?? status.identity?.kv?.format ?? null,
    maximum_batch_width: status.memory_plan?.budget?.maximum_batch_width ?? null,
    model_build_id: status.identity?.cache?.build_id ?? null,
    model_sha256: status.identity?.kv?.target_model_sha256 ?? null,
    method: 'sum of per-process phys_footprint; conservative when shared pages are charged more than once; subtract only synchronized Splash kv.active_bytes',
  };
}

function psSnapshot() {
  return parsePs(execFileSync('/bin/ps', ['-axo', 'pid=,ppid=,command='], { encoding: 'utf8' }));
}

async function sample() {
  const startedAt = Date.now();
  const processes = findStackPids(psSnapshot());
  const args = processes.flatMap((p) => ['-p', String(p.pid)]);
  const output = execFileSync('/usr/bin/footprint', [...args, '-f', 'bytes', '--noCategories'], { encoding: 'utf8' });
  const footprints = parseFootprints(output);
  const missing = processes.filter((p) => footprints[p.pid] == null).map((p) => p.pid);
  if (missing.length) throw new Error(`footprint omitted PIDs: ${missing.join(',')}`);
  const response = await fetch(STATUS_URL, { signal: AbortSignal.timeout(3000) });
  if (!response.ok) throw new Error(`Splash status returned HTTP ${response.status}`);
  const status = await response.json();
  const endedAt = Date.now();
  return makeSample({ startedAt, endedAt, processes, footprints, status });
}

function selfTest() {
  const procs = parsePs('10 1 /usr/bin/lockf server.server --port 9321\n11 10 python -m server.server --port 9321\n12 11 /engine/splash serve\n13 1 python -m server.studio_gateway --backend http://127.0.0.1:9321 --port 18821\n14 1 python -m server.studio_gateway --backend http://127.0.0.1:9321 --port 18826');
  const selected = findStackPids(procs).map((p) => p.pid);
  if (selected.join(',') !== '10,11,12,13,14') throw new Error(`PID selection mismatch: ${selected}`);
  const footprints = parseFootprints('engine [11]: 64-bit Footprint: 1,000 B\nAPI [10]: 64-bit Footprint: 2,000 B\nSummary Footprint: 3,000 B');
  if (footprints[11] !== 1000 || footprints[10] !== 2000) throw new Error('footprint parser failed');
  const row = makeSample({ startedAt: 10, endedAt: 20, processes: procs, footprints: { 10: 2000, 11: 1000, 12: 400 }, status: { kv: { active_bytes: 300, allocated_bytes: 900, pages_active: 2 } } });
  if (row.stack_non_kv_upper_bound_bytes !== 3100 || row.kv_active_bytes !== 300) throw new Error('KV subtraction failed');
  console.log('stack_memory_monitor self-test: ok');
}

if (process.argv.includes('--self-test')) {
  selfTest();
} else {
  const interval = Number(process.env.MEMORY_SAMPLE_INTERVAL_MS ?? DEFAULT_INTERVAL_MS);
  const duration = Number(process.env.MEMORY_SAMPLE_DURATION_SECONDS ?? 3600);
  if (!Number.isFinite(interval) || interval < 250 || !Number.isFinite(duration) || duration <= 0) {
    throw new Error('Set MEMORY_SAMPLE_INTERVAL_MS >= 250 and MEMORY_SAMPLE_DURATION_SECONDS > 0');
  }
  const stopAt = Date.now() + duration * 1000;
  while (Date.now() < stopAt) {
    const row = await sample();
    process.stdout.write(`${JSON.stringify(row)}\n`);
    await delay(Math.max(0, interval - row.sample_window_ms));
  }
}
