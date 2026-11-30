import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export interface MemSnapshot {
  rssMb: number;
  vramMb: number | null;
}

export interface GpuUsage {
  index: number;
  name: string;
  mem_used_mb: number | null;
  mem_total_mb: number | null;
  util_pct: number | null;
  temp_c: number | null;
  power_w: number | null;
}

let prevProcCpuUs = 0;
let prevWallMs = 0;
let prevSysIdle = 0;
let prevSysTotal = 0;

function readProcessRssMb(): number {
  return Math.round((process.memoryUsage.rss() / (1024 * 1024)) * 10) / 10;
}

function readPidStatus(pid: number): { rssMb: number; threads: number } | null {
  try {
    const status = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
    const rssM = status.match(/^VmRSS:\s+(\d+)\s+kB/m);
    const thM = status.match(/^Threads:\s+(\d+)/m);
    const rssMb = rssM ? Math.round((Number(rssM[1]) / 1024) * 10) / 10 : 0;
    const threads = thM ? Number(thM[1]) : 1;
    return { rssMb, threads };
  } catch {
    return null;
  }
}

function readProcessThreads(): number {
  return readPidStatus(process.pid)?.threads ?? 1;
}

function readSystemMem(): { usedMb: number; totalMb: number } {
  const totalMb = Math.round(os.totalmem() / (1024 * 1024));
  const freeMb = Math.round(os.freemem() / (1024 * 1024));
  try {
    const meminfo = fs.readFileSync('/proc/meminfo', 'utf8');
    const tot = meminfo.match(/^MemTotal:\s+(\d+)/m);
    const avail = meminfo.match(/^MemAvailable:\s+(\d+)/m);
    if (tot && avail) {
      const tMb = Math.round(Number(tot[1]) / 1024);
      const aMb = Math.round(Number(avail[1]) / 1024);
      return { usedMb: Math.max(0, tMb - aMb), totalMb: tMb };
    }
  } catch {
    // fallback
  }
  return { usedMb: Math.max(0, totalMb - freeMb), totalMb };
}

function sampleCpuPct(cpus: os.CpuInfo[]): { procPct: number | null; procPctNorm: number | null; sysPct: number | null } {
  const nowMs = performance.now();
  const cpuUsage = process.cpuUsage();
  const procUs = cpuUsage.user + cpuUsage.system;
  let procPct: number | null = null;
  let procPctNorm: number | null = null;
  const cores = Math.max(1, cpus.length);
  if (prevWallMs > 0 && nowMs > prevWallMs) {
    const dtUs = (nowMs - prevWallMs) * 1000;
    const dProc = procUs - prevProcCpuUs;
    procPct = Math.round((dProc / dtUs) * 1000) / 10;
    procPctNorm = Math.round((dProc / (dtUs * cores)) * 1000) / 10;
  }
  prevWallMs = nowMs;
  prevProcCpuUs = procUs;

  let sysPct: number | null = null;
  let idle = 0;
  let total = 0;
  for (const c of cpus) {
    idle += c.times.idle;
    total += c.times.user + c.times.nice + c.times.sys + c.times.idle + c.times.irq;
  }
  if (prevSysTotal > 0 && total > prevSysTotal) {
    const dIdle = idle - prevSysIdle;
    const dTotal = total - prevSysTotal;
    sysPct = Math.round(((dTotal - dIdle) / dTotal) * 1000) / 10;
  }
  prevSysIdle = idle;
  prevSysTotal = total;

  return { procPct, procPctNorm, sysPct };
}

function metric(value: string | undefined): number | null {
  if (!value) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

async function queryGpuDevices(): Promise<GpuUsage[]> {
  const { stdout } = await execFileAsync(
    'nvidia-smi',
    ['--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw', '--format=csv,noheader,nounits'],
    { timeout: 1200 },
  );
  const gpus: GpuUsage[] = [];
  for (const line of stdout.split('\n')) {
    const [rawIndex, name, used, total, util, temp, power] = line.split(',').map((value) => value.trim());
    const index = metric(rawIndex);
    if (index === null || !Number.isInteger(index) || index < 0 || !name || power === undefined) continue;
    gpus.push({
      index,
      name,
      mem_used_mb: metric(used),
      mem_total_mb: metric(total),
      util_pct: metric(util),
      temp_c: metric(temp),
      power_w: metric(power),
    });
  }
  return gpus;
}

async function queryGpuProcessMemory(): Promise<Map<number, number>> {
  const { stdout } = await execFileAsync(
    'nvidia-smi',
    ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
    { timeout: 1200 },
  );
  const memory = new Map<number, number>();
  for (const line of stdout.split('\n')) {
    const [rawPid, rawUsed] = line.split(',').map((value) => value.trim());
    const pid = metric(rawPid);
    const used = metric(rawUsed);
    if (pid === null || !Number.isInteger(pid) || pid <= 0 || used === null || used < 0) continue;
    memory.set(pid, (memory.get(pid) ?? 0) + used);
  }
  return memory;
}

export async function queryGpus(extraPids: number[] = []): Promise<{ gpus: GpuUsage[]; procVramMb: number | null }> {
  const [gpus, memory] = await Promise.all([
    queryGpuDevices().catch(() => []),
    queryGpuProcessMemory().catch(() => null),
  ]);
  let sum: number | null = null;
  for (const pid of new Set([process.pid, ...extraPids])) {
    const used = memory?.get(pid);
    if (used !== undefined) sum = (sum ?? 0) + used;
  }
  return { gpus, procVramMb: sum === null ? null : Math.round(sum * 10) / 10 };
}

export async function memSnapshot(): Promise<MemSnapshot> {
  const memory = await queryGpuProcessMemory().catch(() => null);
  const used = memory?.get(process.pid);
  return { rssMb: readProcessRssMb(), vramMb: used === undefined ? null : Math.round(used * 10) / 10 };
}

export function memDelta(before: MemSnapshot, after: MemSnapshot): { ram_mb: number; vram_mb: number | null } {
  return {
    ram_mb: Math.round((after.rssMb - before.rssMb) * 10) / 10,
    vram_mb:
      before.vramMb !== null && after.vramMb !== null
        ? Math.round((after.vramMb - before.vramMb) * 10) / 10
        : null,
  };
}

export async function getSystemStats(workerPid: number | null = null) {
  const cpus = os.cpus();
  const cpu = sampleCpuPct(cpus);
  const sysMem = readSystemMem();
  const serverRssMb = readProcessRssMb();
  const serverThreads = readProcessThreads();
  const workerStat = workerPid && workerPid > 0 ? readPidStatus(workerPid) : null;
  const workerRssMb = workerStat ? workerStat.rssMb : 0;
  const workerThreads = workerStat ? workerStat.threads : 0;
  const { gpus, procVramMb } = await queryGpus(workerPid && workerPid > 0 ? [workerPid] : []);
  return {
    process: {
      pid: process.pid,
      worker_pid: workerStat ? workerPid : null,
      rss_mb: Math.round((serverRssMb + workerRssMb) * 10) / 10,
      server_rss_mb: serverRssMb,
      worker_rss_mb: workerRssMb,
      cpu_pct: cpu.procPct,
      cpu_pct_norm: cpu.procPctNorm,
      threads: serverThreads + workerThreads,
      vram_mb: procVramMb,
    },
    system: {
      cpu_count: cpus.length,
      cpu_pct: cpu.sysPct,
      ram_used_mb: sysMem.usedMb,
      ram_total_mb: sysMem.totalMb,
      load_avg: os.loadavg().map((x) => Math.round(x * 100) / 100),
    },
    gpus,
  };
}
