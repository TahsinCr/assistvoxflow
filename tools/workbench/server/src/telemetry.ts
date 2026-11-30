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

export async function queryGpus(extraPids: number[] = []): Promise<{ gpus: GpuUsage[]; procVramMb: number | null }> {
  const gpus: GpuUsage[] = [];
  let procVramMb: number | null = null;
  try {
    const { stdout } = await execFileAsync(
      'nvidia-smi',
      ['--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw', '--format=csv,noheader,nounits'],
      { timeout: 1200 },
    );
    for (const line of stdout.trim().split('\n')) {
      if (!line.trim()) continue;
      const p = line.split(',').map((s) => s.trim());
      if (p.length >= 7) {
        const num = (v: string): number | null => {
          const x = Number(v);
          return Number.isFinite(x) ? x : null;
        };
        gpus.push({
          index: Number(p[0]) || 0,
          name: p[1],
          mem_used_mb: num(p[2]),
          mem_total_mb: num(p[3]),
          util_pct: num(p[4]),
          temp_c: num(p[5]),
          power_w: num(p[6]),
        });
      }
    }
    const pidSet = new Set<number>([process.pid, ...extraPids.filter((p) => Number.isFinite(p) && p > 0)]);
    const { stdout: appOut } = await execFileAsync(
      'nvidia-smi',
      ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
      { timeout: 1200 },
    );
    let sum = 0;
    let found = false;
    for (const line of appOut.trim().split('\n')) {
      const [pidStr, memStr] = line.split(',').map((s) => s.trim());
      if (pidSet.has(Number(pidStr))) {
        sum += Number(memStr) || 0;
        found = true;
      }
    }
    if (found) procVramMb = Math.round(sum * 10) / 10;
  } catch {
    // nvidia-smi unavailable
  }
  return { gpus, procVramMb };
}

export async function memSnapshot(): Promise<MemSnapshot> {
  const { procVramMb } = await queryGpus();
  return { rssMb: readProcessRssMb(), vramMb: procVramMb };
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
