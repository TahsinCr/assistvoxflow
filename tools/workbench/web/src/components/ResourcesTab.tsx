import { UsageBar, fmtMb, fmtUptime } from './shared';
import type { ModelKind, SystemUsage } from '../types';

interface ResourcesTabProps {
  usage: SystemUsage | null;
  modelBusy: string | null;
  reloadModel: (k: ModelKind) => void;
  unloadModel: (k: ModelKind) => void;
  loadModel: (k: ModelKind) => void;
}

export function ResourcesTab({ usage, modelBusy, reloadModel, unloadModel, loadModel }: ResourcesTabProps) {
  return (
    <>
              <>
                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="k">Process RAM (RSS)</div>
                    <div className="v">{fmtMb(usage?.process.rss_mb)}</div>
                    <UsageBar pct={usage ? (usage.process.rss_mb / Math.max(1, usage.system.ram_total_mb)) * 100 : 0} />
                  </div>
                  <div className="metric-card">
                    <div className="k">Process CPU</div>
                    <div className="v">{usage?.process.cpu_pct ?? '—'}%</div>
                    <UsageBar pct={usage?.process.cpu_pct_norm} />
                    <div className="sub">{usage?.process.cpu_pct_norm ?? '—'}% of {usage?.system.cpu_count ?? '?'} cores</div>
                  </div>
                  <div className="metric-card">
                    <div className="k">Process Threads</div>
                    <div className="v">{usage?.process.threads ?? '—'}</div>
                    <div className="sub">PID {usage?.process.pid ?? '—'}</div>
                  </div>
                  <div className="metric-card">
                    <div className="k">System RAM</div>
                    <div className="v">{fmtMb(usage?.system.ram_used_mb)} / {fmtMb(usage?.system.ram_total_mb)}</div>
                    <UsageBar pct={usage ? (usage.system.ram_used_mb / Math.max(1, usage.system.ram_total_mb)) * 100 : 0} />
                  </div>
                  <div className="metric-card">
                    <div className="k">System CPU</div>
                    <div className="v">{usage?.system.cpu_pct ?? '—'}%</div>
                    <UsageBar pct={usage?.system.cpu_pct} />
                    <div className="sub">load {usage?.system.load_avg?.join(' / ') ?? '—'}</div>
                  </div>
                  {usage?.gpus.map((g) => (
                    <div className="metric-card" key={g.index}>
                      <div className="k">GPU{g.index} · {g.name}</div>
                      <div className="v">{fmtMb(g.mem_used_mb)} / {fmtMb(g.mem_total_mb)}</div>
                      <UsageBar pct={g.mem_total_mb ? ((g.mem_used_mb ?? 0) / g.mem_total_mb) * 100 : 0} />
                      <div className="sub">
                        util {g.util_pct ?? '—'}% · {g.temp_c ?? '—'}°C · {g.power_w ?? '—'} W
                        {usage.process.vram_mb !== null ? ` · this process ${fmtMb(usage.process.vram_mb)}` : ''}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="panel">
                  <div className="panel-title">
                    <span>Resident Models</span>
                    <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--muted)' }}>
                      RAM/VRAM = measured delta at load · Duty = busy time in last 10 s
                    </span>
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table className="res-table">
                      <thead>
                        <tr>
                          <th>Kind</th>
                          <th>Model</th>
                          <th>Backend</th>
                          <th>Disk</th>
                          <th>RAM Δ</th>
                          <th>VRAM Δ</th>
                          <th>Threads</th>
                          <th>Load</th>
                          <th>Uptime</th>
                          <th>Ops</th>
                          <th>Last</th>
                          <th>Duty (10s)</th>
                          <th style={{ textAlign: 'right' }}>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(['stt', 'tts', 'vad', 'denoiser'] as const).map((k) => {
                          const m = usage?.models?.[k] ?? null;
                          const busy = modelBusy === k;
                          return (
                            <tr key={k} className={m ? '' : 'unloaded'}>
                              <td><span className={`chip ${m ? 'loaded' : ''}`}>{k.toUpperCase()}</span></td>
                              <td className="mono">{m ? m.filename : 'UNLOADED'}</td>
                              <td className="mono">{m?.active_backend ?? '—'}</td>
                              <td>{m ? fmtMb(m.size_mb) : '—'}</td>
                              <td>{m ? fmtMb(m.ram_mb) : '—'}</td>
                              <td>{m ? fmtMb(m.vram_mb) : '—'}</td>
                              <td>{m ? (m.threads ? m.threads : `auto (${m.threads_effective})`) : '—'}</td>
                              <td>{m ? `${m.load_ms} ms` : '—'}</td>
                              <td>{m ? fmtUptime(m.uptime_s) : '—'}</td>
                              <td>{m?.usage?.calls ?? '—'}</td>
                              <td>{m?.usage?.last_ms != null ? `${m.usage.last_ms} ms` : '—'}</td>
                              <td style={{ minWidth: 110 }}>
                                {m ? (
                                  <>
                                    <UsageBar pct={m.usage?.duty_pct} />
                                    <span className="sub">{m.usage?.duty_pct ?? 0}%</span>
                                  </>
                                ) : '—'}
                              </td>
                              <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                                {m ? (
                                  <>
                                    <button className="btn sm" disabled={busy} onClick={() => reloadModel(k)}>
                                      {busy ? '...' : 'Reload'}
                                    </button>{' '}
                                    <button className="btn sm danger" disabled={busy} onClick={() => unloadModel(k)}>
                                      Unload
                                    </button>
                                  </>
                                ) : (
                                  <button className="btn sm primary" disabled={busy} onClick={() => loadModel(k)}>
                                    {busy ? 'Loading...' : 'Load'}
                                  </button>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
    </>
  );
}
