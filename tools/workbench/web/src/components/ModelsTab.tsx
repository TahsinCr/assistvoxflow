import { Download, Trash2 } from 'lucide-react';
import type { CatalogModel, ModelKind, WorkbenchInfo } from '../types';

interface ModelsTabProps {
  info: WorkbenchInfo | null;
  catalogFilter: 'all' | ModelKind;
  setCatalogFilter: (v: 'all' | ModelKind) => void;
  catalogSearch: string;
  setCatalogSearch: (v: string) => void;
  refreshInfo: () => void;
  modelBusy: string | null;
  downloadModel: (m: CatalogModel) => void;
  deleteModel: (m: CatalogModel) => void;
  unloadModel: (k: ModelKind) => void;
  loadModel: (kind: ModelKind, overrideFilename?: string) => void;
}

export function ModelsTab({
  info,
  catalogFilter,
  setCatalogFilter,
  catalogSearch,
  setCatalogSearch,
  refreshInfo,
  modelBusy,
  downloadModel,
  deleteModel,
  unloadModel,
  loadModel,
}: ModelsTabProps) {
  return (
    <>
              <div className="panel">
                <div className="panel-title">
                  <span>Official Model Catalog &amp; Memory Manager (shared `data/models/`)</span>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                    {(['all', 'stt', 'tts', 'vad', 'denoiser'] as const).map((f) => (
                      <button
                        key={f}
                        className={`btn sm ${catalogFilter === f ? 'primary' : ''}`}
                        onClick={() => setCatalogFilter(f)}
                      >
                        {f.toUpperCase()}
                      </button>
                    ))}
                    <input
                      type="text"
                      placeholder="Filter..."
                      style={{ width: 150 }}
                      value={catalogSearch}
                      onChange={(e) => setCatalogSearch(e.target.value)}
                    />
                    <button className="btn sm" onClick={() => void refreshInfo()}>Refresh</button>
                  </div>
                </div>
                <div className="table-wrap">
                <table className="bench">
                  <thead>
                    <tr>
                      <th>Kind</th>
                      <th>Model / Quant</th>
                      <th>Filename</th>
                      <th>Req VRAM / RAM</th>
                      <th>Disk Status</th>
                      <th>Memory State</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {info?.catalog
                      .filter((m) => (catalogFilter === 'all' || m.kind === catalogFilter))
                      .filter((m) => !catalogSearch.trim() || m.filename.toLowerCase().includes(catalogSearch.toLowerCase()))
                      .map((m) => {
                      const loaded = info.loaded_models?.[m.kind]?.filename === m.filename;
                      const dl = m.download_state;
                      return (
                        <tr key={m.filename}>
                          <td>{m.kind.toUpperCase()}</td>
                          <td>{m.name} ({m.quant})</td>
                          <td>{m.filename}</td>
                          <td>{m.min_vram_mb} / {m.min_ram_mb} MB</td>
                          <td>
                            {m.downloaded ? (
                              <span style={{ color: 'var(--ok)' }}>READY ({m.size_mb} MB)</span>
                            ) : dl?.status === 'downloading' ? (
                              <span style={{ color: 'var(--warn)' }}>DOWNLOADING {dl.pct}%</span>
                            ) : dl?.status === 'error' ? (
                              <span style={{ color: 'var(--err)' }}>ERR: {dl.error}</span>
                            ) : (
                              <span style={{ color: 'var(--muted)' }}>
                                MISSING{m.download_size_mb ? ` (${m.download_size_mb} MB)` : ''}
                              </span>
                            )}
                          </td>
                          <td>
                            {loaded ? (
                              <span style={{ color: '#93c5fd' }}>
                                LOADED ({info.loaded_models[m.kind]?.active_backend})
                              </span>
                            ) : (
                              <span style={{ color: 'var(--muted)' }}>—</span>
                            )}
                          </td>
                          <td style={{ display: 'flex', gap: 6 }}>
                            {!m.downloaded ? (
                              <button
                                className="btn sm primary"
                                disabled={dl?.status === 'downloading'}
                                onClick={() => void downloadModel(m)}
                              >
                                <Download size={12} /> Download
                              </button>
                            ) : (
                              <>
                                {loaded ? (
                                  <button className="btn sm danger" onClick={() => void unloadModel(m.kind)}>
                                    Unload
                                  </button>
                                ) : (
                                  <button
                                    className="btn sm ok"
                                    disabled={modelBusy === m.kind}
                                    onClick={() => void loadModel(m.kind, m.filename)}
                                  >
                                    Load
                                  </button>
                                )}
                                <button className="btn sm" onClick={() => void deleteModel(m)} title="Delete from disk">
                                  <Trash2 size={12} />
                                </button>
                              </>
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
  );
}
