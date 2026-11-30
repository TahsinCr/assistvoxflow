import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, Download, Trash2 } from 'lucide-react';
import type { CatalogModel, ModelKind, WorkbenchInfo } from '../types';

type SortKey = 'kind' | 'model' | 'filename' | 'vram' | 'size' | 'memory';
type SortDir = 'asc' | 'desc';

const SORT_COLUMNS: ReadonlyArray<{ key: SortKey; label: string }> = [
  { key: 'kind', label: 'Kind' },
  { key: 'model', label: 'Model / Quant' },
  { key: 'filename', label: 'Filename' },
  { key: 'vram', label: 'Req VRAM / RAM' },
  { key: 'size', label: 'Disk Status' },
  { key: 'memory', label: 'Memory State' },
];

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
  const [sortKey, setSortKey] = useState<SortKey | null>(null);
  const [sortDir, setSortDir] = useState<SortDir>('asc');

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
  };

  const visibleModels = useMemo(() => {
    const query = catalogSearch.trim().toLowerCase();
    const filtered = (info?.catalog ?? [])
      .filter((m) => catalogFilter === 'all' || m.kind === catalogFilter)
      .filter(
        (m) =>
          !query ||
          m.filename.toLowerCase().includes(query) ||
          m.name.toLowerCase().includes(query),
      );
    if (!sortKey) return filtered;

    const dir = sortDir === 'asc' ? 1 : -1;
    const loadedMap = info?.loaded_models;
    const effectiveSize = (m: CatalogModel) =>
      m.downloaded ? (m.size_mb ?? 0) : (m.download_size_mb ?? 0);

    return [...filtered].sort((a, b) => {
      let cmp = 0;
      switch (sortKey) {
        case 'kind':
          cmp = a.kind.localeCompare(b.kind);
          break;
        case 'model':
          cmp =
            a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }) ||
            a.quant.localeCompare(b.quant, undefined, { numeric: true, sensitivity: 'base' });
          break;
        case 'filename':
          cmp = a.filename.localeCompare(b.filename, undefined, { numeric: true, sensitivity: 'base' });
          break;
        case 'vram':
          cmp = a.min_vram_mb - b.min_vram_mb || a.min_ram_mb - b.min_ram_mb;
          break;
        case 'size':
          cmp = effectiveSize(a) - effectiveSize(b);
          break;
        case 'memory': {
          const aLoaded = loadedMap?.[a.kind]?.filename === a.filename ? 1 : 0;
          const bLoaded = loadedMap?.[b.kind]?.filename === b.filename ? 1 : 0;
          cmp = bLoaded - aLoaded;
          break;
        }
      }
      return cmp * dir;
    });
  }, [info, catalogFilter, catalogSearch, sortKey, sortDir]);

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
                      {SORT_COLUMNS.map(({ key, label }) => {
                        const active = sortKey === key;
                        const ariaSort = active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none';
                        return (
                          <th
                            key={key}
                            aria-sort={ariaSort}
                            onClick={() => handleSort(key)}
                            style={{ cursor: 'pointer', userSelect: 'none', whiteSpace: 'nowrap' }}
                            title={`Sort by ${label}`}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                              {label}
                              {active ? (
                                sortDir === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />
                              ) : (
                                <ArrowUpDown size={12} style={{ opacity: 0.35 }} />
                              )}
                            </span>
                          </th>
                        );
                      })}
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleModels.map((m) => {
                      const loadedMeta = info?.loaded_models?.[m.kind];
                      const loaded = loadedMeta?.filename === m.filename;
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
                                LOADED ({loadedMeta?.active_backend})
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
