import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Copy,
  Download,
  FileText,
  Gauge,
  Mic,
  Play,
  RefreshCw,
  Square,
  Upload,
} from 'lucide-react';
import type { WorkbenchInfo } from '../types';

export interface SavedBenchmarkReport {
  id: string;
  json_file: string | null;
  md_file: string | null;
  mtime_ms: number;
  size_kb: number;
  summary: {
    timestamp_utc: string | null;
    primary_device: string | null;
    os: string | null;
    arch: string | null;
    suites: string[];
  } | null;
}

export interface BenchmarkTabProps {
  info: WorkbenchInfo | null;
  deviceIndex: number;
  threads: number;
  ttsLang: string;
  language: string;
  addLog: (msg: string, level?: 'info' | 'ok' | 'warn' | 'err') => void;
  // Multi-model & DSP matrix benchmark state shared with Audio Lab recording/upload
  labBlob: Blob | null;
  labRecording: boolean;
  micRms: number;
  toggleLabRecord: () => void;
  onUploadLabWav: (file: File) => void;
  labRefText: string;
  setLabRefText: (s: string) => void;
  labBenchModels: string[];
  setLabBenchModels: (fn: (prev: string[]) => string[]) => void;
  labBenchPresets: string[];
  setLabBenchPresets: (fn: (prev: string[]) => string[]) => void;
  labBenchModes: string[];
  setLabBenchModes: (fn: (prev: string[]) => string[]) => void;
  labBenchBusy: boolean;
  labBenchRes: any;
  runAudioLabBench: () => void;
}

const ALL_SUITES = ['tts', 'stt', 'vad', 'denoiser', 'audio_proc', 'session'] as const;
const ALL_BACKENDS = ['gpu', 'cpu', 'vulkan', 'auto'] as const;
const ALL_PRESETS = ['RAW', 'HPF', 'HPF+AGC2', 'HPF+GTCRN', 'AGC2+GTCRN', 'HPF+AGC2+GTCRN'] as const;

export function BenchmarkTab({
  info,
  deviceIndex,
  threads,
  ttsLang,
  language,
  addLog,
  labBlob,
  labRecording,
  micRms,
  toggleLabRecord,
  onUploadLabWav,
  labRefText,
  setLabRefText,
  labBenchModels,
  setLabBenchModels,
  labBenchPresets,
  setLabBenchPresets,
  labBenchModes,
  setLabBenchModes,
  labBenchBusy,
  labBenchRes,
  runAudioLabBench,
}: BenchmarkTabProps) {
  const [hwSuites, setHwSuites] = useState<string[]>(['tts', 'stt', 'vad', 'denoiser', 'audio_proc']);
  const [hwBackends, setHwBackends] = useState<string[]>(['gpu', 'cpu']);
  const [hwWarmup, setHwWarmup] = useState(1);
  const [hwRuns, setHwRuns] = useState(3);
  const [hwSave, setHwSave] = useState(true);
  const [hwCompare, setHwCompare] = useState('');
  const [hwTtsModel, setHwTtsModel] = useState('auto');
  const [hwSttModel, setHwSttModel] = useState('auto');
  const [hwBusy, setHwBusy] = useState(false);
  const [hwLogs, setHwLogs] = useState<string[]>([]);
  const [reports, setReports] = useState<SavedBenchmarkReport[]>([]);
  const [previewName, setPreviewName] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState<string>('');
  const abortRef = useRef<AbortController | null>(null);
  const logBoxRef = useRef<HTMLPreElement | null>(null);

  const loadReports = useCallback(async () => {
    try {
      const r = await fetch('/api/benchmark/reports');
      if (!r.ok) return;
      const data = await r.json();
      setReports(Array.isArray(data.reports) ? data.reports : []);
    } catch {
      // ignore transient poll errors
    }
  }, []);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [hwLogs]);

  const toggleArr = (arr: string[], item: string, setter: (v: string[]) => void) => {
    setter(arr.includes(item) ? arr.filter((x) => x !== item) : [...arr, item]);
  };

  const openReport = async (filename: string) => {
    try {
      const r = await fetch(`/api/benchmark/reports/${encodeURIComponent(filename)}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const text = await r.text();
      setPreviewName(filename);
      setPreviewText(text);
    } catch (e: any) {
      addLog(`Failed to load report ${filename}: ${e.message}`, 'err');
    }
  };

  const runHardwareBenchmark = async () => {
    if (hwBusy || hwSuites.length === 0 || hwBackends.length === 0) return;
    setHwBusy(true);
    setHwLogs([]);
    const ac = new AbortController();
    abortRef.current = ac;
    addLog(`Hardware benchmark started (${hwSuites.join(',')} on ${hwBackends.join(',')})...`);

    try {
      const r = await fetch('/api/benchmark/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ac.signal,
        body: JSON.stringify({
          suites: hwSuites,
          backends: hwBackends,
          device_index: deviceIndex,
          threads,
          warmup: hwWarmup,
          runs: hwRuns,
          tts_models: hwTtsModel,
          stt_models: hwSttModel,
          tts_lang: ttsLang,
          stt_lang: language,
          save: hwSave,
          compare: hwCompare || undefined,
        }),
      });
      if (!r.ok || !r.body) {
        const err = await r.json().catch(() => ({ detail: `HTTP ${r.status}` }));
        throw new Error(err.detail || `HTTP ${r.status}`);
      }

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let currentEvent = 'message';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() ?? '';
        for (const raw of lines) {
          const line = raw.trimEnd();
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            const payloadStr = line.slice(5).trim();
            try {
              const payload = JSON.parse(payloadStr);
              if (currentEvent === 'log' && payload.line) {
                setHwLogs((prev) => [...prev.slice(-400), String(payload.line)]);
              } else if (currentEvent === 'done') {
                await loadReports();
                if (payload.ok) {
                  const created = Array.isArray(payload.new_reports) ? payload.new_reports.join(', ') : '';
                  addLog(
                    created
                      ? `Hardware benchmark finished — saved to benchmarks/reports/: ${created}`
                      : 'Hardware benchmark finished cleanly.',
                    'ok',
                  );
                  const firstMd = (payload.new_reports || []).find((f: string) => f.endsWith('.md'));
                  if (firstMd) openReport(firstMd);
                } else {
                  addLog(`Hardware benchmark exited with code ${payload.code}`, 'err');
                }
              }
            } catch {
              // ignore malformed SSE chunk
            }
          }
        }
      }
    } catch (e: any) {
      if (e.name === 'AbortError') {
        addLog('Hardware benchmark stopped by user.', 'warn');
        setHwLogs((prev) => [...prev, '[STOPPED BY USER]']);
      } else {
        addLog(`Hardware benchmark error: ${e.message}`, 'err');
      }
    } finally {
      abortRef.current = null;
      setHwBusy(false);
    }
  };

  const stopHardwareBenchmark = () => {
    abortRef.current?.abort();
  };

  return (
    <>
      {/* 1. Official Hardware Benchmark Suite -> benchmarks/reports/ */}
      <div className="panel">
        <div className="panel-title">
          <span>
            <Gauge size={14} style={{ verticalAlign: -2, marginRight: 6 }} />
            Hardware Benchmark Suite &rarr; <code>benchmarks/reports/</code>
          </span>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, cursor: 'pointer', color: 'var(--text)' }}>
              <input type="checkbox" checked={hwSave} onChange={(e) => setHwSave(e.target.checked)} disabled={hwBusy} />
              Save JSON + MD Report
            </label>
            <button className="btn sm" onClick={loadReports} disabled={hwBusy}>
              <RefreshCw size={12} /> Refresh
            </button>
          </div>
        </div>

        <div className="row-2" style={{ marginBottom: 12 }}>
          <div>
            <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>Suites to Run</div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {ALL_SUITES.map((s) => {
                const active = hwSuites.includes(s);
                return (
                  <button
                    key={s}
                    type="button"
                    className={`chip-toggle ${active ? 'active' : ''}`}
                    disabled={hwBusy}
                    onClick={() => toggleArr(hwSuites, s, setHwSuites)}
                  >
                    {s}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>Backends</div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {ALL_BACKENDS.map((b) => {
                const active = hwBackends.includes(b);
                return (
                  <button
                    key={b}
                    type="button"
                    className={`chip-toggle ${active ? 'active ok' : ''}`}
                    disabled={hwBusy}
                    onClick={() => toggleArr(hwBackends, b, setHwBackends)}
                  >
                    {b}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="bench-controls-grid">
          <div className="field">
            <label>TTS Model Scope</label>
            <select value={hwTtsModel} onChange={(e) => setHwTtsModel(e.target.value)} disabled={hwBusy}>
              <option value="auto">All local TTS models</option>
              {(info?.models.tts || []).map((m) => (
                <option key={m.filename} value={m.filename}>{m.filename}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>STT Model Scope</label>
            <select value={hwSttModel} onChange={(e) => setHwSttModel(e.target.value)} disabled={hwBusy}>
              <option value="auto">All local STT models</option>
              {(info?.models.stt || []).map((m) => (
                <option key={m.filename} value={m.filename}>{m.filename}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Warmup</label>
            <input type="number" min={0} max={10} value={hwWarmup} onChange={(e) => setHwWarmup(Number(e.target.value))} disabled={hwBusy} />
          </div>
          <div className="field">
            <label>Runs</label>
            <input type="number" min={1} max={20} value={hwRuns} onChange={(e) => setHwRuns(Number(e.target.value))} disabled={hwBusy} />
          </div>
          <div className="field">
            <label>Compare Baseline (Optional)</label>
            <select value={hwCompare} onChange={(e) => setHwCompare(e.target.value)} disabled={hwBusy}>
              <option value="">None</option>
              {reports.filter((r) => r.json_file).map((r) => (
                <option key={r.json_file!} value={r.json_file!}>{r.id}</option>
              ))}
            </select>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 12, flexWrap: 'wrap' }}>
          {!hwBusy ? (
            <button
              className="btn primary"
              disabled={hwSuites.length === 0 || hwBackends.length === 0}
              onClick={runHardwareBenchmark}
            >
              <Play size={13} /> Run Hardware Benchmark &amp; Generate Report
            </button>
          ) : (
            <button className="btn danger" onClick={stopHardwareBenchmark}>
              <Square size={13} /> Stop Benchmark
            </button>
          )}
          <span style={{ fontSize: 12, color: 'var(--muted)' }}>
            Device: <code style={{ color: 'var(--text)' }}>{deviceIndex}</code> · Threads: <code style={{ color: 'var(--text)' }}>{threads}</code> (uses Inspector settings)
          </span>
        </div>

        {hwLogs.length > 0 && (
          <pre ref={logBoxRef} className="bench-log">
            {hwLogs.join('\n')}
          </pre>
        )}
      </div>

      {/* 2. Saved Reports Browser */}
      <div className="panel">
        <div className="panel-title">
          <span>Saved Hardware Reports (<code>benchmarks/reports/</code> · {reports.length})</span>
        </div>

        {reports.length === 0 ? (
          <div style={{ color: 'var(--muted)', fontSize: 13 }}>No reports found yet. Run the Hardware Benchmark Suite above to generate one.</div>
        ) : (
          <div className="table-wrap">
            <table className="res-table">
              <thead>
                <tr>
                  <th>Report ID</th>
                  <th>Device / OS</th>
                  <th>Suites</th>
                  <th>Size</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {reports.map((rep) => (
                  <tr key={rep.id}>
                    <td className="mono">{rep.id}</td>
                    <td>
                      {rep.summary?.primary_device || '—'}
                      {rep.summary?.os ? <span style={{ color: 'var(--muted)', marginLeft: 6 }}>({rep.summary.os}/{rep.summary.arch})</span> : null}
                    </td>
                    <td className="mono">{rep.summary?.suites?.join(', ') || '—'}</td>
                    <td className="mono">{rep.size_kb} KB</td>
                    <td>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {rep.md_file && (
                          <button className="btn sm" onClick={() => openReport(rep.md_file!)}>
                            <FileText size={12} /> View MD
                          </button>
                        )}
                        {rep.json_file && (
                          <button className="btn sm" onClick={() => openReport(rep.json_file!)}>
                            JSON
                          </button>
                        )}
                        {rep.md_file && (
                          <a className="btn sm" href={`/api/benchmark/reports/${encodeURIComponent(rep.md_file)}`} download={rep.md_file} style={{ textDecoration: 'none' }}>
                            <Download size={12} /> MD
                          </a>
                        )}
                        {rep.json_file && (
                          <a className="btn sm" href={`/api/benchmark/reports/${encodeURIComponent(rep.json_file)}`} download={rep.json_file} style={{ textDecoration: 'none' }}>
                            <Download size={12} /> JSON
                          </a>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {previewName && (
          <div style={{ marginTop: 12 }}>
            <div className="panel-title" style={{ marginBottom: 6 }}>
              <span>Preview: <code>{previewName}</code></span>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  className="btn sm"
                  onClick={() => {
                    navigator.clipboard?.writeText(previewText);
                    addLog(`Copied ${previewName} to clipboard`, 'ok');
                  }}
                >
                  <Copy size={12} /> Copy
                </button>
                <button className="btn sm" onClick={() => setPreviewName(null)}>Close</button>
              </div>
            </div>
            <pre className="report-preview">{previewText}</pre>
          </div>
        )}
      </div>

      {/* 3. Multi-Model & DSP Matrix Benchmark (Moved from Audio Lab) */}
      <div className="panel">
        <div className="panel-title">
          <span>Multi-Model &amp; DSP Matrix Benchmark (STT × DSP × Mode)</span>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className={`btn sm ${labRecording ? 'danger' : ''}`} onClick={toggleLabRecord}>
              {labRecording ? <Square size={12} /> : <Mic size={12} />}
              {labRecording ? `Stop (${micRms.toFixed(3)})` : 'Record Sample'}
            </button>
            <label className="btn sm" style={{ cursor: 'pointer' }}>
              <Upload size={12} /> {labBlob ? 'Replace WAV' : 'Upload WAV'}
              <input
                type="file"
                accept=".wav,audio/wav"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onUploadLabWav(f);
                }}
              />
            </label>
            <button className="btn sm" onClick={() => setLabBenchModels(() => (info?.models.stt || []).map((m) => m.filename))}>Select All STT</button>
            <button className="btn sm" onClick={() => setLabBenchModels(() => [])}>Clear</button>
          </div>
        </div>

        <div className="field" style={{ marginBottom: 10 }}>
          <label>
            Reference Text (for WER / CER accuracy scoring)
            <span className="val">{labBlob ? 'Sample ready' : 'Record or upload a WAV sample first'}</span>
          </label>
          <textarea
            rows={2}
            style={{ minHeight: 58 }}
            placeholder="e.g. Bugün hava çok güzel, dışarı çıkıp biraz yürüyüş yapalım."
            value={labRefText}
            onChange={(e) => setLabRefText(e.target.value)}
          />
        </div>

        <div style={{ marginBottom: 10 }}>
          <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>1. STT Models ({labBenchModels.length} selected):</div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(info?.models.stt || []).map((m) => {
              const checked = labBenchModels.includes(m.filename);
              return (
                <label key={m.filename} className={`chip-toggle ${checked ? 'active' : ''}`}>
                  <input
                    type="checkbox"
                    hidden
                    checked={checked}
                    onChange={(e) => setLabBenchModels((prev) => (e.target.checked ? [...prev, m.filename] : prev.filter((x) => x !== m.filename)))}
                  />
                  <span>{m.filename}</span>
                </label>
              );
            })}
          </div>
        </div>

        <div style={{ marginBottom: 10 }}>
          <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>2. DSP Presets ({labBenchPresets.length} selected):</div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {ALL_PRESETS.map((pName) => {
              const checked = labBenchPresets.includes(pName);
              return (
                <label key={pName} className={`chip-toggle ${checked ? 'active ok' : ''}`}>
                  <input
                    type="checkbox"
                    hidden
                    checked={checked}
                    onChange={(e) => setLabBenchPresets((prev) => (e.target.checked ? [...prev, pName] : prev.filter((x) => x !== pName)))}
                  />
                  <span>{pName}</span>
                </label>
              );
            })}
          </div>
        </div>

        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>3. Mode ({labBenchModes.length} selected):</div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(['Normal', 'Live'] as const).map((mLabel) => {
              const checked = labBenchModes.includes(mLabel);
              return (
                <label key={mLabel} className={`chip-toggle ${checked ? 'active warn' : ''}`}>
                  <input
                    type="checkbox"
                    hidden
                    checked={checked}
                    onChange={(e) => setLabBenchModes((prev) => (e.target.checked ? [...prev, mLabel] : prev.filter((x) => x !== mLabel)))}
                  />
                  <span>{mLabel === 'Normal' ? 'Normal (Offline WAV)' : 'Live (Streaming Sim)'}</span>
                </label>
              );
            })}
          </div>
        </div>

        <button
          className="btn primary"
          disabled={!labBlob || labBenchBusy || labRecording || labBenchModels.length === 0 || labBenchPresets.length === 0 || labBenchModes.length === 0}
          onClick={runAudioLabBench}
        >
          <Play size={13} />{' '}
          {labBenchBusy
            ? 'Running Sequential Matrix Benchmark...'
            : `Run Matrix (${labBenchModels.length} × ${labBenchPresets.length} × ${labBenchModes.length} = ${labBenchModels.length * labBenchPresets.length * labBenchModes.length} tests)`}
        </button>

        {labBenchRes && (
          <div style={{ marginTop: 14 }} className="table-wrap">
            <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 6 }}>
              Audio: {labBenchRes.audio_sec}s · Raw RMS {labBenchRes.in_rms_db} dB · Peak {labBenchRes.in_peak_db} dB
            </div>
            <table className="res-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Model</th>
                  <th>Mode</th>
                  <th>DSP</th>
                  {labBenchRes.has_reference && <th>Accuracy</th>}
                  {labBenchRes.has_reference && <th>WER / CER</th>}
                  {labBenchRes.has_reference && <th>S / D / I</th>}
                  <th>STT ms (RTF)</th>
                  <th>Backend</th>
                  <th>Transcript</th>
                </tr>
              </thead>
              <tbody>
                {(labBenchRes.results || []).map((r: any, idx: number) => (
                  <tr
                    key={`${r.model}-${r.mode}-${r.preset}-${idx}`}
                    style={{ background: idx === 0 && !r.error ? 'rgba(16, 185, 129, 0.08)' : undefined }}
                  >
                    <td className="mono">{idx + 1}</td>
                    <td style={{ fontWeight: idx === 0 ? 600 : 400 }}>{r.model}</td>
                    <td className="mono">{r.mode}</td>
                    <td className="mono">{r.preset}</td>
                    {labBenchRes.has_reference && (
                      <td className="mono" style={{ color: idx === 0 ? 'var(--ok)' : undefined, fontWeight: 600 }}>
                        {r.accuracy_pct !== undefined ? `${r.accuracy_pct}%` : '-'}
                      </td>
                    )}
                    {labBenchRes.has_reference && (
                      <td className="mono">{r.wer_pct !== undefined ? `${r.wer_pct}% / ${r.cer_pct}%` : '-'}</td>
                    )}
                    {labBenchRes.has_reference && (
                      <td className="mono">{r.subs !== undefined ? `${r.subs} / ${r.dels} / ${r.ins}` : '-'}</td>
                    )}
                    <td className="mono">{r.error ? 'ERR' : `${r.stt_ms} (${r.rtf})`}</td>
                    <td style={{ color: 'var(--muted)', fontSize: 11.5 }}>{r.active_backend || '-'}</td>
                    <td style={{ whiteSpace: 'normal', maxWidth: 340 }}>
                      {r.error ? <span style={{ color: 'var(--err)' }}>{r.error}</span> : (r.text || <span style={{ color: 'var(--muted)' }}>(empty)</span>)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
