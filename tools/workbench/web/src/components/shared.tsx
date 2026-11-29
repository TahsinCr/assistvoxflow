export function fmtMb(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || Number.isNaN(mb)) return '—';
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${Math.round(mb)} MB`;
}

export function fmtUptime(s: number | null | undefined): string {
  if (s === null || s === undefined) return '—';
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

export function UsageBar({ pct, tone }: { pct: number | null | undefined; tone?: 'ok' | 'warn' | 'err' | 'accent' }) {
  const v = Math.max(0, Math.min(100, pct ?? 0));
  const auto = v >= 90 ? 'err' : v >= 70 ? 'warn' : 'accent';
  return (
    <div className="usage-bar">
      <div className={`usage-fill ${tone ?? auto}`} style={{ width: `${v}%` }} />
    </div>
  );
}

export function b64ToAudioUrl(b64: string): string {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
}

export interface LogEntry {
  ts: string;
  level: 'info' | 'ok' | 'warn' | 'err';
  msg: string;
}
