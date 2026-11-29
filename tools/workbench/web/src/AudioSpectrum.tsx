import { useEffect, useRef } from 'react';

interface AudioSpectrumProps {
  analyser: AnalyserNode | null;
  active: boolean;
  speaking?: boolean;
  vadProb?: number | null;
  vadThreshold?: number;
  label?: string;
}

export function AudioSpectrum({
  analyser,
  active,
  speaking = false,
  vadProb = null,
  vadThreshold = 0.5,
  label = 'Audio Spectrum',
}: AudioSpectrumProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    const freqData = analyser ? new Uint8Array(analyser.frequencyBinCount) : null;

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) {
        if (active && analyser) rafId = requestAnimationFrame(draw);
        return;
      }
      const targetW = Math.min(4096, Math.floor(w * dpr));
      const targetH = Math.min(512, Math.floor(h * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const bars = 48;
      const gap = 3;
      const barW = Math.max(2, (w - gap * (bars - 1)) / bars);

      if (analyser && freqData && active) {
        analyser.getByteFrequencyData(freqData);
      }

      for (let i = 0; i < bars; i++) {
        const idx = freqData ? Math.min(freqData.length - 1, Math.floor((i * freqData.length * 0.75) / bars)) : 0;
        const val = active && freqData ? freqData[idx] / 255 : 0;
        const barH = Math.max(2, val * (h - 6));
        const x = i * (barW + gap);
        const y = h - barH - 2;
        ctx.fillStyle = speaking ? '#10b981' : active ? '#3b82f6' : '#27272a';
        ctx.globalAlpha = active ? 0.35 + val * 0.65 : 0.45;
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      if (active && analyser) {
        rafId = requestAnimationFrame(draw);
      }
    };

    draw();
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [analyser, active, speaking]);

  const showVad = vadProb !== null && vadProb !== undefined;
  const pct = showVad ? Math.max(0, Math.min(100, vadProb * 100)) : 0;
  const thrPct = Math.max(0, Math.min(100, vadThreshold * 100));

  return (
    <div className="spectrum-strip">
      <div className="spectrum-meta">
        <span>{label}</span>
        {showVad && (
          <span style={{ color: speaking ? 'var(--ok)' : 'var(--muted)' }}>
            VAD {(vadProb * 100).toFixed(0)}% / thr {(vadThreshold * 100).toFixed(0)}%
          </span>
        )}
      </div>
      <div className="spectrum-row">
        <canvas ref={canvasRef} className="spectrum-canvas" />
        {showVad && (
          <div className="vad-meter" title={`VAD Prob: ${vadProb.toFixed(2)} (Threshold: ${vadThreshold.toFixed(2)})`}>
            <div
              className="vad-meter-fill"
              style={{
                width: `${pct}%`,
                background: speaking ? 'var(--ok)' : 'var(--accent)',
              }}
            />
            <div className="vad-meter-thr" style={{ left: `${thrPct}%` }} />
          </div>
        )}
      </div>
    </div>
  );
}
