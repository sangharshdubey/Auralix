import React from 'react';

interface LedMeterProps {
  label: string;
  rms: number;   // 0..1 linear
  peak: number;  // 0..1 linear
  segments?: number;
}

export const LedMeter: React.FC<LedMeterProps> = ({
  label,
  rms,
  peak,
  segments = 24,
}) => {
  // Convert linear amplitude to a perceptual meter scale (-48 dB .. 0 dB)
  const toNorm = (amp: number) => {
    if (amp <= 0.0001) return 0;
    const db = 20 * Math.log10(amp);
    return Math.max(0, Math.min(1, (db + 48) / 48));
  };

  const rmsLit = Math.round(toNorm(rms) * segments);
  const peakIdx = Math.min(segments - 1, Math.floor(toNorm(peak) * segments));
  const peakDb = peak > 0.0001 ? `${(20 * Math.log10(peak)).toFixed(1)} dB` : '-inf';

  return (
    <div className="flex flex-col" style={{ gap: 6, minWidth: 180 }}>
      <div className="flex items-center justify-between">
        <span className="micro-label">{label}</span>
        <span className="font-mono-num" style={{ fontSize: 10, color: peak > 0.96 ? 'var(--led-clip)' : 'var(--text-secondary)' }}>
          PK {peakDb}
        </span>
      </div>
      <div
        className="flex items-center"
        style={{
          gap: 2,
          padding: 4,
          background: 'var(--bg-app)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-sm)',
        }}
      >
        {Array.from({ length: segments }).map((_, i) => {
          const ratio = i / (segments - 1);
          const color =
            ratio > 0.88 ? 'var(--led-clip)' : ratio > 0.68 ? 'var(--led-warn)' : 'var(--led-ok)';
          const active = i < rmsLit || (peak > 0.002 && i === peakIdx);
          return (
            <div
              key={i}
              style={{
                flex: 1,
                height: 12,
                borderRadius: 1,
                background: active ? color : '#1D1D25',
                opacity: active ? (i === peakIdx && i >= rmsLit ? 1 : 0.92) : 1,
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
