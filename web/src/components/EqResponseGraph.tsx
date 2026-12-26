import React, { useMemo, useRef, useState } from 'react';
import {
  computeEqPeakAndHeadroomDb,
  computeEqResponseDb,
  makeLogFrequencies,
} from '../audio/outputTuning';
import type { EqBand } from '../types/auralix';

interface EqResponseGraphProps {
  bands: readonly EqBand[];
  selectedBandId: string;
  onSelectBand: (id: string) => void;
  onDragBand: (id: string, freqHz: number, gainDb: number) => void;
  bypass: boolean;
  autoeqPreampDb: number | null;
  sampleRate?: number;
}

const WIDTH = 248;
const HEIGHT = 104;
const PAD_L = 22;
const PAD_R = 6;
const PAD_T = 8;
const PAD_B = 16;
const F_MIN = 20;
const F_MAX = 20000;
const DB_MIN = -18;
const DB_MAX = 18;

const GRID_FREQS = [50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000];
const LABEL_FREQS = new Set([50, 250, 1000, 4000, 16000]);
const GRID_DBS = [-12, -6, 0, 6, 12];

function freqToX(freq: number): number {
  const clamped = Math.max(F_MIN, Math.min(F_MAX, freq));
  const t = (Math.log(clamped) - Math.log(F_MIN)) / (Math.log(F_MAX) - Math.log(F_MIN));
  return PAD_L + t * (WIDTH - PAD_L - PAD_R);
}

function xToFreq(x: number): number {
  const t = Math.max(0, Math.min(1, (x - PAD_L) / (WIDTH - PAD_L - PAD_R)));
  return Math.exp(Math.log(F_MIN) + t * (Math.log(F_MAX) - Math.log(F_MIN)));
}

function dbToY(db: number): number {
  const clamped = Math.max(DB_MIN, Math.min(DB_MAX, db));
  const t = (DB_MAX - clamped) / (DB_MAX - DB_MIN);
  return PAD_T + t * (HEIGHT - PAD_T - PAD_B);
}

function yToDb(y: number): number {
  const t = Math.max(0, Math.min(1, (y - PAD_T) / (HEIGHT - PAD_T - PAD_B)));
  return DB_MAX - t * (DB_MAX - DB_MIN);
}

function fmtFreqShort(hz: number): string {
  return hz >= 1000 ? `${hz / 1000}k` : String(hz);
}

export const EqResponseGraph: React.FC<EqResponseGraphProps> = ({
  bands,
  selectedBandId,
  onSelectBand,
  onDragBand,
  bypass,
  autoeqPreampDb,
  sampleRate = 44100,
}) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);

  const plotFreqs = useMemo(() => makeLogFrequencies(128, F_MIN, F_MAX), []);
  const responseDb = useMemo(
    () => (bypass ? plotFreqs.map(() => 0) : computeEqResponseDb(bands, plotFreqs, sampleRate)),
    [bands, bypass, plotFreqs, sampleRate]
  );

  const { peakDb, headroomDb } = useMemo(
    () =>
      bypass
        ? { peakDb: 0, headroomDb: 0 }
        : computeEqPeakAndHeadroomDb(bands, sampleRate, autoeqPreampDb),
    [bands, bypass, autoeqPreampDb, sampleRate]
  );

  const buildPath = (values: number[], offsetDb = 0): string =>
    values
      .map((db, i) => {
        const x = freqToX(plotFreqs[i]).toFixed(1);
        const y = dbToY(db + offsetDb).toFixed(1);
        return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
      })
      .join(' ');

  const rawPath = buildPath(responseDb, 0);
  const trimmedPath = headroomDb < -0.05 ? buildPath(responseDb, headroomDb) : null;

  const updateFromPointer = (e: React.PointerEvent<SVGSVGElement>, bandId: string) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * WIDTH;
    const sy = ((e.clientY - rect.top) / rect.height) * HEIGHT;
    const nextFreq = Math.round(xToFreq(sx));
    const nextGain = Math.round(yToDb(sy) * 2) / 2;
    onDragBand(
      bandId,
      Math.max(F_MIN, Math.min(F_MAX, nextFreq)),
      Math.max(DB_MIN, Math.min(DB_MAX, nextGain))
    );
  };

  return (
    <div className="flex flex-col" style={{ gap: 4 }}>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        width="100%"
        role="img"
        aria-label="EQ Frequency Response Graph"
        style={{
          background: 'var(--bg-app)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-sm)',
          touchAction: 'none',
          userSelect: 'none',
          opacity: bypass ? 0.55 : 1,
        }}
        onPointerMove={(e) => {
          if (draggingId) updateFromPointer(e, draggingId);
        }}
        onPointerUp={() => setDraggingId(null)}
        onPointerCancel={() => setDraggingId(null)}
        onPointerLeave={() => setDraggingId(null)}
      >
        {/* Horizontal dB grid */}
        {GRID_DBS.map((db) => {
          const y = dbToY(db);
          return (
            <g key={db}>
              <line
                x1={PAD_L}
                x2={WIDTH - PAD_R}
                y1={y}
                y2={y}
                stroke={db === 0 ? 'var(--border-strong)' : 'var(--border-subtle)'}
                strokeWidth={db === 0 ? 1 : 0.75}
              />
              <text
                x={PAD_L - 3}
                y={y + 3}
                textAnchor="end"
                fill="var(--text-muted)"
                style={{ fontSize: 7.5, fontFamily: 'var(--font-mono)' }}
              >
                {db > 0 ? `+${db}` : db}
              </text>
            </g>
          );
        })}

        {/* Vertical log-frequency grid */}
        {GRID_FREQS.map((hz) => {
          const x = freqToX(hz);
          return (
            <g key={hz}>
              <line
                x1={x}
                x2={x}
                y1={PAD_T}
                y2={HEIGHT - PAD_B}
                stroke="var(--border-subtle)"
                strokeWidth={0.75}
              />
              {LABEL_FREQS.has(hz) && (
                <text
                  x={x}
                  y={HEIGHT - 4}
                  textAnchor="middle"
                  fill="var(--text-muted)"
                  style={{ fontSize: 7.5, fontFamily: 'var(--font-mono)' }}
                >
                  {fmtFreqShort(hz)}
                </text>
              )}
            </g>
          );
        })}

        {/* Post-headroom trimmed curve (dashed) */}
        {trimmedPath && !bypass && (
          <path
            d={trimmedPath}
            fill="none"
            stroke="var(--text-secondary)"
            strokeWidth={1}
            strokeDasharray="3 2"
            opacity={0.7}
          />
        )}

        {/* Combined raw EQ response curve */}
        <path
          d={rawPath}
          fill="none"
          stroke={bypass ? 'var(--text-muted)' : 'var(--accent)'}
          strokeWidth={1.6}
        />

        {/* Band control dots */}
        {bands.map((band) => {
          const cx = freqToX(band.freq_hz);
          const cy = dbToY(band.enabled && !bypass ? band.gain_db : 0);
          const selected = band.id === selectedBandId;
          return (
            <circle
              key={band.id}
              cx={cx}
              cy={cy}
              r={selected ? 4.2 : 2.8}
              fill={
                !band.enabled
                  ? 'var(--bg-surface)'
                  : selected
                    ? 'var(--accent)'
                    : 'var(--text-primary)'
              }
              stroke={selected ? '#0B0B0E' : 'var(--border-strong)'}
              strokeWidth={1}
              style={{ cursor: bypass ? 'default' : 'grab' }}
              onPointerDown={(e) => {
                e.stopPropagation();
                onSelectBand(band.id);
                if (!bypass) {
                  setDraggingId(band.id);
                  e.currentTarget.setPointerCapture(e.pointerId);
                }
              }}
            />
          );
        })}
      </svg>

      {/* Peak & auto-headroom readout */}
      <div
        className="flex items-center justify-between font-mono-num"
        style={{ fontSize: 9.5, color: 'var(--text-secondary)' }}
      >
        <span>
          {bypass
            ? 'EQ BYPASSED'
            : `PEAK ${peakDb >= 0 ? '+' : ''}${peakDb.toFixed(1)} dB`}
        </span>
        <span style={{ color: headroomDb < -0.05 ? 'var(--accent)' : 'var(--text-muted)' }}>
          TRIM {headroomDb.toFixed(1)} dB
        </span>
      </div>
    </div>
  );
};
