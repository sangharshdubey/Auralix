import React, { useEffect, useRef, useState } from 'react';
import type { WebAudioSpatialEngine } from '../audio/webAudioEngine';
import type { AudioObject } from '../types/auralix';
import { LedMeter } from './LedMeter';

interface BottomDockProps {
  engine: WebAudioSpatialEngine;
  selected: AudioObject | null;
  isPlaying: boolean;
}

export const BottomDock: React.FC<BottomDockProps> = ({ engine, selected, isPlaying }) => {
  const waveRef = useRef<HTMLCanvasElement>(null);
  const specRef = useRef<HTMLCanvasElement>(null);
  const [meter, setMeter] = useState({ rms: 0, peak: 0 });

  useEffect(() => {
    let rafId = 0;
    let frameCount = 0;

    const draw = () => {
      rafId = requestAnimationFrame(draw);
      frameCount++;

      // Update LED meter smoothly (~30Hz React state update)
      if (frameCount % 2 === 0) {
        setMeter(engine.getMasterLevel());
      }

      const waveCanvas = waveRef.current;
      const specCanvas = specRef.current;

      if (waveCanvas) {
        const ctx = waveCanvas.getContext('2d');
        if (ctx) {
          const w = waveCanvas.width;
          const h = waveCanvas.height;
          ctx.fillStyle = '#0B0B0E';
          ctx.fillRect(0, 0, w, h);

          // Center zero-line
          ctx.strokeStyle = '#26262F';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, h / 2);
          ctx.lineTo(w, h / 2);
          ctx.stroke();

          const data = selected ? engine.getStemWaveform(selected.id) : null;
          if (data && isPlaying) {
            ctx.strokeStyle = selected?.color || '#FFB347';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            for (let i = 0; i < data.length; i++) {
              const x = (i / (data.length - 1)) * w;
              const y = h / 2 - data[i] * (h * 0.44);
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();
          }
        }
      }

      if (specCanvas) {
        const ctx = specCanvas.getContext('2d');
        if (ctx) {
          const w = specCanvas.width;
          const h = specCanvas.height;
          ctx.fillStyle = '#0B0B0E';
          ctx.fillRect(0, 0, w, h);

          const freq = selected ? engine.getStemSpectrum(selected.id) : null;
          if (freq && isPlaying) {
            const bars = 48;
            const step = Math.max(1, Math.floor(freq.length / bars));
            const barW = w / bars - 1;
            ctx.fillStyle = '#FFB347';
            for (let i = 0; i < bars; i++) {
              const val = freq[i * step] / 255;
              const barH = Math.max(1, val * (h - 6));
              ctx.globalAlpha = 0.35 + val * 0.65;
              ctx.fillRect(i * (barW + 1), h - barH, barW, barH);
            }
            ctx.globalAlpha = 1;
          }
        }
      }
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [engine, selected, isPlaying]);

  return (
    <footer
      className="panel-surface flex flex-wrap items-center justify-between px-4 py-2"
      style={{
        minHeight: 88,
        borderBottom: 'none',
        borderLeft: 'none',
        borderRight: 'none',
        gap: 16,
      }}
    >
      <div className="flex flex-1 items-center" style={{ gap: 16, minWidth: 280 }}>
        {/* Waveform */}
        <div className="flex flex-col flex-1" style={{ gap: 4 }}>
          <div className="flex justify-between">
            <span className="micro-label">Waveform · {selected?.name ?? '—'}</span>
            <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
              TIME DOMAIN
            </span>
          </div>
          <canvas
            ref={waveRef}
            width={360}
            height={48}
            style={{
              width: '100%',
              height: 48,
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
            }}
          />
        </div>

        {/* Spectrum */}
        <div className="flex flex-col flex-1 hidden sm:flex" style={{ gap: 4 }}>
          <div className="flex justify-between">
            <span className="micro-label">Spectrum</span>
            <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
              FFT BINS
            </span>
          </div>
          <canvas
            ref={specRef}
            width={360}
            height={48}
            style={{
              width: '100%',
              height: 48,
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
            }}
          />
        </div>
      </div>

      <div className="flex flex-col" style={{ gap: 6 }}>
        <LedMeter label="Master Output" rms={meter.rms} peak={meter.peak} />
        <span
          className="font-mono-num hidden lg:block text-right"
          style={{ fontSize: 9, letterSpacing: '0.06em', color: 'var(--text-muted)' }}
        >
          SPACE PLAY · M MUTE · L LOOP · O ORBIT · A/B COMPARE
        </span>
      </div>
    </footer>
  );
};
