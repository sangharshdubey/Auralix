import React from 'react';
import { Headphones, Radio } from 'lucide-react';
import type { AbMode, OutputPreset } from '../types/auralix';

export type ViewMode = 'studio' | 'eval';

interface TopBarProps {
  viewMode: ViewMode;
  onViewModeChange: (mode: ViewMode) => void;
  abMode: AbMode;
  onAbChange: (mode: AbMode) => void;
  exportHrtfLabel: string;
  outputPreset?: OutputPreset;
  latencyMs: number | null;
  wsConnected: boolean;
  gpuName: string | null;
  recommendedDevice?: 'cuda' | 'cpu';
  powerSource?: 'ac' | 'battery' | 'unknown';
  computeReason?: string;
}

export const TopBar: React.FC<TopBarProps> = ({
  viewMode,
  onViewModeChange,
  abMode,
  onAbChange,
  exportHrtfLabel,
  outputPreset = 'headphones',
  latencyMs,
  wsConnected,
  gpuName,
  recommendedDevice,
  powerSource,
  computeReason,
}) => {
  return (
    <header
      className="panel-surface flex items-center justify-between px-4"
      style={{
        height: 48,
        borderTop: 'none',
        borderLeft: 'none',
        borderRight: 'none',
        gap: 16,
      }}
    >
      {/* Brand mark */}
      <div className="flex items-center" style={{ gap: 12 }}>
        <div className="flex items-center" style={{ gap: 8 }}>
          <Headphones size={16} color="var(--accent)" />
          <span
            className="font-display"
            style={{ fontSize: 16, fontWeight: 700, letterSpacing: '0.06em', color: 'var(--text-primary)' }}
          >
            AURALIX
          </span>
        </div>
        <div
          className="flex items-center"
          style={{
            marginLeft: 8,
            padding: 2,
            gap: 2,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <button
            type="button"
            className={`ctrl-btn ${viewMode === 'studio' ? 'ctrl-btn-active' : ''}`}
            style={{ border: 'none', height: 22, padding: '0 8px', fontSize: 10 }}
            onClick={() => onViewModeChange('studio')}
          >
            Studio
          </button>
          <button
            type="button"
            className={`ctrl-btn ${viewMode === 'eval' ? 'ctrl-btn-active' : ''}`}
            style={{ border: 'none', height: 22, padding: '0 8px', fontSize: 10 }}
            onClick={() => onViewModeChange('eval')}
          >
            Eval
          </button>
        </div>
      </div>

      {/* Center A/B Switch */}
      {viewMode === 'studio' ? (
        <div
          className="flex items-center"
          style={{
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
            padding: 2,
            gap: 2,
          }}
          role="group"
          aria-label="A/B Monitoring Switch"
        >
          <button
            type="button"
            className={`ctrl-btn ${abMode === 'original' ? 'ctrl-btn-active' : ''}`}
            style={{ border: 'none', height: 26, padding: '0 12px' }}
            onClick={() => onAbChange('original')}
          >
            A · Original Stereo
          </button>
          <button
            type="button"
            className={`ctrl-btn ${abMode === 'spatial' ? 'ctrl-btn-active' : ''}`}
            style={{ border: 'none', height: 26, padding: '0 12px' }}
            onClick={() => onAbChange('spatial')}
          >
            B · Auralix 3D
          </button>
        </div>
      ) : (
        <span className="micro-label" style={{ color: 'var(--accent)' }}>
          BLIND A/B LISTENING TEST
        </span>
      )}

      {/* Right technical readouts */}
      <div className="flex items-center" style={{ gap: 16 }}>
        <div
          className="hidden lg:flex items-center font-mono-num"
          style={{
            fontSize: 10,
            letterSpacing: '0.06em',
            color: 'var(--text-secondary)',
            padding: '4px 8px',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
            background: 'var(--bg-app)',
            gap: 8,
          }}
        >
          <span>{outputPreset === 'speakers' ? 'Live: Stereo Pan' : 'Live: Browser HRTF'}</span>
          <span style={{ color: 'var(--border-strong)' }}>/</span>
          <span>{outputPreset === 'speakers' ? 'Export: Stereo Pan' : `Export: ${exportHrtfLabel}`}</span>
        </div>

        <div className="hidden md:flex items-center font-mono-num" style={{ gap: 6, fontSize: 11, color: 'var(--text-secondary)' }}>
          <span>LAT</span>
          <span style={{ color: 'var(--text-primary)' }}>{latencyMs !== null ? `${latencyMs} ms` : '-- ms'}</span>
        </div>

        <div
          className="hidden md:flex items-center font-mono-num"
          style={{
            fontSize: 10,
            padding: '2px 6px',
            borderRadius: 'var(--radius-sm)',
            border: `1px solid ${recommendedDevice === 'cuda' ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
            color: recommendedDevice === 'cuda' ? 'var(--accent)' : 'var(--text-secondary)',
            background: 'var(--bg-app)',
          }}
          title={computeReason || (gpuName ? `GPU: ${gpuName}` : 'CPU low-load mode')}
        >
          {recommendedDevice === 'cuda' ? 'CUDA FP16' : powerSource === 'battery' ? 'CPU ECO' : 'CPU'}
        </div>

        <div
          className="flex items-center font-mono-num"
          style={{ gap: 6, fontSize: 10, color: wsConnected ? 'var(--text-primary)' : 'var(--text-muted)' }}
          title={gpuName ? `Backend GPU: ${gpuName}` : 'Backend CPU mode'}
        >
          <Radio size={12} color={wsConnected ? 'var(--led-ok)' : 'var(--status-offline)'} />
          <span>{wsConnected ? 'SYNC' : 'IDLE'}</span>
        </div>
      </div>
    </header>
  );
};
