import React, { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { DetailConfig } from '../types/auralix';
import { RotaryKnob } from './RotaryKnob';

interface DetailSectionProps {
  detail: DetailConfig;
  lufsMatchEnabled: boolean;
  liftDb: number;
  workletActive: boolean;
  onUpdateDetail: (patch: Partial<DetailConfig>) => void;
  onToggleLufsMatch: () => void;
}

export const DEFAULT_DETAIL_CONFIG: DetailConfig = {
  enabled: true,
  amount: 0,
  gate_threshold_db: -52,
  side_boost_enabled: true,
};

/**
 * Simple default UI: shows ONLY Detail (0-100%) and ON/OFF.
 * Gate threshold, Side Lift, and LUFS Match sit inside the Advanced drawer.
 */
export const DetailSection: React.FC<DetailSectionProps> = ({
  detail,
  lufsMatchEnabled,
  liftDb,
  workletActive,
  onUpdateDetail,
  onToggleLufsMatch,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const active = detail.enabled && detail.amount > 0;

  return (
    <section className="flex flex-col" style={{ gap: 8 }}>
      <div className="flex items-center justify-between">
        <span className="micro-label">Detail</span>
        <button
          type="button"
          className={`ctrl-btn ${detail.enabled ? 'ctrl-btn-active' : ''}`}
          style={{ height: 22, padding: '0 8px', fontSize: 10 }}
          onClick={() => onUpdateDetail({ enabled: !detail.enabled })}
        >
          {detail.enabled ? 'ON' : 'OFF'}
        </button>
      </div>

      <div
        className="flex items-center justify-between"
        style={{
          padding: '8px 12px',
          background: 'var(--bg-app)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-sm)',
          opacity: detail.enabled ? 1 : 0.45,
        }}
      >
        <div className="flex flex-col" style={{ gap: 2 }}>
          <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
            {active ? `LIFT +${liftDb.toFixed(1)} dB` : 'BYPASSED'}
          </span>
          <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>
            {workletActive ? 'Mid/High upward comp' : 'Offline export ready'}
          </span>
        </div>
        <RotaryKnob
          label="Detail"
          value={detail.amount}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          unit="%"
          precision={0}
          accent={active}
          onChange={(amount) => onUpdateDetail({ amount })}
        />
      </div>

      <button
        type="button"
        className="flex items-center font-mono-num"
        style={{
          gap: 4,
          fontSize: 9.5,
          letterSpacing: '0.06em',
          color: 'var(--text-muted)',
          background: 'transparent',
          border: 'none',
          padding: '2px 0',
          cursor: 'pointer',
          textTransform: 'uppercase',
        }}
        onClick={() => setAdvancedOpen((prev) => !prev)}
      >
        {advancedOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        Advanced
      </button>

      {advancedOpen && (
        <div
          className="flex flex-col"
          style={{
            gap: 8,
            padding: 10,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <div className="flex justify-center">
            <RotaryKnob
              label="Gate"
              value={detail.gate_threshold_db}
              min={-72}
              max={-30}
              step={1}
              defaultValue={-52}
              unit="dB"
              precision={0}
              onChange={(gate_threshold_db) => onUpdateDetail({ gate_threshold_db })}
            />
          </div>
          <div className="grid grid-cols-2" style={{ gap: 4 }}>
            <button
              type="button"
              className={`ctrl-btn ${detail.side_boost_enabled ? 'ctrl-btn-active' : ''}`}
              style={{ height: 24, fontSize: 9.5, padding: '0 4px' }}
              onClick={() => onUpdateDetail({ side_boost_enabled: !detail.side_boost_enabled })}
            >
              Side Lift: {detail.side_boost_enabled ? 'ON' : 'OFF'}
            </button>
            <button
              type="button"
              className={`ctrl-btn ${lufsMatchEnabled ? 'ctrl-btn-active' : ''}`}
              style={{ height: 24, fontSize: 9.5, padding: '0 4px' }}
              onClick={onToggleLufsMatch}
            >
              LUFS Match: {lufsMatchEnabled ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>
      )}
    </section>
  );
};
