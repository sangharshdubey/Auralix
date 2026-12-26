import React, { useRef, useState } from 'react';
import { RotateCcw, Upload } from 'lucide-react';
import {
  isPresetModified,
  parseAutoEqTxt,
  type ParsedAutoEqProfile,
} from '../audio/outputTuning';
import type { EqBand, EqFilterType, OutputPreset, OutputTuningConfig } from '../types/auralix';
import { EqResponseGraph } from './EqResponseGraph';
import { RotaryKnob } from './RotaryKnob';

interface OutputTuningSectionProps {
  tuning: OutputTuningConfig;
  limiterGrDb: number;
  limiterWorkletActive: boolean;
  abTrimDb: number;
  onSelectPreset: (preset: OutputPreset) => void;
  onUpdateBand: (id: string, patch: Partial<EqBand>) => void;
  onResetPreset: () => void;
  onToggleBypass: () => void;
  onToggleIncludeEqExport: () => void;
  onToggleLufsMatchAb: () => void;
  onImportAutoEq: (profile: ParsedAutoEqProfile) => void;
}

const PRESETS: Array<{ id: OutputPreset; label: string }> = [
  { id: 'headphones', label: 'Headphones' },
  { id: 'earbuds', label: 'Earbuds' },
  { id: 'speakers', label: 'Speakers' },
];

const FILTER_TYPE_LABELS: Array<{ id: EqFilterType; label: string }> = [
  { id: 'lowshelf', label: 'LS' },
  { id: 'peaking', label: 'PK' },
  { id: 'highshelf', label: 'HS' },
];

export const OutputTuningSection: React.FC<OutputTuningSectionProps> = ({
  tuning,
  limiterGrDb,
  limiterWorkletActive,
  abTrimDb,
  onSelectPreset,
  onUpdateBand,
  onResetPreset,
  onToggleBypass,
  onToggleIncludeEqExport,
  onToggleLufsMatchAb,
  onImportAutoEq,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [selectedBandId, setSelectedBandId] = useState<string>(tuning.bands[0]?.id ?? 'b1');
  const [importError, setImportError] = useState<string | null>(null);

  const activeBand =
    tuning.bands.find((b) => b.id === selectedBandId) ?? tuning.bands[0] ?? null;
  const modified = isPresetModified(tuning);
  const isSpeakers = tuning.preset === 'speakers';

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setImportError(null);
    try {
      const text = await file.text();
      const baseName = file.name.replace(/\.txt$/i, '').replace(/[_-]+/g, ' ').trim();
      const parsed = parseAutoEqTxt(text, baseName ? `${baseName} (AutoEq)` : 'Imported AutoEq');
      onImportAutoEq(parsed);
      if (parsed.bands[0]) setSelectedBandId(parsed.bands[0].id);
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Could not parse AutoEq file.');
    }
  };

  return (
    <section className="flex flex-col" style={{ gap: 8 }}>
      {/* Header + output path pill */}
      <div className="flex items-center justify-between">
        <span className="micro-label">Output Tuning</span>
        <span
          className="font-mono-num"
          style={{
            fontSize: 9,
            letterSpacing: '0.06em',
            padding: '1px 6px',
            borderRadius: 'var(--radius-sm)',
            border: `1px solid ${isSpeakers ? 'var(--border-strong)' : 'var(--accent-border)'}`,
            color: isSpeakers ? 'var(--text-secondary)' : 'var(--accent)',
            background: 'var(--bg-app)',
          }}
        >
          {isSpeakers ? 'STEREO PAN' : 'HRTF ON'}
        </span>
      </div>

      {/* Preset selector */}
      <div className="grid grid-cols-3" style={{ gap: 4 }}>
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`ctrl-btn ${tuning.preset === p.id ? 'ctrl-btn-active' : ''}`}
            style={{ height: 26, fontSize: 10, padding: '0 4px' }}
            onClick={() => onSelectPreset(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Honest profile subtitle */}
      <div
        className="flex items-center justify-between font-mono-num"
        style={{ fontSize: 9.5, color: 'var(--text-muted)' }}
      >
        <span className="truncate" title={tuning.profile_name}>
          {tuning.profile_name}
        </span>
        {tuning.is_autoeq && tuning.autoeq_preamp_db !== null && (
          <span style={{ color: 'var(--text-secondary)', marginLeft: 4, flexShrink: 0 }}>
            PRE {tuning.autoeq_preamp_db.toFixed(1)}dB
          </span>
        )}
      </div>

      {/* EQ Graph */}
      <EqResponseGraph
        bands={tuning.bands}
        selectedBandId={activeBand?.id ?? ''}
        onSelectBand={setSelectedBandId}
        onDragBand={(id, freqHz, gainDb) => onUpdateBand(id, { freq_hz: freqHz, gain_db: gainDb })}
        bypass={tuning.eq_bypass}
        autoeqPreampDb={tuning.is_autoeq ? tuning.autoeq_preamp_db : null}
      />

      {/* Bypass / Reset / Import AutoEq */}
      <input
        ref={fileRef}
        type="file"
        accept=".txt,text/plain"
        className="hidden"
        onChange={(e) => void handleFileChange(e)}
      />
      <div className="grid grid-cols-3" style={{ gap: 4 }}>
        <button
          type="button"
          className={`ctrl-btn ${tuning.eq_bypass ? 'ctrl-btn-active' : ''}`}
          style={{ height: 24, fontSize: 9.5, padding: '0 4px' }}
          onClick={onToggleBypass}
        >
          {tuning.eq_bypass ? 'Bypassed' : 'EQ On'}
        </button>
        <button
          type="button"
          className="ctrl-btn"
          style={{
            height: 24,
            fontSize: 9.5,
            padding: '0 4px',
            borderColor: modified ? 'var(--accent-border)' : undefined,
            color: modified ? 'var(--accent)' : undefined,
          }}
          disabled={!modified}
          onClick={onResetPreset}
          title="Reset EQ bands back to the active preset's starting point"
        >
          <RotateCcw size={10} />
          Reset
        </button>
        <button
          type="button"
          className="ctrl-btn"
          style={{ height: 24, fontSize: 9.5, padding: '0 4px' }}
          onClick={() => fileRef.current?.click()}
          title="Import an AutoEq ParametricEQ .txt profile"
        >
          <Upload size={10} />
          AutoEq
        </button>
      </div>

      {importError && (
        <div
          style={{
            fontSize: 10,
            color: '#F28B82',
            padding: '4px 6px',
            border: '1px solid rgba(242, 139, 130, 0.35)',
            borderRadius: 'var(--radius-sm)',
            background: 'rgba(242, 139, 130, 0.08)',
          }}
        >
          {importError}
        </div>
      )}

      {/* Selected band selector & knobs */}
      {activeBand && (
        <div
          className="flex flex-col"
          style={{
            gap: 8,
            padding: 8,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          {/* Band selector strip */}
          <div className="flex flex-wrap" style={{ gap: 3 }}>
            {tuning.bands.map((b, i) => {
              const sel = b.id === activeBand.id;
              return (
                <button
                  key={b.id}
                  type="button"
                  className={`ctrl-btn ${sel ? 'ctrl-btn-active' : ''}`}
                  style={{
                    height: 18,
                    padding: '0 4px',
                    fontSize: 9,
                    minWidth: 22,
                    opacity: b.enabled ? 1 : 0.4,
                  }}
                  onClick={() => setSelectedBandId(b.id)}
                >
                  {i + 1}
                </button>
              );
            })}
          </div>

          {/* Filter type + enable toggle */}
          <div className="flex items-center justify-between" style={{ gap: 4 }}>
            <div className="flex" style={{ gap: 2 }}>
              {FILTER_TYPE_LABELS.map((ft) => (
                <button
                  key={ft.id}
                  type="button"
                  className={`ctrl-btn ${activeBand.type === ft.id ? 'ctrl-btn-active' : ''}`}
                  style={{ height: 20, padding: '0 6px', fontSize: 9 }}
                  onClick={() => onUpdateBand(activeBand.id, { type: ft.id })}
                >
                  {ft.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              className={`ctrl-btn ${activeBand.enabled ? 'ctrl-btn-active' : ''}`}
              style={{ height: 20, padding: '0 6px', fontSize: 9 }}
              onClick={() => onUpdateBand(activeBand.id, { enabled: !activeBand.enabled })}
            >
              {activeBand.enabled ? 'ON' : 'OFF'}
            </button>
          </div>

          {/* Freq / Gain / Q rotary knobs */}
          <div className="grid grid-cols-3" style={{ gap: 2 }}>
            <RotaryKnob
              label="Freq"
              value={activeBand.freq_hz}
              min={20}
              max={20000}
              step={10}
              defaultValue={1000}
              unit="Hz"
              precision={0}
              onChange={(freq_hz) => onUpdateBand(activeBand.id, { freq_hz })}
            />
            <RotaryKnob
              label="Gain"
              value={activeBand.gain_db}
              min={-18}
              max={18}
              step={0.5}
              defaultValue={0}
              unit="dB"
              precision={1}
              accent={Math.abs(activeBand.gain_db) >= 0.1}
              onChange={(gain_db) => onUpdateBand(activeBand.id, { gain_db })}
            />
            <RotaryKnob
              label="Q"
              value={activeBand.q}
              min={0.2}
              max={10}
              step={0.05}
              defaultValue={1.0}
              precision={2}
              onChange={(q) => onUpdateBand(activeBand.id, { q })}
            />
          </div>
        </div>
      )}

      {/* Export EQ toggle & LUFS Match A/B + live GR readout */}
      <div className="grid grid-cols-2" style={{ gap: 4 }}>
        <button
          type="button"
          className={`ctrl-btn ${tuning.include_eq_in_export ? 'ctrl-btn-active' : ''}`}
          style={{ height: 24, fontSize: 9, padding: '0 4px' }}
          onClick={onToggleIncludeEqExport}
          title="Include or exclude output EQ when exporting WAV (selected path and limiter still apply)"
        >
          Export EQ: {tuning.include_eq_in_export ? 'ON' : 'OFF'}
        </button>
        <button
          type="button"
          className={`ctrl-btn ${tuning.lufs_match_ab ? 'ctrl-btn-active' : ''}`}
          style={{ height: 24, fontSize: 9, padding: '0 4px' }}
          onClick={onToggleLufsMatchAb}
          title="Match A/B loudness using ITU-R BS.1770-4 integrated LUFS"
        >
          LUFS A/B: {tuning.lufs_match_ab ? 'ON' : 'OFF'}
        </button>
      </div>

      <div
        className="flex items-center justify-between font-mono-num"
        style={{ fontSize: 9.5, color: 'var(--text-muted)' }}
      >
        <span>
          {limiterWorkletActive ? 'TP LIMITER' : 'LIMITER (FB)'}{' '}
          <span style={{ color: limiterGrDb < -0.1 ? 'var(--accent)' : 'var(--text-secondary)' }}>
            GR {limiterGrDb.toFixed(1)} dB
          </span>
        </span>
        <span>
          AB {abTrimDb >= 0 ? '+' : ''}
          {abTrimDb.toFixed(1)} dB
        </span>
      </div>
    </section>
  );
};
