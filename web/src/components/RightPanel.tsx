import React, { useRef } from 'react';
import { Download, FileCode2, Upload } from 'lucide-react';
import { apiUrl } from '../api/client';
import { cartesianToSpherical, sphericalToCartesian } from '../audio/coords';
import type { ParsedAutoEqProfile } from '../audio/outputTuning';
import type {
  AudioObject,
  ContentMode,
  DetailConfig,
  DistanceZone,
  EqBand,
  LoudnessMode,
  OutputPreset,
  OutputTuningConfig,
  PresetName,
  RoomConfig,
} from '../types/auralix';
import { DetailSection } from './DetailSection';
import { OutputTuningSection } from './OutputTuningSection';
import { RotaryKnob } from './RotaryKnob';

interface RightPanelProps {
  selected: AudioObject | null;
  mode: ContentMode;
  onModeChange: (mode: ContentMode) => void;
  dialogueEnhance: number;
  onDialogueEnhanceChange: (val: number) => void;
  loudnessMode: LoudnessMode;
  onLoudnessModeChange: (mode: LoudnessMode) => void;
  detail: DetailConfig;
  detailLiftDb: number;
  detailWorkletActive: boolean;
  onUpdateDetail: (patch: Partial<DetailConfig>) => void;
  outputTuning: OutputTuningConfig;
  limiterGrDb: number;
  limiterWorkletActive: boolean;
  abTrimDb: number;
  onOutputPresetChange: (preset: OutputPreset) => void;
  onUpdateEqBand: (id: string, patch: Partial<EqBand>) => void;
  onResetEqPreset: () => void;
  onToggleEqBypass: () => void;
  onToggleIncludeEqExport: () => void;
  onToggleLufsMatchAb: () => void;
  onImportAutoEq: (profile: ParsedAutoEqProfile) => void;
  songId: string | null;
  spatialAmount: number;
  onSpatialAmountChange: (val: number) => void;
  room: RoomConfig;
  activePreset: PresetName | null;
  orbitEnabled: boolean;
  orbitSpeed: number;
  onToggleOrbit: () => void;
  onOrbitSpeedChange: (speed: number) => void;
  onUpdateObject: (id: string, patch: Partial<AudioObject>) => void;
  onUpdateRoom: (patch: Partial<RoomConfig>) => void;
  onSelectPreset: (preset: PresetName) => void;
  onSaveSceneJson: () => void;
  onLoadSceneJson: (file: File) => void;
}

const PRESETS: PresetName[] = ['Concert', 'Studio', 'Cinema', '360 Orbit'];
const CONTENT_MODES: Array<{ id: ContentMode; label: string }> = [
  { id: 'music', label: 'Music' },
  { id: 'film', label: 'Film' },
  { id: 'podcast', label: 'Podcast' },
];
const DISTANCE_ZONES: Array<{ id: DistanceZone; label: string }> = [
  { id: 'off', label: 'OFF' },
  { id: 'near', label: 'NEAR' },
  { id: 'mid', label: 'MID' },
  { id: 'far', label: 'FAR' },
];

export const RightPanel: React.FC<RightPanelProps> = ({
  selected,
  mode,
  onModeChange,
  dialogueEnhance,
  onDialogueEnhanceChange,
  loudnessMode,
  onLoudnessModeChange,
  detail,
  detailLiftDb,
  detailWorkletActive,
  onUpdateDetail,
  outputTuning,
  limiterGrDb,
  limiterWorkletActive,
  abTrimDb,
  onOutputPresetChange,
  onUpdateEqBand,
  onResetEqPreset,
  onToggleEqBypass,
  onToggleIncludeEqExport,
  onToggleLufsMatchAb,
  onImportAutoEq,
  songId,
  spatialAmount,
  onSpatialAmountChange,
  room,
  activePreset,
  orbitEnabled,
  orbitSpeed,
  onToggleOrbit,
  onOrbitSpeedChange,
  onUpdateObject,
  onUpdateRoom,
  onSelectPreset,
  onSaveSceneJson,
  onLoadSceneJson,
}) => {
  const sceneFileRef = useRef<HTMLInputElement>(null);
  const sph = selected ? cartesianToSpherical(selected.position) : null;

  const setSpherical = (az: number, el: number, dist: number) => {
    if (!selected) return;
    onUpdateObject(selected.id, { position: sphericalToCartesian(az, el, dist) });
  };

  const handleExportAdm = () => {
    if (!songId) return;
    const a = document.createElement('a');
    a.href = apiUrl(`/api/songs/${songId}/scene/adm.xml`);
    a.download = `auralix_${songId}_adm.xml`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  return (
    <aside
      className="panel-surface flex flex-col overflow-y-auto overflow-x-hidden"
      style={{ borderTop: 'none', borderBottom: 'none', borderRight: 'none', padding: 14, gap: 16 }}
    >
      {/* Content mode selector */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <div className="flex items-center justify-between">
          <span className="micro-label">Mode</span>
          <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
            {mode.toUpperCase()}
          </span>
        </div>
        <div className="grid grid-cols-3" style={{ gap: 4 }}>
          {CONTENT_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`ctrl-btn ${mode === m.id ? 'ctrl-btn-active' : ''}`}
              style={{ height: 28, fontSize: 11 }}
              onClick={() => onModeChange(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Object controls */}
      <section className="flex flex-col" style={{ gap: 12 }}>
        <div className="flex items-center justify-between">
          <span className="micro-label">Object Inspector</span>
          {selected && (
            <span className="font-mono-num" style={{ fontSize: 11, color: 'var(--accent)' }}>
              {selected.name}
            </span>
          )}
        </div>

        {selected && sph ? (
          <div className="flex flex-col" style={{ gap: 8 }}>
            <div
              className="grid grid-cols-3"
              style={{
                gap: '12px 4px',
                padding: 12,
                background: 'var(--bg-app)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
              }}
            >
              <RotaryKnob
                label="Azimuth"
                value={sph.azimuthDeg}
                min={-180}
                max={180}
                step={1}
                defaultValue={0}
                unit="°"
                precision={0}
                accent
                onChange={(az) => setSpherical(az, sph.elevationDeg, sph.distanceM)}
              />
              <RotaryKnob
                label="Elevation"
                value={sph.elevationDeg}
                min={-60}
                max={75}
                step={1}
                defaultValue={0}
                unit="°"
                precision={0}
                onChange={(el) => setSpherical(sph.azimuthDeg, el, sph.distanceM)}
              />
              <RotaryKnob
                label="Distance"
                value={sph.distanceM}
                min={0.4}
                max={6.0}
                step={0.05}
                defaultValue={1.6}
                unit="m"
                precision={2}
                onChange={(dist) => setSpherical(sph.azimuthDeg, sph.elevationDeg, dist)}
              />
              <RotaryKnob
                label="Gain"
                value={selected.gain}
                min={0}
                max={2.0}
                step={0.02}
                defaultValue={1.0}
                unit="x"
                precision={2}
                onChange={(gain) => onUpdateObject(selected.id, { gain })}
              />
              <RotaryKnob
                label="Spread"
                value={selected.size}
                min={0}
                max={1.0}
                step={0.02}
                defaultValue={0.2}
                precision={2}
                onChange={(size) => onUpdateObject(selected.id, { size })}
              />
              <RotaryKnob
                label="Divergence"
                value={selected.divergence ?? 0}
                min={0}
                max={1.0}
                step={0.02}
                defaultValue={0.0}
                precision={2}
                onChange={(divergence) => onUpdateObject(selected.id, { divergence })}
              />
            </div>

            <div
              className="flex flex-col"
              style={{
                gap: 6,
                padding: '8px 10px',
                background: 'var(--bg-app)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
              }}
            >
              <div className="flex items-center justify-between">
                <span className="micro-label">Distance Zone</span>
                <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                  {(selected.distance_zone ?? 'mid').toUpperCase()}
                </span>
              </div>
              <div className="grid grid-cols-4" style={{ gap: 4 }}>
                {DISTANCE_ZONES.map((z) => {
                  const active = (selected.distance_zone ?? 'mid') === z.id;
                  return (
                    <button
                      key={z.id}
                      type="button"
                      className={`ctrl-btn ${active ? 'ctrl-btn-active' : ''}`}
                      style={{ height: 24, padding: 0, fontSize: 10 }}
                      onClick={() => onUpdateObject(selected.id, { distance_zone: z.id })}
                    >
                      {z.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <div className="micro-label">Select an object on the 3D stage</div>
        )}
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Room & master controls */}
      <section className="flex flex-col" style={{ gap: 12 }}>
        <div className="flex items-center justify-between">
          <span className="micro-label">Room Simulation (Optional)</span>
          <button
            type="button"
            className={`ctrl-btn ${room.enabled ? 'ctrl-btn-active' : ''}`}
            style={{ height: 22, padding: '0 8px', fontSize: 10 }}
            onClick={() => onUpdateRoom({ enabled: !room.enabled })}
          >
            {room.enabled ? 'ON' : 'OFF'}
          </button>
        </div>

        <div
          className="grid grid-cols-3"
          style={{
            gap: '8px 4px',
            padding: 12,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
            opacity: room.enabled ? 1 : 0.45,
          }}
        >
          <RotaryKnob
            label="Size"
            value={room.size}
            min={0.05}
            max={1.0}
            step={0.02}
            defaultValue={0.45}
            precision={2}
            onChange={(size) => onUpdateRoom({ size })}
          />
          <RotaryKnob
            label="Damping"
            value={room.damping}
            min={0.05}
            max={1.0}
            step={0.02}
            defaultValue={0.5}
            precision={2}
            onChange={(damping) => onUpdateRoom({ damping })}
          />
          <RotaryKnob
            label="Reverb"
            value={room.wet_mix}
            min={0}
            max={0.85}
            step={0.02}
            defaultValue={0.10}
            precision={2}
            onChange={(wet_mix) => onUpdateRoom({ wet_mix })}
          />
        </div>

        <div
          className="grid grid-cols-2"
          style={{
            gap: 8,
            padding: '10px 8px',
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <RotaryKnob
            label="Spatial"
            value={spatialAmount}
            min={0}
            max={1.0}
            step={0.02}
            defaultValue={0.7}
            precision={2}
            accent
            onChange={onSpatialAmountChange}
          />
          <RotaryKnob
            label="Dialogue"
            value={dialogueEnhance}
            min={0}
            max={1.0}
            step={0.02}
            defaultValue={0.0}
            precision={2}
            accent={dialogueEnhance > 0.01}
            onChange={onDialogueEnhanceChange}
          />
        </div>

        <div
          className="flex flex-col"
          style={{
            gap: 6,
            padding: '8px 10px',
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <span className="micro-label">Loudness Target</span>
          <div className="grid grid-cols-2" style={{ gap: 4 }}>
            <button
              type="button"
              className={`ctrl-btn ${loudnessMode === 'match' ? 'ctrl-btn-active' : ''}`}
              style={{ height: 26, fontSize: 10 }}
              onClick={() => onLoudnessModeChange('match')}
            >
              Match
            </button>
            <button
              type="button"
              className={`ctrl-btn ${loudnessMode === 'headroom' ? 'ctrl-btn-active' : ''}`}
              style={{ height: 26, fontSize: 10 }}
              onClick={() => onLoudnessModeChange('headroom')}
            >
              -18 LUFS
            </button>
          </div>
        </div>
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Detail (0-100%, gentle gated upward compression; Advanced drawer collapsed by default) */}
      <DetailSection
        detail={detail}
        lufsMatchEnabled={outputTuning.lufs_match_ab}
        liftDb={detailLiftDb}
        workletActive={detailWorkletActive}
        onUpdateDetail={onUpdateDetail}
        onToggleLufsMatch={onToggleLufsMatchAb}
      />

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Output Tuning (Headphones / Earbuds / Speakers + 10-band EQ + AutoEq) */}
      <OutputTuningSection
        tuning={outputTuning}
        limiterGrDb={limiterGrDb}
        limiterWorkletActive={limiterWorkletActive}
        abTrimDb={abTrimDb}
        onSelectPreset={onOutputPresetChange}
        onUpdateBand={onUpdateEqBand}
        onResetPreset={onResetEqPreset}
        onToggleBypass={onToggleEqBypass}
        onToggleIncludeEqExport={onToggleIncludeEqExport}
        onToggleLufsMatchAb={onToggleLufsMatchAb}
        onImportAutoEq={onImportAutoEq}
      />

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Spatial presets */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <span className="micro-label">Presets</span>
        <div className="grid grid-cols-2" style={{ gap: 8 }}>
          {PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              className={`ctrl-btn ${activePreset === preset ? 'ctrl-btn-active' : ''}`}
              style={{ height: 32 }}
              onClick={() => onSelectPreset(preset)}
            >
              {preset}
            </button>
          ))}
        </div>
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Live 360° Auto-Orbit */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <div className="flex items-center justify-between">
          <span className="micro-label">Auto-Orbit (360°)</span>
          <button
            type="button"
            className={`ctrl-btn ${orbitEnabled ? 'ctrl-btn-active' : ''}`}
            style={{ height: 22, padding: '0 8px', fontSize: 10 }}
            onClick={onToggleOrbit}
            title="Continuously orbit the soundfield around the listener (O)"
          >
            {orbitEnabled ? 'LIVE' : 'OFF'}
          </button>
        </div>
        {orbitEnabled && (
          <div
            className="flex justify-center"
            style={{
              padding: 8,
              background: 'var(--bg-app)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            <RotaryKnob
              label="Speed"
              value={orbitSpeed}
              min={4}
              max={60}
              step={1}
              defaultValue={18}
              unit="°/s"
              precision={0}
              accent
              onChange={onOrbitSpeedChange}
            />
          </div>
        )}
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)', marginTop: 'auto' }} />

      {/* Scene JSON Save / Load + ADM XML Export */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <span className="micro-label">Scene Export</span>
        <input
          ref={sceneFileRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onLoadSceneJson(f);
            e.target.value = '';
          }}
        />
        <div className="grid grid-cols-2" style={{ gap: 8 }}>
          <button
            type="button"
            className="ctrl-btn"
            style={{ height: 30 }}
            onClick={onSaveSceneJson}
          >
            <Download size={12} />
            Save
          </button>
          <button
            type="button"
            className="ctrl-btn"
            style={{ height: 30 }}
            onClick={() => sceneFileRef.current?.click()}
          >
            <Upload size={12} />
            Load
          </button>
        </div>
        <button
          type="button"
          className="ctrl-btn"
          style={{ height: 30 }}
          disabled={!songId}
          onClick={handleExportAdm}
          title={songId ? 'Export ITU-R BS.2076 ADM XML metadata' : 'Upload a song first to export ADM XML'}
        >
          <FileCode2 size={12} />
          Export ADM XML
        </button>
      </section>
    </aside>
  );
};
