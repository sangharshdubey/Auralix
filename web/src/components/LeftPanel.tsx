import React, { useRef, useState } from 'react';
import { Cloud, Download, Pause, Play, Repeat, Sparkles, Trash2, Upload, X } from 'lucide-react';
import { formatTime } from '../audio/coords';
import type { AudioObject, CloudDatasetEntry, CloudStatus, JobInfo, SongSummary } from '../types/auralix';

interface LeftPanelProps {
  song: SongSummary | null;
  songs: SongSummary[];
  onSelectSong: (song: SongSummary) => void;
  objects: AudioObject[];
  selectedId: string;
  onSelectObject: (id: string) => void;
  onUpload: (file: File) => void;
  previewMode: boolean;
  onPreviewModeChange: (val: boolean) => void;
  cloudMode: boolean;
  onCloudModeChange: (val: boolean) => void;
  cloudStatus: CloudStatus | null;
  cloudDatasets: CloudDatasetEntry[];
  onDeleteCloudDatasets: () => Promise<void>;
  onCancelJob: (jobId: string) => void;
  isPreviewClip: boolean;
  originalDuration: number;
  loadingAudio: boolean;
  onSeparate: (forceFull?: boolean) => void;
  separationJob: JobInfo | null;
  renderJob: JobInfo | null;
  onExportWav: () => void;
  isPlaying: boolean;
  loopEnabled: boolean;
  onToggleLoop: () => void;
  canPlay: boolean;
  currentTime: number;
  duration: number;
  onTogglePlay: () => void;
  onSeek: (time: number) => void;
  onToggleMute: (id: string) => void;
  onToggleSolo: (id: string) => void;
  errorMsg: string | null;
}

export const LeftPanel: React.FC<LeftPanelProps> = ({
  song,
  songs,
  onSelectSong,
  objects,
  selectedId,
  onSelectObject,
  onUpload,
  previewMode,
  onPreviewModeChange,
  cloudMode,
  onCloudModeChange,
  cloudStatus,
  cloudDatasets,
  onDeleteCloudDatasets,
  onCancelJob,
  isPreviewClip,
  originalDuration,
  loadingAudio,
  onSeparate,
  separationJob,
  renderJob,
  onExportWav,
  isPlaying,
  loopEnabled,
  onToggleLoop,
  canPlay,
  currentTime,
  duration,
  onTogglePlay,
  onSeek,
  onToggleMute,
  onToggleSolo,
  errorMsg,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [confirmCleanup, setConfirmCleanup] = useState(false);
  const [cleaningDatasets, setCleaningDatasets] = useState(false);
  const separating = separationJob?.status === 'queued' || separationJob?.status === 'running';
  const rendering = renderJob?.status === 'queued' || renderJob?.status === 'running';
  const progressPct = duration > 0 ? (currentTime / duration) * 100 : 0;

  return (
    <aside
      className="panel-surface flex flex-col overflow-y-auto"
      style={{ borderTop: 'none', borderBottom: 'none', borderLeft: 'none', padding: 16, gap: 16 }}
    >
      {/* Source File */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <span className="micro-label">Source Audio</span>
        <input
          ref={fileRef}
          type="file"
          accept=".wav,.flac,.ogg,.mp3,.m4a,.aac"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUpload(f);
            e.target.value = '';
          }}
        />
        <button
          type="button"
          className="ctrl-btn w-full"
          style={{ height: 34 }}
          onClick={() => fileRef.current?.click()}
        >
          <Upload size={13} />
          Upload Track
        </button>

        {songs.length > 0 && (
          <div className="flex flex-col" style={{ gap: 4 }}>
            <span className="micro-label" style={{ fontSize: 9 }}>Library</span>
            <select
              value={song?.song_id ?? ''}
              onChange={(e) => {
                const found = songs.find((s) => s.song_id === e.target.value);
                if (found) onSelectSong(found);
              }}
              className="font-mono-num"
              style={{
                height: 28,
                padding: '0 6px',
                fontSize: 11,
                background: 'var(--bg-app)',
                color: 'var(--text-primary)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
              }}
            >
              {songs.map((s) => (
                <option key={s.song_id} value={s.song_id}>
                  {s.filename} {s.separated ? (s.preview ? '(30s)' : '(Full)') : '(Raw)'}
                </option>
              ))}
            </select>
          </div>
        )}

        {song && (
          <div
            style={{
              padding: 8,
              background: 'var(--bg-app)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            <div className="truncate" style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-primary)' }}>
              {song.filename}
            </div>
            <div className="font-mono-num flex justify-between" style={{ fontSize: 10, color: 'var(--text-secondary)', marginTop: 4 }}>
              <span>{formatTime(song.duration_s)}</span>
              <span>{(song.sample_rate / 1000).toFixed(1)} kHz</span>
              <span>{song.was_mono ? 'MONO→2CH' : `${song.channels}CH`}</span>
            </div>
          </div>
        )}

        {isPreviewClip && !separating && (
          <div
            className="flex flex-col"
            style={{
              gap: 6,
              padding: 8,
              background: 'var(--accent-dim)',
              border: '1px solid var(--accent-border)',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--accent)' }}>
              PREVIEW: {formatTime(duration)} OF {formatTime(originalDuration)}
            </span>
            <button
              type="button"
              className="ctrl-btn ctrl-btn-active w-full"
              style={{ height: 24, fontSize: 10 }}
              onClick={() => onSeparate(true)}
            >
              Separate Full Track
            </button>
          </div>
        )}

        <label className="flex items-center justify-between cursor-pointer" style={{ paddingTop: 4 }}>
          <span className="micro-label">30s Preview Mode</span>
          <button
            type="button"
            className={`ctrl-btn ${previewMode ? 'ctrl-btn-active' : ''}`}
            style={{ height: 22, padding: '0 8px', fontSize: 10 }}
            onClick={() => onPreviewModeChange(!previewMode)}
          >
            {previewMode ? 'ON' : 'OFF'}
          </button>
        </label>

        {/* Optional Cloud Mode (Kaggle) — OFF by default */}
        <div
          className="flex flex-col"
          style={{
            gap: 6,
            padding: 8,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <div className="flex items-center justify-between">
            <span className="flex items-center micro-label" style={{ gap: 4 }}>
              <Cloud size={11} />
              Cloud Mode (Kaggle)
            </span>
            <button
              type="button"
              className={`ctrl-btn ${cloudMode ? 'ctrl-btn-active' : ''}`}
              style={{ height: 20, padding: '0 8px', fontSize: 9.5 }}
              onClick={() => onCloudModeChange(!cloudMode)}
              title={cloudStatus?.auth.hint ?? 'Optional private Kaggle GPU batch processing'}
            >
              {cloudMode ? 'ON' : 'OFF'}
            </button>
          </div>
          {cloudMode && (
            <div className="flex items-center justify-between font-mono-num" style={{ fontSize: 9, color: 'var(--text-muted)' }}>
              <span>
                {cloudStatus?.auth.configured ? 'KAGGLE READY' : 'SETUP NEEDED'}
              </span>
              {cloudStatus?.engine_version && <span>v{cloudStatus.engine_version.slice(0, 8)}</span>}
            </div>
          )}
          {cloudMode && !cloudStatus?.auth.configured && cloudStatus?.auth.hint && (
            <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>{cloudStatus.auth.hint}</span>
          )}
          {cloudDatasets.length > 0 && !confirmCleanup && (
            <button
              type="button"
              className="ctrl-btn"
              style={{ height: 22, fontSize: 9.5 }}
              onClick={() => setConfirmCleanup(true)}
            >
              <Trash2 size={10} />
              Remove Old Job Datasets ({cloudDatasets.length})
            </button>
          )}
          {confirmCleanup && (
            <div className="flex flex-col" style={{ gap: 4 }}>
              <span style={{ fontSize: 9.5, color: 'var(--accent)' }}>
                Delete {cloudDatasets.length} Kaggle job dataset(s)?
              </span>
              <div className="grid grid-cols-2" style={{ gap: 4 }}>
                <button
                  type="button"
                  className="ctrl-btn ctrl-btn-active"
                  style={{ height: 22, fontSize: 9.5 }}
                  disabled={cleaningDatasets}
                  onClick={() => {
                    setCleaningDatasets(true);
                    void onDeleteCloudDatasets().finally(() => {
                      setCleaningDatasets(false);
                      setConfirmCleanup(false);
                    });
                  }}
                >
                  Confirm
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  style={{ height: 22, fontSize: 9.5 }}
                  disabled={cleaningDatasets}
                  onClick={() => setConfirmCleanup(false)}
                >
                  Keep
                </button>
              </div>
            </div>
          )}
        </div>

        <div className="flex" style={{ gap: 4 }}>
          <button
            type="button"
            className={`ctrl-btn flex-1 ${song && !separating ? 'ctrl-btn-active' : ''}`}
            style={{ height: 34 }}
            disabled={!song || separating}
            onClick={() => onSeparate(false)}
          >
            <Sparkles size={13} />
            {separating ? `Separating ${separationJob?.percent.toFixed(0)}%` : 'Separate Stems'}
          </button>
          {separating && separationJob && (
            <button
              type="button"
              className="ctrl-btn"
              style={{ height: 34, padding: '0 8px' }}
              onClick={() => onCancelJob(separationJob.job_id)}
              title="Cancel local wait (remote Kaggle session must be stopped in Active Events)"
              aria-label="Cancel job"
            >
              <X size={13} />
            </button>
          )}
        </div>

        {loadingAudio && (
          <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--accent)' }}>
            Decoding audio buffers...
          </span>
        )}

        {separationJob && (
          <div className="flex flex-col" style={{ gap: 4 }}>
            <div
              style={{
                height: 4,
                width: '100%',
                background: 'var(--bg-app)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${separationJob.percent}%`,
                  height: '100%',
                  background: separationJob.status === 'error' ? 'var(--led-clip)' : 'var(--accent)',
                  transition: 'width 180ms ease-out',
                }}
              />
            </div>
            <span
              className="font-mono-num"
              style={{
                fontSize: 10,
                color:
                  separationJob.status === 'error'
                    ? 'var(--led-clip)'
                    : separationJob.status === 'cancelled'
                      ? 'var(--text-muted)'
                      : 'var(--text-secondary)',
              }}
            >
              {separationJob.cloud_stage ? `[${separationJob.cloud_stage.toUpperCase()}] ` : ''}
              {separationJob.message}
            </span>
            {separationJob.warning && (
              <span style={{ fontSize: 9.5, color: 'var(--accent)' }}>{separationJob.warning}</span>
            )}
            {separationJob.kernel_url && (
              <a
                href={separationJob.kernel_url}
                target="_blank"
                rel="noreferrer"
                className="font-mono-num"
                style={{ fontSize: 9.5, color: 'var(--accent)', textDecoration: 'underline' }}
              >
                Open Kaggle Session
              </a>
            )}
          </div>
        )}

        {errorMsg && (
          <div
            style={{
              padding: 8,
              fontSize: 11,
              color: 'var(--led-clip)',
              border: '1px solid rgba(255, 89, 89, 0.35)',
              background: 'rgba(255, 89, 89, 0.08)',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            {errorMsg}
          </div>
        )}
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Transport */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <div className="flex items-center justify-between">
          <span className="micro-label">Transport</span>
          <span className="font-mono-num" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
            {formatTime(currentTime)} / {formatTime(duration)}
          </span>
        </div>

        <div className="flex items-center" style={{ gap: 6 }}>
          <button
            type="button"
            className={`ctrl-btn flex-1 ${isPlaying ? 'ctrl-btn-active' : ''}`}
            style={{ height: 34 }}
            disabled={!canPlay || loadingAudio}
            onClick={onTogglePlay}
          >
            {isPlaying ? <Pause size={13} /> : <Play size={13} />}
            {isPlaying ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            className={`ctrl-btn ${loopEnabled ? 'ctrl-btn-active' : ''}`}
            style={{ width: 36, height: 34, padding: 0 }}
            onClick={onToggleLoop}
            title="Loop playback (L)"
            aria-label="Loop playback"
          >
            <Repeat size={13} />
          </button>
        </div>

        {/* Custom timeline scrubber */}
        <div
          role="slider"
          aria-label="Timeline"
          aria-valuemin={0}
          aria-valuemax={duration}
          aria-valuenow={currentTime}
          tabIndex={0}
          onClick={(e) => {
            if (duration <= 0) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            onSeek(frac * duration);
          }}
          style={{
            position: 'relative',
            height: 16,
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
            cursor: canPlay ? 'pointer' : 'default',
          }}
        >
          <div
            style={{
              height: '100%',
              width: `${progressPct}%`,
              background: 'var(--accent-dim)',
              borderRight: progressPct > 0 ? '2px solid var(--accent)' : 'none',
            }}
          />
        </div>
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

      {/* Per-stem tracks */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <span className="micro-label">Audio Objects ({objects.length})</span>
        <div className="flex flex-col" style={{ gap: 4 }}>
          {objects.map((obj) => {
            const selected = obj.id === selectedId;
            return (
              <div
                key={obj.id}
                onClick={() => onSelectObject(obj.id)}
                className="flex items-center justify-between cursor-pointer"
                style={{
                  padding: '6px 8px',
                  borderRadius: 'var(--radius-sm)',
                  border: `1px solid ${selected ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
                  background: selected ? 'var(--accent-dim)' : 'var(--bg-app)',
                  transition: 'border-color 150ms ease-out, background-color 150ms ease-out',
                }}
              >
                <div className="flex items-center" style={{ gap: 8 }}>
                  <span
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: '50%',
                      background: obj.color,
                      opacity: obj.mute ? 0.3 : 1,
                    }}
                  />
                  <div className="flex flex-col" style={{ minWidth: 0 }}>
                    <span className="truncate" style={{ fontSize: 12, fontWeight: 500, color: selected ? 'var(--text-primary)' : 'var(--text-secondary)' }}>
                      {obj.name}
                    </span>
                    {typeof obj.confidence === 'number' && obj.confidence < 0.999 && (
                      <span className="font-mono-num" style={{ fontSize: 9, color: 'var(--text-muted)' }}>
                        {(obj.confidence * 100).toFixed(0)}% conf
                      </span>
                    )}
                  </div>
                </div>
                <div className="flex items-center" style={{ gap: 4 }} onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    className={`ctrl-btn ${obj.mute ? 'ctrl-btn-active' : ''}`}
                    style={{ width: 24, height: 22, padding: 0, fontSize: 10 }}
                    onClick={() => onToggleMute(obj.id)}
                    title={`Mute ${obj.name}`}
                  >
                    M
                  </button>
                  <button
                    type="button"
                    className={`ctrl-btn ${obj.solo ? 'ctrl-btn-active' : ''}`}
                    style={{ width: 24, height: 22, padding: 0, fontSize: 10 }}
                    onClick={() => onToggleSolo(obj.id)}
                    title={`Solo ${obj.name}`}
                  >
                    S
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <div style={{ borderTop: '1px solid var(--border-subtle)', marginTop: 'auto' }} />

      {/* Export offline MIT KEMAR WAV */}
      <section className="flex flex-col" style={{ gap: 8 }}>
        <span className="micro-label">Offline Export</span>
        <button
          type="button"
          className="ctrl-btn w-full"
          style={{ height: 34 }}
          disabled={!song?.separated || rendering}
          onClick={onExportWav}
        >
          <Download size={13} />
          {rendering ? `Rendering ${renderJob?.percent.toFixed(0)}%` : 'Export KEMAR WAV'}
        </button>
        {renderJob?.status === 'done' && renderJob.download_url && (
          <a
            href={renderJob.download_url}
            className="font-mono-num text-center"
            style={{ fontSize: 10, color: 'var(--accent)', textDecoration: 'underline' }}
          >
            Download Rendered WAV
          </a>
        )}
      </section>
    </aside>
  );
};
