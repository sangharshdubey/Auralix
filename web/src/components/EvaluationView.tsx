import React, { useEffect, useState } from 'react';
import { Download, Pause, Play, RefreshCw } from 'lucide-react';
import { apiUrl, fetchEvalResults, submitEvalResult, type EvalSummary } from '../api/client';
import type { AbMode, AuralixScene, SongSummary } from '../types/auralix';

interface EvaluationViewProps {
  song: SongSummary | null;
  scene?: AuralixScene;
  isPlaying: boolean;
  onTogglePlay: () => void;
  onSwitchMode: (mode: AbMode) => void;
}

const RatingRow: React.FC<{
  label: string;
  value: number;
  onChange: (val: number) => void;
}> = ({ label, value, onChange }) => (
  <div className="flex items-center justify-between" style={{ gap: 12 }}>
    <span className="micro-label" style={{ minWidth: 108 }}>
      {label}
    </span>
    <div className="flex items-center" style={{ gap: 4 }}>
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          className={`ctrl-btn font-mono-num ${value === n ? 'ctrl-btn-active' : ''}`}
          style={{ width: 32, height: 28, padding: 0 }}
          onClick={() => onChange(n)}
        >
          {n}
        </button>
      ))}
    </div>
  </div>
);

export const EvaluationView: React.FC<EvaluationViewProps> = ({
  song,
  scene,
  isPlaying,
  onTogglePlay,
  onSwitchMode,
}) => {
  const [listenerId, setListenerId] = useState('L01');
  const [auralixClip, setAuralixClip] = useState<'X' | 'Y'>(() =>
    Math.random() < 0.5 ? 'X' : 'Y'
  );
  const [activeClip, setActiveClip] = useState<'X' | 'Y'>('X');
  const [preferredClip, setPreferredClip] = useState<'X' | 'Y' | 'tie'>('X');
  const [immersion, setImmersion] = useState(4);
  const [clarity, setClarity] = useState(4);
  const [naturalness, setNaturalness] = useState(4);
  const [notes, setNotes] = useState('');
  const [revealed, setRevealed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [summary, setSummary] = useState<EvalSummary>({
    count: 0,
    preferred_counts: { auralix: 0, original: 0, tie: 0 },
    mean_immersion: 0,
    mean_clarity: 0,
    mean_naturalness: 0,
  });

  const loadSummary = () => {
    fetchEvalResults()
      .then((res) => setSummary(res.summary))
      .catch(() => {
        // Offline UI still renders cleanly
      });
  };

  useEffect(() => {
    loadSummary();
  }, []);

  // Ensure live audio bus matches the blind clip currently selected
  useEffect(() => {
    const mode: AbMode = activeClip === auralixClip ? 'spatial' : 'original';
    onSwitchMode(mode);
  }, [activeClip, auralixClip, onSwitchMode]);

  const handleSubmit = async () => {
    setSaving(true);
    setFeedback(null);
    const preferred =
      preferredClip === 'tie' ? 'tie' : preferredClip === auralixClip ? 'auralix' : 'original';
    try {
      await submitEvalResult({
        listener_id: listenerId.trim() || 'anonymous',
        song_name: song?.filename ?? 'Demo Session',
        auralix_clip: auralixClip,
        preferred,
        immersion,
        clarity,
        naturalness,
        notes,
        spatial_amount: scene?.spatial_amount ?? null,
        detail_enabled: scene?.detail?.enabled ?? null,
        detail_amount: scene?.detail?.amount ?? null,
        preset: scene?.output_tuning?.preset ?? null,
        lufs_match_ab: scene?.output_tuning?.lufs_match_ab ?? null,
      });
      setRevealed(true);
      setFeedback('Saved to data/eval/results.csv');
      loadSummary();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Failed to save result.');
    } finally {
      setSaving(false);
    }
  };

  const nextTrial = () => {
    setAuralixClip(Math.random() < 0.5 ? 'X' : 'Y');
    setActiveClip('X');
    setPreferredClip('X');
    setNotes('');
    setRevealed(false);
    setFeedback(null);
  };

  const totalVotes = Math.max(1, summary.count);

  return (
    <div
      className="flex-1 overflow-y-auto p-6"
      style={{ background: 'var(--bg-app)' }}
    >
      <div
        className="mx-auto grid gap-6"
        style={{ maxWidth: 960, gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))' }}
      >
        {/* Left: Blind Trial Card */}
        <section
          className="panel-surface flex flex-col"
          style={{ padding: 20, borderRadius: 'var(--radius-md)', gap: 16 }}
        >
          <div className="flex items-center justify-between">
            <h2 className="font-display" style={{ fontSize: 16, fontWeight: 700, margin: 0 }}>
              BLIND A/B TRIAL
            </h2>
            <span className="font-mono-num" style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
              {song ? song.filename : 'Upload & separate a track in Studio'}
            </span>
          </div>

          <div className="grid grid-cols-2" style={{ gap: 8 }}>
            <div className="flex flex-col" style={{ gap: 4 }}>
              <span className="micro-label">Listener ID</span>
              <input
                value={listenerId}
                onChange={(e) => setListenerId(e.target.value)}
                className="font-mono-num"
                style={{
                  height: 30,
                  padding: '0 8px',
                  background: 'var(--bg-app)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-sm)',
                  color: 'var(--text-primary)',
                  fontSize: 12,
                }}
              />
            </div>
            <div className="flex flex-col" style={{ gap: 4 }}>
              <span className="micro-label">Playback</span>
              <button
                type="button"
                className={`ctrl-btn ${isPlaying ? 'ctrl-btn-active' : ''}`}
                style={{ height: 30 }}
                disabled={!song}
                onClick={onTogglePlay}
              >
                {isPlaying ? <Pause size={12} /> : <Play size={12} />}
                {isPlaying ? 'Pause' : 'Play'}
              </button>
            </div>
          </div>

          {/* Blind Clip X vs Clip Y selector */}
          <div className="grid grid-cols-2" style={{ gap: 8 }}>
            {(['X', 'Y'] as const).map((clip) => (
              <button
                key={clip}
                type="button"
                className={`ctrl-btn ${activeClip === clip ? 'ctrl-btn-active' : ''}`}
                style={{ height: 42, fontSize: 12 }}
                onClick={() => setActiveClip(clip)}
              >
                Listen: Clip {clip}
                {revealed && (
                  <span style={{ fontSize: 9, opacity: 0.85 }}>
                    ({clip === auralixClip ? 'Auralix 3D' : 'Original'})
                  </span>
                )}
              </button>
            ))}
          </div>

          {/* Preference */}
          <div className="flex flex-col" style={{ gap: 6 }}>
            <span className="micro-label">Overall Preference</span>
            <div className="grid grid-cols-3" style={{ gap: 6 }}>
              {(['X', 'tie', 'Y'] as const).map((choice) => (
                <button
                  key={choice}
                  type="button"
                  className={`ctrl-btn ${preferredClip === choice ? 'ctrl-btn-active' : ''}`}
                  style={{ height: 30 }}
                  onClick={() => setPreferredClip(choice)}
                >
                  {choice === 'tie' ? 'Tie' : `Clip ${choice}`}
                </button>
              ))}
            </div>
          </div>

          <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

          <div className="flex flex-col" style={{ gap: 10 }}>
            <RatingRow label="Immersion (1-5)" value={immersion} onChange={setImmersion} />
            <RatingRow label="Clarity (1-5)" value={clarity} onChange={setClarity} />
            <RatingRow label="Naturalness (1-5)" value={naturalness} onChange={setNaturalness} />
          </div>

          <div className="flex flex-col" style={{ gap: 4 }}>
            <span className="micro-label">Notes (Optional)</span>
            <input
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="e.g. vocals felt closer / wider stage"
              style={{
                height: 30,
                padding: '0 8px',
                background: 'var(--bg-app)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
                color: 'var(--text-primary)',
                fontSize: 12,
              }}
            />
          </div>

          <div className="flex items-center" style={{ gap: 8 }}>
            <button
              type="button"
              className="ctrl-btn ctrl-btn-active flex-1"
              style={{ height: 34 }}
              disabled={saving || revealed}
              onClick={() => void handleSubmit()}
            >
              {saving ? 'Saving...' : revealed ? 'Trial Recorded' : 'Submit & Reveal'}
            </button>
            <button
              type="button"
              className="ctrl-btn"
              style={{ height: 34, padding: '0 12px' }}
              onClick={nextTrial}
            >
              <RefreshCw size={12} />
              Next
            </button>
          </div>

          {feedback && (
            <div className="font-mono-num" style={{ fontSize: 11, color: 'var(--accent)' }}>
              {feedback}
            </div>
          )}
        </section>

        {/* Right: Results Summary Chart & CSV */}
        <section
          className="panel-surface flex flex-col"
          style={{ padding: 20, borderRadius: 'var(--radius-md)', gap: 16 }}
        >
          <div className="flex items-center justify-between">
            <h2 className="font-display" style={{ fontSize: 16, fontWeight: 700, margin: 0 }}>
              RESULTS SUMMARY
            </h2>
            <a
              href={apiUrl('/api/eval/results.csv')}
              className="ctrl-btn"
              style={{ height: 26, padding: '0 10px', fontSize: 10, textDecoration: 'none' }}
            >
              <Download size={11} />
              CSV
            </a>
          </div>

          <div className="font-mono-num" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            TOTAL TRIALS: <span style={{ color: 'var(--text-primary)' }}>{summary.count}</span>
          </div>

          {/* Preference bar chart */}
          <div className="flex flex-col" style={{ gap: 8 }}>
            <span className="micro-label">Blind Preference</span>
            {(
              [
                ['Auralix 3D', summary.preferred_counts.auralix, 'var(--accent)'],
                ['Original Stereo', summary.preferred_counts.original, '#7FA3B8'],
                ['Tie', summary.preferred_counts.tie, '#5D5C66'],
              ] as const
            ).map(([label, count, color]) => {
              const pct = summary.count > 0 ? Math.round((count / totalVotes) * 100) : 0;
              return (
                <div key={label} className="flex flex-col" style={{ gap: 4 }}>
                  <div className="flex justify-between font-mono-num" style={{ fontSize: 11 }}>
                    <span>{label}</span>
                    <span>
                      {count} ({pct}%)
                    </span>
                  </div>
                  <div
                    style={{
                      height: 10,
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-sm)',
                      overflow: 'hidden',
                    }}
                  >
                    <div style={{ width: `${pct}%`, height: '100%', background: color }} />
                  </div>
                </div>
              );
            })}
          </div>

          <div style={{ borderTop: '1px solid var(--border-subtle)' }} />

          {/* Mean 1-5 quality scores */}
          <div className="flex flex-col" style={{ gap: 8 }}>
            <span className="micro-label">Mean Ratings (out of 5.0)</span>
            {(
              [
                ['Immersion', summary.mean_immersion],
                ['Clarity', summary.mean_clarity],
                ['Naturalness', summary.mean_naturalness],
              ] as const
            ).map(([label, score]) => (
              <div key={label} className="flex flex-col" style={{ gap: 4 }}>
                <div className="flex justify-between font-mono-num" style={{ fontSize: 11 }}>
                  <span>{label}</span>
                  <span style={{ color: 'var(--accent)' }}>{score.toFixed(2)}</span>
                </div>
                <div
                  style={{
                    height: 8,
                    background: 'var(--bg-app)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 'var(--radius-sm)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${(score / 5) * 100}%`,
                      height: '100%',
                      background: 'var(--accent)',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};
