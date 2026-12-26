import React, { useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, Compass, Crosshair } from 'lucide-react';
import type { HeadPose } from '../types/auralix';
import { WebcamFaceTracker } from '../tracking/faceTracker';
import { HeadPoseSmoother } from '../tracking/oneEuroFilter';

export type TrackingMode = 'off' | 'webcam' | 'phone';

interface CameraPreviewProps {
  mode: TrackingMode;
  onModeChange: (mode: TrackingMode) => void;
  songId: string | null;
  headPose: HeadPose;
  onPoseUpdate: (pose: HeadPose) => void;
  onCalibratePhone: () => void;
}

export const CameraPreview: React.FC<CameraPreviewProps> = ({
  mode,
  onModeChange,
  songId,
  headPose,
  onPoseUpdate,
  onCalibratePhone,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const trackerRef = useRef<WebcamFaceTracker | null>(null);
  const smootherRef = useRef(new HeadPoseSmoother(1.2, 0.04));

  const [status, setStatus] = useState<'idle' | 'starting' | 'locked' | 'no-face' | 'error'>('idle');
  const [statusMsg, setStatusMsg] = useState<string>('');
  const [trackMs, setTrackMs] = useState<number | null>(null);

  useEffect(() => {
    if (mode !== 'webcam') {
      trackerRef.current?.stop();
      setStatus('idle');
      setStatusMsg('');
      setTrackMs(null);
      if (mode === 'off') {
        smootherRef.current.reset();
        onPoseUpdate({ yaw: 0, pitch: 0, roll: 0, source: 'webcam' });
      }
      return;
    }

    const videoEl = videoRef.current;
    if (!videoEl) return;

    const tracker = new WebcamFaceTracker();
    trackerRef.current = tracker;
    smootherRef.current.reset();

    void tracker.start(
      videoEl,
      (raw, latencyMs) => {
        setTrackMs(Math.round(latencyMs));
        if (raw) {
          const smoothed = smootherRef.current.update(raw, performance.now() / 1000, 'webcam');
          onPoseUpdate(smoothed);
        }
      },
      (st, msg) => {
        setStatus(st);
        setStatusMsg(msg ?? '');
      }
    );

    return () => {
      tracker.stop();
    };
  }, [mode, onPoseUpdate]);

  const handleCalibrate = () => {
    if (mode === 'phone') {
      onCalibratePhone();
      return;
    }
    smootherRef.current.calibrate();
    onPoseUpdate({ yaw: 0, pitch: 0, roll: 0, source: 'webcam' });
  };

  const dotColor =
    mode === 'off'
      ? 'var(--status-offline)'
      : mode === 'phone'
        ? 'var(--accent)'
        : status === 'locked'
          ? 'var(--led-ok)'
          : status === 'error'
            ? 'var(--led-clip)'
            : 'var(--led-warn)';

  const statusLabel =
    mode === 'off'
      ? 'OFF'
      : mode === 'phone'
        ? 'PHONE WS'
        : status === 'locked'
          ? 'LOCKED'
          : status === 'starting'
            ? 'INIT'
            : status === 'no-face'
              ? 'NO FACE'
              : status === 'error'
                ? 'NO CAM'
                : 'IDLE';

  const gyroUrl = songId
    ? `${window.location.origin}/?mode=gyro&song=${encodeURIComponent(songId)}`
    : `${window.location.origin}/?mode=gyro`;

  return (
    <div
      className="absolute top-3 right-3 flex flex-col"
      style={{
        width: 196,
        background: 'rgba(18, 18, 23, 0.92)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        padding: 8,
        gap: 6,
        zIndex: 12,
      }}
    >
      {/* Header row */}
      <div className="flex items-center justify-between">
        <div className="flex items-center" style={{ gap: 6 }}>
          <span style={{ width: 6, height: 6, borderRadius: '50%', background: dotColor }} />
          <span className="micro-label" style={{ fontSize: 9 }}>
            HEAD · {statusLabel}
          </span>
        </div>
        {trackMs !== null && mode === 'webcam' && (
          <span className="font-mono-num" style={{ fontSize: 9, color: 'var(--text-muted)' }}>
            {trackMs}ms
          </span>
        )}
      </div>

      {/* Mode toggle buttons */}
      <div className="grid grid-cols-3" style={{ gap: 2 }}>
        <button
          type="button"
          className={`ctrl-btn ${mode === 'off' ? 'ctrl-btn-active' : ''}`}
          style={{ height: 22, padding: 0, fontSize: 9 }}
          onClick={() => onModeChange('off')}
          title="Disable head tracking"
        >
          <CameraOff size={10} />
          Off
        </button>
        <button
          type="button"
          className={`ctrl-btn ${mode === 'webcam' ? 'ctrl-btn-active' : ''}`}
          style={{ height: 22, padding: 0, fontSize: 9 }}
          onClick={() => onModeChange('webcam')}
          title="Use webcam MediaPipe Face Landmarker"
        >
          <Camera size={10} />
          Cam
        </button>
        <button
          type="button"
          className={`ctrl-btn ${mode === 'phone' ? 'ctrl-btn-active' : ''}`}
          style={{ height: 22, padding: 0, fontSize: 9 }}
          onClick={() => onModeChange('phone')}
          title="Receive phone gyroscope over WebSocket"
        >
          <Compass size={10} />
          Gyro
        </button>
      </div>

      {/* Compact webcam preview */}
      {mode === 'webcam' && (
        <div
          className="relative overflow-hidden"
          style={{
            height: 98,
            background: '#0B0B0E',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <video
            ref={videoRef}
            muted
            playsInline
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              transform: 'scaleX(-1)',
              opacity: status === 'error' ? 0.15 : 0.9,
            }}
          />
          {statusMsg && status !== 'locked' && (
            <div
              className="absolute inset-0 flex items-center justify-center text-center p-2"
              style={{
                fontSize: 10,
                lineHeight: 1.3,
                color: status === 'error' ? 'var(--led-clip)' : 'var(--text-primary)',
                background: 'rgba(11,11,14,0.65)',
              }}
            >
              {statusMsg}
            </div>
          )}
        </div>
      )}

      {/* Phone gyro instructions */}
      {mode === 'phone' && (
        <div
          style={{
            padding: 6,
            fontSize: 9,
            lineHeight: 1.35,
            color: 'var(--text-secondary)',
            background: 'var(--bg-app)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <div style={{ marginBottom: 4, color: 'var(--text-primary)' }}>
            Open on phone (HTTPS required for iOS/Android gyro):
          </div>
          <span
            className="font-mono-num"
            style={{ color: 'var(--accent)', wordBreak: 'break-all' }}
          >
            {gyroUrl}
          </span>
        </div>
      )}

      {/* Angles readout + Calibrate */}
      {mode !== 'off' && (
        <>
          <div
            className="grid grid-cols-3 font-mono-num text-center"
            style={{ fontSize: 10, color: 'var(--text-primary)' }}
          >
            <div>
              <span className="micro-label block" style={{ fontSize: 8 }}>YAW</span>
              {headPose.yaw.toFixed(0)}°
            </div>
            <div>
              <span className="micro-label block" style={{ fontSize: 8 }}>PITCH</span>
              {headPose.pitch.toFixed(0)}°
            </div>
            <div>
              <span className="micro-label block" style={{ fontSize: 8 }}>ROLL</span>
              {headPose.roll.toFixed(0)}°
            </div>
          </div>

          <button
            type="button"
            className="ctrl-btn w-full"
            style={{ height: 24, fontSize: 10 }}
            onClick={handleCalibrate}
          >
            <Crosshair size={11} />
            Calibrate Front
          </button>
        </>
      )}
    </div>
  );
};
