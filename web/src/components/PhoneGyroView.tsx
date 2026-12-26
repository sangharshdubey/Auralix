import React, { useEffect, useRef, useState } from 'react';
import { Compass, Crosshair } from 'lucide-react';

interface PhoneGyroViewProps {
  initialSongId: string;
}

export const PhoneGyroView: React.FC<PhoneGyroViewProps> = ({ initialSongId }) => {
  const [songId, setSongId] = useState(initialSongId);
  const [connected, setConnected] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [angles, setAngles] = useState({ yaw: 0, pitch: 0, roll: 0 });

  const wsRef = useRef<WebSocket | null>(null);
  const offsetRef = useRef({ yaw: 0, pitch: 0, roll: 0 });
  const lastRef = useRef({ yaw: 0, pitch: 0, roll: 0 });

  useEffect(() => {
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const connectAndStream = async () => {
    setErrorMsg(null);
    if (!songId.trim()) {
      setErrorMsg('Enter the active Song ID from the desktop app URL.');
      return;
    }

    // Request iOS 13+ DeviceOrientation permission when required
    const DevOri = DeviceOrientationEvent as unknown as {
      requestPermission?: () => Promise<'granted' | 'denied'>;
    };
    if (typeof DevOri?.requestPermission === 'function') {
      try {
        const result = await DevOri.requestPermission();
        if (result !== 'granted') {
          setErrorMsg('Motion sensor permission was denied.');
          return;
        }
      } catch {
        setErrorMsg('Could not request motion sensor permission (HTTPS is required on mobile).');
        return;
      }
    }

    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/${encodeURIComponent(songId.trim())}`);
    ws.onopen = () => {
      setConnected(true);
      setStreaming(true);
    };
    ws.onclose = () => {
      setConnected(false);
      setStreaming(false);
    };
    ws.onerror = () => {
      setErrorMsg('WebSocket connection failed. Confirm both devices share the same network.');
    };
    wsRef.current = ws;
  };

  useEffect(() => {
    if (!streaming) return;
    const onOrientation = (e: DeviceOrientationEvent) => {
      const yaw = e.alpha ?? 0;
      const pitch = (e.beta ?? 0) - 90;
      const roll = e.gamma ?? 0;
      lastRef.current = { yaw, pitch, roll };

      const adj = {
        yaw: Math.max(-180, Math.min(180, yaw - offsetRef.current.yaw)),
        pitch: Math.max(-90, Math.min(90, pitch - offsetRef.current.pitch)),
        roll: Math.max(-90, Math.min(90, roll - offsetRef.current.roll)),
      };
      setAngles(adj);

      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: 'head_pose', ...adj, source: 'phone' }));
      }
    };

    window.addEventListener('deviceorientation', onOrientation);
    return () => window.removeEventListener('deviceorientation', onOrientation);
  }, [streaming]);

  return (
    <div
      className="flex flex-col items-center justify-center min-h-screen p-6"
      style={{ background: 'var(--bg-app)', color: 'var(--text-primary)', gap: 16 }}
    >
      <div
        className="panel-surface w-full flex flex-col"
        style={{ maxWidth: 360, padding: 24, borderRadius: 'var(--radius-md)', gap: 16 }}
      >
        <div className="flex items-center" style={{ gap: 8 }}>
          <Compass size={18} color="var(--accent)" />
          <h1 className="font-display" style={{ fontSize: 18, fontWeight: 700, margin: 0 }}>
            AURALIX GYRO
          </h1>
        </div>

        <p style={{ fontSize: 12, color: 'var(--text-secondary)', margin: 0 }}>
          Streams phone orientation to the desktop engine over WebSocket. Mobile browsers require{' '}
          <strong style={{ color: 'var(--text-primary)' }}>HTTPS</strong> for gyroscope sensors.
        </p>

        <div className="flex flex-col" style={{ gap: 4 }}>
          <span className="micro-label">Song ID</span>
          <input
            value={songId}
            onChange={(e) => setSongId(e.target.value)}
            placeholder="e.g. 9f2a1c4b8e7d"
            className="font-mono-num"
            style={{
              height: 36,
              padding: '0 10px',
              background: 'var(--bg-app)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              color: 'var(--text-primary)',
              fontSize: 12,
            }}
          />
        </div>

        <button
          type="button"
          className={`ctrl-btn w-full ${connected ? 'ctrl-btn-active' : ''}`}
          style={{ height: 38 }}
          onClick={() => void connectAndStream()}
        >
          {connected ? 'Streaming Live' : 'Start Gyroscope'}
        </button>

        <button
          type="button"
          className="ctrl-btn w-full"
          style={{ height: 34 }}
          disabled={!streaming}
          onClick={() => {
            offsetRef.current = { ...lastRef.current };
            setAngles({ yaw: 0, pitch: 0, roll: 0 });
          }}
        >
          <Crosshair size={13} />
          Calibrate Front
        </button>

        <div className="grid grid-cols-3 font-mono-num text-center" style={{ fontSize: 13 }}>
          <div>
            <span className="micro-label block">YAW</span>
            {angles.yaw.toFixed(0)}°
          </div>
          <div>
            <span className="micro-label block">PITCH</span>
            {angles.pitch.toFixed(0)}°
          </div>
          <div>
            <span className="micro-label block">ROLL</span>
            {angles.roll.toFixed(0)}°
          </div>
        </div>

        {errorMsg && (
          <div style={{ fontSize: 11, color: 'var(--led-clip)' }}>{errorMsg}</div>
        )}
      </div>
    </div>
  );
};
