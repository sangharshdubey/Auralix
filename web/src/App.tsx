import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  apiUrl,
  cancelJob,
  deleteCloudDataset,
  fetchCloudDatasets,
  fetchCloudStatus,
  fetchHealth,
  fetchJob,
  fetchScene,
  fetchSongs,
  fetchStems,
  openSongSocket,
  saveScene,
  startOfflineRender,
  startSeparation,
  uploadSongFile,
} from './api/client';
import { cartesianToSpherical, sphericalToCartesian } from './audio/coords';
import {
  DEFAULT_OUTPUT_TUNING,
  defaultTuningForPreset,
  type ParsedAutoEqProfile,
} from './audio/outputTuning';
import { applyPreset, DEFAULT_DEMO_SCENE } from './audio/presets';
import { WebAudioSpatialEngine } from './audio/webAudioEngine';
import { BottomDock } from './components/BottomDock';
import { CameraPreview, type TrackingMode } from './components/CameraPreview';
import { DEFAULT_DETAIL_CONFIG } from './components/DetailSection';
import { EvaluationView } from './components/EvaluationView';
import { LeftPanel } from './components/LeftPanel';
import { PhoneGyroView } from './components/PhoneGyroView';
import { RightPanel } from './components/RightPanel';
import { Stage3D } from './components/Stage3D';
import { TopBar, type ViewMode } from './components/TopBar';
import { HeadPoseSmoother } from './tracking/oneEuroFilter';
import type {
  AbMode,
  AudioObject,
  AuralixScene,
  CloudDatasetEntry,
  CloudStatus,
  ContentMode,
  DetailConfig,
  DistanceZone,
  EqBand,
  HeadPose,
  HealthInfo,
  JobInfo,
  LoudnessMode,
  OutputPreset,
  PresetName,
  RoomConfig,
  SongSummary,
  Vec3,
  WsEvent,
} from './types/auralix';

const ROLE_DISTANCE_ZONES: Record<string, DistanceZone> = {
  bass: 'off',
  vocals: 'near',
  drums: 'mid',
  guitar: 'mid',
  piano: 'mid',
  percussion: 'mid',
  synth: 'far',
  strings: 'far',
  ambience: 'far',
};

function applyModeProfileLocal(scene: AuralixScene, mode: ContentMode): AuralixScene {
  const objects = scene.objects.map((obj) => {
    const role = (obj.role || obj.id).toLowerCase();
    const sph = cartesianToSpherical(obj.position);
    const kind = role === 'ambience' || obj.id === 'ambience' ? 'bed' : 'object';
    let distance_zone: DistanceZone = ROLE_DISTANCE_ZONES[role] ?? 'mid';
    let divergence =
      role === 'strings' || role === 'synth' ? 0.15 : role === 'guitar' || role === 'piano' ? 0.08 : 0.0;
    let az = sph.azimuthDeg;
    let el = sph.elevationDeg;
    let dist = sph.distanceM;
    let gain = obj.gain;

    if (mode === 'music') {
      if (role === 'bass' || role === 'drums') {
        el = Math.min(el, -8);
      } else if (role === 'vocals') {
        el = Math.max(-4, Math.min(el, 12));
      } else {
        el = Math.max(-15, Math.min(el, 22));
      }
    } else if (mode === 'film') {
      if (role === 'vocals') {
        az = 0;
        el = 6;
        dist = 1.45;
        distance_zone = 'near';
        divergence = 0;
      } else if (role === 'strings' || role === 'synth' || role === 'ambience') {
        dist = Math.min(3.4, dist * 1.18);
        distance_zone = 'far';
        divergence = Math.max(divergence, 0.22);
      }
    } else {
      if (role === 'vocals') {
        az = 0;
        el = 4;
        dist = 1.2;
        distance_zone = 'near';
        divergence = 0;
        gain = Math.max(gain, 1.05);
      } else if (role === 'ambience') {
        distance_zone = 'near';
        gain = Math.min(gain, 0.35);
      } else {
        distance_zone = 'mid';
        gain = Math.min(gain, 0.65);
      }
    }

    return {
      ...obj,
      kind,
      distance_zone,
      divergence: Number(divergence.toFixed(2)),
      position: sphericalToCartesian(az, el, dist),
      gain: Number(gain.toFixed(3)),
    } as AudioObject;
  });

  if (mode === 'music') {
    return {
      ...scene,
      mode,
      spatial_amount: 0.7,
      dialogue_enhance: 0.0,
      dynamic_widening: true,
      room: { enabled: false, size: 0.45, damping: 0.5, wet_mix: 0.1 },
      objects,
    };
  }
  if (mode === 'film') {
    return {
      ...scene,
      mode,
      spatial_amount: 0.85,
      dialogue_enhance: 0.45,
      dynamic_widening: true,
      room: { enabled: true, size: 0.62, damping: 0.48, wet_mix: 0.16 },
      objects,
    };
  }
  return {
    ...scene,
    mode,
    spatial_amount: 0.6,
    dialogue_enhance: 0.8,
    dynamic_widening: false,
    room: { enabled: true, size: 0.18, damping: 0.8, wet_mix: 0.05 },
    objects,
  };
}

export function App() {
  const params = new URLSearchParams(window.location.search);
  if (params.get('mode') === 'gyro') {
    return <PhoneGyroView initialSongId={params.get('song') ?? ''} />;
  }

  return <MainStudioApp />;
}

function MainStudioApp() {
  const engine = useMemo(() => new WebAudioSpatialEngine(), []);
  const wsRef = useRef<WebSocket | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const phoneSmootherRef = useRef(new HeadPoseSmoother(1.4, 0.05));

  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [songs, setSongs] = useState<SongSummary[]>([]);
  const [song, setSong] = useState<SongSummary | null>(null);
  const [scene, setScene] = useState<AuralixScene>(DEFAULT_DEMO_SCENE);
  const [selectedId, setSelectedId] = useState<string>('vocals');
  const [activePreset, setActivePreset] = useState<PresetName | null>(null);
  const [abMode, setAbMode] = useState<AbMode>('spatial');
  const [viewMode, setViewMode] = useState<ViewMode>('studio');
  // Default to FULL song separation so uploaded tracks play completely from start to end
  const [previewMode, setPreviewMode] = useState<boolean>(false);
  // Cloud Mode (Kaggle) is strictly OFF by default
  const [cloudMode, setCloudMode] = useState<boolean>(false);
  const [cloudStatus, setCloudStatus] = useState<CloudStatus | null>(null);
  const [cloudDatasets, setCloudDatasets] = useState<CloudDatasetEntry[]>([]);
  const [wsConnected, setWsConnected] = useState<boolean>(false);

  const [separationJob, setSeparationJob] = useState<JobInfo | null>(null);
  const [renderJob, setRenderJob] = useState<JobInfo | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loadingAudio, setLoadingAudio] = useState<boolean>(false);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [loopEnabled, setLoopEnabled] = useState<boolean>(false);
  const [orbitEnabled, setOrbitEnabled] = useState<boolean>(false);
  const [orbitSpeed, setOrbitSpeed] = useState<number>(18);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [originalDuration, setOriginalDuration] = useState<number>(0);
  const [isPreviewClip, setIsPreviewClip] = useState<boolean>(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [limiterGrDb, setLimiterGrDb] = useState<number>(0);
  const [limiterWorkletActive, setLimiterWorkletActive] = useState<boolean>(false);
  const [detailLiftDb, setDetailLiftDb] = useState<number>(0);
  const [detailWorkletActive, setDetailWorkletActive] = useState<boolean>(false);
  const [abTrimDb, setAbTrimDb] = useState<number>(0);
  const [trackingMode, setTrackingMode] = useState<TrackingMode>('off');
  const [headPose, setHeadPose] = useState<HeadPose>({ yaw: 0, pitch: 0, roll: 0, source: 'webcam' });
  const trackingModeRef = useRef<TrackingMode>('off');
  useEffect(() => {
    trackingModeRef.current = trackingMode;
  }, [trackingMode]);

  // Clean up audio engine and websocket on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close();
      engine.dispose();
    };
  }, [engine]);

  // Refresh Cloud Mode status and tracked job datasets (safe, no secrets)
  const refreshCloudInfo = useCallback(() => {
    fetchCloudStatus().then(setCloudStatus).catch(() => {});
    fetchCloudDatasets().then(setCloudDatasets).catch(() => {});
  }, []);

  useEffect(() => {
    refreshCloudInfo();
  }, [refreshCloudInfo]);

  // Initial backend health check with brief retry on cold startup
  useEffect(() => {
    let cancelled = false;
    const load = (attempt: number) => {
      fetchHealth()
        .then((info) => {
          if (!cancelled) setHealth(info);
        })
        .catch(() => {
          if (!cancelled && attempt < 3) {
            window.setTimeout(() => load(attempt + 1), 1500);
          }
        });
    };
    load(0);
    return () => {
      cancelled = true;
    };
  }, []);

  // Push scene updates to Web Audio live
  useEffect(() => {
    engine.applyScene(scene);
  }, [engine, scene]);

  // Push head pose updates to Web Audio live
  useEffect(() => {
    engine.setHeadPose(headPose);
  }, [engine, headPose]);

  // Sync loop mode into audio engine
  useEffect(() => {
    engine.setLoop(loopEnabled);
  }, [engine, loopEnabled]);

  // Live 360° Auto-Orbit: smoothly rotates all stems around the listener in real time
  useEffect(() => {
    if (!orbitEnabled) return;
    let rafId = 0;
    let lastTs = performance.now();
    const step = (ts: number) => {
      rafId = requestAnimationFrame(step);
      const dtS = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;
      const rad = (orbitSpeed * dtS * Math.PI) / 180;
      const cos = Math.cos(rad);
      const sin = Math.sin(rad);
      setScene((prev) => ({
        ...prev,
        objects: prev.objects.map((o) => {
          const { x, y, z } = o.position;
          return {
            ...o,
            position: {
              x: Number((x * cos - z * sin).toFixed(4)),
              y,
              z: Number((x * sin + z * cos).toFixed(4)),
            },
          };
        }),
      }));
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [orbitEnabled, orbitSpeed]);

  // Poll playhead, latency, limiter telemetry & A/B LUFS trim at ~15Hz
  useEffect(() => {
    const id = window.setInterval(() => {
      setCurrentTime(engine.getCurrentTime());
      setIsPlaying(engine.getPlaying());
      const lat = engine.getLatencyMs();
      if (lat !== null) setLatencyMs(lat);
      const lim = engine.getLimiterTelemetry();
      setLimiterGrDb(lim.grDb);
      setLimiterWorkletActive(lim.workletActive);
      const det = engine.getDetailTelemetry();
      setDetailLiftDb(det.liftDb);
      setDetailWorkletActive(det.workletActive);
      setAbTrimDb(engine.getLoudnessInfo().abTrimDb);
    }, 66);
    return () => window.clearInterval(id);
  }, [engine]);

  // Schedule debounced PUT /scene persistence
  const persistSceneDebounced = useCallback(
    (nextScene: AuralixScene) => {
      if (!song) return;
      if (saveTimerRef.current) window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = window.setTimeout(() => {
        saveScene(song.song_id, nextScene).catch(() => {
          // Non-fatal
        });
      }, 300);
    },
    [song]
  );

  // Load stems & scene after separation completes (or when selecting a song from Library)
  const loadSeparatedSong = useCallback(
    async (activeSong: SongSummary) => {
      setLoadingAudio(true);
      setErrorMsg(null);
      try {
        const [{ stems }, loadedScene] = await Promise.all([
          fetchStems(activeSong.song_id),
          fetchScene(activeSong.song_id),
        ]);
        setScene(loadedScene);
        if (loadedScene.objects.length > 0) {
          setSelectedId(loadedScene.objects[0].id);
        }
        const stemUrlMap: Record<string, string> = {};
        stems.forEach((s) => {
          stemUrlMap[s.id] = s.url;
        });
        const dur = await engine.loadAudio(activeSong.audio_url, stemUrlMap);
        setDuration(dur);
        setOriginalDuration(engine.getOriginalDuration());
        setIsPreviewClip(engine.isPreviewClip());
        setAbMode('spatial');
        engine.setAbMode('spatial');
        setLatencyMs(engine.getLatencyMs());
        const updated = { ...activeSong, separated: true };
        setSong(updated);
        setSongs((prev) => [updated, ...prev.filter((s) => s.song_id !== updated.song_id)]);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to load separated stems.');
      } finally {
        setLoadingAudio(false);
      }
    },
    [engine]
  );

  const handleSelectSong = useCallback(
    async (selected: SongSummary) => {
      setSeparationJob(null);
      setRenderJob(null);
      setErrorMsg(null);
      engine.stop();
      setSong(selected);
      if (selected.separated) {
        await loadSeparatedSong(selected);
      } else {
        setLoadingAudio(true);
        try {
          setAbMode('original');
          engine.setAbMode('original');
          const dur = await engine.loadAudio(selected.audio_url, {});
          setDuration(dur);
          setOriginalDuration(engine.getOriginalDuration());
          setIsPreviewClip(false);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : 'Failed to load audio.');
        } finally {
          setLoadingAudio(false);
        }
      }
    },
    [engine, loadSeparatedSong]
  );

  // Load recent songs library on startup so refreshing never loses separated tracks
  useEffect(() => {
    fetchSongs()
      .then((list) => {
        setSongs(list);
        if (list.length > 0) {
          const preferred = list.find((s) => s.separated && !s.preview) ?? list.find((s) => s.separated) ?? list[0];
          void handleSelectSong(preferred);
        }
      })
      .catch(() => {
        // Offline UI still works cleanly
      });
    // Intentionally run once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Lightweight polling fallback so active jobs always complete even if WS reconnects
  useEffect(() => {
    const activeJob =
      separationJob && (separationJob.status === 'queued' || separationJob.status === 'running')
        ? separationJob
        : renderJob && (renderJob.status === 'queued' || renderJob.status === 'running')
          ? renderJob
          : null;
    if (!activeJob || !song) return;

    const timer = window.setInterval(() => {
      fetchJob(activeJob.job_id)
        .then((updated) => {
          if (updated.kind === 'separate') {
            setSeparationJob(updated);
            if (updated.status === 'done') {
              void loadSeparatedSong(song);
            }
          } else {
            setRenderJob(updated);
          }
        })
        .catch(() => {
          // Ignore transient poll errors
        });
    }, 1200);
    return () => window.clearInterval(timer);
  }, [separationJob, renderJob, song, loadSeparatedSong]);

  // Connect WebSocket for active song
  useEffect(() => {
    if (!song) return;
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    const ws = openSongSocket(
      song.song_id,
      (event: WsEvent) => {
        if (event.type === 'progress') {
          if (event.task === 'separate') {
            setSeparationJob({
              job_id: event.job_id,
              song_id: song.song_id,
              kind: 'separate',
              status: event.status,
              percent: event.percent,
              message: event.message,
              cloud_stage: event.cloud_stage ?? null,
              kernel_url: event.kernel_url ?? null,
              fallback_local: event.fallback_local ?? false,
              warning: event.warning ?? null,
              result: event.result ?? null,
              error: event.error ?? null,
            });
            if (event.status === 'done') {
              refreshCloudInfo();
              void loadSeparatedSong(song);
            }
          } else if (event.task === 'render') {
            const rawDl = (event.result as { download_url?: string } | undefined)?.download_url;
            const dl = rawDl ? apiUrl(rawDl) : undefined;
            setRenderJob({
              job_id: event.job_id,
              song_id: song.song_id,
              kind: 'render',
              status: event.status,
              percent: event.percent,
              message: event.message,
              result: event.result ?? null,
              error: event.error ?? null,
              download_url: dl,
            });
          }
        } else if (event.type === 'head_pose') {
          if (trackingModeRef.current === 'phone' || event.source === 'phone') {
            const smoothed = phoneSmootherRef.current.update(
              { yaw: event.yaw, pitch: event.pitch, roll: event.roll },
              performance.now() / 1000,
              'phone'
            );
            setHeadPose(smoothed);
          }
        } else if (event.type === 'object_update') {
          setScene((prev) => ({
            ...prev,
            objects: prev.objects.map((o) =>
              o.id === event.id
                ? {
                    ...o,
                    ...(event.position ? { position: event.position } : {}),
                    ...(event.gain !== undefined ? { gain: event.gain } : {}),
                    ...(event.size !== undefined ? { size: event.size } : {}),
                    ...(event.mute !== undefined ? { mute: event.mute } : {}),
                    ...(event.solo !== undefined ? { solo: event.solo } : {}),
                  }
                : o
            ),
          }));
        }
      },
      setWsConnected
    );
    wsRef.current = ws;

    return () => {
      ws.close();
      wsRef.current = null;
    };
  }, [song?.song_id, loadSeparatedSong]);

  const sendWsObjectUpdate = useCallback((id: string, patch: Partial<AudioObject>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'object_update', id, ...patch }));
    }
  }, []);

  const handleUpload = async (file: File) => {
    setErrorMsg(null);
    setSeparationJob(null);
    setRenderJob(null);
    engine.stop();
    setLoadingAudio(true);
    try {
      const uploaded = await uploadSongFile(file);
      setSongs((prev) => [uploaded, ...prev.filter((s) => s.song_id !== uploaded.song_id)]);
      setSong(uploaded);
      setDuration(uploaded.duration_s);
      setOriginalDuration(uploaded.duration_s);
      setIsPreviewClip(false);
      // Before stems exist, default monitoring to Original Stereo so Play is immediately audible
      setAbMode('original');
      engine.setAbMode('original');
      const dur = await engine.loadAudio(uploaded.audio_url, {});
      setDuration(dur);
      setOriginalDuration(engine.getOriginalDuration());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setLoadingAudio(false);
    }
  };

  const handleSeparate = async (forceFull = false) => {
    if (!song) return;
    setErrorMsg(null);
    try {
      const usePreview = forceFull ? false : previewMode;
      if (forceFull) setPreviewMode(false);
      const job = await startSeparation(song.song_id, usePreview, cloudMode);
      setSeparationJob(job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not start separation.');
    }
  };

  const handleCancelJob = useCallback(async (jobId: string) => {
    try {
      const res = await cancelJob(jobId);
      setSeparationJob((prev) =>
        prev && prev.job_id === jobId
          ? {
              ...prev,
              status: 'cancelled',
              cloud_stage: 'cancelled',
              fallback_local: false,
              kernel_url: res.kernel_url ?? prev.kernel_url,
              message: 'Cancelled locally. Stop remote session in Kaggle Active Events if needed.',
            }
          : prev
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not cancel job.');
    }
  }, []);

  const handleDeleteCloudDatasets = useCallback(async () => {
    for (const ds of cloudDatasets) {
      await deleteCloudDataset(ds.slug);
    }
    refreshCloudInfo();
  }, [cloudDatasets, refreshCloudInfo]);

  const handleExportWav = async () => {
    if (!song) return;
    setErrorMsg(null);
    try {
      const includeEq = scene.output_tuning?.include_eq_in_export ?? true;
      const job = await startOfflineRender(song.song_id, includeEq);
      setRenderJob(job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not start offline render.');
    }
  };

  const handleUpdateObject = useCallback(
    (id: string, patch: Partial<AudioObject>) => {
      setActivePreset(null);
      setScene((prev) => {
        const next = {
          ...prev,
          objects: prev.objects.map((o) => (o.id === id ? { ...o, ...patch } : o)),
        };
        persistSceneDebounced(next);
        return next;
      });
      sendWsObjectUpdate(id, patch);
    },
    [persistSceneDebounced, sendWsObjectUpdate]
  );

  const handleMoveObject = useCallback(
    (id: string, position: Vec3) => {
      handleUpdateObject(id, { position });
    },
    [handleUpdateObject]
  );

  const handleUpdateRoom = useCallback(
    (patch: Partial<RoomConfig>) => {
      setActivePreset(null);
      setScene((prev) => {
        const next = { ...prev, room: { ...prev.room, ...patch } };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleSelectPreset = useCallback(
    (preset: PresetName) => {
      setActivePreset(preset);
      setScene((prev) => {
        const next = applyPreset(prev, preset);
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleModeChange = useCallback(
    (mode: ContentMode) => {
      setActivePreset(null);
      setScene((prev) => {
        const next = applyModeProfileLocal(prev, mode);
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleDialogueEnhanceChange = useCallback(
    (val: number) => {
      setScene((prev) => {
        const next = { ...prev, dialogue_enhance: val };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleLoudnessModeChange = useCallback(
    (loudnessMode: LoudnessMode) => {
      setScene((prev) => {
        const next = { ...prev, loudness_mode: loudnessMode };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleUpdateDetail = useCallback(
    (patch: Partial<DetailConfig>) => {
      setScene((prev) => {
        const cur = prev.detail ?? DEFAULT_DETAIL_CONFIG;
        const next = { ...prev, detail: { ...cur, ...patch } };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleOutputPresetChange = useCallback(
    (preset: OutputPreset) => {
      setScene((prev) => {
        const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
        const nextTuning = {
          ...defaultTuningForPreset(preset),
          eq_bypass: cur.eq_bypass,
          include_eq_in_export: cur.include_eq_in_export,
          lufs_match_ab: cur.lufs_match_ab,
        };
        const next = { ...prev, output_tuning: nextTuning };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleUpdateEqBand = useCallback(
    (bandId: string, patch: Partial<EqBand>) => {
      setScene((prev) => {
        const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
        const next = {
          ...prev,
          output_tuning: {
            ...cur,
            bands: cur.bands.map((b) => (b.id === bandId ? { ...b, ...patch } : b)),
          },
        };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleResetEqPreset = useCallback(() => {
    setScene((prev) => {
      const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
      const next = {
        ...prev,
        output_tuning: {
          ...defaultTuningForPreset(cur.preset),
          eq_bypass: cur.eq_bypass,
          include_eq_in_export: cur.include_eq_in_export,
          lufs_match_ab: cur.lufs_match_ab,
        },
      };
      persistSceneDebounced(next);
      return next;
    });
  }, [persistSceneDebounced]);

  const handleToggleEqBypass = useCallback(() => {
    setScene((prev) => {
      const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
      const next = { ...prev, output_tuning: { ...cur, eq_bypass: !cur.eq_bypass } };
      persistSceneDebounced(next);
      return next;
    });
  }, [persistSceneDebounced]);

  const handleToggleIncludeEqExport = useCallback(() => {
    setScene((prev) => {
      const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
      const next = {
        ...prev,
        output_tuning: { ...cur, include_eq_in_export: !cur.include_eq_in_export },
      };
      persistSceneDebounced(next);
      return next;
    });
  }, [persistSceneDebounced]);

  const handleToggleLufsMatchAb = useCallback(() => {
    setScene((prev) => {
      const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
      const next = { ...prev, output_tuning: { ...cur, lufs_match_ab: !cur.lufs_match_ab } };
      persistSceneDebounced(next);
      return next;
    });
  }, [persistSceneDebounced]);

  const handleImportAutoEq = useCallback(
    (profile: ParsedAutoEqProfile) => {
      setScene((prev) => {
        const cur = prev.output_tuning ?? DEFAULT_OUTPUT_TUNING;
        const next = {
          ...prev,
          output_tuning: {
            ...cur,
            profile_name: profile.profileName,
            is_autoeq: true,
            autoeq_preamp_db: profile.preampDb,
            eq_bypass: false,
            bands: profile.bands,
          },
        };
        persistSceneDebounced(next);
        return next;
      });
    },
    [persistSceneDebounced]
  );

  const handleAbChange = useCallback(
    (mode: AbMode) => {
      setAbMode(mode);
      engine.setAbMode(mode);
    },
    [engine]
  );

  const handleTogglePlay = useCallback(() => {
    if (!song) return;
    if (engine.getPlaying()) {
      engine.pause();
      setIsPlaying(false);
    } else {
      void engine.play().then(() => {
        setIsPlaying(true);
        setLatencyMs(engine.getLatencyMs());
      });
    }
  }, [engine, song]);

  const handleToggleMute = useCallback(
    (id: string) => {
      const target = scene.objects.find((o) => o.id === id);
      if (target) handleUpdateObject(id, { mute: !target.mute });
    },
    [scene.objects, handleUpdateObject]
  );

  const handleToggleSolo = useCallback(
    (id: string) => {
      const target = scene.objects.find((o) => o.id === id);
      if (target) handleUpdateObject(id, { solo: !target.solo });
    },
    [scene.objects, handleUpdateObject]
  );

  // Keyboard shortcuts: Space = play/pause, M = mute, L = loop, O = orbit, A/B/Tab = compare
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Space') {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.key === 'm' || e.key === 'M') {
        if (selectedId) handleToggleMute(selectedId);
      } else if (e.key === 'l' || e.key === 'L') {
        setLoopEnabled((prev) => !prev);
      } else if (e.key === 'o' || e.key === 'O') {
        setOrbitEnabled((prev) => !prev);
      } else if (e.key === 'a' || e.key === 'A') {
        handleAbChange('original');
      } else if (e.key === 'b' || e.key === 'B') {
        handleAbChange('spatial');
      } else if (e.key === 'Tab') {
        e.preventDefault();
        handleAbChange(abMode === 'spatial' ? 'original' : 'spatial');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [abMode, handleAbChange, handleToggleMute, handleTogglePlay, selectedId]);

  const handlePoseUpdate = useCallback((pose: HeadPose) => {
    setHeadPose(pose);
    const ws = wsRef.current;
    if (pose.source === 'webcam' && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: 'head_pose',
          yaw: Number(pose.yaw.toFixed(2)),
          pitch: Number(pose.pitch.toFixed(2)),
          roll: Number(pose.roll.toFixed(2)),
          source: 'webcam',
        })
      );
    }
  }, []);

  const handleCalibratePhone = useCallback(() => {
    phoneSmootherRef.current.calibrate();
    setHeadPose({ yaw: 0, pitch: 0, roll: 0, source: 'phone' });
  }, []);

  const handleSaveSceneJson = useCallback(() => {
    const blob = new Blob([JSON.stringify(scene, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(scene.name || 'auralix_scene').toLowerCase().replace(/[^a-z0-9]+/g, '_')}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [scene]);

  const handleLoadSceneJson = useCallback(
    async (file: File) => {
      setErrorMsg(null);
      try {
        const text = await file.text();
        const parsed = JSON.parse(text) as Partial<AuralixScene>;
        if (parsed.format !== 'auralix-scene' || !Array.isArray(parsed.objects) || parsed.objects.length === 0) {
          throw new Error('Invalid Auralix scene file (expected format "auralix-scene" with objects).');
        }
        const loaded = parsed as AuralixScene;
        setScene(loaded);
        setSelectedId(loaded.objects[0].id);
        setActivePreset(null);
        persistSceneDebounced(loaded);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Could not load scene JSON.');
      }
    },
    [persistSceneDebounced]
  );

  const selectedObj = scene.objects.find((o) => o.id === selectedId) ?? scene.objects[0] ?? null;

  return (
    <div className="flex flex-col h-full w-full" style={{ background: 'var(--bg-app)' }}>
      <TopBar
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        abMode={abMode}
        onAbChange={handleAbChange}
        exportHrtfLabel={health?.hrtf_label ?? 'MIT KEMAR'}
        outputPreset={scene.output_tuning?.preset ?? 'headphones'}
        latencyMs={latencyMs}
        wsConnected={wsConnected}
        gpuName={health?.gpu_name ?? null}
        recommendedDevice={health?.recommended_device}
        powerSource={health?.power_source}
        computeReason={health?.compute_reason}
      />

      {viewMode === 'eval' ? (
        <EvaluationView
          song={song}
          scene={scene}
          isPlaying={isPlaying}
          onTogglePlay={handleTogglePlay}
          onSwitchMode={handleAbChange}
        />
      ) : (
        <>
          <main className="flex-1 daw-main-grid overflow-hidden">
            <LeftPanel
              song={song}
              songs={songs}
              onSelectSong={(s) => void handleSelectSong(s)}
              objects={scene.objects}
              selectedId={selectedId}
              onSelectObject={setSelectedId}
              onUpload={handleUpload}
              previewMode={previewMode}
              onPreviewModeChange={setPreviewMode}
              cloudMode={cloudMode}
              onCloudModeChange={setCloudMode}
              cloudStatus={cloudStatus}
              cloudDatasets={cloudDatasets}
              onDeleteCloudDatasets={handleDeleteCloudDatasets}
              onCancelJob={(id) => void handleCancelJob(id)}
              isPreviewClip={isPreviewClip}
              originalDuration={originalDuration}
              loadingAudio={loadingAudio}
              onSeparate={(forceFull) => void handleSeparate(forceFull)}
              separationJob={separationJob}
              renderJob={renderJob}
              onExportWav={handleExportWav}
              isPlaying={isPlaying}
              loopEnabled={loopEnabled}
              onToggleLoop={() => setLoopEnabled((prev) => !prev)}
              canPlay={Boolean(song)}
              currentTime={currentTime}
              duration={duration}
              onTogglePlay={handleTogglePlay}
              onSeek={(t) => {
                engine.seek(t);
                setCurrentTime(t);
              }}
              onToggleMute={handleToggleMute}
              onToggleSolo={handleToggleSolo}
              errorMsg={errorMsg}
            />

            <div className="relative w-full h-full overflow-hidden">
              <Stage3D
                objects={scene.objects}
                selectedId={selectedId}
                engine={engine}
                headPose={headPose}
                onSelectObject={setSelectedId}
                onMoveObject={handleMoveObject}
              />
              <CameraPreview
                mode={trackingMode}
                onModeChange={setTrackingMode}
                songId={song?.song_id ?? null}
                headPose={headPose}
                onPoseUpdate={handlePoseUpdate}
                onCalibratePhone={handleCalibratePhone}
              />
            </div>

            <RightPanel
              selected={selectedObj}
              mode={scene.mode ?? 'music'}
              onModeChange={handleModeChange}
              dialogueEnhance={scene.dialogue_enhance ?? 0}
              onDialogueEnhanceChange={handleDialogueEnhanceChange}
              loudnessMode={scene.loudness_mode ?? 'match'}
              onLoudnessModeChange={handleLoudnessModeChange}
              detail={scene.detail ?? DEFAULT_DETAIL_CONFIG}
              detailLiftDb={detailLiftDb}
              detailWorkletActive={detailWorkletActive}
              onUpdateDetail={handleUpdateDetail}
              outputTuning={scene.output_tuning ?? DEFAULT_OUTPUT_TUNING}
              limiterGrDb={limiterGrDb}
              limiterWorkletActive={limiterWorkletActive}
              abTrimDb={abTrimDb}
              onOutputPresetChange={handleOutputPresetChange}
              onUpdateEqBand={handleUpdateEqBand}
              onResetEqPreset={handleResetEqPreset}
              onToggleEqBypass={handleToggleEqBypass}
              onToggleIncludeEqExport={handleToggleIncludeEqExport}
              onToggleLufsMatchAb={handleToggleLufsMatchAb}
              onImportAutoEq={handleImportAutoEq}
              songId={song?.song_id ?? null}
              spatialAmount={scene.spatial_amount ?? 0.7}
              onSpatialAmountChange={(val) => {
                setScene((prev) => {
                  const next = { ...prev, spatial_amount: val };
                  persistSceneDebounced(next);
                  return next;
                });
              }}
              room={scene.room}
              activePreset={activePreset}
              orbitEnabled={orbitEnabled}
              orbitSpeed={orbitSpeed}
              onToggleOrbit={() => setOrbitEnabled((prev) => !prev)}
              onOrbitSpeedChange={setOrbitSpeed}
              onUpdateObject={handleUpdateObject}
              onUpdateRoom={handleUpdateRoom}
              onSelectPreset={handleSelectPreset}
              onSaveSceneJson={handleSaveSceneJson}
              onLoadSceneJson={(f) => void handleLoadSceneJson(f)}
            />
          </main>

          <BottomDock engine={engine} selected={selectedObj} isPlaying={isPlaying} />
        </>
      )}
    </div>
  );
}

export default App;
