export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export type DistanceZone = 'off' | 'near' | 'mid' | 'far';
export type ObjectKind = 'object' | 'bed';
export type ContentMode = 'music' | 'film' | 'podcast';
export type LoudnessMode = 'match' | 'headroom';
export type OutputPreset = 'headphones' | 'earbuds' | 'speakers';
export type EqFilterType = 'lowshelf' | 'peaking' | 'highshelf';

export interface EqBand {
  id: string;
  type: EqFilterType;
  freq_hz: number;
  gain_db: number;
  q: number;
  enabled: boolean;
}

export interface DetailConfig {
  enabled: boolean;
  amount: number; // 0..100 (default 0)
  gate_threshold_db: number; // -72..-30 (default -52)
  side_boost_enabled: boolean;
}

export interface OutputTuningConfig {
  preset: OutputPreset;
  profile_name: string;
  is_autoeq: boolean;
  autoeq_preamp_db: number | null;
  eq_bypass: boolean;
  include_eq_in_export: boolean;
  lufs_match_ab: boolean;
  bands: EqBand[];
}

export interface AudioObject {
  id: string;
  name: string;
  position: Vec3;
  gain: number;
  size: number;
  divergence?: number;
  kind?: ObjectKind;
  distance_zone?: DistanceZone;
  mute: boolean;
  solo: boolean;
  color: string;
  label?: string;
  confidence?: number;
  role?: string;
}

export interface RoomConfig {
  enabled: boolean;
  size: number;
  damping: number;
  wet_mix: number;
}

export interface AuralixScene {
  format: 'auralix-scene';
  version: string;
  name: string;
  hrtf: string;
  sample_rate: number;
  spatial_amount?: number;
  mode?: ContentMode;
  dialogue_enhance?: number;
  loudness_mode?: LoudnessMode;
  dynamic_widening?: boolean;
  room: RoomConfig;
  detail?: DetailConfig;
  output_tuning?: OutputTuningConfig;
  objects: AudioObject[];
}

export interface SphericalCoords {
  azimuthDeg: number;
  elevationDeg: number;
  distanceM: number;
}

export interface SongSummary {
  song_id: string;
  filename: string;
  sample_rate: number;
  duration_s: number;
  channels: number;
  was_mono: boolean;
  created_at: number;
  separated: boolean;
  preview: boolean;
  stem_names: string[];
  device_used: string | null;
  audio_url: string;
}

export interface StemMetrics {
  stem_id: string;
  rms: number;
  peak: number;
  stereo_width: number;
  lr_balance: number;
  spectral_centroid_hz: number;
  low_ratio: number;
  mid_ratio: number;
  high_ratio: number;
  relative_energy: number;
}

export interface StemInfo {
  id: string;
  name: string;
  url: string;
  metrics: StemMetrics | null;
}

export interface HealthInfo {
  status: string;
  version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  power_source?: 'ac' | 'battery' | 'unknown';
  recommended_device?: 'cuda' | 'cpu';
  cpu_threads?: number;
  compute_reason?: string;
  hrtf_available: boolean;
  hrtf_file: string;
  hrtf_label: string;
  live_hrtf_label: string;
  sample_rate: number;
  block_size: number;
  demucs_model: string;
  demucs_segment_seconds: number;
  preview_seconds: number;
}

export interface CloudAuthInfo {
  kaggle_installed: boolean;
  configured: boolean;
  auth_method: 'oauth' | 'access_token' | 'kaggle_json' | 'env' | 'none';
  username: string | null;
  hint: string;
}

export interface CloudStatus {
  enabled_default: boolean;
  auto_fallback_local: boolean;
  machine_shape: string;
  queue_timeout_seconds: number;
  processing_timeout_seconds: number;
  engine_version: string;
  auth: CloudAuthInfo;
  job_dataset_count: number;
}

export interface CloudDatasetEntry {
  slug: string;
  job_key: string;
  engine_version: string;
  local_dir: string;
  size_bytes: number;
  created_at: number;
}

export interface JobInfo {
  job_id: string;
  song_id: string;
  kind: 'separate' | 'render';
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  percent: number;
  message: string;
  result: Record<string, unknown> | null;
  error: string | null;
  cloud_stage?: string | null;
  kernel_url?: string | null;
  fallback_local?: boolean;
  warning?: string | null;
  download_url?: string;
}

export interface HeadPose {
  yaw: number;   // degrees, + = looking left
  pitch: number; // degrees, + = looking up
  roll: number;  // degrees, + = tilt right
  source: 'webcam' | 'phone' | 'manual';
}

export type WsEvent =
  | {
      type: 'progress';
      job_id: string;
      task: 'separate' | 'render';
      status: 'running' | 'done' | 'error' | 'cancelled';
      percent: number;
      message: string;
      cloud_stage?: string | null;
      kernel_url?: string | null;
      fallback_local?: boolean;
      warning?: string | null;
      result?: Record<string, unknown>;
      error?: string;
    }
  | {
      type: 'object_update';
      id: string;
      position?: Vec3;
      gain?: number;
      size?: number;
      mute?: boolean;
      solo?: boolean;
    }
  | {
      type: 'scene_updated';
      scene: AuralixScene;
    }
  | {
      type: 'head_pose';
      yaw: number;
      pitch: number;
      roll: number;
      source: 'webcam' | 'phone';
    }
  | {
      type: 'error';
      message: string;
    }
  | {
      type: 'pong';
      ts: number;
    };

export type AbMode = 'original' | 'spatial';
export type PresetName = 'Concert' | 'Studio' | 'Cinema' | '360 Orbit';
