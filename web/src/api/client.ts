import type {
  AuralixScene,
  CloudDatasetEntry,
  CloudStatus,
  HealthInfo,
  JobInfo,
  SongSummary,
  StemInfo,
  WsEvent,
} from '../types/auralix';

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';
const API_BASE = RAW_API_BASE.replace(/\/+$/, '');

export function apiUrl(path: string): string {
  if (!path || /^https?:\/\//i.test(path)) return path;
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return API_BASE ? `${API_BASE}${normalized}` : normalized;
}

export function wsUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  if (API_BASE) {
    const wsBase = API_BASE.replace(/^http:\/\//i, 'ws://').replace(/^https:\/\//i, 'wss://');
    return `${wsBase}${normalized}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}${normalized}`;
}

async function readJson<T>(resp: Response): Promise<T> {
  const contentType = resp.headers?.get('content-type') ?? '';
  const isJson = contentType.toLowerCase().includes('application/json');
  const data = isJson ? await resp.json().catch(() => null) : null;
  if (!resp.ok) {
    const errMsg =
      (data as { error?: string; detail?: string } | null)?.error ||
      (data as { detail?: string } | null)?.detail ||
      `Request failed (${resp.status})`;
    throw new Error(errMsg);
  }
  if (!isJson || data === null) {
    throw new Error(
      'Backend API is not connected (received non-JSON response). Set VITE_API_BASE_URL to your deployed API relay URL.'
    );
  }
  return data as T;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const resp = await fetch(apiUrl('/api/health'));
  return readJson<HealthInfo>(resp);
}

export async function fetchSongs(): Promise<SongSummary[]> {
  const resp = await fetch(apiUrl('/api/songs'));
  const data = await readJson<{ songs?: SongSummary[] }>(resp);
  if (!Array.isArray(data.songs)) {
    throw new Error('Backend API returned invalid songs payload.');
  }
  return data.songs;
}

export async function uploadSongFile(file: File): Promise<SongSummary> {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch(apiUrl('/api/songs/upload'), { method: 'POST', body: form });
  return readJson<SongSummary>(resp);
}

export async function startSeparation(
  songId: string,
  preview: boolean,
  cloud = false
): Promise<JobInfo> {
  const resp = await fetch(
    apiUrl(
      `/api/songs/${songId}/separate?preview=${preview ? 'true' : 'false'}&cloud=${cloud ? 'true' : 'false'}`
    ),
    { method: 'POST' }
  );
  return readJson<JobInfo>(resp);
}

export async function fetchCloudStatus(): Promise<CloudStatus> {
  const resp = await fetch(apiUrl('/api/cloud/status'));
  const data = await readJson<CloudStatus>(resp);
  if (!data || !data.auth || typeof data.auth.configured !== 'boolean') {
    throw new Error('Backend API returned invalid cloud status payload.');
  }
  return data;
}

export async function fetchCloudDatasets(): Promise<CloudDatasetEntry[]> {
  const resp = await fetch(apiUrl('/api/cloud/datasets'));
  const data = await readJson<{ datasets?: CloudDatasetEntry[] }>(resp);
  if (!Array.isArray(data.datasets)) {
    throw new Error('Backend API returned invalid datasets payload.');
  }
  return data.datasets;
}

export async function deleteCloudDataset(slug: string): Promise<{ deleted: boolean; slug: string }> {
  const resp = await fetch(apiUrl(`/api/cloud/datasets?slug=${encodeURIComponent(slug)}`), {
    method: 'DELETE',
  });
  return readJson<{ deleted: boolean; slug: string }>(resp);
}

export async function cancelJob(jobId: string): Promise<{ cancelled: boolean; kernel_url?: string | null }> {
  const resp = await fetch(apiUrl(`/api/jobs/${jobId}/cancel`), { method: 'POST' });
  return readJson<{ cancelled: boolean; kernel_url?: string | null }>(resp);
}

export async function fetchStems(songId: string): Promise<{ stems: StemInfo[]; device_used: string | null }> {
  const resp = await fetch(apiUrl(`/api/songs/${songId}/stems`));
  const data = await readJson<{ stems: StemInfo[]; device_used: string | null }>(resp);
  return {
    ...data,
    stems: data.stems.map((s) => ({ ...s, url: apiUrl(s.url) })),
  };
}

export async function fetchScene(songId: string): Promise<AuralixScene> {
  const resp = await fetch(apiUrl(`/api/songs/${songId}/scene`));
  return readJson<AuralixScene>(resp);
}

export async function saveScene(songId: string, scene: AuralixScene): Promise<AuralixScene> {
  const resp = await fetch(apiUrl(`/api/songs/${songId}/scene`), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(scene),
  });
  return readJson<AuralixScene>(resp);
}

export async function startOfflineRender(songId: string, includeEq?: boolean): Promise<JobInfo> {
  const qs = typeof includeEq === 'boolean' ? `?include_eq=${includeEq ? 'true' : 'false'}` : '';
  const resp = await fetch(apiUrl(`/api/songs/${songId}/render${qs}`), { method: 'POST' });
  return readJson<JobInfo>(resp);
}

export async function fetchJob(jobId: string): Promise<JobInfo> {
  const resp = await fetch(apiUrl(`/api/jobs/${jobId}`));
  return readJson<JobInfo>(resp);
}

export interface EvalSubmission {
  listener_id: string;
  song_name: string;
  auralix_clip: 'X' | 'Y';
  preferred: 'original' | 'auralix' | 'tie';
  immersion: number;
  clarity: number;
  naturalness: number;
  notes?: string;
  spatial_amount?: number | null;
  detail_enabled?: boolean | null;
  detail_amount?: number | null;
  preset?: 'headphones' | 'earbuds' | 'speakers' | null;
  lufs_match_ab?: boolean | null;
}

export interface EvalSummary {
  count: number;
  preferred_counts: { auralix: number; original: number; tie: number };
  mean_immersion: number;
  mean_clarity: number;
  mean_naturalness: number;
}

export interface EvalResponse {
  results: Array<EvalSubmission & { timestamp: string }>;
  summary: EvalSummary;
}

export async function submitEvalResult(payload: EvalSubmission): Promise<{ saved: boolean }> {
  const resp = await fetch(apiUrl('/api/eval/results'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return readJson<{ saved: boolean }>(resp);
}

export async function fetchEvalResults(): Promise<EvalResponse> {
  const resp = await fetch(apiUrl('/api/eval/results'));
  return readJson<EvalResponse>(resp);
}

export function openSongSocket(
  songId: string,
  onEvent: (event: WsEvent) => void,
  onStatus: (connected: boolean) => void
): WebSocket {
  const ws = new WebSocket(wsUrl(`/ws/${songId}`));
  ws.onopen = () => onStatus(true);
  ws.onclose = () => onStatus(false);
  ws.onerror = () => onStatus(false);
  ws.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(String(msg.data)) as WsEvent;
      onEvent(parsed);
    } catch {
      // Ignore malformed frames
    }
  };
  return ws;
}
