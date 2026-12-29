// Small typed client for the SafeSight API. The login token lives in localStorage.

export type Severity = "low" | "medium" | "high" | "critical";
export type Review = "true_alarm" | "false_alarm" | null;

export interface EventItem {
  id: string; site_id: string; camera_id: string; camera_name: string; rule: string; label: string;
  severity: Severity; track_id: number; occurred_at: string; received_at: string; duration_s: number;
  confidence: number; zone: string | null; review: Review; alert_status: string; snapshot_url: string | null;
}
export interface EventFull extends EventItem {
  box_norm: number[]; model: string; review_note: string | null; reviewed_by: string | null;
  reviewed_at: string | null; media_deleted: boolean; clip_playable: boolean; clip_url: string | null;
}
export interface CameraItem {
  site_id: string; camera_id: string; name: string; online: boolean; last_heartbeat: string | null;
  last_event_at: string | null; events_24h: number;
  health: { processed_fps?: number | null; dropped_pct?: number | null; error?: string | null; host?: string };
}
export interface ReviewCounts { true_alarm: number; false_alarm: number; unreviewed: number; precision: number | null }
export interface Stats {
  days: number; total: number; reviewed: number; precision: number | null; false_alarms_per_day: number;
  per_day: ({ date: string } & Record<Severity, number>)[];
  by_label: Record<string, number>;
  by_camera: ({ camera_id: string; name: string; events: number } & ReviewCounts)[];
  by_rule: ({ rule: string } & ReviewCounts)[];
  by_model: ({ model: string } & ReviewCounts)[];
}
export interface AlertItem {
  id: number; site_id: string; channel: string; to: string; event_ids: string[]; text: string;
  status: string; error: string | null; created_at: string;
}
export interface Zone { name: string; polygon: [number, number][]; kind?: string }
export interface RuleSettings {
  enabled?: boolean; min_duration_s?: number; vote_ratio?: number; cooldown_s?: number;
  params?: { required?: string[]; min_person_height_px?: number; back_deg?: number };
}
export interface CameraConfig { zones?: Zone[]; rules: Record<string, RuleSettings> }
export interface CameraDetail {
  site_id: string; camera_id: string; name: string; config: CameraConfig; config_version: number;
  site_zones: Zone[] | null;
  config_updated_by: string | null; config_updated_at: string | null;
  effective_rules: Record<string, Required<RuleSettings>>; preview_url: string | null; preview_at: string | null;
  health: CameraItem["health"]; last_heartbeat: string | null;
}
export interface HeatPoint { x: number; y: number; label: string; rule: string; review: Review }
export interface Advice {
  site_id: string; camera_id: string; camera_name: string; rule: string; level: "high" | "medium" | "info";
  precision: number | null; reviewed: number; false_alarms: number; events: number; message: string;
  patch: Partial<CameraConfig> | null;
}
export interface ConfigChange { version: number; changed_by: string; changed_at: string; zones: number }
export interface User { id: number; email: string; name: string; role: "admin" | "reviewer" | "viewer" }

const TOKEN_KEY = "safesight.token";

export function getToken(): string | null {
  try { return localStorage.getItem(TOKEN_KEY); } catch { return null; }
}
export function setToken(t: string | null) {
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch { /* private mode */ }
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const t = getToken();
  if (t) headers.Authorization = `Bearer ${t}`;
  const r = await fetch(`/api/v1${path}`, { ...init, headers: { ...headers, ...(init.headers || {}) } });
  if (r.status === 401 && path !== "/auth/login") {
    setToken(null);
    window.dispatchEvent(new Event("safesight:logout"));
  }
  if (!r.ok) {
    let msg = r.statusText;
    try { const b = await r.json(); msg = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail); } catch { /* not JSON */ }
    throw new ApiError(r.status, msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  login: (email: string, password: string) =>
    call<{ token: string; user: User }>("/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  me: () => call<User>("/me"),
  events: (params: Record<string, string | undefined>) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v && q.set(k, v));
    return call<{ events: EventItem[]; next_cursor: string | null }>(`/events?${q}`);
  },
  event: (id: string) => call<EventFull>(`/events/${encodeURIComponent(id)}`),
  review: (id: string, verdict: "true_alarm" | "false_alarm" | "clear", note?: string) =>
    call<EventFull>(`/events/${encodeURIComponent(id)}/review`, { method: "PUT", body: JSON.stringify({ verdict, note }) }),
  cameras: () => call<CameraItem[]>("/cameras"),
  stats: (days: number) => call<Stats>(`/stats?days=${days}`),
  alerts: () => call<AlertItem[]>("/alerts"),
  camera: (site: string, cam: string) => call<CameraDetail>(`/cameras/${enc(site)}/${enc(cam)}`),
  saveConfig: (site: string, cam: string, cfg: CameraConfig) =>
    call<CameraDetail>(`/cameras/${enc(site)}/${enc(cam)}/config`, { method: "PUT", body: JSON.stringify(cfg) }),
  history: (site: string, cam: string) => call<ConfigChange[]>(`/cameras/${enc(site)}/${enc(cam)}/history`),
  heatmap: (site: string, cam: string, days: number) =>
    call<{ count: number; points: HeatPoint[] }>(`/cameras/${enc(site)}/${enc(cam)}/heatmap?days=${days}`),
  advice: (days = 30) => call<Advice[]>(`/advice?days=${days}`),
  applyAdvice: (a: Advice) =>
    call<CameraDetail>(`/cameras/${enc(a.site_id)}/${enc(a.camera_id)}/apply-advice`,
      { method: "POST", body: JSON.stringify({ patch: a.patch }) }),
};

function enc(s: string) { return encodeURIComponent(s); }

// ---------------------------------------------------------------- display helpers
export function humanLabel(label: string): string {
  if (label.startsWith("zone_intrusion:")) return `Restricted zone: ${label.split(":").slice(1).join(":")}`;
  const map: Record<string, string> = {
    no_helmet: "No helmet", no_vest: "No safety vest", fall: "Person down (fall)", unsafe_bend: "Unsafe lifting posture",
  };
  return map[label] ?? label.replace(/_/g, " ");
}

export function timeAgo(iso: string | null): string {
  if (!iso) return "never";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return `${Math.round(s)} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

export function fmtTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export const RULES = [
  { id: "ppe", name: "PPE" }, { id: "zone", name: "Restricted zone" },
  { id: "fall", name: "Fall" }, { id: "posture", name: "Posture" },
];
