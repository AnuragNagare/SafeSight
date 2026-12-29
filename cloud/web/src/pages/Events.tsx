import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, EventItem, fmtTime, humanLabel, RULES, timeAgo } from "../api";
import { ReviewBadge, SeverityBadge } from "../components/Badges";

const REFRESH_MS = 5000;

export default function Events() {
  const [params, setParams] = useSearchParams();
  const filters = {
    rule: params.get("rule") || undefined, severity: params.get("severity") || undefined,
    review: params.get("review") || undefined, camera: params.get("camera") || undefined,
  };
  const key = JSON.stringify(filters);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const loadFirst = useCallback(async () => {
    try {
      const r = await api.events({ ...filters, limit: "40" });
      setEvents((old) => {
        // keep any extra pages already loaded below the first page
        const ids = new Set(r.events.map((e) => e.id));
        return [...r.events, ...old.slice(40).filter((e) => !ids.has(e.id))];
      });
      setCursor((c) => c ?? r.next_cursor);
      setError("");
    } catch (e) { setError((e as Error).message); }
    finally { setLoading(false); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  useEffect(() => {
    setEvents([]); setCursor(null); setLoading(true);
    loadFirst();
    const t = setInterval(loadFirst, REFRESH_MS);           // new events appear without reloading
    return () => clearInterval(t);
  }, [loadFirst]);

  async function more() {
    if (!cursor) return;
    const r = await api.events({ ...filters, limit: "40", cursor });
    setEvents((old) => [...old, ...r.events.filter((e) => !old.some((o) => o.id === e.id))]);
    setCursor(r.next_cursor);
  }

  function set(k: string, v: string) {
    const p = new URLSearchParams(params);
    v ? p.set(k, v) : p.delete(k);
    setParams(p);
  }

  return (
    <>
      <header className="page-head">
        <h1>Events</h1>
        <div className="filters">
          <select value={filters.review ?? ""} onChange={(e) => set("review", e.target.value)} aria-label="Review status">
            <option value="">All</option><option value="unreviewed">To review</option>
            <option value="true_alarm">True alarms</option><option value="false_alarm">False alarms</option>
          </select>
          <select value={filters.rule ?? ""} onChange={(e) => set("rule", e.target.value)} aria-label="Rule">
            <option value="">All rules</option>
            {RULES.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
          </select>
          <select value={filters.severity ?? ""} onChange={(e) => set("severity", e.target.value)} aria-label="Severity">
            <option value="">All severities</option>
            {["critical", "high", "medium", "low"].map((s) => <option key={s}>{s}</option>)}
          </select>
          {filters.camera && <button className="chip" onClick={() => set("camera", "")}>camera {filters.camera} ✕</button>}
        </div>
      </header>
      {error && <div className="error">{error}</div>}
      {loading ? <div className="muted pad">Loading...</div> : events.length === 0 ? (
        <div className="empty">No events match. When a site computer uploads an event it shows up here within seconds.</div>
      ) : (
        <div className="grid-events">
          {events.map((e) => (
            <Link key={e.id} to={`/events/${e.id}`} className={`ev-card ${e.review ? "reviewed" : ""}`}>
              <div className="thumb">
                {e.snapshot_url ? <img src={e.snapshot_url} alt="" loading="lazy" /> : <div className="no-img">no snapshot</div>}
              </div>
              <div className="ev-body">
                <div className="ev-top"><SeverityBadge s={e.severity} /><ReviewBadge r={e.review} /></div>
                <div className="ev-title">{humanLabel(e.label)}</div>
                <div className="ev-meta">{e.camera_name || e.camera_id} · {e.site_id}</div>
                <div className="ev-meta" title={fmtTime(e.occurred_at)}>{timeAgo(e.occurred_at)} · {fmtTime(e.occurred_at)}</div>
              </div>
            </Link>
          ))}
        </div>
      )}
      {cursor && <div className="pad center"><button onClick={more}>Load older events</button></div>}
    </>
  );
}
