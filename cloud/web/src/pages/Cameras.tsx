import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, CameraItem, timeAgo } from "../api";

export default function Cameras() {
  const [cams, setCams] = useState<CameraItem[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const load = () => api.cameras().then(setCams).catch((e) => setError(e.message));
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, []);
  if (error) return <div className="error">{error}</div>;
  if (!cams) return <div className="muted pad">Loading...</div>;
  const offline = cams.filter((c) => !c.online).length;
  return (
    <>
      <header className="page-head">
        <h1>Cameras</h1>
        <div className="muted">{cams.length} cameras · {cams.length - offline} online · {offline} offline</div>
      </header>
      {cams.length === 0 && <div className="empty">No cameras yet. They appear when a site computer sends its first heartbeat or event.</div>}
      <div className="grid-cams">
        {cams.map((c) => (
          <div key={`${c.site_id}/${c.camera_id}`} className={`card cam ${c.online ? "" : "off"}`}>
            <div className="cam-head">
              <span className={`dot ${c.online ? "on" : "off"}`} aria-hidden />
              <Link to={`/cameras/${encodeURIComponent(c.site_id)}/${encodeURIComponent(c.camera_id)}`}><strong>{c.name || c.camera_id}</strong></Link>
              <span className="muted">{c.online ? "online" : "offline"}</span>
            </div>
            <dl>
              <dt>Site</dt><dd>{c.site_id}</dd>
              <dt>Analysing</dt><dd>{c.health.processed_fps != null ? `${c.health.processed_fps} frames/s` : "-"}</dd>
              <dt>Dropped</dt><dd>{c.health.dropped_pct != null ? `${c.health.dropped_pct}% of frames` : "-"}</dd>
              <dt>Last heartbeat</dt><dd>{timeAgo(c.last_heartbeat)}</dd>
              <dt>Events, 24 h</dt><dd><Link to={`/events?camera=${encodeURIComponent(c.camera_id)}`}>{c.events_24h}</Link></dd>
            </dl>
            {c.health.error && <div className="error small">{c.health.error}</div>}
            <Link className="small" to={`/cameras/${encodeURIComponent(c.site_id)}/${encodeURIComponent(c.camera_id)}`}>Zones, settings and heatmap →</Link>
          </div>
        ))}
      </div>
    </>
  );
}
