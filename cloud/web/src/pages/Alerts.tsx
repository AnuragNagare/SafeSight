import { useEffect, useState } from "react";
import { AlertItem, api, fmtTime } from "../api";

export default function Alerts() {
  const [rows, setRows] = useState<AlertItem[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.alerts().then(setRows).catch((e) => setError(e.message)); }, []);
  if (error) return <div className="error">{error}</div>;
  if (!rows) return <div className="muted pad">Loading...</div>;
  return (
    <>
      <header className="page-head"><h1>Alerts sent</h1><div className="muted">Last {rows.length} messages</div></header>
      {rows.length === 0 ? <div className="empty">No alerts sent yet. Set alert routes for a site to receive them.</div> : (
        <table className="table">
          <thead><tr><th>Time</th><th>Channel</th><th>To</th><th>Message</th><th>Events</th><th>Result</th></tr></thead>
          <tbody>
            {rows.map((a) => (
              <tr key={a.id}>
                <td className="nowrap">{fmtTime(a.created_at)}</td><td>{a.channel}</td><td className="mono">{a.to}</td>
                <td className="msg">{a.text.split("\n").slice(0, 2).join(" · ")}</td><td>{a.event_ids.length}</td>
                <td>{a.status === "sent" ? <span className="rev rev-true">✓ sent</span> : <span className="rev rev-false" title={a.error ?? ""}>✕ failed</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
