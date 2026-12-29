import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, EventFull, fmtTime, humanLabel } from "../api";
import { useAuth } from "../App";
import { ReviewBadge, SeverityBadge } from "../components/Badges";

export default function EventDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const { user } = useAuth();
  const [ev, setEv] = useState<EventFull | null>(null);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const canReview = user.role !== "viewer";

  useEffect(() => {
    setEv(null); setError("");
    api.event(id).then((e) => { setEv(e); setNote(e.review_note ?? ""); }).catch((e) => setError(e.message));
  }, [id]);

  async function review(verdict: "true_alarm" | "false_alarm" | "clear") {
    try { setEv(await api.review(id, verdict, note || undefined)); } catch (e) { setError((e as Error).message); }
  }

  async function nextUnreviewed() {
    const r = await api.events({ review: "unreviewed", limit: "2" });
    const next = r.events.find((e) => e.id !== id);
    nav(next ? `/events/${next.id}` : "/events?review=unreviewed");
  }

  // keyboard: t = true alarm, f = false alarm, n = next to review
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!canReview || (e.target as HTMLElement).tagName === "TEXTAREA") return;
      if (e.key === "t") review("true_alarm");
      if (e.key === "f") review("false_alarm");
      if (e.key === "n") nextUnreviewed();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (error) return <div className="error">{error} <Link to="/events">Back to events</Link></div>;
  if (!ev) return <div className="muted pad">Loading...</div>;

  return (
    <>
      <header className="page-head">
        <div>
          <Link to="/events" className="back">← Events</Link>
          <h1>{humanLabel(ev.label)}</h1>
          <div className="muted">{ev.camera_name || ev.camera_id} · {ev.site_id} · {fmtTime(ev.occurred_at)}</div>
        </div>
        <div className="head-badges"><SeverityBadge s={ev.severity} /><ReviewBadge r={ev.review} /></div>
      </header>
      <div className="detail">
        <div className="media">
          {ev.media_deleted ? <div className="empty">Snapshot and clip were deleted by the retention policy.</div>
            : ev.clip_url && ev.clip_playable ? (
              <video src={ev.clip_url} poster={ev.snapshot_url ?? undefined} controls autoPlay muted loop playsInline />
            ) : ev.snapshot_url ? (
              <>
                <img src={ev.snapshot_url} alt="snapshot at the moment of the alert" />
                {ev.clip_url && <p className="muted small">The clip is still being converted for the browser. <a href={ev.clip_url}>Download it</a>.</p>}
              </>
            ) : <div className="empty">No media uploaded.</div>}
        </div>
        <aside className="facts">
          {canReview && (
            <section className="card">
              <h2>Review</h2>
              <p className="muted small">Was this a real safety problem? Reviews measure each camera's accuracy and improve the models.</p>
              <div className="review-btns">
                <button className={`ok ${ev.review === "true_alarm" ? "on" : ""}`} onClick={() => review("true_alarm")}>✓ True alarm <kbd>T</kbd></button>
                <button className={`bad ${ev.review === "false_alarm" ? "on" : ""}`} onClick={() => review("false_alarm")}>✕ False alarm <kbd>F</kbd></button>
              </div>
              <textarea placeholder="Note (optional): what happened, or why it is wrong" value={note} onChange={(e) => setNote(e.target.value)} rows={3} />
              <div className="row-between">
                {ev.review ? <button className="link" onClick={() => review("clear")}>Clear review</button> : <span />}
                <button onClick={nextUnreviewed}>Next to review <kbd>N</kbd></button>
              </div>
              {ev.reviewed_by && <p className="muted small">Reviewed by {ev.reviewed_by}{ev.reviewed_at ? `, ${fmtTime(ev.reviewed_at)}` : ""}</p>}
            </section>
          )}
          <section className="card">
            <h2>Details</h2>
            <dl>
              <dt>Rule</dt><dd>{ev.rule}</dd>
              <dt>Lasted</dt><dd>{ev.duration_s.toFixed(1)} s before the alert</dd>
              <dt>Confidence</dt><dd>{Math.round(ev.confidence * 100)}% of frames agreed</dd>
              {ev.zone && <><dt>Zone</dt><dd>{ev.zone}</dd></>}
              <dt>Worker</dt><dd>track #{ev.track_id} (no identity is stored)</dd>
              <dt>Alert</dt><dd>{ev.alert_status.replace("_", " ")}</dd>
              <dt>Model</dt><dd className="mono">{ev.model}</dd>
              <dt>Event id</dt><dd className="mono">{ev.id}</dd>
            </dl>
          </section>
        </aside>
      </div>
    </>
  );
}
