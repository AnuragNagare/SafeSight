import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Advice, api, humanLabel, RULES, Stats } from "../api";
import { useAuth } from "../App";
import DayChart from "../components/DayChart";

const pct = (v: number | null) => (v == null ? "-" : `${Math.round(v * 100)}%`);

function Precision({ v }: { v: number | null }) {
  if (v == null) return <span className="muted">not reviewed</span>;
  return <span className="prec"><span className="bar"><i style={{ width: `${v * 100}%` }} /></span>{pct(v)}</span>;
}

export default function StatsPage() {
  const [days, setDays] = useState(7);
  const [st, setSt] = useState<Stats | null>(null);
  const [error, setError] = useState("");
  const [advice, setAdvice] = useState<Advice[]>([]);
  const [applied, setApplied] = useState<Record<string, boolean>>({});
  const { user } = useAuth();
  useEffect(() => { setSt(null); api.stats(days).then(setSt).catch((e) => setError(e.message)); }, [days]);
  useEffect(() => { api.advice(Math.max(days, 7)).then(setAdvice).catch(() => undefined); }, [days]);
  async function apply(a: Advice) {
    try { await api.applyAdvice(a); setApplied({ ...applied, [`${a.site_id}/${a.camera_id}/${a.rule}`]: true }); }
    catch (e) { setError((e as Error).message); }
  }
  if (error) return <div className="error">{error}</div>;

  return (
    <>
      <header className="page-head">
        <h1>Statistics</h1>
        <div className="seg" role="group" aria-label="Period">
          {[1, 7, 30, 90].map((d) => <button key={d} className={d === days ? "on" : ""} onClick={() => setDays(d)}>{d === 1 ? "24 h" : `${d} days`}</button>)}
        </div>
      </header>
      {!st ? <div className="muted pad">Loading...</div> : (
        <>
          <div className="tiles">
            <div className="tile"><span>Events</span><b>{st.total}</b></div>
            <div className="tile"><span>Reviewed</span><b>{st.reviewed}</b><small>{st.total ? pct(st.reviewed / st.total) : "-"} of events</small></div>
            <div className="tile"><span>Alarms that were real</span><b>{pct(st.precision)}</b><small>precision, from reviews</small></div>
            <div className="tile"><span>False alarms</span><b>{st.false_alarms_per_day}</b><small>per day</small></div>
          </div>
          {advice.length > 0 && <section className="card">
            <h2>Advice from reviews</h2>
            <div className="advice">
              {advice.map((a) => {
                const k = `${a.site_id}/${a.camera_id}/${a.rule}`;
                return (
                  <div key={k} className={`adv adv-${a.level}`}>
                    <div className="adv-head">
                      <strong><Link to={`/cameras/${encodeURIComponent(a.site_id)}/${encodeURIComponent(a.camera_id)}`}>{a.camera_name}</Link> · {a.rule}</strong>
                      <span className="muted small">{a.precision != null ? `${pct(a.precision)} real · ${a.false_alarms} false of ${a.reviewed} reviewed` : `${a.events} events`}</span>
                    </div>
                    <p>{a.message}</p>
                    {a.patch && user.role === "admin" && (applied[k]
                      ? <span className="rev rev-true">✓ applied: the site picks it up in about 30 s</span>
                      : <button onClick={() => apply(a)}>Apply this change</button>)}
                  </div>
                );
              })}
            </div>
          </section>}
          <section className="card"><h2>Events per day</h2><DayChart days={st.per_day} /></section>
          <div className="two">
            <section className="card">
              <h2>By camera</h2>
              <table className="table compact">
                <thead><tr><th>Camera</th><th>Events</th><th>True</th><th>False</th><th>To review</th><th>Precision</th></tr></thead>
                <tbody>{st.by_camera.map((c) => (
                  <tr key={c.camera_id}>
                    <td><Link to={`/events?camera=${encodeURIComponent(c.camera_id)}`}>{c.name}</Link></td>
                    <td>{c.events}</td><td>{c.true_alarm}</td><td>{c.false_alarm}</td><td>{c.unreviewed}</td>
                    <td><Precision v={c.precision} /></td>
                  </tr>
                ))}</tbody>
              </table>
              <p className="muted small">A camera with low precision needs attention: zone drawn too loosely, poor angle or light.</p>
            </section>
            <section className="card">
              <h2>By rule</h2>
              <table className="table compact">
                <thead><tr><th>Rule</th><th>True</th><th>False</th><th>To review</th><th>Precision</th></tr></thead>
                <tbody>{st.by_rule.map((r) => (
                  <tr key={r.rule}><td>{RULES.find((x) => x.id === r.rule)?.name ?? r.rule}</td>
                    <td>{r.true_alarm}</td><td>{r.false_alarm}</td><td>{r.unreviewed}</td><td><Precision v={r.precision} /></td></tr>
                ))}</tbody>
              </table>
              {st.by_model.length > 1 && <>
                <h2 className="mt">By model version</h2>
                <table className="table compact">
                  <thead><tr><th>Model</th><th>True</th><th>False</th><th>Precision</th></tr></thead>
                  <tbody>{st.by_model.map((m) => (
                    <tr key={m.model}><td className="mono">{m.model}</td><td>{m.true_alarm}</td><td>{m.false_alarm}</td><td><Precision v={m.precision} /></td></tr>
                  ))}</tbody>
                </table>
              </>}
              <h2 className="mt">Most frequent</h2>
              <ul className="plain">{Object.entries(st.by_label).slice(0, 6).map(([l, n]) => <li key={l}><span>{humanLabel(l)}</span><b>{n}</b></li>)}</ul>
            </section>
          </div>
        </>
      )}
    </>
  );
}
