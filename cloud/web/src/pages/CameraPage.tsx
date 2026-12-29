import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, CameraConfig, CameraDetail, ConfigChange, fmtTime, HeatPoint, RuleSettings, timeAgo } from "../api";
import { useAuth } from "../App";
import ZoneEditor from "../components/ZoneEditor";

const RULE_NAMES: Record<string, string> = { ppe: "PPE (helmet, vest)", zone: "Restricted zones", fall: "Falls", posture: "Unsafe lifting" };

export default function CameraPage() {
  const { site = "", cam = "" } = useParams();
  const { user } = useAuth();
  const admin = user.role === "admin";
  const [cd, setCd] = useState<CameraDetail | null>(null);
  const [cfg, setCfg] = useState<Required<CameraConfig>>({ zones: [], rules: {} });
  const [saved, setSaved] = useState("");
  const [selected, setSelected] = useState<number | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [heatOn, setHeatOn] = useState(false);
  const [heatRule, setHeatRule] = useState("");
  const [heat, setHeat] = useState<HeatPoint[] | null>(null);
  const [history, setHistory] = useState<ConfigChange[]>([]);
  const [error, setError] = useState("");
  const [msg, setMsg] = useState("");

  function load(d: CameraDetail) {
    setCd(d);
    // never edited here: start from the zones the site computer reports, so saving keeps them
    const clean = { zones: d.config.zones ?? d.site_zones ?? [], rules: d.config.rules ?? {} };
    setCfg(clean);
    setSaved(JSON.stringify(clean));
  }

  useEffect(() => {
    api.camera(site, cam).then(load).catch((e) => setError(e.message));
    api.history(site, cam).then(setHistory).catch(() => undefined);
  }, [site, cam]);

  useEffect(() => {
    if (heatOn) api.heatmap(site, cam, 30).then((h) => setHeat(h.points)).catch((e) => setError(e.message));
  }, [heatOn, site, cam]);

  const dirty = JSON.stringify(cfg) !== saved;
  const shownHeat = useMemo(() => (heat ?? []).filter((p) => !heatRule || p.rule === heatRule), [heat, heatRule]);

  async function save() {
    setError(""); setMsg("");
    try {
      load(await api.saveConfig(site, cam, cfg));
      setHistory(await api.history(site, cam));
      setMsg("Saved. The site computer applies it within about 30 seconds.");
    } catch (e) { setError((e as Error).message); }
  }

  function rule(name: string): RuleSettings { return cfg.rules[name] ?? {}; }
  function setRule(name: string, patch: RuleSettings) {
    const cur = rule(name);
    const params = { ...(cur.params ?? {}), ...(patch.params ?? {}) };
    const next: RuleSettings = { ...cur, ...patch };
    if (Object.keys(params).length) next.params = params; else delete next.params;
    setCfg({ ...cfg, rules: { ...cfg.rules, [name]: next } });
  }
  function eff<K extends keyof RuleSettings>(name: string, key: K): RuleSettings[K] {
    return (rule(name)[key] ?? cd?.effective_rules[name]?.[key]) as RuleSettings[K];
  }
  function effParam(name: string, key: "required" | "min_person_height_px" | "back_deg") {
    return rule(name).params?.[key] ?? cd?.effective_rules[name]?.params?.[key];
  }

  if (error && !cd) return <div className="error">{error}</div>;
  if (!cd) return <div className="muted pad">Loading...</div>;
  const z = selected !== null ? cfg.zones[selected] : null;

  return (
    <>
      <header className="page-head">
        <div>
          <Link to="/cameras" className="back">← Cameras</Link>
          <h1>{cd.name || cd.camera_id}</h1>
          <div className="muted">{cd.site_id} · heartbeat {timeAgo(cd.last_heartbeat)} · preview {timeAgo(cd.preview_at)}
            {cd.config_version > 0 && <> · settings v{cd.config_version} by {cd.config_updated_by}</>}</div>
        </div>
        {admin && <div className="row-gap">
          {dirty && <span className="muted small">Unsaved changes</span>}
          <button className="primary" disabled={!dirty} onClick={save}>Save settings</button>
        </div>}
      </header>
      {error && <div className="error">{error}</div>}
      {msg && <div className="okmsg">{msg}</div>}
      <div className="detail">
        <div>
          <ZoneEditor image={cd.preview_url} zones={cfg.zones} selected={selected} drawing={drawing} editable={admin}
            heat={heatOn ? shownHeat : null} onChange={(zones) => setCfg({ ...cfg, zones })} onSelect={setSelected}
            onDrawingDone={() => setDrawing(false)} />
          <div className="editor-bar">
            {admin && (drawing
              ? <span className="hint">Click corners on the image. Click the first corner or press Enter to finish; Esc cancels.</span>
              : <button onClick={() => { setSelected(null); setDrawing(true); }}>+ Draw a zone</button>)}
            <label className="check"><input type="checkbox" checked={heatOn} onChange={(e) => setHeatOn(e.target.checked)} /> Heatmap of events (30 days)</label>
            {heatOn && <>
              <select value={heatRule} onChange={(e) => setHeatRule(e.target.value)} aria-label="Heatmap rule">
                <option value="">all rules</option>{Object.keys(RULE_NAMES).map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
              <span className="heat-legend"><i />fewer<i className="more" />more · {shownHeat.length} events</span>
            </>}
          </div>
        </div>
        <aside className="facts">
          <section className="card">
            <h2>Zones</h2>
            {cfg.zones.length === 0 && <p className="muted small">No restricted zones. {admin ? "Draw one on the image." : ""}</p>}
            <ul className="zone-list">
              {cfg.zones.map((zz, i) => (
                <li key={i} className={i === selected ? "on" : ""} onClick={() => setSelected(i)}>
                  <span className="swatch" />{zz.name}<span className="muted small">{zz.polygon.length} corners</span>
                </li>
              ))}
            </ul>
            {z && admin && (
              <div className="zone-edit">
                <label>Name<input value={z.name} maxLength={60}
                  onChange={(e) => setCfg({ ...cfg, zones: cfg.zones.map((q, i) => (i === selected ? { ...q, name: e.target.value } : q)) })} /></label>
                <p className="muted small">Drag corners to move them. Click a small dot on an edge to add a corner; Alt+click a corner to remove it.</p>
                <button className="link danger" onClick={() => { setCfg({ ...cfg, zones: cfg.zones.filter((_, i) => i !== selected) }); setSelected(null); }}>Delete zone</button>
              </div>
            )}
          </section>
          <section className="card">
            <h2>Rules</h2>
            {Object.keys(RULE_NAMES).map((name) => (
              <div key={name} className="rule-row">
                <label className="check"><input type="checkbox" disabled={!admin} checked={!!eff(name, "enabled")}
                  onChange={(e) => setRule(name, { enabled: e.target.checked })} /> <strong>{RULE_NAMES[name]}</strong></label>
                {eff(name, "enabled") && <div className="rule-fields">
                  <label>Must last<input type="number" min={0.5} max={60} step={0.5} disabled={!admin}
                    value={eff(name, "min_duration_s") ?? ""} onChange={(e) => setRule(name, { min_duration_s: Number(e.target.value) })} /> s</label>
                  {name === "ppe" && <>
                    <span className="inline-checks">Required:
                      {["helmet", "vest"].map((it) => {
                        const req = (effParam("ppe", "required") as string[] | undefined) ?? [];
                        return <label key={it} className="check"><input type="checkbox" disabled={!admin} checked={req.includes(it)}
                          onChange={(e) => {
                            const next = e.target.checked ? [...req, it] : req.filter((x) => x !== it);
                            if (next.length) setRule("ppe", { params: { required: next } });
                          }} /> {it}</label>;
                      })}</span>
                    <label>Ignore people under<input type="number" min={20} max={600} step={10} disabled={!admin}
                      value={(effParam("ppe", "min_person_height_px") as number | undefined) ?? ""}
                      onChange={(e) => setRule("ppe", { params: { min_person_height_px: Number(e.target.value) } })} /> px tall</label>
                  </>}
                  {name === "posture" && <label>Back bent over<input type="number" min={30} max={80} step={5} disabled={!admin}
                    value={(effParam("posture", "back_deg") as number | undefined) ?? ""}
                    onChange={(e) => setRule("posture", { params: { back_deg: Number(e.target.value) } })} /> degrees</label>}
                </div>}
              </div>
            ))}
            <p className="muted small">Settings here override the site computer's own config file for this camera.</p>
          </section>
          {history.length > 0 && <section className="card">
            <h2>Change history</h2>
            <ul className="plain small">{history.slice(0, 8).map((h) => (
              <li key={h.version}><span>v{h.version} · {h.changed_by}</span><span className="muted">{fmtTime(h.changed_at)}</span></li>
            ))}</ul>
          </section>}
        </aside>
      </div>
    </>
  );
}
