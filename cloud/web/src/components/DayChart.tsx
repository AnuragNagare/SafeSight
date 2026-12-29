import { useState } from "react";
import { Severity } from "../api";

// Stacked bars of events per day by severity. Status colours, 2 px gaps between segments,
// rounded top, hover tooltip on the whole day column, and a table view for exact numbers.
const ORDER: Severity[] = ["critical", "high", "medium", "low"];
const COLOR: Record<Severity, string> = { critical: "#dc3c3d", high: "#f18a59", medium: "#fbb315", low: "#9aa0a6" };

type Day = { date: string } & Record<Severity, number>;

export default function DayChart({ days }: { days: Day[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const W = 1000, H = 250, padL = 32, padB = 24, padT = 10;
  const max = Math.max(1, ...days.map((d) => ORDER.reduce((a, s) => a + d[s], 0)));
  const step = niceStep(max);
  const top = Math.ceil(max / step) * step;
  const bw = Math.min(36, ((W - padL) / days.length) * 0.6);
  const x = (i: number) => padL + ((W - padL) / days.length) * (i + 0.5);
  const y = (v: number) => padT + (H - padT - padB) * (1 - v / top);
  const short = (d: string) => new Date(d + "T00:00:00").toLocaleDateString(undefined, { day: "numeric", month: "short" });

  return (
    <div className="chart">
      <div className="chart-head">
        <div className="legend">
          {ORDER.map((s) => <span key={s}><i style={{ background: COLOR[s] }} />{s}</span>)}
        </div>
        <button className="link small" onClick={() => setTable(!table)}>{table ? "Show chart" : "Show table"}</button>
      </div>
      {table ? (
        <table className="table compact">
          <thead><tr><th>Day</th>{ORDER.map((s) => <th key={s}>{s}</th>)}<th>Total</th></tr></thead>
          <tbody>{days.map((d) => (
            <tr key={d.date}><td>{short(d.date)}</td>{ORDER.map((s) => <td key={s}>{d[s]}</td>)}
              <td>{ORDER.reduce((a, s) => a + d[s], 0)}</td></tr>
          ))}</tbody>
        </table>
      ) : (
        <div className="chart-wrap">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Events per day by severity">
            {Array.from({ length: top / step + 1 }, (_, i) => i * step).map((v) => (
              <g key={v}>
                <line x1={padL} x2={W} y1={y(v)} y2={y(v)} className="grid" />
                <text x={padL - 6} y={y(v) + 4} className="axis" textAnchor="end">{v}</text>
              </g>
            ))}
            {days.map((d, i) => {
              let acc = 0;
              const segs = [...ORDER].reverse().filter((s) => d[s] > 0);
              return (
                <g key={d.date} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                  <rect x={x(i) - (W - padL) / days.length / 2} y={padT} width={(W - padL) / days.length} height={H - padT - padB}
                    className={hover === i ? "hover-col on" : "hover-col"} />
                  {segs.map((s, k) => {
                    const y0 = y(acc), y1 = y(acc + d[s]);
                    acc += d[s];
                    const gap = k > 0 ? 2 : 0;           // 2 px surface gap between stacked segments
                    const h = Math.max(1, y0 - y1 - gap);
                    const isTop = k === segs.length - 1;
                    return isTop ? (
                      <path key={s} fill={COLOR[s]} d={topRounded(x(i) - bw / 2, y1, bw, h, Math.min(4, h))} />
                    ) : <rect key={s} x={x(i) - bw / 2} y={y1} width={bw} height={h} fill={COLOR[s]} />;
                  })}
                  {(days.length <= 14 || i % Math.ceil(days.length / 10) === 0) &&
                    <text x={x(i)} y={H - 6} className="axis" textAnchor="middle">{short(d.date)}</text>}
                </g>
              );
            })}
          </svg>
          {hover !== null && (
            <div className="tip" style={{ left: `${(x(hover) / W) * 100}%`,
              transform: x(hover) > W * 0.7 ? "translateX(calc(-100% - 28px))" : "translateX(28px)" }}>
              <strong>{short(days[hover].date)}</strong>
              {ORDER.map((s) => <div key={s}><i style={{ background: COLOR[s] }} />{s}<b>{days[hover][s]}</b></div>)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function niceStep(max: number): number {
  const raw = max / 4;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
}

function topRounded(x: number, y: number, w: number, h: number, r: number): string {
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}
