import { PointerEvent as RPointerEvent, useEffect, useRef, useState } from "react";
import { HeatPoint, Zone } from "../api";

// Draws restricted zones on a camera's preview frame. Coordinates are stored normalised (0..1),
// the same as the site computer's config, so a resolution change does not move a zone.
//   New zone: click points on the image, then click the first point (or press Enter) to close.
//   Edit: drag a corner; click the small mid-edge dot to add a corner; Alt+click a corner to remove it.

interface Props {
  image: string | null;
  zones: Zone[];
  selected: number | null;
  drawing: boolean;
  editable: boolean;
  heat: HeatPoint[] | null;
  onChange: (zones: Zone[]) => void;
  onSelect: (i: number | null) => void;
  onDrawingDone: () => void;
}

const ZONE = "#f5b301";

export default function ZoneEditor(p: Props) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [size, setSize] = useState({ w: 960, h: 540 });
  const [draft, setDraft] = useState<[number, number][]>([]);
  const [drag, setDrag] = useState<{ zone: number; pt: number } | null>(null);
  const [hoverPt, setHoverPt] = useState<[number, number] | null>(null);

  useEffect(() => { if (!p.drawing) setDraft([]); }, [p.drawing]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!p.drawing) return;
      if (e.key === "Escape") { setDraft([]); p.onDrawingDone(); }
      if (e.key === "Enter" && draft.length >= 3) finish(draft);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  function norm(e: { clientX: number; clientY: number }): [number, number] {
    const r = svgRef.current!.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
    return [Math.round(x * 10000) / 10000, Math.round(y * 10000) / 10000];
  }

  function finish(points: [number, number][]) {
    const used = new Set(p.zones.map((z) => z.name));
    let n = p.zones.length + 1;
    while (used.has(`Zone ${n}`)) n++;
    p.onChange([...p.zones, { name: `Zone ${n}`, polygon: points, kind: "restricted" }]);
    p.onSelect(p.zones.length);
    setDraft([]);
    p.onDrawingDone();
  }

  function onBgClick(e: RPointerEvent) {
    if (!p.editable) return;
    if (p.drawing) {
      const pt = norm(e);
      if (draft.length >= 3) {                       // closing click near the first point?
        const [fx, fy] = draft[0];
        if (Math.hypot((pt[0] - fx) * size.w, (pt[1] - fy) * size.h) < 14) { finish(draft); return; }
      }
      setDraft([...draft, pt]);
    } else {
      p.onSelect(null);
    }
  }

  function movePoint(e: RPointerEvent) {
    if (p.drawing) setHoverPt(norm(e));
    if (!drag) return;
    const pt = norm(e);
    const zones = p.zones.map((z, i) => i !== drag.zone ? z :
      { ...z, polygon: z.polygon.map((q, j) => (j === drag.pt ? pt : q)) as [number, number][] });
    p.onChange(zones);
  }

  function cornerDown(e: RPointerEvent, zi: number, pi: number) {
    if (!p.editable) return;
    e.stopPropagation();
    if (e.altKey) {                                  // remove a corner (keep at least 3)
      const z = p.zones[zi];
      if (z.polygon.length > 3) {
        p.onChange(p.zones.map((q, i) => i !== zi ? q : { ...q, polygon: q.polygon.filter((_, j) => j !== pi) }));
      }
      return;
    }
    (e.target as Element).setPointerCapture(e.pointerId);
    p.onSelect(zi);
    setDrag({ zone: zi, pt: pi });
  }

  function addCorner(e: RPointerEvent, zi: number, after: number) {
    e.stopPropagation();
    const z = p.zones[zi];
    const a = z.polygon[after], b = z.polygon[(after + 1) % z.polygon.length];
    const mid: [number, number] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const poly = [...z.polygon.slice(0, after + 1), mid, ...z.polygon.slice(after + 1)];
    p.onChange(p.zones.map((q, i) => (i === zi ? { ...q, polygon: poly } : q)));
    (e.target as Element).setPointerCapture(e.pointerId);
    setDrag({ zone: zi, pt: after + 1 });
  }

  const px = (q: [number, number]) => `${q[0] * size.w},${q[1] * size.h}`;
  const r = Math.max(5, size.w / 160);

  return (
    <div className={`zone-editor ${p.drawing ? "drawing" : ""}`}>
      {p.image ? <img src={p.image} alt="camera preview" onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
        : <div className="no-preview">No preview yet. The site computer sends one every 10 minutes once it is connected.</div>}
      {p.heat && <HeatLayer points={p.heat} w={size.w} h={size.h} />}
      <svg ref={svgRef} viewBox={`0 0 ${size.w} ${size.h}`} onPointerDown={onBgClick} onPointerMove={movePoint}
        onPointerUp={() => setDrag(null)} role="img" aria-label="zones on the camera image">
        {p.zones.map((z, zi) => (
          <g key={zi} className={zi === p.selected ? "zone sel" : "zone"}>
            <polygon points={z.polygon.map(px).join(" ")} fill={ZONE} fillOpacity={zi === p.selected ? 0.28 : 0.16}
              stroke={ZONE} strokeWidth={size.w / 400} onPointerDown={(e) => { e.stopPropagation(); p.onSelect(zi); }} />
            <text x={z.polygon[0][0] * size.w + 6} y={z.polygon[0][1] * size.h + size.w / 50} className="zone-label"
              style={{ fontSize: size.w / 60 }}>{z.name}</text>
            {zi === p.selected && p.editable && !p.drawing && <>
              {z.polygon.map((q, pi) => {
                const nx = z.polygon[(pi + 1) % z.polygon.length];
                return <circle key={`m${pi}`} cx={(q[0] + nx[0]) / 2 * size.w} cy={(q[1] + nx[1]) / 2 * size.h} r={r * 0.6}
                  className="mid" onPointerDown={(e) => addCorner(e, zi, pi)} />;
              })}
              {z.polygon.map((q, pi) => <circle key={pi} cx={q[0] * size.w} cy={q[1] * size.h} r={r}
                className="corner" onPointerDown={(e) => cornerDown(e, zi, pi)} />)}
            </>}
          </g>
        ))}
        {p.drawing && draft.length > 0 && <>
          <polyline points={[...draft, ...(hoverPt ? [hoverPt] : [])].map(px).join(" ")} fill="none" stroke={ZONE}
            strokeWidth={size.w / 400} strokeDasharray={`${size.w / 120}`} />
          {draft.map((q, i) => <circle key={i} cx={q[0] * size.w} cy={q[1] * size.h} r={i === 0 && draft.length >= 3 ? r * 1.4 : r}
            className={i === 0 && draft.length >= 3 ? "corner first" : "corner"} />)}
        </>}
      </svg>
    </div>
  );
}

// Event density: one hue (red-orange), more opaque where more events happened.
function HeatLayer({ points, w, h }: { points: HeatPoint[]; w: number; h: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const W = 320, H = Math.round((320 * h) / w);
    cv.width = W; cv.height = H;
    const ctx = cv.getContext("2d")!;
    ctx.clearRect(0, 0, W, H);
    const acc = new Float32Array(W * H);
    const rad = Math.max(6, W / 30);
    for (const p of points) {
      const cx = p.x * W, cy = p.y * H;
      for (let y = Math.max(0, Math.floor(cy - rad * 3)); y < Math.min(H, cy + rad * 3); y++)
        for (let x = Math.max(0, Math.floor(cx - rad * 3)); x < Math.min(W, cx + rad * 3); x++)
          acc[y * W + x] += Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * rad * rad));
    }
    let max = 0;
    for (const v of acc) max = Math.max(max, v);
    if (!max) return;
    const img = ctx.createImageData(W, H);
    for (let i = 0; i < acc.length; i++) {
      const t = acc[i] / max;
      img.data[i * 4] = 220; img.data[i * 4 + 1] = 60; img.data[i * 4 + 2] = 40;
      img.data[i * 4 + 3] = t < 0.04 ? 0 : Math.round(40 + 190 * t);
    }
    ctx.putImageData(img, 0, 0);
  }, [points, w, h]);
  return <canvas ref={ref} className="heat" aria-hidden />;
}
