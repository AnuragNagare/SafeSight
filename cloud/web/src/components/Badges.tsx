import { Review, Severity } from "../api";

const SEV_ICON: Record<Severity, string> = { low: "·", medium: "!", high: "!!", critical: "▲" };

// Severity uses the status colours, always with an icon and a word, never colour alone.
export function SeverityBadge({ s }: { s: Severity }) {
  return <span className={`sev sev-${s}`}><span aria-hidden>{SEV_ICON[s]}</span>{s}</span>;
}

export function ReviewBadge({ r }: { r: Review }) {
  if (r === "true_alarm") return <span className="rev rev-true">✓ true alarm</span>;
  if (r === "false_alarm") return <span className="rev rev-false">✕ false alarm</span>;
  return <span className="rev rev-none">to review</span>;
}
