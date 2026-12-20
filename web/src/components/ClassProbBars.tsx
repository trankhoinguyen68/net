import type { ClassProb } from "../api/types";

export function ClassProbBars({
  classes,
  confidence,
  maxItems = 8,
}: {
  classes: ClassProb[];
  confidence: number;
  maxItems?: number;
}) {
  const list = classes
    .filter((c) => c.conf >= confidence)
    .sort((a, b) => b.conf - a.conf)
    .slice(0, maxItems);

  if (list.length === 0) {
    return <p className="text-sm text-muted">Không có lớp trên ngưỡng.</p>;
  }

  return (
    <ul className="space-y-2">
      {list.map((c) => (
        <li key={c.label}>
          <div className="mb-1 flex justify-between text-xs">
            <span className="truncate pr-2">{c.label}</span>
            <span className="shrink-0 text-accent">
              {(c.conf * 100).toFixed(1)}%
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-[#2a2a2a]">
            <div
              className="h-full rounded-full bg-accent"
              style={{ width: `${Math.min(100, c.conf * 100)}%` }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}