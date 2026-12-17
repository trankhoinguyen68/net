import type { Detection } from "../api/types";

export function DetectionOverlay({
  detections,
  showLabels,
}: {
  detections: Detection[];
  showLabels: boolean;
}) {
  return (
    <svg className="pointer-events-none absolute inset-0 h-full w-full">
      {detections.map((d, i) => {
        const x = d.x * 100;
        const y = d.y * 100;
        const w = d.w * 100;
        const h = d.h * 100;
        return (
          <g key={`${d.label}-${i}`}>
            <rect
              x={`${x}%`}
              y={`${y}%`}
              width={`${w}%`}
              height={`${h}%`}
              fill="none"
              stroke="#3DDC97"
              strokeWidth="2"
            />
            {showLabels ? (
              <text
                x={`${x}%`}
                y={`${Math.max(y - 0.5, 2)}%`}
                fill="#3DDC97"
                fontSize="11"
                fontFamily="system-ui"
              >
                {d.label} {(d.conf * 100).toFixed(0)}%
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}