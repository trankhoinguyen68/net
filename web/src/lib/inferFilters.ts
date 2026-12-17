import type { Detection } from "../api/types";

function boxIou(a: Detection, b: Detection): number {
  const ax1 = a.x;
  const ay1 = a.y;
  const ax2 = a.x + a.w;
  const ay2 = a.y + a.h;
  const bx1 = b.x;
  const by1 = b.y;
  const bx2 = b.x + b.w;
  const by2 = b.y + b.h;
  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

export function filterDetections(
  detections: Detection[],
  opts: {
    confidence: number;
    iou: number;
    maxBoxes: number;
    classFilter: string;
  },
): Detection[] {
  const cf = opts.classFilter.trim().toLowerCase();
  let list = detections.filter((d) => d.conf >= opts.confidence);
  if (cf) {
    list = list.filter((d) => d.label.toLowerCase().includes(cf));
  }
  list.sort((a, b) => b.conf - a.conf);
  const kept: Detection[] = [];
  for (const d of list) {
    if (kept.length >= opts.maxBoxes) break;
    const overlaps = kept.some((k) => boxIou(k, d) >= opts.iou);
    if (!overlaps) kept.push(d);
  }
  return kept;
}