import type { CatalogModel, LibraryModel } from "../api/types";
import type { ModelFamily } from "./catalogMeta";
import { FAMILY_ORDER, modelFamily } from "./catalogMeta";

export type SizeTier = "small" | "medium" | "large" | "xlarge";

export const SIZE_FILTER_OPTIONS: { id: SizeTier | "all"; label: string }[] =
  [
    { id: "all", label: "Mọi cỡ" },
    { id: "small", label: "Nhỏ" },
    { id: "medium", label: "Vừa" },
    { id: "large", label: "Lớn" },
    { id: "xlarge", label: "Siêu lớn" },
  ];

export const SIZE_TIER_VI: Record<SizeTier, string> = {
  small: "Nhỏ",
  medium: "Vừa",
  large: "Lớn",
  xlarge: "Siêu lớn",
};

const SMALL_KEYS = new Set(["n", "s", "t"]);
const MEDIUM_KEYS = new Set(["m", "b"]);
const LARGE_KEYS = new Set(["l", "c"]);
const XLARGE_KEYS = new Set(["x", "e"]);

export function sizeKeyFromId(id: string): string | null {
  const lower = id.toLowerCase();
  if (lower.startsWith("rtdetr-")) {
    return lower.slice("rtdetr-".length) || null;
  }
  const cls = lower.match(/^(yolov\d+|yolo\d+)([a-z]+)-cls$/);
  if (cls) return cls[2] ?? null;
  const m = lower.match(/(\d+)([a-z]+)$/);
  return m?.[2] ?? null;
}

/** Chỉ thang YOLO detect / RT-DETR / YOLO-cls hiển thị huy hiệu cỡ. */
export function showSizeBadge(
  model: Pick<CatalogModel, "id" | "task" | "size" | "family">,
): boolean {
  const id = model.id.toLowerCase();
  if (id.includes("-cls") && (id.includes("yolo"))) return true;
  if (model.task === "detect") {
    const f = model.family ?? modelFamily(model.id);
    return f === "YOLO" || f === "RT-DETR";
  }
  return false;
}

export function tierFromSizeKey(key: string | null): SizeTier | null {
  if (!key) return null;
  if (SMALL_KEYS.has(key)) return "small";
  if (MEDIUM_KEYS.has(key)) return "medium";
  if (LARGE_KEYS.has(key)) return "large";
  if (XLARGE_KEYS.has(key)) return "xlarge";
  return null;
}

const API_SIZE_MAP: Record<string, SizeTier> = {
  small: "small",
  nano: "small",
  n: "small",
  tiny: "small",
  t: "small",
  s: "small",
  medium: "medium",
  m: "medium",
  b: "medium",
  large: "large",
  l: "large",
  c: "large",
  xlarge: "xlarge",
  x: "xlarge",
  e: "xlarge",
  nhỏ: "small",
  vừa: "medium",
  lớn: "large",
  "siêu lớn": "xlarge",
};

export function resolveSizeTier(
  model: Pick<CatalogModel, "id" | "task" | "size" | "family">,
): SizeTier | null {
  if (!showSizeBadge(model)) return null;
  if (model.size) {
    const k = model.size.toLowerCase().trim();
    if (API_SIZE_MAP[k]) return API_SIZE_MAP[k];
  }
  return tierFromSizeKey(sizeKeyFromId(model.id));
}

export function resolveFamily(
  model: Pick<CatalogModel, "id" | "family"> | LibraryModel,
): ModelFamily {
  if (model.family) {
    const f = model.family as ModelFamily;
    if ((FAMILY_ORDER as string[]).includes(f)) return f;
  }
  return modelFamily(model.id);
}

export function modelBadgeSize(
  model: Pick<CatalogModel, "id" | "task" | "size">,
): string | null {
  const tier = resolveSizeTier(model);
  return tier ? SIZE_TIER_VI[tier] : null;
}

export function asCatalogShape(m: LibraryModel): CatalogModel {
  return {
    id: m.id,
    name: m.name,
    task: m.task,
    params: "",
    size_mb: m.size_mb,
    license: "",
    summary: "",
    installed: true,
    family: m.family,
    size: m.size,
  };
}