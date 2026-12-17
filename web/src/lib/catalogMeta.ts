import type { CatalogModel, LibraryModel, Task } from "../api/types";

export type ModelFamily =
  | "YOLO"
  | "RT-DETR"
  | "MobileNet"
  | "EfficientNet"
  | "ResNet"
  | "ConvNeXt"
  | "Khác";

export const FAMILY_ORDER: ModelFamily[] = [
  "YOLO",
  "RT-DETR",
  "MobileNet",
  "EfficientNet",
  "ResNet",
  "ConvNeXt",
  "Khác",
];

export const FAMILY_LABELS: { id: ModelFamily | "all"; label: string }[] = [
  { id: "all", label: "Tất cả họ" },
  { id: "YOLO", label: "YOLO" },
  { id: "RT-DETR", label: "RT-DETR" },
  { id: "MobileNet", label: "MobileNet" },
  { id: "EfficientNet", label: "EfficientNet" },
  { id: "ResNet", label: "ResNet" },
  { id: "ConvNeXt", label: "ConvNeXt" },
  { id: "Khác", label: "Khác" },
];

export function modelFamily(id: string): ModelFamily {
  const x = id.toLowerCase();
  if (
    x.startsWith("yolov5") ||
    x.startsWith("yolov8") ||
    x.startsWith("yolov9") ||
    x.startsWith("yolov10") ||
    x.startsWith("yolo11")
  ) {
    return "YOLO";
  }
  if (x.startsWith("rtdetr")) return "RT-DETR";
  if (x.includes("mobilenet")) return "MobileNet";
  if (x.includes("efficientnet")) return "EfficientNet";
  if (x.startsWith("resnet")) return "ResNet";
  if (x.includes("convnext")) return "ConvNeXt";
  return "Khác";
}

interface ModelSpec {
  id: string;
  name: string;
  task: Task;
  params: string;
  size_mb: number;
  license: string;
  summary: string;
  family: ModelFamily;
  size?: string;
}

function detect(
  id: string,
  name: string,
  params: string,
  size_mb: number,
  license: string,
  summary: string,
  size?: string,
): ModelSpec {
  return {
    id,
    name,
    task: "detect",
    params,
    size_mb,
    license,
    summary,
    family: modelFamily(id),
    size,
  };
}

function yoloSizes(
  prefix: string,
  label: string,
  sizes: { suf: string; params: string; mb: number; size?: string }[],
  license: string,
): ModelSpec[] {
  return sizes.map(({ suf, params, mb, size }) =>
    detect(
      `${prefix}${suf}`,
      `${label}${suf}`,
      params,
      mb,
      license,
      `${label}${suf} — detect ${suf}, tối ưu cho pipeline Nét.`,
      size,
    ),
  );
}

const DETECT: ModelSpec[] = [
  ...yoloSizes(
    "yolov5",
    "YOLOv5",
    [
      { suf: "n", params: "1.9M", mb: 4 },
      { suf: "s", params: "7.2M", mb: 14 },
      { suf: "m", params: "21.2M", mb: 40 },
      { suf: "l", params: "46.5M", mb: 89 },
      { suf: "x", params: "86.7M", mb: 166 },
    ],
    "AGPL-3.0",
  ),
  ...yoloSizes(
    "yolov8",
    "YOLOv8",
    [
      { suf: "n", params: "3.2M", mb: 6 },
      { suf: "s", params: "11.2M", mb: 22 },
      { suf: "m", params: "25.9M", mb: 50 },
      { suf: "l", params: "43.7M", mb: 87 },
      { suf: "x", params: "68.2M", mb: 131 },
    ],
    "AGPL-3.0",
  ),
  ...yoloSizes(
    "yolov9",
    "YOLOv9",
    [
      { suf: "t", params: "2.0M", mb: 5.5 },
      { suf: "s", params: "7.2M", mb: 15 },
      { suf: "m", params: "20.1M", mb: 40 },
      { suf: "c", params: "25.3M", mb: 52 },
      { suf: "e", params: "58.1M", mb: 112 },
    ],
    "GPL-3.0",
  ),
  ...yoloSizes(
    "yolov10",
    "YOLOv10",
    [
      { suf: "n", params: "2.3M", mb: 5.8 },
      { suf: "s", params: "7.2M", mb: 16 },
      { suf: "m", params: "15.4M", mb: 32 },
      { suf: "b", params: "19.1M", mb: 38 },
      { suf: "l", params: "24.4M", mb: 48 },
      { suf: "x", params: "29.5M", mb: 58 },
    ],
    "AGPL-3.0",
  ),
  ...yoloSizes(
    "yolo11",
    "YOLO11",
    [
      { suf: "n", params: "2.6M", mb: 6 },
      { suf: "s", params: "9.4M", mb: 19 },
      { suf: "m", params: "20.1M", mb: 42 },
      { suf: "l", params: "25.3M", mb: 55 },
      { suf: "x", params: "56.9M", mb: 110 },
    ],
    "AGPL-3.0",
  ),
  detect(
    "rtdetr-l",
    "RT-DETR-L",
    "32M",
    76,
    "Apache-2.0",
    "RT-DETR large — transformer detect.",
    "l",
  ),
  detect(
    "rtdetr-x",
    "RT-DETR-X",
    "67M",
    152,
    "Apache-2.0",
    "RT-DETR xlarge — độ chính xác cao nhất dòng RT-DETR.",
    "x",
  ),
];

const CLASSIFY: ModelSpec[] = [
  {
    id: "mobilenet_v3_small",
    name: "MobileNet V3 Small",
    task: "classify",
    params: "2.5M",
    size_mb: 4.8,
    license: "Apache-2.0",
    summary: "Classify siêu nhẹ cho thiết bị biên.",
    family: "MobileNet",
    size: "small",
  },
  {
    id: "mobilenet_v3_large",
    name: "MobileNet V3 Large",
    task: "classify",
    params: "5.4M",
    size_mb: 8.2,
    license: "Apache-2.0",
    summary: "MobileNet lớn hơn, chính xác hơn small.",
    family: "MobileNet",
    size: "large",
  },
  {
    id: "mobilenet_v2",
    name: "MobileNet V2",
    task: "classify",
    params: "3.4M",
    size_mb: 6.5,
    license: "Apache-2.0",
    summary: "MobileNet V2 cổ điển, ổn định.",
    family: "MobileNet",
    size: "small",
  },
  {
    id: "efficientnet_b0",
    name: "EfficientNet B0",
    task: "classify",
    params: "5.3M",
    size_mb: 9,
    license: "Apache-2.0",
    summary: "EfficientNet B0 — hiệu quả tham số.",
    family: "EfficientNet",
    size: "small",
  },
  {
    id: "efficientnet_v2_s",
    name: "EfficientNet V2-S",
    task: "classify",
    params: "21M",
    size_mb: 28,
    license: "Apache-2.0",
    summary: "EfficientNet V2 small, train nhanh.",
    family: "EfficientNet",
    size: "medium",
  },
  {
    id: "resnet18",
    name: "ResNet-18",
    task: "classify",
    params: "11.7M",
    size_mb: 18,
    license: "BSD-3-Clause",
    summary: "ResNet-18 baseline classify.",
    family: "ResNet",
    size: "small",
  },
  {
    id: "resnet34",
    name: "ResNet-34",
    task: "classify",
    params: "21.8M",
    size_mb: 32,
    license: "BSD-3-Clause",
    summary: "ResNet-34 sâu hơn ResNet-18.",
    family: "ResNet",
    size: "medium",
  },
  {
    id: "resnet50",
    name: "ResNet-50",
    task: "classify",
    params: "25.6M",
    size_mb: 38,
    license: "BSD-3-Clause",
    summary: "ResNet-50 — backbone phổ biến.",
    family: "ResNet",
    size: "large",
  },
  {
    id: "convnext_tiny",
    name: "ConvNeXt Tiny",
    task: "classify",
    params: "28.6M",
    size_mb: 42,
    license: "MIT",
    summary: "ConvNeXt tiny — CNN hiện đại.",
    family: "ConvNeXt",
    size: "small",
  },
  {
    id: "convnext_small",
    name: "ConvNeXt Small",
    task: "classify",
    params: "50.2M",
    size_mb: 72,
    license: "MIT",
    summary: "ConvNeXt small — độ chính xác cao.",
    family: "ConvNeXt",
    size: "medium",
  },
  {
    id: "squeezenet1_1",
    name: "SqueezeNet 1.1",
    task: "classify",
    params: "1.2M",
    size_mb: 2.4,
    license: "BSD-3-Clause",
    summary: "SqueezeNet — cực nhẹ cho demo.",
    family: "Khác",
    size: "small",
  },
  {
    id: "densenet121",
    name: "DenseNet-121",
    task: "classify",
    params: "8.0M",
    size_mb: 14,
    license: "BSD-3-Clause",
    summary: "DenseNet-121 với kết nối dày.",
    family: "Khác",
    size: "medium",
  },
];

const SPEC: ModelSpec[] = [...DETECT, ...CLASSIFY];

/** Xem trước: toàn bộ catalog đã cài (đủ n/s/m/l/x). */
export function buildPreviewCatalog(): CatalogModel[] {
  return SPEC.map((s) => ({
    id: s.id,
    name: s.name,
    task: s.task,
    params: s.params,
    size_mb: s.size_mb,
    license: s.license,
    summary: s.summary,
    installed: true,
    family: s.family,
    size: s.size,
  }));
}

export function buildPreviewLibrary(): LibraryModel[] {
  return SPEC.map((s) => ({
    id: s.id,
    name: s.name,
    task: s.task,
    source: "shop" as const,
    size_mb: s.size_mb,
    device_ready: true,
    family: s.family,
    size: s.size,
  }));
}

export function specById(id: string): ModelSpec | undefined {
  return SPEC.find((s) => s.id === id);
}