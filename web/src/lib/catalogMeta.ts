import type { CatalogModel, LibraryModel, Task } from "../api/types";

export type ModelFamily =
  | "YOLO"
  | "RT-DETR"
  | "Faster R-CNN"
  | "RetinaNet"
  | "FCOS"
  | "SSD"
  | "MobileNet"
  | "EfficientNet"
  | "ResNet"
  | "ConvNeXt"
  | "ViT"
  | "Swin"
  | "RegNet"
  | "ShuffleNet"
  | "DenseNet"
  | "MCU"
  | "Khác";

export const FAMILY_ORDER: ModelFamily[] = [
  "YOLO",
  "RT-DETR",
  "Faster R-CNN",
  "RetinaNet",
  "FCOS",
  "SSD",
  "MobileNet",
  "EfficientNet",
  "ResNet",
  "ConvNeXt",
  "ViT",
  "Swin",
  "RegNet",
  "ShuffleNet",
  "DenseNet",
  "MCU",
  "Khác",
];

export const FAMILY_LABELS: { id: ModelFamily | "all"; label: string }[] = [
  { id: "all", label: "Tất cả họ" },
  ...FAMILY_ORDER.map((id) => ({ id, label: id })),
];

export function modelFamily(id: string): ModelFamily {
  const x = id.toLowerCase();
  if (x.includes("-cls") && (x.includes("yolov8") || x.includes("yolo11"))) {
    return "YOLO";
  }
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
  if (x.startsWith("fasterrcnn")) return "Faster R-CNN";
  if (x.startsWith("retinanet")) return "RetinaNet";
  if (x.startsWith("fcos")) return "FCOS";
  if (x.startsWith("ssd")) return "SSD";
  if (x.includes("mobilenet")) return "MobileNet";
  if (x.includes("efficientnet")) return "EfficientNet";
  if (x.startsWith("resnet")) return "ResNet";
  if (x.includes("convnext")) return "ConvNeXt";
  if (x.startsWith("vit_")) return "ViT";
  if (x.startsWith("swin_")) return "Swin";
  if (x.startsWith("regnet_")) return "RegNet";
  if (x.includes("shufflenet")) return "ShuffleNet";
  if (x.startsWith("densenet")) return "DenseNet";
  if (x.startsWith("mcu-")) return "MCU";
  if (x === "googlenet" || x === "inception_v3" || x === "mnasnet1_0") {
    return "Khác";
  }
  if (x.includes("mobilenet")) return "MobileNet";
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
  family?: ModelFamily,
): ModelSpec {
  return {
    id,
    name,
    task: "detect",
    params,
    size_mb,
    license,
    summary,
    family: family ?? modelFamily(id),
    size,
  };
}

function classify(
  id: string,
  name: string,
  params: string,
  size_mb: number,
  license: string,
  summary: string,
  family?: ModelFamily,
  size?: string,
): ModelSpec {
  return {
    id,
    name,
    task: "classify",
    params,
    size_mb,
    license,
    summary,
    family: family ?? modelFamily(id),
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
  detect(
    "fasterrcnn_mobilenet_v3_large_320_fpn",
    "Faster R-CNN MobileNet V3 320",
    "—",
    28,
    "BSD-3-Clause",
    "Faster R-CNN nhẹ, đầu ra 320px — torchvision.",
  ),
  detect(
    "fasterrcnn_mobilenet_v3_large_fpn",
    "Faster R-CNN MobileNet V3",
    "—",
    42,
    "BSD-3-Clause",
    "Faster R-CNN MobileNet V3 FPN đầy đủ.",
  ),
  detect(
    "fasterrcnn_resnet50_fpn",
    "Faster R-CNN ResNet-50",
    "—",
    98,
    "BSD-3-Clause",
    "Faster R-CNN ResNet-50 FPN baseline.",
  ),
  detect(
    "retinanet_resnet50_fpn",
    "RetinaNet ResNet-50",
    "—",
    95,
    "BSD-3-Clause",
    "RetinaNet một giai đoạn, FPN ResNet-50.",
  ),
  detect(
    "fcos_resnet50_fpn",
    "FCOS ResNet-50",
    "—",
    92,
    "BSD-3-Clause",
    "FCOS anchor-free trên ResNet-50.",
  ),
  detect(
    "ssdlite320_mobilenet_v3_large",
    "SSD Lite 320 MobileNet V3",
    "—",
    14,
    "BSD-3-Clause",
    "SSD Lite 320px — rất nhẹ cho biên.",
  ),
  detect(
    "ssd300_vgg16",
    "SSD300 VGG16",
    "—",
    62,
    "BSD-3-Clause",
    "SSD300 cổ điển với backbone VGG16.",
  ),
];

const YOLO_CLASSIFY: ModelSpec[] = [
  classify(
    "yolov8n-cls",
    "YOLOv8n-cls",
    "2.7M",
    5.5,
    "AGPL-3.0",
    "Ultralytics classify nano.",
    "YOLO",
    "n",
  ),
  classify(
    "yolov8s-cls",
    "YOLOv8s-cls",
    "6.4M",
    13,
    "AGPL-3.0",
    "Ultralytics classify small.",
    "YOLO",
    "s",
  ),
  classify(
    "yolov8m-cls",
    "YOLOv8m-cls",
    "17M",
    34,
    "AGPL-3.0",
    "Ultralytics classify medium.",
    "YOLO",
    "m",
  ),
  classify(
    "yolo11n-cls",
    "YOLO11n-cls",
    "2.9M",
    6,
    "AGPL-3.0",
    "YOLO11 classify nano.",
    "YOLO",
    "n",
  ),
  classify(
    "yolo11s-cls",
    "YOLO11s-cls",
    "7M",
    14,
    "AGPL-3.0",
    "YOLO11 classify small.",
    "YOLO",
    "s",
  ),
  classify(
    "yolo11m-cls",
    "YOLO11m-cls",
    "18M",
    36,
    "AGPL-3.0",
    "YOLO11 classify medium.",
    "YOLO",
    "m",
  ),
];

const CLASSIFY_LEGACY: ModelSpec[] = [
  classify(
    "mobilenet_v3_small",
    "MobileNet V3 Small",
    "2.5M",
    4.8,
    "Apache-2.0",
    "Classify siêu nhẹ cho thiết bị biên.",
  ),
  classify(
    "mobilenet_v3_large",
    "MobileNet V3 Large",
    "5.4M",
    8.2,
    "Apache-2.0",
    "MobileNet lớn hơn, chính xác hơn small.",
  ),
  classify(
    "mobilenet_v2",
    "MobileNet V2",
    "3.4M",
    6.5,
    "Apache-2.0",
    "MobileNet V2 cổ điển, ổn định.",
  ),
  classify(
    "efficientnet_b0",
    "EfficientNet B0",
    "5.3M",
    9,
    "Apache-2.0",
    "EfficientNet B0 — hiệu quả tham số.",
  ),
  classify(
    "efficientnet_v2_s",
    "EfficientNet V2-S",
    "21M",
    28,
    "Apache-2.0",
    "EfficientNet V2 small, train nhanh.",
  ),
  classify(
    "resnet18",
    "ResNet-18",
    "11.7M",
    18,
    "BSD-3-Clause",
    "ResNet-18 baseline classify.",
  ),
  classify(
    "resnet34",
    "ResNet-34",
    "21.8M",
    32,
    "BSD-3-Clause",
    "ResNet-34 sâu hơn ResNet-18.",
  ),
  classify(
    "resnet50",
    "ResNet-50",
    "25.6M",
    38,
    "BSD-3-Clause",
    "ResNet-50 — backbone phổ biến.",
  ),
  classify(
    "convnext_tiny",
    "ConvNeXt Tiny",
    "28.6M",
    42,
    "MIT",
    "ConvNeXt tiny — CNN hiện đại.",
  ),
  classify(
    "convnext_small",
    "ConvNeXt Small",
    "50.2M",
    72,
    "MIT",
    "ConvNeXt small — độ chính xác cao.",
  ),
  classify(
    "squeezenet1_1",
    "SqueezeNet 1.1",
    "1.2M",
    2.4,
    "BSD-3-Clause",
    "SqueezeNet — cực nhẹ cho demo.",
  ),
  classify(
    "densenet121",
    "DenseNet-121",
    "8.0M",
    14,
    "BSD-3-Clause",
    "DenseNet-121 với kết nối dày.",
  ),
];

const CLASSIFY_TORCHVISION: ModelSpec[] = [
  classify("efficientnet_b1", "EfficientNet B1", "7.8M", 12, "Apache-2.0", "EfficientNet B1."),
  classify("efficientnet_b2", "EfficientNet B2", "9.1M", 14, "Apache-2.0", "EfficientNet B2."),
  classify("efficientnet_b3", "EfficientNet B3", "12M", 18, "Apache-2.0", "EfficientNet B3."),
  classify(
    "efficientnet_v2_m",
    "EfficientNet V2-M",
    "54M",
    68,
    "Apache-2.0",
    "EfficientNet V2 medium.",
  ),
  classify("resnet101", "ResNet-101", "44.5M", 65, "BSD-3-Clause", "ResNet-101 classify."),
  classify("resnet152", "ResNet-152", "60.2M", 88, "BSD-3-Clause", "ResNet-152 classify."),
  classify(
    "convnext_base",
    "ConvNeXt Base",
    "89M",
    110,
    "MIT",
    "ConvNeXt base — ImageNet.",
  ),
  classify("vit_b_16", "ViT-B/16", "86M", 105, "Apache-2.0", "Vision Transformer base, patch 16."),
  classify("vit_b_32", "ViT-B/32", "88M", 108, "Apache-2.0", "ViT base patch 32."),
  classify("swin_t", "Swin-T", "28M", 42, "BSD-3-Clause", "Swin Transformer tiny."),
  classify("swin_s", "Swin-S", "50M", 72, "BSD-3-Clause", "Swin Transformer small."),
  classify(
    "regnet_y_400mf",
    "RegNet Y 400MF",
    "4M",
    8,
    "BSD-3-Clause",
    "RegNet Y nhỏ.",
  ),
  classify(
    "regnet_y_800mf",
    "RegNet Y 800MF",
    "6M",
    11,
    "BSD-3-Clause",
    "RegNet Y 800MF.",
  ),
  classify(
    "regnet_y_1_6gf",
    "RegNet Y 1.6GF",
    "11M",
    18,
    "BSD-3-Clause",
    "RegNet Y 1.6 GF.",
  ),
  classify(
    "shufflenet_v2_x1_0",
    "ShuffleNet V2 x1.0",
    "2.3M",
    5,
    "Apache-2.0",
    "ShuffleNet V2 1.0x.",
  ),
  classify("densenet169", "DenseNet-169", "14M", 22, "BSD-3-Clause", "DenseNet-169."),
  classify("densenet201", "DenseNet-201", "20M", 32, "BSD-3-Clause", "DenseNet-201."),
  classify("mnasnet1_0", "MnasNet 1.0", "4.2M", 8, "Apache-2.0", "MnasNet mobile."),
  classify("googlenet", "GoogLeNet", "6.6M", 12, "Apache-2.0", "Inception v1 GoogLeNet."),
  classify(
    "inception_v3",
    "Inception V3",
    "23.9M",
    36,
    "Apache-2.0",
    "Inception V3 classify.",
  ),
];

const CLASSIFY: ModelSpec[] = [
  ...CLASSIFY_LEGACY,
  ...YOLO_CLASSIFY,
  ...CLASSIFY_TORCHVISION,
];

const MCU: ModelSpec[] = [
  classify(
    "mcu-cls-pico",
    "MCU Classify Pico",
    "7K",
    0.03,
    "Apache-2.0",
    "Phân loại rất nhỏ cho vi điều khiển, ảnh 96×96. Xuất ONNX, ảnh RGB từ 0 đến 1.",
    "MCU",
  ),
  classify(
    "mcu-cls-nano",
    "MCU Classify Nano",
    "14K",
    0.06,
    "Apache-2.0",
    "Phân loại nhỏ cho ESP32-S3 hoặc STM32H7, ảnh 96×96. Xuất ONNX, ảnh RGB từ 0 đến 1.",
    "MCU",
  ),
  detect(
    "mcu-det-pico",
    "MCU Detect Pico",
    "4K",
    0.02,
    "Apache-2.0",
    "Phát hiện bằng lưới ô cho vi điều khiển, ảnh 96×96. Xuất ONNX, ảnh RGB từ 0 đến 1.",
    undefined,
    "MCU",
  ),
  detect(
    "mcu-det-nano",
    "MCU Detect Nano",
    "14K",
    0.06,
    "Apache-2.0",
    "Phát hiện lưới cho mạch mạnh hơn, ảnh 160×160. Xuất ONNX, ảnh RGB từ 0 đến 1.",
    undefined,
    "MCU",
  ),
];

const SPEC: ModelSpec[] = [...DETECT, ...CLASSIFY, ...MCU];

const PREVIEW_LIBRARY_EXTRA = new Set([
  "yolov8n-cls",
  "ssdlite320_mobilenet_v3_large",
  "fasterrcnn_mobilenet_v3_large_320_fpn",
  "shufflenet_v2_x1_0",
  "swin_t",
]);

const LEGACY_CLASSIFY_IDS = new Set(CLASSIFY_LEGACY.map((s) => s.id));

function previewShopInstalled(id: string): boolean {
  if (DETECT.some((d) => d.id === id)) return true;
  if (LEGACY_CLASSIFY_IDS.has(id)) return true;
  if (PREVIEW_LIBRARY_EXTRA.has(id)) return true;
  return false;
}

function previewLibraryIncludes(id: string): boolean {
  if (DETECT.some((d) => d.id === id)) return true;
  return PREVIEW_LIBRARY_EXTRA.has(id);
}

/** Xem trước Shop: đủ catalog; chỉ một phần đánh dấu đã cài. */
export function buildPreviewCatalog(): CatalogModel[] {
  return SPEC.map((s) => ({
    id: s.id,
    name: s.name,
    task: s.task,
    params: s.params,
    size_mb: s.size_mb,
    license: s.license,
    summary: s.summary,
    installed: previewShopInstalled(s.id),
    family: s.family,
    size: s.size,
  }));
}

export function buildPreviewLibrary(): LibraryModel[] {
  return SPEC.filter((s) => previewLibraryIncludes(s.id)).map((s) => ({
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