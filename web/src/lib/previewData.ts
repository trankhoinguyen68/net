import type {
  CatalogModel,
  Dataset,
  LibraryModel,
  Project,
  Run,
} from "../api/types";

/** Dữ liệu cục bộ chỉ dùng khi engine không phản hồi — không trộn với API thật. */

export const previewCatalog: CatalogModel[] = [
  {
    id: "yolov8n",
    name: "YOLOv8n",
    task: "detect",
    params: "3.2M",
    size_mb: 6.2,
    license: "AGPL-3.0",
    summary:
      "Mô hình YOLO nhỏ gọn cho phát hiện vật thể thời gian thực. Phù hợp thử nhanh trên CPU hoặc GPU.",
    installed: true,
  },
  {
    id: "mobilenet_v3_small",
    name: "MobileNet V3 Small",
    task: "classify",
    params: "2.5M",
    size_mb: 4.8,
    license: "Apache-2.0",
    summary:
      "Phân loại ảnh nhẹ cho thiết bị biên. ImageNet-pretrained, fine-tune nhanh.",
    installed: false,
  },
];

export const previewLibrary: LibraryModel[] = [
  {
    id: "yolov8n",
    name: "YOLOv8n",
    task: "detect",
    source: "shop",
    size_mb: 6.2,
    device_ready: true,
  },
  {
    id: "runs/demo-detect-v1",
    name: "demo-detect-v1",
    task: "detect",
    source: "trained",
    size_mb: 12.4,
    device_ready: true,
  },
];

export const previewDatasets: Dataset[] = [
  {
    id: "sample-detect",
    name: "Sample Detect",
    task: "detect",
    images: 120,
    classes: 4,
    sample: true,
  },
  {
    id: "sample-classify",
    name: "Sample Classify",
    task: "classify",
    images: 200,
    classes: 10,
    sample: true,
  },
];

export const previewProjects: Project[] = [
  {
    id: "preview-p1",
    name: "Giao thông HCM",
    notes: "Dataset camera giao lộ, train YOLO detect xe và người.",
    created_at: "2026-12-10T08:00:00Z",
  },
  {
    id: "preview-p2",
    name: "Phân loại sản phẩm",
    notes: "MobileNet classify kệ hàng.",
    created_at: "2026-12-14T14:30:00Z",
  },
];

export const previewRuns: Run[] = [
  {
    id: "preview-run-1",
    model_id: "yolov8n",
    dataset_id: "sample-detect",
    project_id: "preview-p1",
    preset: "standard",
    status: "done",
    device: "cuda",
    device_name: "NVIDIA RTX 3060",
    epochs: 50,
    batch: 16,
    imgsz: 640,
    lr: 0.001,
    metrics: [
      { step: 40, loss: 0.82 },
      { step: 50, loss: 0.71 },
    ],
    log: "Epoch 50/50 · loss 0.71 · mAP50 0.68\nHoàn tất.",
    created_at: "2026-12-15T10:00:00Z",
  },
  {
    id: "preview-run-2",
    model_id: "mobilenet_v3_small",
    dataset_id: "sample-classify",
    project_id: "preview-p2",
    preset: "fast",
    status: "running",
    device: "cpu",
    device_name: "CPU",
    epochs: 10,
    batch: 32,
    imgsz: 224,
    lr: 0.01,
    metrics: [{ step: 3, loss: 1.42 }],
    log: "Epoch 3/10 đang chạy…\n",
    created_at: "2026-12-17T02:00:00Z",
  },
];

export const previewSettings = {
  token: "net_preview_token_local",
  port: 8787,
  lan_urls: ["http://192.168.1.24:8787", "http://10.0.0.8:8787"],
};

export const previewInferDetect = {
  model_id: "yolov8n",
  task: "detect" as const,
  device: "cpu" as const,
  device_name: "CPU (xem trước)",
  latency_ms: 48,
  detections: [
    { label: "person", conf: 0.91, x: 0.12, y: 0.18, w: 0.22, h: 0.55 },
    { label: "car", conf: 0.87, x: 0.45, y: 0.35, w: 0.38, h: 0.28 },
    { label: "bicycle", conf: 0.62, x: 0.72, y: 0.42, w: 0.15, h: 0.2 },
  ],
  classes: [],
};