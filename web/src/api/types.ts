export type Device = "cpu" | "cuda" | "mps";

export interface Health {
  ok: boolean;
  device: Device;
  device_name: string;
  vram_gb: number | null;
  ram_gb: number;
  backend?: "cpu" | "cuda" | "rocm" | "mps";
  precision?: "fp32" | "fp16" | "bf16";
}

export type Task = "detect" | "classify";

export interface CatalogModel {
  id: string;
  name: string;
  task: Task;
  params: string;
  size_mb: number;
  license: string;
  summary: string;
  installed: boolean;
  trainable?: boolean;
  imgsz?: number;
  /** Họ mô hình từ API (YOLO, MobileNet, …). */
  family?: string;
  /** Cỡ/suffix từ API (n, m, x, small, …). */
  size?: string;
}

export interface CatalogResponse {
  models: CatalogModel[];
}

export type ModelSource = "shop" | "trained";

export interface LibraryModel {
  id: string;
  name: string;
  task: Task;
  source: ModelSource;
  size_mb: number;
  device_ready: boolean;
  trainable?: boolean;
  imgsz?: number;
  arch?: string;
  family?: string;
  size?: string;
}

export interface LibraryResponse {
  models: LibraryModel[];
}

export interface Project {
  id: string;
  name: string;
  notes: string;
  created_at: string;
}

export interface ProjectsResponse {
  projects: Project[];
}

export interface Dataset {
  id: string;
  name: string;
  task: Task;
  images: number;
  classes: number;
  sample: boolean;
}

export interface ClassifyLabel {
  class_name: string;
}

export interface DetectLabel {
  class_name: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export type DatasetImageLabel = ClassifyLabel | DetectLabel;

export interface DatasetImage {
  id: string;
  name: string;
  url?: string;
  labels: DatasetImageLabel[];
}

export interface DatasetDetail {
  id: string;
  name: string;
  task: Task;
  classes: string[];
  images: DatasetImage[];
}

export interface CreateDatasetBody {
  name: string;
  task: Task;
}

export interface UploadImagesResponse {
  images: { id: string; name: string }[];
}

export type PackageFormat = "onnx" | "pt" | "net" | "mcu";
export type PackageStatus = "queued" | "running" | "done" | "error";

export interface PackageJob {
  id: string;
  model_id: string;
  format: PackageFormat;
  status: PackageStatus;
  filename: string;
  size_mb: number;
  error?: string;
}

export interface CreatePackageBody {
  model_id: string;
  format: PackageFormat;
  imgsz: number;
  include_labels: boolean;
}

export interface DatasetsResponse {
  datasets: Dataset[];
}

export type RunPreset = "fast" | "standard" | "custom";
export type RunStatus = "queued" | "running" | "pausing" | "paused" | "done" | "error";

export interface RunMetric {
  step: number;
  loss: number;
  epoch?: number;
  accuracy?: number;
  map50_95?: number;
}

export interface Run {
  id: string;
  model_id: string;
  dataset_id: string;
  project_id: string;
  preset: RunPreset;
  status: RunStatus;
  device: Device;
  device_name: string;
  epochs: number;
  batch: number;
  imgsz: number;
  lr: number;
  metrics: RunMetric[];
  total_steps?: number;
  auto_batch?: boolean;
  pausable?: boolean;
  log: string;
  error?: string;
  created_at: string;
}

export interface RunsResponse {
  runs: Run[];
}

export interface CreateRunBody {
  model_id: string;
  dataset_id: string;
  project_id?: string;
  preset: RunPreset;
  epochs?: number;
  batch?: number;
  imgsz?: number;
  lr?: number;
}

export interface Detection {
  label: string;
  conf: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ClassProb {
  label: string;
  conf: number;
}

export interface InferResponse {
  model_id: string;
  task: Task;
  device: Device;
  device_name: string;
  latency_ms: number;
  detections: Detection[];
  classes: ClassProb[];
}

export interface Settings {
  token: string;
  port: number;
  lan_urls: string[];
}

export interface CreateProjectBody {
  name: string;
  notes?: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}