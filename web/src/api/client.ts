import type {
  CatalogModel,
  CatalogResponse,
  CreateDatasetBody,
  CreatePackageBody,
  CreateProjectBody,
  CreateRunBody,
  Dataset,
  DatasetDetail,
  DatasetImage,
  DatasetsResponse,
  Health,
  InferResponse,
  LibraryResponse,
  PackageJob,
  Project,
  ProjectsResponse,
  Run,
  RunsResponse,
  Settings,
  UploadImagesResponse,
} from "./types";

function wrapProjects(
  res: ProjectsResponse | Project[],
): ProjectsResponse {
  if (Array.isArray(res)) return { projects: res };
  return res;
}
import { ApiError } from "./types";

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      if (Array.isArray(body?.detail)) {
        message = body.detail.map((e: { msg: string }) => e.msg).join("; ");
      } else if (body?.detail) message = String(body.detail);
      else if (body?.error) message = String(body.error);
    } catch {
      /* ignore */
    }
    throw new ApiError(message, res.status);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/api/health", { signal: AbortSignal.timeout(10000) }),

  catalog: () => request<CatalogResponse>("/api/catalog"),

  downloadCatalog: (id: string) =>
    request<CatalogModel>(`/api/catalog/${encodeURIComponent(id)}/download`, {
      method: "POST",
    }),

  library: () => request<LibraryResponse>("/api/library"),

  projects: () =>
    request<ProjectsResponse | Project[]>("/api/projects").then(wrapProjects),

  createProject: (body: CreateProjectBody) =>
    request<Project>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  datasets: () => request<DatasetsResponse>("/api/datasets"),

  importDataset: ({ name, task }: CreateDatasetBody, file: File) => {
    const form = new FormData();
    form.append("name", name);
    form.append("task", task);
    form.append("file", file);
    return request<Dataset>("/api/datasets", { method: "POST", body: form });
  },

  createDataset: (body: CreateDatasetBody) =>
    request<Dataset>("/api/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  dataset: (id: string) =>
    request<DatasetDetail>(`/api/datasets/${encodeURIComponent(id)}`),

  uploadDatasetImages: (datasetId: string, files: File[]) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    return request<UploadImagesResponse>(
      `/api/datasets/${encodeURIComponent(datasetId)}/images`,
      { method: "POST", body: form },
    );
  },

  datasetImageUrl: (datasetId: string, imageId: string) =>
    `/api/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(imageId)}`,

  putImageLabels: (
    datasetId: string,
    imageId: string,
    labels: DatasetImage["labels"],
  ) =>
    request<DatasetImage>(
      `/api/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(imageId)}/labels`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ labels }),
      },
    ),

  deleteDatasetImage: (datasetId: string, imageId: string) =>
    request<void>(
      `/api/datasets/${encodeURIComponent(datasetId)}/images/${encodeURIComponent(imageId)}`,
      { method: "DELETE" },
    ),

  createPackage: (body: CreatePackageBody) =>
    request<PackageJob>("/api/packages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  package: (id: string) =>
    request<PackageJob>(`/api/packages/${encodeURIComponent(id)}`),

  packageDownloadUrl: (id: string) =>
    `/api/packages/${encodeURIComponent(id)}/download`,

  runs: () => request<RunsResponse>("/api/runs"),

  run: (id: string) => request<Run>(`/api/runs/${encodeURIComponent(id)}`),

  createRun: (body: CreateRunBody) =>
    request<Run>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  infer: (modelId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model_id", modelId);
    // Include candidates down to the interactive sliders' minimum confidence.
    form.append("conf", "0.05");
    form.append("iou", "0.9");
    form.append("max_det", "300");
    return request<InferResponse>("/api/infer", { method: "POST", body: form });
  },

  settings: () => request<Settings>("/api/settings"),
};

export function subscribeRunEvents(
  runId: string,
  handlers: {
    onLog?: (text: string) => void;
    onMetric?: (data: { step: number; loss: number }) => void;
    onStatus?: (data: { status: string }) => void;
    onError?: () => void;
  },
): () => void {
  const es = new EventSource(
    `/api/runs/${encodeURIComponent(runId)}/events`,
  );

  es.addEventListener("log", (e) => {
    handlers.onLog?.(e.data);
  });

  es.addEventListener("metric", (e) => {
    try {
      handlers.onMetric?.(JSON.parse(e.data));
    } catch {
      /* ignore */
    }
  });

  es.addEventListener("status", (e) => {
    try {
      const data = JSON.parse(e.data);
      if (["paused", "done", "error"].includes(data.status)) es.close();
      handlers.onStatus?.(data);
    } catch {
      /* ignore */
    }
  });

  es.onerror = () => {
    handlers.onError?.();
  };

  return () => es.close();
}