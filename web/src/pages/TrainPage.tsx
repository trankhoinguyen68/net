import { Pause, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { CreateRunBody, Run, RunPreset } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import {
  Button, Card, CardHeader, EmptyState, ErrorBanner, Input, LoadingBlock, PageHeader, Pill, Select,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import { usePrefs } from "../lib/preferences";
import { previewDatasets, previewLibrary, previewProjects, previewRuns } from "../lib/previewData";

const tabs = { config: "Cấu hình", running: "Tiến độ", history: "Lịch sử" };
const presets = { fast: "Nhanh", standard: "Chuẩn", custom: "Tùy chỉnh" };
const statuses: Record<string, string> = {
  queued: "Hàng đợi", running: "Đang chạy", pausing: "Đang lưu checkpoint",
  paused: "Tạm dừng", done: "Hoàn tất", error: "Lỗi",
};
const pending = (run: Run) => ["queued", "running", "pausing"].includes(run.status);
type Plan = Pick<Run, "epochs" | "batch" | "imgsz" | "lr" | "device_name" | "device"> & {
  runner: string; samples: number; total_steps: number; auto_batch: boolean; pausable: boolean;
};
type ProgressRun = Run & Partial<Pick<Plan, "pausable" | "total_steps">>;

async function post<T>(path: string, body?: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/runs/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body, signal,
  });
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(Array.isArray(detail) ? detail.map(e => e.msg).join("; ") : detail || response.statusText);
  }
  return data;
}

function usePreview(body: string) {
  const [result, setResult] = useState<{ key: string; plan?: Plan; error?: string }>();
  useEffect(() => {
    if (!body) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      post<Plan>("preview", body, controller.signal).then(plan => setResult({ key: body, plan })).catch(err => {
        if (!controller.signal.aborted) setResult({ key: body, error: err.message });
      });
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [body]);
  return result?.key === body ? result : undefined;
}

export function TrainPage() {
  const [search] = useSearchParams();
  const [tab, setTab] = useState(search.get("tab") || "config");
  const { engineUp } = useEngineMode();
  const { prefs } = usePrefs();
  const lib = useAsync(api.library, [engineUp, tab], engineUp && tab === "config");
  const ds = useAsync(api.datasets, [engineUp, tab], engineUp && tab === "config");
  const projects = useAsync(api.projects, [engineUp], engineUp);
  const history = useAsync(api.runs, [engineUp, tab], engineUp && tab !== "config");
  const [modelId, setModelId] = useState(search.get("model") || "");
  const [datasetId, setDatasetId] = useState(search.get("dataset") || "");
  const [projectId, setProjectId] = useState("");
  const [preset, setPreset] = useState<RunPreset>(search.get("advanced") === "1" ? "custom" : prefs.trainDefaultPreset);
  const [values, setValues] = useState({ epochs: "10", batch: "", imgsz: "320", lr: "0.001" });
  const [selected, setSelected] = useState<Run | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const models = (engineUp ? lib.data?.models ?? [] : previewLibrary)
    .filter(m => m.device_ready && m.trainable !== false);
  const datasets = engineUp ? ds.data?.datasets ?? [] : previewDatasets;
  const requested = datasets.find(d => d.id === datasetId);
  const model = models.find(m => m.id === modelId) ??
    models.find(m => m.task === requested?.task) ?? models[0];
  const choices = datasets.filter(d => d.task === model?.task);
  const dataset = choices.find(d => d.id === datasetId) ?? choices[0];
  const fixedSize = model?.family === "mcu" || /^(mcu-|vit_)/.test(model?.arch ?? "");
  const body: CreateRunBody = {
    model_id: model?.id, dataset_id: dataset?.id, preset, project_id: projectId,
    ...(preset === "custom" && {
      epochs: Number(values.epochs), lr: Number(values.lr),
      batch: values.batch.trim() ? Number(values.batch) : undefined,
      imgsz: fixedSize ? undefined : Number(values.imgsz),
    }),
  };
  const invalid = Object.values(body).some(v => typeof v === "number" && !Number.isFinite(v));
  const preview = usePreview(engineUp && tab === "config" && model && dataset && !invalid ? JSON.stringify(body) : "");
  const plan = preview?.plan;
  const runs = engineUp ? history.data?.runs ?? [] : previewRuns;
  const active: ProgressRun = selected ?? runs.find(pending) ?? runs.find(r => r.status === "paused") ?? runs[0];
  const polling = engineUp && tab === "running" && active && pending(active);
  const runId = active?.id;
  const [pollError, setPollError] = useState("");
  useEffect(() => {
    setPollError("");
    if (!polling || busy || !runId) return;
    let cancelled = false;
    let timer: number;
    async function update(id: string) {
      try {
        const run = await api.run(id);
        if (!cancelled) { setSelected(run); setPollError(""); }
      } catch (e) {
        if (!cancelled) setPollError(String(e));
      }
      if (!cancelled) timer = window.setTimeout(() => update(id), 900);
    }
    void update(runId);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [runId, polling, busy]);

  async function change(action: () => Promise<Run>) {
    setBusy(true);
    setError("");
    try {
      setSelected(await action());
      setTab("running");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  }
  const configError = lib.error || ds.error || projects.error;
  const fields = { epochs: "Epoch", batch: "Batch (trống = tự động)", imgsz: "Ảnh (px)", lr: "Tốc độ học (lr)" };
  return (
    <div>
      <PageHeader title="Train" subtitle="Huấn luyện và theo dõi mô hình thị giác."
        action={!engineUp && <PreviewBadge />} />
      <div className="mb-6 flex gap-6 border-b border-border">
        {Object.entries(tabs).map(([id, title]) => (
          <button key={id} onClick={() => { setTab(id); setError(""); }}
            className={`border-b-2 pb-2 text-sm ${tab === id ? "border-accent text-white" : "border-transparent text-muted"}`}>
            {title}
          </button>
        ))}
      </div>
      {error && <ErrorBanner message={error} />}
      {engineUp && (tab === "config" ? configError : history.error) &&
        <ErrorBanner message={(tab === "config" ? configError : history.error)!} />}
      {tab === "config" && (
        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_300px]">
          {engineUp && (lib.loading || ds.loading) ? <LoadingBlock /> :
            !model ? <EmptyState message="Chưa có mô hình hỗ trợ train trong thư viện."
              action={<Link to="/shop" className="text-accent">Mở Shop</Link>} /> :
            <div className="space-y-4">
              <Card>
                <CardHeader title="Dữ liệu huấn luyện" subtitle="Chỉ hiện mô hình hỗ trợ train và dataset cùng nhiệm vụ." />
                <div className="space-y-4 p-5">
                  <Field title="Mô hình"><Select value={model.id} onChange={setModelId}
                    options={models.map(m => ({ value: m.id, label: `${m.name} · ${m.task}` }))} /></Field>
                  {dataset ? <Field title="Dataset"><Select value={dataset.id} onChange={setDatasetId}
                    options={choices.map(d => ({ value: d.id, label: `${d.name} · ${d.images} ảnh · ${d.classes} lớp` }))} /></Field>
                    : <p className="text-sm text-muted">Chưa có dataset {model.task}.</p>}
                  <Field title="Dự án"><Select value={projectId} onChange={setProjectId}
                    options={[{ value: "", label: "Không gắn dự án" },
                      ...(engineUp ? projects.data?.projects ?? [] : previewProjects).map(p => ({ value: p.id, label: p.name }))]} /></Field>
                </div>
              </Card>
              <Card>
                <CardHeader title="Tham số" />
                <div className="space-y-4 p-5">
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(presets).map(([key, label]) => (
                      <Button key={key} variant={preset === key ? "primary" : "secondary"}
                        onClick={() => setPreset(key as RunPreset)}>{label}</Button>
                    ))}
                  </div>
                  {preset === "custom" && <div className="grid grid-cols-2 gap-3">
                    {(Object.keys(fields) as (keyof typeof fields)[]).map(key =>
                      key === "imgsz" && fixedSize ? null :
                        <Field key={key} title={fields[key]}><Input value={values[key]}
                          onChange={value => setValues({ ...values, [key]: value })} /></Field>)}
                  </div>}
                  {fixedSize && <p className="text-xs text-muted">Kích thước ảnh cố định theo kiến trúc.</p>}
                </div>
              </Card>
            </div>}
          <Card>
            <CardHeader title="Xem trước lần chạy" subtitle={model?.name} />
            <div className="space-y-4 p-4 text-sm">
              {plan ? <>
                <dl className="space-y-3">
                  {Object.entries({
                    Dataset: dataset.name, "Ảnh train": plan.samples, Epoch: plan.epochs,
                    Batch: `${plan.batch}${plan.auto_batch ? " · tự động" : ""}`,
                    "Ảnh (px)": `${plan.imgsz} × ${plan.imgsz}`, lr: plan.lr,
                    "Số bước": plan.total_steps, "Thiết bị": `${plan.device_name} · ${plan.device}`,
                  }).map(([name, value]) => <div className="flex justify-between gap-3" key={name}>
                    <dt className="shrink-0 text-muted">{name}</dt><dd className="break-words text-right">{value}</dd>
                  </div>)}
                </dl>
                <p className="text-xs text-muted">{plan.runner} · {plan.pausable ? "Có thể tạm dừng sau mỗi batch" : "Không hỗ trợ tạm dừng"}</p>
                {preset === "fast" && (
                  <p className="text-xs text-muted">Nhanh chỉ chạy 1 epoch để thử quy trình. Mô hình có thể dự đoán sai ngay cả trên ảnh mẫu.</p>
                )}
              </> : <p className="text-muted">{!engineUp ? "Cần kết nối engine để xem thông số thực tế." :
                invalid ? "Hãy nhập giá trị số hợp lệ." : preview?.error ?? (dataset ? "Đang kiểm tra…" : "Chọn mô hình và dataset.")}</p>}
              <Button variant="primary" className="w-full" disabled={!plan || busy}
                onClick={() => change(() => api.createRun(body))}><Play size={16} /> Bắt đầu train</Button>
            </div>
          </Card>
        </div>
      )}
      {tab === "running" && (active ? <>
        {pollError && <ErrorBanner message={pollError} />}
        <Progress run={active} />
        {engineUp && active.pausable && (["running", "queued", "paused"].includes(active.status)) &&
          <Button disabled={busy} onClick={() => change(() => post<Run>(
            `${encodeURIComponent(active.id)}/${active.status === "paused" ? "resume" : "pause"}`))}>
            {active.status === "paused" ? <><Play size={16} /> Tiếp tục</> : <><Pause size={16} /> Tạm dừng</>}
          </Button>}
      </> : history.loading ? <LoadingBlock /> : <EmptyState message="Chưa có lần chạy." />)}
      {tab === "history" && <Card>
        {history.loading ? <LoadingBlock /> : !runs.length ? <EmptyState message="Chưa có lần train nào." /> :
          runs.map(r => <div key={r.id} className="flex flex-wrap items-center justify-between gap-3 border-b border-border p-4 text-sm">
            <button className="text-left hover:text-accent" onClick={() => { setSelected(r); setTab("running"); }}>
              {r.model_id} · {r.dataset_id}
              <div className="mt-1 text-xs text-muted">{new Date(r.created_at).toLocaleString("vi-VN")} · {r.device_name}</div>
            </button>
            <Pill>{statuses[r.status]}</Pill>
            {engineUp && r.status === "done" && (
              <div className="flex gap-4 text-accent">
                <Link to={`/?model=trained-${encodeURIComponent(r.id)}`}>Thử với ảnh</Link>
                <Link to={`/package?model=trained-${encodeURIComponent(r.id)}`}>Đóng gói</Link>
              </div>
            )}
          </div>)}
      </Card>}
    </div>
  );
}

function Field({ title, children }: { title: string; children: React.ReactNode }) {
  return <label className="block space-y-1 text-xs text-muted"><span>{title}</span>{children}</label>;
}

function Progress({ run }: { run: ProgressRun }) {
  const last: (Run["metrics"][number] & { epoch?: number }) | undefined = run.metrics.at(-1);
  const score = run.metrics.reduce<number | undefined>((prev, m) => m.map50_95 ?? prev, undefined);
  const metrics = run.metrics.slice(-200);
  const max = Math.max(0.000001, ...metrics.map(m => m.loss));
  const points = metrics.map((m, i) =>
    `${4 + i * 392 / Math.max(1, metrics.length - 1)},${116 - m.loss / max * 112}`);
  return <div className="mb-4 grid gap-4 lg:grid-cols-2">
    <Card className="min-w-0 space-y-4 p-5 text-sm">
      <div className="flex flex-wrap items-center gap-2"><Pill>{statuses[run.status]}</Pill>{run.device_name}</div>
      <div className="break-words">{run.model_id} · {run.dataset_id}</div>
      {run.status === "done" && (
        <div className="flex gap-5 font-medium text-accent">
          <Link to={`/?model=trained-${encodeURIComponent(run.id)}`}>Thử với ảnh →</Link>
          <Link to={`/package?model=trained-${encodeURIComponent(run.id)}`}>Đóng gói →</Link>
        </div>
      )}
      {run.error && <ErrorBanner message={run.error} />}
      <p>Epoch {last?.epoch ?? "—"}/{run.epochs} · Bước {last?.step ?? 0}/{run.total_steps ?? "—"} · Batch {run.batch} · {run.imgsz}px</p>
      {run.total_steps && <progress aria-label="Tiến độ" className="h-2 w-full accent-accent" max={run.total_steps} value={last?.step ?? 0} />}
      {last && <>
        <p>Loss {last.loss.toFixed(4)}
          {last.accuracy != null && ` · Accuracy (batch train) ${(last.accuracy * 100).toFixed(1)}%`}
          {score != null && ` · mAP50–95 (val) ${(score * 100).toFixed(1)}%`}</p>
        <svg role="img" aria-label="Loss theo bước" viewBox="0 0 400 120" className="w-full rounded border border-border text-accent">
          <polyline points={points.join(" ")} fill="none" stroke="currentColor" strokeWidth="2" />
          <circle cx={points.at(-1)?.split(",")[0]} cy={points.at(-1)?.split(",")[1]} r="3" fill="currentColor" />
        </svg>
        <p className="text-xs text-muted">Loss 0 – {max.toFixed(4)} · Bước {metrics[0].step} – {last.step}</p>
      </>}
    </Card>
    <Card className="min-w-0"><CardHeader title="Nhật ký" />
      <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words p-4 text-xs text-muted">{run.log}</pre>
    </Card>
  </div>;
}
