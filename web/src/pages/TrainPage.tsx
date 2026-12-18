import { Box, Database, Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, subscribeRunEvents } from "../api/client";
import type { Run, RunPreset } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";

function isPreviewRunId(id: string) {
  return id.startsWith("preview-");
}
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  CardHeader,
  EmptyState,
  ErrorBanner,
  Input,
  LoadingBlock,
  PageHeader,
  Pill,
  Select,
  Toggle,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useDensity } from "../hooks/useDensity";
import { useEngineMode } from "../hooks/useEngineMode";
import { usePrefs } from "../lib/preferences";
import {
  previewDatasets,
  previewLibrary,
  previewProjects,
  previewRuns,
} from "../lib/previewData";

type Tab = "config" | "running" | "history";

const presetOptions: { value: RunPreset; label: string }[] = [
  { value: "fast", label: "Nhanh" },
  { value: "standard", label: "Chuẩn" },
  { value: "custom", label: "Tùy chỉnh" },
];

const statusVi: Record<string, string> = {
  queued: "Hàng đợi",
  running: "Đang chạy",
  done: "Hoàn tất",
  error: "Lỗi",
};

const devicePrefLabel: Record<string, string> = {
  auto: "Tự động",
  cuda: "CUDA",
  mps: "MPS",
  cpu: "CPU",
};

export function TrainPage() {
  const [search] = useSearchParams();
  const initialTab = (search.get("tab") as Tab) || "config";
  const [tab, setTab] = useState<Tab>(initialTab);
  const { engineUp, health, engineDown } = useEngineMode();
  const { prefs } = usePrefs();
  const density = useDensity();
  const isPreview = !engineUp;

  const lib = useAsync(() => api.library(), [], engineUp);
  const ds = useAsync(() => api.datasets(), [], engineUp);
  const proj = useAsync(() => api.projects(), [], engineUp);
  const runsQ = useAsync(
    () => api.runs(),
    [],
    engineUp && (tab === "history" || tab === "running"),
  );

  const [advanced, setAdvanced] = useState(
    search.get("advanced") === "1",
  );
  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [projectId, setProjectId] = useState("");
  const [preset, setPreset] = useState<RunPreset>(
    prefs.trainDefaultPreset,
  );
  const [epochs, setEpochs] = useState("10");
  const [batch, setBatch] = useState("16");
  const [imgsz, setImgsz] = useState("640");
  const [lr, setLr] = useState("0.001");
  const [optimizer, setOptimizer] = useState("AdamW");
  const [warmupEpochs, setWarmupEpochs] = useState("3");
  const [mosaic, setMosaic] = useState(true);
  const [flipH, setFlipH] = useState(true);
  const [rotateDeg, setRotateDeg] = useState("10");
  const [freezeBackbone, setFreezeBackbone] = useState(false);
  const [patience, setPatience] = useState("50");
  const [seed, setSeed] = useState("42");

  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [activeRun, setActiveRun] = useState<Run | null>(null);
  const [liveLog, setLiveLog] = useState("");
  const [liveMetrics, setLiveMetrics] = useState<
    { step: number; loss: number }[]
  >([]);

  const libraryModels = isPreview
    ? previewLibrary
    : (lib.data?.models ?? []);
  const datasets = isPreview ? previewDatasets : (ds.data?.datasets ?? []);
  const projects = isPreview ? previewProjects : (proj.data?.projects ?? []);
  const runs = isPreview
    ? previewRuns
    : (runsQ.data?.runs ?? []);

  const pickModel = modelId || libraryModels[0]?.id || "";
  const selectedModel = libraryModels.find((m) => m.id === pickModel);
  const datasetChoices = useMemo(
    () =>
      selectedModel
        ? datasets.filter((d) => d.task === selectedModel.task)
        : datasets,
    [datasets, selectedModel],
  );
  const pickDataset =
    datasetChoices.find((d) => d.id === datasetId)?.id ||
    datasetChoices[0]?.id ||
    "";

  const preview = useMemo(() => {
    const model = libraryModels.find((m) => m.id === pickModel);
    const dataset = datasets.find((d) => d.id === pickDataset);
    return {
      modelName: model?.name ?? "—",
      datasetName: dataset?.name ?? "—",
      device:
        prefs.devicePref === "auto"
          ? (health?.device_name ?? devicePrefLabel.auto)
          : devicePrefLabel[prefs.devicePref],
      hardware:
        prefs.devicePref === "auto"
          ? (health?.device ?? "auto")
          : prefs.devicePref,
      vram: health?.vram_gb,
    };
  }, [libraryModels, datasets, pickModel, pickDataset, health, prefs.devicePref]);

  useEffect(() => {
    if (!activeRun?.id || isPreview) return;
    return subscribeRunEvents(activeRun.id, {
      onLog: (text) => setLiveLog((prev) => prev + text),
      onMetric: (m) => setLiveMetrics((prev) => [...prev, m].slice(-200)),
      onStatus: () => {
        void api.run(activeRun.id).then(setActiveRun).catch(() => {});
      },
    });
  }, [activeRun?.id, isPreview]);

  const startRun = async () => {
    if (!pickModel || !pickDataset) return;
    if (isPreview) {
      setStartError("Engine chưa chạy — chỉ xem trước cấu hình.");
      return;
    }
    setStarting(true);
    setStartError(null);
    setLiveLog("");
    setLiveMetrics([]);
    try {
      const body = {
        model_id: pickModel,
        dataset_id: pickDataset,
        preset,
        ...(projectId ? { project_id: projectId } : {}),
        ...(preset === "custom"
          ? {
              epochs: Number(epochs),
              batch: Number(batch),
              imgsz: Number(imgsz),
              lr: Number(lr),
            }
          : {}),
      };
      const run = await api.createRun(body);
      setActiveRun(run);
      setTab("running");
    } catch (e) {
      setStartError(e instanceof Error ? e.message : "Không thể bắt đầu train");
    } finally {
      setStarting(false);
    }
  };

  const tabs: { id: Tab; label: string }[] = [
    { id: "config", label: "Cấu hình" },
    { id: "running", label: "Đang chạy" },
    { id: "history", label: "Lịch sử" },
  ];

  const loadError =
    engineUp && (lib.error || ds.error || (tab === "history" && runsQ.error));

  const loadingConfig =
    engineUp && (lib.loading || ds.loading);

  return (
    <div>
      <PageHeader
        title="Train"
        subtitle="Cấu hình và bắt đầu huấn luyện mô hình thị giác."
        action={isPreview ? <PreviewBadge /> : null}
      />

      <div className={`mb-6 flex gap-6 border-b border-border`}>
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`border-b-2 pb-2 text-sm transition-colors focus-visible:outline focus-visible:outline-accent/50 ${
              tab === t.id
                ? "border-accent text-white"
                : "border-transparent text-muted hover:text-white"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {loadError ? <ErrorBanner message={loadError} /> : null}
      {startError ? <ErrorBanner message={startError} /> : null}

      {tab === "config" && (
        <div className="flex gap-6">
          <div className={`min-w-0 flex-1 ${density.stack}`}>
            {loadingConfig ? (
              <LoadingBlock />
            ) : libraryModels.length === 0 ? (
              <EmptyState message="Chưa có mô hình trong thư viện. Tải từ Shop trước." />
            ) : datasets.length === 0 ? (
              <EmptyState message="Chưa có dataset." />
            ) : (
              <>
                <Card>
                  <CardHeader
                    title="Mô hình"
                    subtitle="Chọn mô hình nền để train"
                    action={
                      <Box className={ICON.sm} strokeWidth={ICON.stroke} />
                    }
                  />
                  <div className={density.cardPad}>
                    <Select
                      value={pickModel}
                      onChange={setModelId}
                      options={libraryModels.map((m) => ({
                        value: m.id,
                        label: `${m.name} (${m.task})`,
                      }))}
                    />
                  </div>
                </Card>

                <Card>
                  <CardHeader
                    title="Dataset"
                    subtitle="Chỉ dataset cùng nhiệm vụ với mô hình"
                    action={
                      <Database className={ICON.sm} strokeWidth={ICON.stroke} />
                    }
                  />
                  <div className={density.cardPad}>
                    <Select
                      value={pickDataset}
                      onChange={setDatasetId}
                      options={datasetChoices.map((d) => ({
                        value: d.id,
                        label: `${d.name}${d.sample ? " (mẫu)" : ""} · ${d.images} ảnh · ${d.classes} lớp`,
                      }))}
                    />
                    {datasetChoices.length === 0 ? (
                      <p className="mt-2 text-xs text-muted">
                        Chưa có dataset{" "}
                        {selectedModel?.task === "detect" ? "phát hiện" : "phân loại"}.
                      </p>
                    ) : null}
                  </div>
                </Card>

                <Card>
                  <CardHeader
                    title="Tham số"
                    subtitle="Preset hoặc tinh chỉnh chi tiết"
                    action={
                      <div className="flex items-center gap-3">
                        <span className="text-xs text-muted">Đơn giản</span>
                        <Toggle
                          checked={advanced}
                          onChange={setAdvanced}
                          label="Nâng cao"
                        />
                        <span className="text-xs text-white">Nâng cao</span>
                      </div>
                    }
                  />
                  <div className={`space-y-4 ${density.cardPad}`}>
                    <div className="flex flex-wrap gap-2">
                      {presetOptions.map((p) => (
                        <button
                          key={p.value}
                          type="button"
                          onClick={() => setPreset(p.value)}
                          className={`rounded-md px-3 py-1.5 text-sm transition-colors ${
                            preset === p.value
                              ? "bg-accent text-ink"
                              : "text-muted hover:bg-card-hover"
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                    {(preset === "custom" || advanced) && (
                      <div className="grid grid-cols-2 gap-3">
                        <LabelInput label="epoch" value={epochs} onChange={setEpochs} />
                        <LabelInput label="batch" value={batch} onChange={setBatch} />
                        <LabelInput label="imgsz" value={imgsz} onChange={setImgsz} />
                        <LabelInput label="lr" value={lr} onChange={setLr} />
                      </div>
                    )}
                    {advanced ? (
                      <div className="space-y-4 border-t border-border pt-4">
                        <div>
                          <label className="mb-2 block text-xs text-muted">
                            Optimizer
                          </label>
                          <Select
                            value={optimizer}
                            onChange={setOptimizer}
                            options={[
                              { value: "AdamW", label: "AdamW" },
                              { value: "SGD", label: "SGD" },
                              { value: "Adam", label: "Adam" },
                            ]}
                          />
                        </div>
                        <LabelInput
                          label="Warmup epochs"
                          value={warmupEpochs}
                          onChange={setWarmupEpochs}
                        />
                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted">Mosaic</span>
                          <Toggle checked={mosaic} onChange={setMosaic} label="Mosaic" />
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted">Lật ngang</span>
                          <Toggle checked={flipH} onChange={setFlipH} label="Lật ngang" />
                        </div>
                        <LabelInput
                          label="Xoay (degrees)"
                          value={rotateDeg}
                          onChange={setRotateDeg}
                        />
                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted">Freeze backbone</span>
                          <Toggle
                            checked={freezeBackbone}
                            onChange={setFreezeBackbone}
                            label="Freeze"
                          />
                        </div>
                        <LabelInput label="Patience" value={patience} onChange={setPatience} />
                        <LabelInput label="Seed" value={seed} onChange={setSeed} />
                      </div>
                    ) : null}
                    {projects.length > 0 ? (
                      <div>
                        <label className="mb-2 block text-xs text-muted">
                          Dự án (tuỳ chọn)
                        </label>
                        <Select
                          value={projectId}
                          onChange={setProjectId}
                          options={[
                            { value: "", label: "Không gắn dự án" },
                            ...projects.map((p) => ({
                              value: p.id,
                              label: p.name,
                            })),
                          ]}
                        />
                      </div>
                    ) : null}
                  </div>
                </Card>
              </>
            )}
          </div>

          <Card className="w-[300px] shrink-0 self-start">
            <div className="border-b border-border p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-muted">Xem trước lần chạy</span>
                <Pill className="max-w-[100px] truncate text-[10px]">
                  {engineDown ? "Chưa sẵn sàng" : "Sẵn sàng"}
                </Pill>
              </div>
              <p className="mt-2 truncate text-lg font-semibold">
                {preview.modelName}
              </p>
            </div>
            <dl className="space-y-2 p-4 text-sm">
              <Row k="Dataset" v={preview.datasetName} />
              <Row
                k="Preset"
                v={presetOptions.find((p) => p.value === preset)?.label ?? ""}
              />
              <Row k="epoch" v={epochs} />
              <Row k="batch" v={batch} />
              <Row k="imgsz" v={imgsz} />
              <Row k="lr" v={lr} />
              {advanced ? (
                <>
                  <Row k="Optimizer" v={optimizer} />
                  <Row k="Warmup" v={warmupEpochs} />
                  <Row k="Mosaic" v={mosaic ? "Bật" : "Tắt"} />
                  <Row k="Lật ngang" v={flipH ? "Bật" : "Tắt"} />
                  <Row k="Xoay" v={`${rotateDeg}°`} />
                  <Row k="Freeze" v={freezeBackbone ? "Có" : "Không"} />
                  <Row k="Patience" v={patience} />
                  <Row k="Seed" v={seed} />
                </>
              ) : null}
              <Row k="Thiết bị (UI)" v={preview.device} />
              <Row k="Hardware" v={String(preview.hardware)} />
              {preview.vram != null ? (
                <Row k="VRAM" v={`${preview.vram} GB`} />
              ) : null}
            </dl>
            <div className="border-t border-border p-4">
              <Button
                variant="primary"
                className="w-full"
                disabled={starting || !pickModel || !pickDataset}
                onClick={startRun}
              >
                <Play className={ICON.sm} strokeWidth={ICON.stroke} />
                {starting ? "Đang gửi…" : "Bắt đầu train"}
              </Button>
            </div>
          </Card>
        </div>
      )}

      {tab === "running" && (
        <div className="grid gap-4 lg:grid-cols-2">
          {!activeRun ? (
            <EmptyState message="Chưa có lần chạy trong phiên này." />
          ) : (
            <>
              <Card className={density.cardPad}>
                <div className="flex flex-wrap gap-2">
                  <Pill>{statusVi[activeRun.status] ?? activeRun.status}</Pill>
                  <Pill className="max-w-[160px] truncate">
                    {activeRun.device_name}
                  </Pill>
                </div>
                <h3 className="mt-4 text-sm font-medium text-muted">Loss</h3>
                <div className="mt-2 max-h-40 overflow-y-auto font-mono text-xs text-[#aaa]">
                  {(liveMetrics.length ? liveMetrics : activeRun.metrics)
                    .slice(-12)
                    .map((m) => (
                      <div key={m.step}>
                        step {m.step}: {m.loss.toFixed(4)}
                      </div>
                    ))}
                </div>
              </Card>
              <Card className="flex max-h-[420px] flex-col overflow-hidden">
                <CardHeader title="Nhật ký" subtitle="SSE events" />
                <pre className="flex-1 overflow-auto p-4 font-mono text-xs whitespace-pre-wrap text-[#b0b0b0]">
                  {liveLog || activeRun.log}
                </pre>
              </Card>
            </>
          )}
        </div>
      )}

      {tab === "history" && (
        <Card>
          {engineUp && runsQ.loading ? (
            <LoadingBlock />
          ) : runs.length === 0 ? (
            <EmptyState message="Chưa có lần train nào." />
          ) : (
            <ul className="divide-y divide-border">
              {runs.map((r) => (
                <li
                  key={r.id}
                  className="flex flex-wrap items-center justify-between gap-3 px-5 py-4"
                >
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-white">
                      {r.model_id} · {r.dataset_id}
                    </p>
                    <p className="mt-1 text-xs text-muted">
                      {new Date(r.created_at).toLocaleString("vi-VN")} ·{" "}
                      {statusVi[r.status] ?? r.status}
                      {isPreviewRunId(r.id)
                        ? " · Xem trước"
                        : r.device_name
                          ? ` · ${r.device_name}`
                          : ""}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {isPreviewRunId(r.id) ? <PreviewBadge /> : null}
                    <Pill>{r.preset}</Pill>
                    {r.status === "done" ? (
                      <Link
                        to={`/package?model_id=${
                          isPreviewRunId(r.id)
                            ? "runs/demo-detect-v1"
                            : encodeURIComponent(r.model_id)
                        }`}
                      >
                        <Button variant="secondary" className="!py-1.5 text-xs">
                          Đóng gói
                        </Button>
                      </Link>
                    ) : null}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      )}
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between gap-2">
      <dt className="text-muted">{k}</dt>
      <dd className="max-w-[140px] truncate text-right text-white">{v}</dd>
    </div>
  );
}

function LabelInput({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <label className="text-xs text-muted">
      {label}
      <Input value={value} onChange={onChange} className="mt-1" />
    </label>
  );
}
