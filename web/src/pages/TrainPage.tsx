import { Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, subscribeRunEvents } from "../api/client";
import type { Run, RunPreset } from "../api/types";
import { useAsync } from "../hooks/useAsync";
import { useHealth } from "../hooks/useHealth";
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
} from "../components/ui";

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

export function TrainPage() {
  const [tab, setTab] = useState<Tab>("config");
  const { health, engineDown } = useHealth();

  const lib = useAsync(() => api.library(), []);
  const ds = useAsync(() => api.datasets(), []);
  const proj = useAsync(() => api.projects(), []);
  const runsQ = useAsync(() => api.runs(), [], tab === "history" || tab === "running");

  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [projectId, setProjectId] = useState("");
  const [preset, setPreset] = useState<RunPreset>("standard");
  const [epochs, setEpochs] = useState("10");
  const [batch, setBatch] = useState("16");
  const [imgsz, setImgsz] = useState("640");
  const [lr, setLr] = useState("0.001");

  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [activeRun, setActiveRun] = useState<Run | null>(null);
  const [liveLog, setLiveLog] = useState("");
  const [liveMetrics, setLiveMetrics] = useState<{ step: number; loss: number }[]>(
    [],
  );

  const libraryModels = lib.data?.models ?? [];
  const datasets = ds.data?.datasets ?? [];
  const projects = proj.data?.projects ?? [];

  const pickModel = modelId || libraryModels[0]?.id || "";
  const pickDataset = datasetId || datasets[0]?.id || "";

  const preview = useMemo(() => {
    const model = libraryModels.find((m) => m.id === pickModel);
    const dataset = datasets.find((d) => d.id === pickDataset);
    return {
      modelName: model?.name ?? "—",
      datasetName: dataset?.name ?? "—",
      device: health?.device_name ?? "—",
      hardware: health?.device ?? "—",
      vram: health?.vram_gb,
    };
  }, [libraryModels, datasets, pickModel, pickDataset, health]);

  useEffect(() => {
    if (!activeRun?.id) return;
    const unsub = subscribeRunEvents(activeRun.id, {
      onLog: (text) => setLiveLog((prev) => prev + text),
      onMetric: (m) =>
        setLiveMetrics((prev) => [...prev, m].slice(-200)),
      onStatus: () => {
        void api.run(activeRun.id).then(setActiveRun).catch(() => {});
      },
    });
    return unsub;
  }, [activeRun?.id]);

  const startRun = async () => {
    if (!pickModel || !pickDataset) return;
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
    lib.error || ds.error || (tab === "history" && runsQ.error);

  return (
    <div>
      <PageHeader
        title="Train"
        subtitle="Cấu hình và bắt đầu huấn luyện mô hình thị giác."
      />

      <div className="mb-6 flex gap-6 border-b border-border">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`border-b-2 pb-2 text-sm transition-colors ${
              tab === t.id
                ? "border-white text-white"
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
          <div className="min-w-0 flex-1 space-y-4">
            {lib.loading || ds.loading ? (
              <LoadingBlock />
            ) : libraryModels.length === 0 ? (
              <EmptyState message="Chưa có mô hình trong thư viện. Tải từ Shop trước." />
            ) : datasets.length === 0 ? (
              <EmptyState message="Chưa có dataset. Kiểm tra engine hoặc sample datasets." />
            ) : (
              <>
                <Card>
                  <CardHeader
                    title="Mô hình"
                    subtitle="Chọn mô hình nền để train"
                  />
                  <div className="p-5">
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
                    subtitle="Dữ liệu huấn luyện (gồm sample datasets)"
                  />
                  <div className="p-5">
                    <Select
                      value={pickDataset}
                      onChange={setDatasetId}
                      options={datasets.map((d) => ({
                        value: d.id,
                        label: `${d.name}${d.sample ? " (mẫu)" : ""} · ${d.images} ảnh`,
                      }))}
                    />
                  </div>
                </Card>

                <Card>
                  <CardHeader
                    title="Tham số"
                    subtitle="Preset hoặc tùy chỉnh epoch / batch"
                  />
                  <div className="space-y-4 p-5">
                    <div className="flex flex-wrap gap-2">
                      {presetOptions.map((p) => (
                        <button
                          key={p.value}
                          type="button"
                          onClick={() => setPreset(p.value)}
                          className={`rounded-full px-4 py-2 text-sm ${
                            preset === p.value
                              ? "bg-[#333] text-white"
                              : "text-muted hover:bg-card-hover"
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                    {preset === "custom" ? (
                      <div className="grid grid-cols-2 gap-3">
                        <label className="text-xs text-muted">
                          epoch
                          <Input
                            value={epochs}
                            onChange={setEpochs}
                            className="mt-1"
                          />
                        </label>
                        <label className="text-xs text-muted">
                          batch
                          <Input
                            value={batch}
                            onChange={setBatch}
                            className="mt-1"
                          />
                        </label>
                        <label className="text-xs text-muted">
                          imgsz
                          <Input
                            value={imgsz}
                            onChange={setImgsz}
                            className="mt-1"
                          />
                        </label>
                        <label className="text-xs text-muted">
                          lr
                          <Input
                            value={lr}
                            onChange={setLr}
                            className="mt-1"
                          />
                        </label>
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

          <Card className="w-[280px] shrink-0 self-start">
            <div className="border-b border-border p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs text-muted">Xem trước lần chạy</span>
                <Pill className="text-[10px]">
                  {engineDown ? "Chưa sẵn sàng" : "Sẵn sàng"}
                </Pill>
              </div>
              <p className="mt-2 text-lg font-semibold">{preview.modelName}</p>
            </div>
            <dl className="space-y-3 p-4 text-sm">
              <Row k="Dataset" v={preview.datasetName} />
              <Row k="Preset" v={presetOptions.find((p) => p.value === preset)?.label ?? ""} />
              {preset === "custom" ? (
                <>
                  <Row k="epoch" v={epochs} />
                  <Row k="batch" v={batch} />
                  <Row k="imgsz" v={imgsz} />
                  <Row k="lr" v={lr} />
                </>
              ) : null}
              <Row k="Thiết bị" v={preview.device} />
              <Row k="Hardware" v={preview.hardware} />
              {preview.vram != null ? (
                <Row k="VRAM" v={`${preview.vram} GB`} />
              ) : null}
            </dl>
            <div className="border-t border-border p-4">
              <Button
                variant="primary"
                className="w-full"
                disabled={
                  starting ||
                  engineDown ||
                  !pickModel ||
                  !pickDataset
                }
                onClick={startRun}
              >
                <Play className="h-4 w-4" />
                {starting ? "Đang gửi…" : "Bắt đầu train"}
              </Button>
            </div>
          </Card>
        </div>
      )}

      {tab === "running" && (
        <div className="grid gap-4 lg:grid-cols-2">
          {!activeRun ? (
            <EmptyState message="Chưa có lần chạy nào trong phiên này. Bắt đầu từ tab Cấu hình." />
          ) : (
            <>
              <Card className="p-5">
                <div className="flex flex-wrap items-center gap-2">
                  <Pill>{statusVi[activeRun.status] ?? activeRun.status}</Pill>
                  <Pill>{activeRun.device_name}</Pill>
                  <Pill>
                    batch {activeRun.batch} · {activeRun.epochs} epoch
                  </Pill>
                </div>
                {activeRun.error ? (
                  <p className="mt-3 text-sm text-red-400">{activeRun.error}</p>
                ) : null}
                <h3 className="mt-4 text-sm font-medium text-muted">Loss</h3>
                <div className="mt-2 max-h-40 overflow-y-auto font-mono text-xs text-[#aaa]">
                  {liveMetrics.length === 0 ? (
                    <span className="text-muted">Chưa có metric…</span>
                  ) : (
                    liveMetrics
                      .slice(-12)
                      .map((m) => (
                        <div key={m.step}>
                          step {m.step}: {m.loss.toFixed(4)}
                        </div>
                      ))
                  )}
                </div>
              </Card>
              <Card className="flex max-h-[420px] flex-col overflow-hidden">
                <CardHeader title="Nhật ký" subtitle="SSE /api/runs/…/events" />
                <pre className="flex-1 overflow-auto p-4 font-mono text-xs text-[#b0b0b0] whitespace-pre-wrap">
                  {liveLog || activeRun.log || "Đang chờ log…"}
                </pre>
              </Card>
            </>
          )}
        </div>
      )}

      {tab === "history" && (
        <Card>
          {runsQ.loading ? (
            <LoadingBlock />
          ) : !runsQ.data?.runs.length ? (
            <EmptyState message="Chưa có lần train nào." />
          ) : (
            <ul className="divide-y divide-border">
              {runsQ.data.runs.map((r) => (
                <li key={r.id} className="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
                  <div>
                    <p className="text-sm font-medium text-white">
                      {r.model_id} · {r.dataset_id}
                    </p>
                    <p className="mt-1 text-xs text-muted">
                      {new Date(r.created_at).toLocaleString("vi-VN")} ·{" "}
                      {statusVi[r.status] ?? r.status}
                    </p>
                  </div>
                  <Pill>{r.preset}</Pill>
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
      <dd className="text-right text-white">{v}</dd>
    </div>
  );
}
