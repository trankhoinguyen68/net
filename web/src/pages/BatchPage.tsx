import { Images, Upload, Zap } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { canInfer } from "../lib/modelDisplay";
import { api } from "../api/client";
import type { InferResponse, LibraryModel } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Pill,
  Select,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useDensity } from "../hooks/useDensity";
import { useEngineMode } from "../hooks/useEngineMode";
import { filterDetections } from "../lib/inferFilters";
import { usePrefs } from "../lib/preferences";
import { previewInferDetect, previewLibrary } from "../lib/previewData";

type RowStatus = "pending" | "running" | "done" | "error";

interface BatchRow {
  id: string;
  file: File;
  thumbUrl: string;
  status: RowStatus;
  result: InferResponse | null;
  error: string | null;
}

function rowSummary(result: InferResponse, confidence: number): string {
  if (result.task === "classify") {
    const top = result.classes
      .filter((c) => c.conf >= confidence)
      .sort((a, b) => b.conf - a.conf)[0];
    return top ? `${top.label} ${(top.conf * 100).toFixed(0)}%` : "—";
  }
  const n = filterDetections(result.detections, {
    confidence,
    iou: 0.45,
    maxBoxes: 1000,
    classFilter: "",
  }).length;
  return `${n} hộp`;
}

async function inferOne(
  modelId: string,
  file: File,
  isPreview: boolean,
): Promise<InferResponse> {
  if (isPreview) {
    await new Promise((r) => setTimeout(r, 120 + Math.random() * 180));
    return {
      ...previewInferDetect,
      model_id: modelId,
      latency_ms: 40 + Math.floor(Math.random() * 60),
    };
  }
  return api.infer(modelId, file);
}

export function BatchPage() {
  const { engineUp, engineDown } = useEngineMode();
  const { prefs } = usePrefs();
  const density = useDensity();
  const libQ = useAsync(() => api.library(), [], engineUp);

  const isPreview = !engineUp;
  const models: LibraryModel[] = isPreview
    ? previewLibrary.filter((m) => m.device_ready)
    : (libQ.data?.models ?? []).filter(canInfer);

  const [modelId, setModelId] = useState("");
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [running, setRunning] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const pickModel = modelId || models[0]?.id || "";
  const confidence = prefs.try.confidence;

  const addFiles = useCallback((files: FileList | File[]) => {
    const list = Array.from(files).filter((f) => f.type.startsWith("image/"));
    if (list.length === 0) return;
    setRows((prev) => [
      ...prev,
      ...list.map((file) => ({
        id: `${file.name}-${file.size}-${file.lastModified}-${Math.random()}`,
        file,
        thumbUrl: URL.createObjectURL(file),
        status: "pending" as const,
        result: null,
        error: null,
      })),
    ]);
  }, []);

  const runBatch = async () => {
    if (!pickModel || rows.length === 0) return;
    setRunning(true);
    const pending = rows.filter((r) => r.status !== "done" || !r.result);
    for (const row of pending.length ? pending : rows) {
      setRows((prev) =>
        prev.map((r) =>
          r.id === row.id ? { ...r, status: "running", error: null } : r,
        ),
      );
      try {
        const result = await inferOne(pickModel, row.file, isPreview);
        setRows((prev) =>
          prev.map((r) =>
            r.id === row.id ? { ...r, status: "done", result, error: null } : r,
          ),
        );
      } catch (e) {
        const message = e instanceof Error ? e.message : "Suy luận thất bại";
        setRows((prev) =>
          prev.map((r) =>
            r.id === row.id ? { ...r, status: "error", error: message } : r,
          ),
        );
      }
    }
    setRunning(false);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files);
  };

  const doneCount = useMemo(
    () => rows.filter((r) => r.status === "done").length,
    [rows],
  );

  const loading = engineUp && libQ.loading;
  const loadErr = engineUp ? libQ.error : null;

  return (
    <div className={density.page}>
      <PageHeader
        title="Hàng loạt"
        subtitle="Một mô hình, nhiều ảnh — suy luận từng ảnh, lỗi không dừng cả lô."
        action={isPreview ? <PreviewBadge /> : null}
      />

      {engineDown ? <ErrorBanner message="Engine chưa chạy" /> : null}
      {loadErr ? <ErrorBanner message={loadErr} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : models.length === 0 ? (
        <EmptyState message="Chưa có mô hình sẵn sàng." />
      ) : (
        <div className={density.stack}>
          <Card className={density.cardPad}>
            <label className="mb-2 flex items-center gap-2 text-sm text-muted">
              <Images className={ICON.sm} strokeWidth={ICON.stroke} />
              Mô hình
            </label>
            <Select
              value={pickModel}
              onChange={setModelId}
              options={models.map((m) => ({
                value: m.id,
                label: `${m.name} (${m.task})`,
              }))}
            />
          </Card>

          <div onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
          <Card className="overflow-hidden p-0">
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) addFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="flex w-full flex-col items-center justify-center gap-2 py-12 text-muted transition-colors hover:bg-card-hover"
            >
              <Upload className="h-8 w-8 opacity-50" strokeWidth={ICON.stroke} />
              <span className="text-sm">Thả nhiều ảnh hoặc bấm để chọn</span>
            </button>
          </Card>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <Button
              variant="primary"
              disabled={rows.length === 0 || running || !pickModel}
              onClick={runBatch}
            >
              <Zap className={ICON.sm} strokeWidth={ICON.stroke} />
              {running ? "Đang chạy…" : "Chạy hàng loạt"}
            </Button>
            {rows.length > 0 ? (
              <Pill>
                {doneCount}/{rows.length} xong
              </Pill>
            ) : null}
            {rows.length > 0 ? (
              <Button variant="ghost" onClick={() => setRows([])}>
                Xóa danh sách
              </Button>
            ) : null}
          </div>

          {rows.length > 0 ? (
            <Card className="overflow-hidden p-0">
              <ul className="divide-y divide-border">
                {rows.map((row) => (
                  <li
                    key={row.id}
                    className="flex items-center gap-4 px-4 py-3 hover:bg-card-hover/50"
                  >
                    <img
                      src={row.thumbUrl}
                      alt=""
                      className="h-12 w-12 shrink-0 rounded-lg object-cover bg-[#0a0a0a]"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm text-white">{row.file.name}</p>
                      {row.status === "error" ? (
                        <p className="truncate text-xs text-red-400">{row.error}</p>
                      ) : row.result ? (
                        <p className="text-xs text-muted">
                          {rowSummary(row.result, confidence)}
                          {isPreview ? " · xem trước" : ""}
                        </p>
                      ) : (
                        <p className="text-xs text-muted">
                          {row.status === "running"
                            ? "Đang suy luận…"
                            : "Chờ"}
                        </p>
                      )}
                    </div>
                    <div className="shrink-0 text-right">
                      {row.result ? (
                        <Pill>{row.result.latency_ms} ms</Pill>
                      ) : row.status === "running" ? (
                        <span className="text-xs text-accent">…</span>
                      ) : null}
                    </div>
                  </li>
                ))}
              </ul>
            </Card>
          ) : (
            <EmptyState message="Thêm ảnh để bắt đầu hàng loạt." />
          )}
        </div>
      )}
    </div>
  );
}