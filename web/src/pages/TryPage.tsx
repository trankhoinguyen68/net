import { Upload } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import { api } from "../api/client";
import type { Detection, InferResponse, LibraryModel } from "../api/types";
import { useAsync } from "../hooks/useAsync";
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

function DetectionOverlay({
  detections,
  naturalW,
  naturalH,
}: {
  detections: Detection[];
  naturalW: number;
  naturalH: number;
}) {
  if (!naturalW || !naturalH) return null;
  return (
    <svg className="pointer-events-none absolute inset-0 h-full w-full">
      {detections.map((d, i) => {
        const x = d.x * 100;
        const y = d.y * 100;
        const w = d.w * 100;
        const h = d.h * 100;
        return (
          <g key={i}>
            <rect
              x={`${x}%`}
              y={`${y}%`}
              width={`${w}%`}
              height={`${h}%`}
              fill="none"
              stroke="#3DDC97"
              strokeWidth="2"
            />
            <text
              x={`${x}%`}
              y={`${Math.max(y - 1, 0)}%`}
              fill="#3DDC97"
              fontSize="11"
              fontFamily="system-ui"
            >
              {d.label} {(d.conf * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function TryPage() {
  const { data, error, loading, reload } = useAsync(
    () => api.library(),
    [],
  );
  const models = (data?.models ?? []).filter((m) => m.device_ready);
  const [modelId, setModelId] = useState("");
  const [preview, setPreview] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [imgSize, setImgSize] = useState({ w: 0, h: 0 });
  const [inferring, setInferring] = useState(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [result, setResult] = useState<InferResponse | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const pickModel = modelId || models[0]?.id || "";

  const onFile = useCallback((f: File) => {
    setFile(f);
    setResult(null);
    setInferError(null);
    const url = URL.createObjectURL(f);
    setPreview(url);
    const img = new Image();
    img.onload = () => setImgSize({ w: img.naturalWidth, h: img.naturalHeight });
    img.src = url;
  }, []);

  const runInfer = async () => {
    if (!file || !pickModel) return;
    setInferring(true);
    setInferError(null);
    setResult(null);
    try {
      const res = await api.infer(pickModel, file);
      setResult(res);
    } catch (e) {
      setInferError(e instanceof Error ? e.message : "Suy luận thất bại");
    } finally {
      setInferring(false);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f?.type.startsWith("image/")) onFile(f);
  };

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        title="Thử"
        subtitle="Chọn mô hình đã cài, thả ảnh và xem kết quả suy luận."
      />

      {error ? <ErrorBanner message={error} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : models.length === 0 ? (
        <EmptyState message="Chưa có mô hình sẵn sàng. Vào Shop để tải mô hình, hoặc chờ engine chạy." />
      ) : (
        <div className="space-y-4">
          <Card className="p-5">
            <label className="mb-2 block text-sm text-muted">Mô hình</label>
            <Select
              value={pickModel}
              onChange={setModelId}
              options={models.map((m: LibraryModel) => ({
                value: m.id,
                label: `${m.name} (${m.task})`,
              }))}
            />
          </Card>

          <Card className="relative overflow-hidden p-0">
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={onDrop}
            >
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onFile(f);
              }}
            />
            {!preview ? (
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="flex w-full flex-col items-center justify-center gap-3 py-20 text-muted transition-colors hover:bg-card-hover"
              >
                <Upload className="h-8 w-8 opacity-50" />
                <span className="text-sm">Thả ảnh hoặc bấm để chọn</span>
              </button>
            ) : (
              <div className="relative flex justify-center bg-[#0a0a0a] p-4">
                <div className="relative inline-block max-h-[480px] max-w-full">
                  <img
                    src={preview}
                    alt="Xem trước"
                    className="max-h-[480px] max-w-full object-contain"
                  />
                  {result?.task === "detect" ? (
                    <DetectionOverlay
                      detections={result.detections}
                      naturalW={imgSize.w}
                      naturalH={imgSize.h}
                    />
                  ) : null}
                </div>
              </div>
            )}
            </div>
          </Card>

          <div className="flex flex-wrap items-center gap-3">
            <Button
              variant="primary"
              disabled={!file || inferring}
              onClick={runInfer}
            >
              {inferring ? "Đang suy luận…" : "Suy luận"}
            </Button>
            {preview ? (
              <Button
                variant="ghost"
                onClick={() => {
                  setPreview(null);
                  setFile(null);
                  setResult(null);
                }}
              >
                Xóa ảnh
              </Button>
            ) : null}
          </div>

          {inferError ? <ErrorBanner message={inferError} /> : null}

          {result ? (
            <Card className="p-5">
              <div className="mb-4 flex flex-wrap gap-2">
                <Pill>{result.latency_ms} ms</Pill>
                <Pill>{result.device_name}</Pill>
                <Pill>{result.task}</Pill>
              </div>
              {result.task === "classify" ? (
                <ul className="space-y-2">
                  {result.classes.length === 0 ? (
                    <li className="text-sm text-muted">Không có kết quả.</li>
                  ) : (
                    result.classes.map((c) => (
                      <li
                        key={c.label}
                        className="flex items-center justify-between text-sm"
                      >
                        <span>{c.label}</span>
                        <span className="text-accent">
                          {(c.conf * 100).toFixed(1)}%
                        </span>
                      </li>
                    ))
                  )}
                </ul>
              ) : (
                <ul className="space-y-2 text-sm">
                  {result.detections.length === 0 ? (
                    <li className="text-muted">Không phát hiện đối tượng.</li>
                  ) : (
                    result.detections.map((d, i) => (
                      <li key={i} className="flex justify-between gap-4">
                        <span>{d.label}</span>
                        <span className="shrink-0 text-muted">
                          {(d.conf * 100).toFixed(1)}% · xywh ({d.x.toFixed(3)},{" "}
                          {d.y.toFixed(3)}, {d.w.toFixed(3)}, {d.h.toFixed(3)})
                        </span>
                      </li>
                    ))
                  )}
                </ul>
              )}
            </Card>
          ) : null}
        </div>
      )}

      {!loading && error ? (
        <Button variant="ghost" className="mt-4" onClick={reload}>
          Thử lại
        </Button>
      ) : null}
    </div>
  );
}