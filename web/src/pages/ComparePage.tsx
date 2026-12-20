import { GitCompare, Sliders, Upload, Zap } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { canInfer } from "../lib/modelDisplay";
import { api } from "../api/client";
import type { InferResponse, LibraryModel } from "../api/types";
import { CompareResultPane } from "../components/CompareResultPane";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Select,
  Slider,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useDensity } from "../hooks/useDensity";
import { useEngineMode } from "../hooks/useEngineMode";
import { filterDetections } from "../lib/inferFilters";
import { usePrefs } from "../lib/preferences";
import { previewInferDetect, previewLibrary } from "../lib/previewData";

const previewInferDetectB: InferResponse = {
  model_id: "yolov8s",
  task: "detect",
  device: "cpu",
  device_name: "CPU (xem trước)",
  latency_ms: 72,
  detections: [
    { label: "person", conf: 0.88, x: 0.11, y: 0.2, w: 0.24, h: 0.52 },
    { label: "car", conf: 0.79, x: 0.44, y: 0.38, w: 0.4, h: 0.26 },
    { label: "dog", conf: 0.41, x: 0.68, y: 0.55, w: 0.12, h: 0.18 },
  ],
  classes: [],
};

export function ComparePage() {
  const { engineUp, engineDown } = useEngineMode();
  const { prefs, setTry } = usePrefs();
  const density = useDensity();
  const libQ = useAsync(() => api.library(), [], engineUp);

  const isPreview = !engineUp;
  const models: LibraryModel[] = isPreview
    ? previewLibrary.filter((m) => m.device_ready)
    : (libQ.data?.models ?? []).filter(canInfer);

  const [modelA, setModelA] = useState("");
  const [modelB, setModelB] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [inferring, setInferring] = useState(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [resultA, setResultA] = useState<InferResponse | null>(null);
  const [resultB, setResultB] = useState<InferResponse | null>(null);
  const [previewResults, setPreviewResults] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const pickA = modelA || models[0]?.id || "";
  const pickB =
    modelB || models.find((m) => m.id !== pickA)?.id || models[1]?.id || pickA;

  const tryP = prefs.try;

  const filteredA = useMemo(() => {
    if (!resultA || resultA.task !== "detect") return [];
    return filterDetections(resultA.detections, {
      confidence: tryP.confidence,
      iou: tryP.iou,
      maxBoxes: tryP.maxBoxes,
      classFilter: tryP.classFilter,
    });
  }, [resultA, tryP]);

  const filteredB = useMemo(() => {
    if (!resultB || resultB.task !== "detect") return [];
    return filterDetections(resultB.detections, {
      confidence: tryP.confidence,
      iou: tryP.iou,
      maxBoxes: tryP.maxBoxes,
      classFilter: tryP.classFilter,
    });
  }, [resultB, tryP]);

  const task = models.find((m) => m.id === pickA)?.task;
  const loadDemo = useCallback(async () => {
    if (!task) return;
    try {
      const url = isPreview ? "/samples/demo.svg" : (await api.dataset(`sample-${task}`)).images[0]?.url;
      if (!url) throw new Error("Không có ảnh mẫu.");
      const response = await fetch(url);
      if (!response.ok) throw new Error("Không tải được ảnh mẫu.");
      const blob = await response.blob();
      setFile(new File([blob], isPreview ? "demo.svg" : "demo.png", { type: blob.type }));
      setResultA(null);
      setResultB(null);
      setPreviewResults(false);
      setInferError(null);
      setPreviewUrl(url);
    } catch (e) {
      setInferError((e as Error).message);
    }
  }, [task, isPreview]);

  useEffect(() => {
    if (isPreview && !previewUrl) {
      loadDemo();
    }
  }, [isPreview, previewUrl, loadDemo]);

  useEffect(() => {
    if (isPreview && previewUrl && !resultA && !resultB && !inferring) {
      setResultA({ ...previewInferDetect, model_id: pickA });
      setResultB({ ...previewInferDetectB, model_id: pickB });
      setPreviewResults(true);
    }
  }, [isPreview, previewUrl, resultA, resultB, inferring, pickA, pickB]);

  const onFile = useCallback((f: File) => {
    setFile(f);
    setResultA(null);
    setResultB(null);
    setPreviewResults(false);
    setInferError(null);
    setPreviewUrl(URL.createObjectURL(f));
  }, []);

  const runCompare = async () => {
    if (!file || !pickA || !pickB) return;
    setInferring(true);
    setInferError(null);
    setResultA(null);
    setResultB(null);
    setPreviewResults(false);
    try {
      if (isPreview) {
        await new Promise((r) => setTimeout(r, 500));
        setResultA({ ...previewInferDetect, model_id: pickA });
        setResultB({ ...previewInferDetectB, model_id: pickB });
        setPreviewResults(true);
      } else {
        const [a, b] = await Promise.all([
          api.infer(pickA, file),
          api.infer(pickB, file),
        ]);
        setResultA(a);
        setResultB(b);
      }
    } catch (e) {
      setInferError(e instanceof Error ? e.message : "So sánh thất bại");
    } finally {
      setInferring(false);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f?.type.startsWith("image/")) onFile(f);
  };

  const modelById = (id: string) => models.find((m) => m.id === id);
  const loading = engineUp && libQ.loading;
  const loadErr = engineUp ? libQ.error : null;

  return (
    <div className={density.page}>
      <PageHeader
        title="So sánh"
        subtitle="Cùng một ảnh, hai mô hình — xem độ trễ và kết quả song song."
        action={isPreview ? <PreviewBadge /> : null}
      />

      {engineDown ? (
        <ErrorBanner message="Engine chưa chạy" />
      ) : null}
      {loadErr ? <ErrorBanner message={loadErr} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : models.length < 2 ? (
        <EmptyState message="Cần ít nhất hai mô hình trong thư viện để so sánh." />
      ) : (
        <div className={`grid gap-6 lg:grid-cols-[1fr_260px] ${density.stack}`}>
          <div className={density.stack}>
            <Card className={density.cardPad}>
              <div className="mb-3 flex items-center gap-2 text-sm text-muted">
                <GitCompare className={ICON.sm} strokeWidth={ICON.stroke} />
                Chọn mô hình
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs text-muted">Mô hình A</label>
                  <Select
                    value={pickA}
                    onChange={setModelA}
                    options={models.map((m) => ({
                      value: m.id,
                      label: `${m.name} (${m.task})`,
                    }))}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">Mô hình B</label>
                  <Select
                    value={pickB}
                    onChange={setModelB}
                    options={models.map((m) => ({
                      value: m.id,
                      label: `${m.name} (${m.task})`,
                    }))}
                  />
                </div>
              </div>
            </Card>

            <Card className="relative overflow-hidden p-0">
              <div onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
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
                {!previewUrl ? (
                  <div className="flex flex-col items-center py-16">
                    <button
                      type="button"
                      onClick={() => inputRef.current?.click()}
                      className="flex w-full flex-col items-center justify-center gap-3 py-8 text-muted transition-colors hover:bg-card-hover"
                    >
                      <Upload className="h-8 w-8 opacity-50" strokeWidth={ICON.stroke} />
                      <span className="text-sm">Thả một ảnh để so sánh</span>
                    </button>
                    <Button variant="ghost" className="mt-2 text-xs" onClick={loadDemo}>
                      Dùng ảnh mẫu
                    </Button>
                  </div>
                ) : (
                  <div className="flex justify-center bg-[#0a0a0a] p-4">
                    <img
                      src={previewUrl}
                      alt="Ảnh đầu vào"
                      className="max-h-[240px] max-w-full object-contain"
                    />
                  </div>
                )}
              </div>
            </Card>

            <div className="flex flex-wrap items-center gap-3">
              <Button
                variant="primary"
                disabled={!file || inferring || pickA === pickB}
                onClick={runCompare}
              >
                <Zap className={ICON.sm} strokeWidth={ICON.stroke} />
                {inferring ? "Đang so sánh…" : "So sánh"}
              </Button>
              {pickA === pickB ? (
                <span className="text-xs text-amber-200/80">
                  Chọn hai mô hình khác nhau.
                </span>
              ) : null}
            </div>

            {inferError ? <ErrorBanner message={inferError} /> : null}

            <div className="grid gap-4 md:grid-cols-2">
              <CompareResultPane
                model={modelById(pickA)}
                result={resultA}
                preview={isPreview}
                imageUrl={previewUrl}
                filteredDetections={filteredA}
                confidence={tryP.confidence}
                showLabels={tryP.showLabels}
                isPreviewResult={previewResults}
              />
              <CompareResultPane
                model={modelById(pickB)}
                result={resultB}
                preview={isPreview}
                imageUrl={previewUrl}
                filteredDetections={filteredB}
                confidence={tryP.confidence}
                showLabels={tryP.showLabels}
                isPreviewResult={previewResults}
              />
            </div>
          </div>

          <Card>
            <div className={`space-y-4 ${density.cardPad}`}>
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                <Sliders className={ICON.sm} strokeWidth={ICON.stroke} />
                Lọc confidence
              </div>
              <Slider
                label="Confidence"
                value={tryP.confidence}
                min={0.05}
                max={0.95}
                step={0.05}
                format={(v) => v.toFixed(2)}
                onChange={(v) => setTry({ confidence: v })}
              />
              <p className="text-xs text-muted">
                Giống trang Thử — lọc client-side trên kết quả API.
              </p>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}