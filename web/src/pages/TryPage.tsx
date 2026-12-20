import { ImageIcon, Sliders, Upload, Zap } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { canInfer } from "../lib/modelDisplay";
import { api } from "../api/client";
import { Link, useSearchParams } from "react-router-dom";
import { DetectionOverlay } from "../components/DetectionOverlay";
import { ClassProbBars } from "../components/ClassProbBars";
import type { InferResponse, LibraryModel } from "../api/types";
import { Frame } from "../components/Logo";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  CardHeader,
  ErrorBanner,
  Input,
  LoadingBlock,
  PageHeader,
  Pill,
  Select,
  Slider,
  Toggle,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useDensity } from "../hooks/useDensity";
import { useEngineMode } from "../hooks/useEngineMode";
import { filterDetections, labelMatches } from "../lib/inferFilters";
import { usePrefs } from "../lib/preferences";
import { previewInferDetect, previewLibrary } from "../lib/previewData";

export function TryPage() {
  const { engineUp } = useEngineMode();
  const { prefs, setTry } = usePrefs();
  const density = useDensity();
  const libQ = useAsync(() => api.library(), [], engineUp);

  const isPreview = !engineUp;
  const models: LibraryModel[] = isPreview
    ? previewLibrary
    : (libQ.data?.models ?? []).filter(canInfer);

  const [search] = useSearchParams();
  const [modelId, setModelId] = useState(search.get("model") ?? "");
  const [preview, setPreview] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [inferring, setInferring] = useState(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [result, setResult] = useState<InferResponse | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const tryP = prefs.try;
  const model = models.find((m) => m.id === modelId) ?? models[0];
  const pickModel = model?.id ?? "";

  const filteredDetections = useMemo(() => {
    if (!result || result.task !== "detect") return [];
    return filterDetections(result.detections, {
      confidence: tryP.confidence,
      iou: tryP.iou,
      maxBoxes: tryP.maxBoxes,
      classFilter: tryP.classFilter,
    });
  }, [result, tryP]);

  const task = model?.task;
  const loadDemo = useCallback(async () => {
    if (!task) return;
    try {
      const url = isPreview ? "/samples/demo.svg" : (await api.dataset(`sample-${task}`)).images[0]?.url;
      if (!url) throw new Error("Không có ảnh mẫu.");
      const response = await fetch(url);
      if (!response.ok) throw new Error("Không tải được ảnh mẫu.");
      const blob = await response.blob();
      setFile(new File([blob], isPreview ? "demo.svg" : "demo.png", { type: blob.type }));
      setResult(null);
      setInferError(null);
      setPreview(url);
    } catch (e) {
      setInferError((e as Error).message);
    }
  }, [task, isPreview]);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    if (q.get("demo") === "1") loadDemo();
  }, [loadDemo]);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    if (q.get("infer") === "1" && file && pickModel && !result && !inferring) {
      void runInfer();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file, pickModel]);

  const onFile = useCallback((f: File) => {
    setFile(f);
    setResult(null);
    setInferError(null);
    setPreview((prev) => {
      if (prev?.startsWith("blob:")) URL.revokeObjectURL(prev);
      return URL.createObjectURL(f);
    });
  }, []);

  const runInfer = async () => {
    if (!file || !pickModel) return;
    setInferring(true);
    setInferError(null);
    setResult(null);
    try {
      if (isPreview) {
        await new Promise((r) => setTimeout(r, 400));
        setResult({ ...previewInferDetect, model_id: pickModel });
      } else {
        const res = await api.infer(pickModel, file);
        setResult(res);
      }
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

  const loading = engineUp && libQ.loading;
  const loadErr = engineUp ? libQ.error : null;

  return (
    <div className={density.page}>
      <PageHeader
        title="Thử"
        subtitle="Chọn mô hình, tinh chỉnh ngưỡng và xem suy luận trên ảnh."
        action={isPreview ? <PreviewBadge /> : null}
      />

      {loadErr ? <ErrorBanner message={loadErr} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : models.length === 0 ? (
        <Card className="space-y-4 p-6">
          <h2 className="text-lg font-semibold">Bắt đầu với một mô hình</h2>
          <p className="text-sm text-muted">Tải mô hình đã học sẵn hoặc train một mạng MCU với dữ liệu mẫu ngay trên máy.</p>
          <div className="flex gap-4 text-sm">
            <Link className="rounded-md bg-accent px-4 py-2 font-semibold text-ink" to="/shop">Mở Shop</Link>
            <Link className="py-2 text-accent" to="/shop?family=MCU&model=mcu-cls-pico">Thử MCU không cần tải weight →</Link>
          </div>
        </Card>
      ) : (
        <div className={`grid gap-6 lg:grid-cols-[1fr_300px] ${density.stack}`}>
          <div className={density.stack}>
            <Card className={density.cardPad}>
              <label className="mb-2 flex items-center gap-2 text-sm text-muted">
                <ImageIcon className={ICON.sm} strokeWidth={ICON.stroke} />
                Mô hình
              </label>
              <Select
                value={pickModel}
                onChange={(id) => { setModelId(id); setResult(null); setInferError(null); }}
                options={models.map((m) => ({
                  value: m.id,
                  label: `${m.name} (${m.task})`,
                }))}
              />
            </Card>

            <Card className="relative overflow-hidden p-0">
              <Frame />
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
                {!preview ? (
                  <div className="flex flex-col items-center py-20">
                    <button
                      type="button"
                      onClick={() => inputRef.current?.click()}
                      className="flex w-full flex-col items-center justify-center gap-3 py-8 text-muted transition-colors hover:bg-card-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent/40"
                    >
                      <Upload className="h-8 w-8 opacity-50" strokeWidth={ICON.stroke} />
                      <span className="text-sm">Thả ảnh hoặc bấm để chọn</span>
                    </button>
                    <Button variant="ghost" className="mt-2 text-xs" onClick={loadDemo}>
                      Dùng ảnh mẫu
                    </Button>
                  </div>
                ) : (
                  <div className="relative flex justify-center bg-[#0a0a0a] p-4">
                    <div className="relative inline-block max-h-[520px] max-w-full">
                      <img
                        src={preview}
                        alt="Xem trước"
                        className="max-h-[520px] max-w-full object-contain"
                        style={{ maxWidth: `min(100%, ${tryP.imageSize}px)` }}
                      />
                      {result?.task === "detect" ? (
                        <DetectionOverlay
                          detections={filteredDetections}
                          showLabels={tryP.showLabels}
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
                <Zap className={ICON.sm} strokeWidth={ICON.stroke} />
                {inferring ? "Đang suy luận…" : "Suy luận"}
              </Button>
              {preview ? (
                <Button
                  variant="ghost"
                  onClick={() => {
                    setPreview((prev) => {
                      if (prev?.startsWith("blob:")) URL.revokeObjectURL(prev);
                      return null;
                    });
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
              <Card className={density.cardPad}>
                <div className="mb-4 flex flex-wrap gap-2">
                  <Pill>{result.latency_ms} ms</Pill>
                  <Pill className="max-w-[180px] truncate">
                    {result.device_name}
                  </Pill>
                  <Pill>{result.task}</Pill>
                  <Pill>conf ≥ {tryP.confidence}</Pill>
                  <Pill>IoU {tryP.iou}</Pill>
                  <Pill>max {tryP.maxBoxes}</Pill>
                  <Pill>{tryP.imageSize}px</Pill>
                </div>
                {result.task === "classify" ? (
                  <ClassProbBars
                    classes={result.classes.filter((c) => labelMatches(c.label, tryP.classFilter))}
                    confidence={tryP.confidence}
                    maxItems={tryP.maxBoxes}
                  />
                ) : (
                  <ul className="space-y-2 text-sm">
                    {filteredDetections.length === 0 ? (
                      <li className="text-muted">
                        Không còn detection sau lọc.
                      </li>
                    ) : (
                      filteredDetections.map((d, i) => (
                        <li key={i} className="flex justify-between gap-4">
                          <span>{d.label}</span>
                          <span className="shrink-0 text-muted">
                            {(d.conf * 100).toFixed(1)}%
                          </span>
                        </li>
                      ))
                    )}
                  </ul>
                )}
              </Card>
            ) : null}
          </div>

          <Card>
            <CardHeader
              title="Điều chỉnh"
              subtitle="Lọc client-side trên kết quả API"
              action={
                <Sliders className={ICON.sm} strokeWidth={ICON.stroke} />
              }
            />
            <div className={`space-y-4 ${density.cardPad}`}>
              <Slider
                label="Confidence"
                value={tryP.confidence}
                min={0.05}
                max={0.95}
                step={0.05}
                format={(v) => v.toFixed(2)}
                onChange={(v) => setTry({ confidence: v })}
              />
              <Slider
                label="IoU (NMS)"
                value={tryP.iou}
                min={0.1}
                max={0.9}
                step={0.05}
                format={(v) => v.toFixed(2)}
                onChange={(v) => setTry({ iou: v })}
              />
              <Slider
                label="Max detections"
                value={tryP.maxBoxes}
                min={1}
                max={300}
                step={1}
                onChange={(v) => setTry({ maxBoxes: v })}
              />
              <Slider
                label="Kích thước hiển thị"
                value={tryP.imageSize}
                min={320}
                max={1280}
                step={32}
                onChange={(v) => setTry({ imageSize: v })}
              />
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted">Nhãn trên ảnh</span>
                <Toggle
                  checked={tryP.showLabels}
                  onChange={(v) => setTry({ showLabels: v })}
                  label="Nhãn"
                />
              </div>
              <div>
                <label className="mb-2 block text-xs text-muted">
                  Lọc lớp (chuỗi)
                </label>
                <Input
                  value={tryP.classFilter}
                  onChange={(v) => setTry({ classFilter: v })}
                  placeholder="vd: person, car"
                />
              </div>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
