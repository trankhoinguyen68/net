import {
  Box,
  Check,
  Cpu,
  Download,
  FileArchive,
  Layers,
  Package,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { canInfer } from "../lib/modelDisplay";
import type { LibraryModel, PackageFormat, PackageJob } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Pill,
  Slider,
  Toggle,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import { previewLibrary } from "../lib/previewData";

const formats: {
  id: PackageFormat;
  title: string;
  subtitle: string;
  icon: typeof Box;
}[] = [
  {
    id: "mcu",
    title: "MCU · C/C++",
    subtitle: "Header, mã mẫu và ước tính RAM/flash",
    icon: Cpu,
  },
  {
    id: "onnx",
    title: "ONNX",
    subtitle: "App khác hoặc vi điều khiển",
    icon: Layers,
  },
  {
    id: "pt",
    title: "PyTorch",
    subtitle: "Train tiếp",
    icon: Box,
  },
  {
    id: "net",
    title: "Gói Nét",
    subtitle: "Zip: weight, tên lớp, card.json",
    icon: FileArchive,
  },
];

export function PackagePage() {
  const { engineUp } = useEngineMode();
  const isPreview = !engineUp;
  const [search] = useSearchParams();
  const navigate = useNavigate();
  const libQ = useAsync(() => api.library(), [], engineUp);

  const models = useMemo(() => {
    const list = isPreview
      ? previewLibrary
      : (libQ.data?.models ?? []);
    return list.filter(canInfer).sort((a, b) => {
      if (a.source === "trained" && b.source !== "trained") return -1;
      if (b.source === "trained" && a.source !== "trained") return 1;
      return a.name.localeCompare(b.name);
    });
  }, [isPreview, libQ.data]);

  const linkedModel = search.get("model") ?? search.get("model_id");
  const initialModel = linkedModel ?? models[0]?.id ?? "";

  const [modelId, setModelId] = useState("");
  const [chosenFormat, setFormat] = useState<PackageFormat | null>(null);
  const [imgsz, setImgsz] = useState(640);
  const [includeLabels, setIncludeLabels] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<(PackageJob & { preview?: boolean }) | null>(
    null,
  );

  useEffect(() => {
    setModelId("");
    setFormat(null);
    setError(null);
    setResult(null);
  }, [linkedModel]);

  useEffect(() => {
    if (isPreview && search.get("demo") === "done") {
      setModelId(initialModel || "runs/demo-detect-v1");
      setResult({
        id: "preview-pkg-demo",
        model_id: "runs/demo-detect-v1",
        format: "net",
        status: "done",
        filename: "demo-detect-v1.net.zip",
        size_mb: 14.2,
        preview: true,
      });
    }
  }, [search, initialModel, isPreview]);

  const pickModel = modelId || initialModel;
  const selected = models.find((m) => m.id === pickModel);
  const isMcu = selected?.family === "mcu" || Boolean(selected?.arch?.startsWith("mcu-"));
  const nativeSize = selected?.imgsz || (selected?.arch === "mcu-det-nano" ? 160 : 96);
  const format = isMcu ? chosenFormat ?? "mcu" : !chosenFormat || chosenFormat === "mcu" ? "net" : chosenFormat;
  const canExport = selected?.device_ready && !(isPreview && isMcu);

  const runPackage = async () => {
    if (!canExport) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      if (isPreview) {
        await new Promise((r) => setTimeout(r, 600));
        setResult({
          id: `preview-pkg-${Date.now()}`,
          model_id: pickModel,
          format,
          status: "done",
          filename: `${pickModel}.${format === "net" ? "net.zip" : format}`,
          size_mb: Math.round((12 + Math.random() * 8) * 10) / 10,
          preview: true,
        });
      } else {
        let job = await api.createPackage({
          model_id: pickModel,
          format,
          imgsz: isMcu ? nativeSize : imgsz,
          include_labels: includeLabels,
        });
        while (job.status === "queued" || job.status === "running") {
          await new Promise((r) => setTimeout(r, 400));
          job = await api.package(job.id);
        }
        if (job.status === "error") throw new Error(job.error || "Đóng gói thất bại");
        setResult(job);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Đóng gói thất bại");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        title="Đóng gói"
        subtitle="Xuất mô hình đã train sang định dạng dùng được ngay."
        action={isPreview ? <PreviewBadge /> : null}
      />

      {error ? <ErrorBanner message={error} /> : null}

      {models.length === 0 ? (
        <EmptyState message="Chưa có mô hình trong thư viện. Train hoặc tải từ Shop trước." />
      ) : (
        <div className="space-y-4">
          <Card className="p-5">
            <label className="mb-2 flex items-center gap-2 text-sm text-muted">
              <Package className={ICON.sm} strokeWidth={ICON.stroke} />
              Mô hình
            </label>
            <div className="grid gap-2 sm:grid-cols-2">
              {models.map((m: LibraryModel) => (
                <button
                  key={m.id}
                  type="button"
                  disabled={busy}
                  aria-pressed={pickModel === m.id}
                  onClick={() => {
                    setModelId(m.id);
                    setFormat(null);
                    setResult(null);
                    setError(null);
                  }}
                  className={`flex items-center justify-between rounded-xl border px-4 py-3 text-left text-sm transition-colors ${
                    pickModel === m.id
                      ? "border-accent/50 bg-accent/10 text-white"
                      : "border-border hover:bg-card-hover"
                  }`}
                >
                  <span className="truncate">{m.name}</span>
                  <Pill className="text-[10px]">
                    {m.source === "trained" ? "Train" : "Shop"}
                  </Pill>
                </button>
              ))}
            </div>
          </Card>

          <Card className="p-5">
            <h3 className="mb-3 text-sm font-medium text-white">Định dạng</h3>
            <div className={`grid gap-3 ${isMcu ? "sm:grid-cols-2 md:grid-cols-4" : "sm:grid-cols-3"}`}>
              {formats.filter((f) => isMcu || f.id !== "mcu").map((f) => {
                const Icon = f.icon;
                const active = format === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    disabled={busy}
                    aria-pressed={active}
                    onClick={() => {
                      setFormat(f.id);
                      setResult(null);
                      setError(null);
                    }}
                    className={`rounded-2xl border p-4 text-left transition-colors ${
                      active
                        ? "border-accent bg-accent/10"
                        : "border-border hover:border-[#444]"
                    }`}
                  >
                    <Icon
                      className={`${ICON.md} ${active ? "text-accent" : "text-muted"}`}
                      strokeWidth={ICON.stroke}
                    />
                    <p className="mt-2 font-medium text-white">{f.title}</p>
                    <p className="mt-1 text-xs text-muted">{f.subtitle}</p>
                    {active ? (
                      <Check
                        className={`${ICON.sm} mt-2 text-accent`}
                        strokeWidth={ICON.stroke}
                      />
                    ) : null}
                  </button>
                );
              })}
            </div>
          </Card>

          <Card className="space-y-4 p-5">
            {isMcu ? (
              <div className="space-y-2 text-sm text-muted">
                <p className="font-medium text-white">MCU · RGB {nativeSize} × {nativeSize} cố định</p>
                {format === "mcu" && (
                  <p>
                    Trọng số INT8, tính toán FP32. Gói ZIP có net_model.h và example.c.
                    Kiểm tra RAM và flash trong card.json trước khi nạp lên mạch.
                    Đây không phải gói TFLite Micro.
                  </p>
                )}
                {selected?.source === "shop" && (
                  <p className="text-amber-200">Bản khởi tạo chưa học. Hãy train trước khi dùng để dự đoán.</p>
                )}
                {isPreview && <p>Khởi động engine để xuất mô hình MCU.</p>}
              </div>
            ) : (
              <Slider
                label="Kích thước ảnh"
                value={imgsz}
                min={320}
                max={1280}
                step={32}
                onChange={setImgsz}
              />
            )}
            {(format === "net" || format === "mcu") && (
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted">Kèm tên lớp</span>
                <Toggle
                  checked={includeLabels}
                  onChange={(value) => {
                    if (!busy) {
                      setIncludeLabels(value);
                      setResult(null);
                    }
                  }}
                  label="Kèm tên lớp"
                />
              </div>
            )}
            {!selected?.device_ready && <p className="text-sm text-amber-200">Chọn mô hình đã tải trong thư viện.</p>}
          </Card>

          <Button
            variant="primary"
            disabled={busy || !canExport}
            onClick={runPackage}
          >
            {busy ? "Đang đóng gói…" : "Đóng gói"}
          </Button>

          {result ? (
            <Card className="p-5">
              {result.preview ? (
                <p className="mb-3 text-xs text-amber-200/90">
                  Kết quả xem trước — engine chưa chạy, không có file weight thật.
                </p>
              ) : null}
              <div className="flex flex-wrap items-center gap-2">
                <Pill>{result.filename}</Pill>
                <Pill>{result.size_mb} MB</Pill>
                <Pill>{result.format}</Pill>
              </div>
              <div className="mt-4 flex flex-wrap gap-2">
                {result.preview ? (
                  <Button variant="secondary" disabled>
                    <Download className={ICON.sm} strokeWidth={ICON.stroke} />
                    Tải về (xem trước)
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    onClick={() => {
                      window.location.href = api.packageDownloadUrl(result.id);
                    }}
                  >
                    <Download className={ICON.sm} strokeWidth={ICON.stroke} />
                    Tải về
                  </Button>
                )}
                <Button variant="ghost" onClick={() => navigate("/library")}>
                  Về thư viện
                </Button>
              </div>
              <pre className="mt-4 overflow-x-auto rounded-xl border border-border bg-[#0d0d0d] p-3 font-mono text-xs text-[#bbb]">
                {`curl -s -OJ "${typeof window !== "undefined" ? window.location.origin : ""}/v1/packages/${result.id}/download" \\
  -H "Authorization: Bearer $NET_TOKEN"`}
              </pre>
            </Card>
          ) : null}
        </div>
      )}
    </div>
  );
}
