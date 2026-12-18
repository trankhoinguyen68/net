import {
  Box,
  Check,
  Download,
  FileArchive,
  Layers,
  Package,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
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
    return [...list].sort((a, b) => {
      if (a.source === "trained" && b.source !== "trained") return -1;
      if (b.source === "trained" && a.source !== "trained") return 1;
      return a.name.localeCompare(b.name);
    });
  }, [isPreview, libQ.data]);

  const initialModel =
    search.get("model_id") ?? models.find((m) => m.source === "trained")?.id ?? models[0]?.id ?? "";

  const [modelId, setModelId] = useState(initialModel);
  const [format, setFormat] = useState<PackageFormat>("net");
  const [imgsz, setImgsz] = useState(640);
  const [includeLabels, setIncludeLabels] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<(PackageJob & { preview?: boolean }) | null>(
    null,
  );
  const [settingsToken, setSettingsToken] = useState("TOKEN");

  useEffect(() => {
    const m = search.get("model_id");
    if (m) setModelId(m);
  }, [search]);

  useEffect(() => {
    if (search.get("demo") === "done") {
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
  }, [search, initialModel]);

  useEffect(() => {
    if (!engineUp) return;
    void api.settings().then((s) => setSettingsToken(s.token)).catch(() => {});
  }, [engineUp]);

  const pickModel = modelId || models[0]?.id || "";

  const runPackage = async () => {
    if (!pickModel) return;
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
          imgsz,
          include_labels: includeLabels,
        });
        while (job.status === "queued" || job.status === "running") {
          await new Promise((r) => setTimeout(r, 400));
          job = await api.package(job.id);
        }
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
                  onClick={() => setModelId(m.id)}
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
            <p className="grid gap-3 sm:grid-cols-3">
              {formats.map((f) => {
                const Icon = f.icon;
                const active = format === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setFormat(f.id)}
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
            </p>
          </Card>

          <Card className="space-y-4 p-5">
            <Slider
              label="Kích thước ảnh"
              value={imgsz}
              min={320}
              max={1280}
              step={32}
              onChange={setImgsz}
            />
            <div className="flex items-center justify-between">
              <span className="text-sm text-muted">Kèm tên lớp</span>
              <Toggle
                checked={includeLabels}
                onChange={setIncludeLabels}
                label="Kèm tên lớp"
              />
            </div>
          </Card>

          <Button
            variant="primary"
            disabled={busy || !pickModel}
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
  -H "Authorization: Bearer ${settingsToken}"`}
              </pre>
            </Card>
          ) : null}
        </div>
      )}
    </div>
  );
}
