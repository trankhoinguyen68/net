import {
  ArrowDownToLine,
  CheckCircle2,
  HardDrive,
  Scale,
  Search,
  Shield,
} from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { CatalogModel, Task } from "../api/types";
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
  Tag,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import { previewCatalog } from "../lib/previewData";

type Filter = "all" | Task;
type Sort = "recommended" | "newest" | "lightest";

const filters: { id: Filter; label: string }[] = [
  { id: "all", label: "Tất cả" },
  { id: "detect", label: "Detect" },
  { id: "classify", label: "Classify" },
];

function taskLabel(task: Task) {
  return task === "detect" ? "Detect" : "Classify";
}

export function ShopPage() {
  const { engineUp } = useEngineMode();
  const { data, error, loading, reload } = useAsync(
    () => api.catalog(),
    [],
    engineUp,
  );
  const isPreview = !engineUp;
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<Sort>("recommended");
  const [selectedId, setSelectedId] = useState<string | null>("yolov8n");
  const [downloading, setDownloading] = useState<string | null>(null);
  const [dlError, setDlError] = useState<string | null>(null);
  const [localModels, setLocalModels] = useState<CatalogModel[] | null>(null);

  const models = localModels ?? (isPreview ? previewCatalog : data?.models ?? []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    let list = models.filter((m) => {
      if (filter !== "all" && m.task !== filter) return false;
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.summary.toLowerCase().includes(q)
      );
    });
    if (sort === "lightest") {
      list = [...list].sort((a, b) => a.size_mb - b.size_mb);
    } else if (sort === "newest") {
      list = [...list].sort((a, b) => b.id.localeCompare(a.id));
    }
    return list;
  }, [models, query, filter, sort]);

  const selected =
    filtered.find((m) => m.id === selectedId) ?? filtered[0] ?? null;

  const download = async (m: CatalogModel) => {
    if (isPreview) {
      setDlError("Engine chưa chạy — không thể tải trong chế độ xem trước.");
      return;
    }
    setDownloading(m.id);
    setDlError(null);
    try {
      const updated = await api.downloadCatalog(m.id);
      setLocalModels(models.map((x) => (x.id === updated.id ? updated : x)));
    } catch (e) {
      setDlError(e instanceof Error ? e.message : "Tải thất bại");
    } finally {
      setDownloading(null);
    }
  };

  return (
    <div className="flex h-[calc(100vh-120px)] flex-col">
      <PageHeader
        title="Shop"
        subtitle="Khám phá và tải mô hình thị giác về máy."
        action={isPreview ? <PreviewBadge /> : null}
      />

      {engineUp && error ? <ErrorBanner message={error} /> : null}
      {dlError ? <ErrorBanner message={dlError} /> : null}

      {engineUp && loading ? (
        <LoadingBlock />
      ) : engineUp && error ? (
        <Button variant="ghost" onClick={reload}>
          Thử lại
        </Button>
      ) : (
        <>
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <div className="relative min-w-[200px] flex-1 max-w-md">
              <Search
                className={`absolute left-3 top-1/2 ${ICON.sm} -translate-y-1/2 text-muted`}
                strokeWidth={ICON.stroke}
              />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Tìm mô hình…"
                className="w-full rounded-full border border-border bg-card py-2 pl-10 pr-4 text-sm outline-none focus:border-accent/40"
              />
            </div>
            <div className="flex gap-1 rounded-full border border-border bg-[#1a1a1a] p-1">
              {filters.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setFilter(f.id)}
                  className={`rounded-full px-3 py-1.5 text-xs transition-colors ${
                    filter === f.id
                      ? "bg-[#333] text-white"
                      : "text-muted hover:text-white"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <Select
              value={sort}
              onChange={(v) => setSort(v as Sort)}
              className="!w-auto min-w-[140px]"
              options={[
                { value: "recommended", label: "Gợi ý" },
                { value: "newest", label: "Mới" },
                { value: "lightest", label: "Nhẹ nhất" },
              ]}
            />
          </div>

          <div className="flex min-h-0 flex-1 gap-4">
            <Card className="flex w-[360px] shrink-0 flex-col overflow-hidden">
              <div className="border-b border-border px-4 py-3 text-xs font-medium text-muted">
                Mô hình ({filtered.length})
              </div>
              <ul className="flex-1 overflow-y-auto">
                {filtered.map((m) => (
                  <li key={m.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(m.id)}
                      className={`w-full border-b border-border/50 px-4 py-3 text-left transition-colors hover:bg-card-hover ${
                        selected?.id === m.id ? "bg-card-hover" : ""
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-sm font-medium text-white">
                          {m.name}
                        </span>
                        {m.installed ? (
                          <CheckCircle2
                            className={`${ICON.sm} text-accent`}
                            strokeWidth={ICON.stroke}
                          />
                        ) : null}
                      </div>
                      <p className="mt-1 line-clamp-1 text-xs text-muted">
                        {m.params} · {m.size_mb} MB
                      </p>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>

            <Card className="min-w-0 flex-1 overflow-y-auto">
              {!selected ? (
                <EmptyState message="Chọn một mô hình từ danh sách." />
              ) : (
                <div className="p-6">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="min-w-0 flex-1">
                      <h2 className="text-xl font-semibold text-white">
                        {selected.name}
                      </h2>
                      <p className="mt-1 truncate text-sm text-muted">
                        {selected.id}
                      </p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        <Tag active>{taskLabel(selected.task)}</Tag>
                        <Tag>{selected.params}</Tag>
                        <Tag>{selected.license}</Tag>
                      </div>
                    </div>
                    <Button
                      variant="primary"
                      disabled={
                        selected.installed || downloading === selected.id
                      }
                      onClick={() => download(selected)}
                    >
                      <ArrowDownToLine
                        className={ICON.sm}
                        strokeWidth={ICON.stroke}
                      />
                      {selected.installed
                        ? "Đã cài"
                        : downloading === selected.id
                          ? "Đang tải…"
                          : "Tải về"}
                    </Button>
                  </div>

                  <p className="mt-6 text-sm leading-relaxed text-[#c4c4c4]">
                    {selected.summary}
                  </p>

                  <dl className="mt-6 grid gap-3 sm:grid-cols-2">
                    <Detail
                      icon={Scale}
                      label="Task"
                      value={taskLabel(selected.task)}
                    />
                    <Detail icon={HardDrive} label="Kích thước" value={`${selected.size_mb} MB`} />
                    <Detail icon={Shield} label="Giấy phép" value={selected.license} />
                    <Detail
                      icon={CheckCircle2}
                      label="Trạng thái"
                      value={selected.installed ? "Đã cài" : "Chưa tải"}
                    />
                  </dl>

                  <div className="mt-6 flex flex-wrap gap-2">
                    <Pill>{selected.params}</Pill>
                    {selected.installed ? (
                      <Pill className="border-accent/30 text-accent">
                        Sẵn sàng trong Thư viện
                      </Pill>
                    ) : null}
                  </div>
                </div>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

function Detail({
  icon: Icon,
  label,
  value,
}: {
  icon: typeof Scale;
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-border bg-[#1a1a1a] p-3">
      <Icon className={`${ICON.sm} mt-0.5 text-muted`} strokeWidth={ICON.stroke} />
      <div>
        <p className="text-xs text-muted">{label}</p>
        <p className="text-sm text-white">{value}</p>
      </div>
    </div>
  );
}
