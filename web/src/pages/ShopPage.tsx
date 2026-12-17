import { Download, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { CatalogModel, Task } from "../api/types";
import { useAsync } from "../hooks/useAsync";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Pill,
  Tag,
} from "../components/ui";

type Filter = "all" | Task;

const filters: { id: Filter; label: string }[] = [
  { id: "all", label: "Tất cả" },
  { id: "detect", label: "Detect" },
  { id: "classify", label: "Classify" },
];

function taskLabel(task: Task) {
  return task === "detect" ? "Detect" : "Classify";
}

export function ShopPage() {
  const { data, error, loading, reload } = useAsync(
    () => api.catalog(),
    [],
  );
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [downloading, setDownloading] = useState<string | null>(null);
  const [dlError, setDlError] = useState<string | null>(null);
  const [localModels, setLocalModels] = useState<CatalogModel[] | null>(null);

  const models = localModels ?? data?.models ?? [];

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models.filter((m) => {
      if (filter !== "all" && m.task !== filter) return false;
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.summary.toLowerCase().includes(q)
      );
    });
  }, [models, query, filter]);

  const selected =
    filtered.find((m) => m.id === selectedId) ??
    filtered[0] ??
    null;

  const download = async (m: CatalogModel) => {
    setDownloading(m.id);
    setDlError(null);
    try {
      const updated = await api.downloadCatalog(m.id);
      setLocalModels(
        models.map((x) => (x.id === updated.id ? updated : x)),
      );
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
      />

      {error ? <ErrorBanner message={error} /> : null}
      {dlError ? <ErrorBanner message={dlError} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : error ? (
        <Button variant="ghost" onClick={reload}>
          Thử lại
        </Button>
      ) : (
        <>
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <div className="relative min-w-[200px] flex-1 max-w-md">
              <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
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
          </div>

          <div className="flex min-h-0 flex-1 gap-4">
            <Card className="flex w-[340px] shrink-0 flex-col overflow-hidden">
              <div className="border-b border-border px-4 py-3 text-xs font-medium text-muted">
                Mô hình ({filtered.length})
              </div>
              <ul className="flex-1 overflow-y-auto">
                {filtered.length === 0 ? (
                  <li className="p-4 text-sm text-muted">Không có kết quả.</li>
                ) : (
                  filtered.map((m) => (
                    <li key={m.id}>
                      <button
                        type="button"
                        onClick={() => setSelectedId(m.id)}
                        className={`w-full border-b border-border/50 px-4 py-3 text-left transition-colors hover:bg-card-hover ${
                          selected?.id === m.id ? "bg-card-hover" : ""
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-medium text-white">
                            {m.name}
                          </span>
                          {m.installed ? (
                            <span className="h-2 w-2 rounded-full bg-accent" />
                          ) : null}
                        </div>
                        <p className="mt-1 line-clamp-1 text-xs text-muted">
                          {m.params} · {m.size_mb} MB
                        </p>
                      </button>
                    </li>
                  ))
                )}
              </ul>
            </Card>

            <Card className="min-w-0 flex-1 overflow-y-auto">
              {!selected ? (
                <EmptyState message="Chọn một mô hình từ danh sách." />
              ) : (
                <div className="p-6">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div>
                      <h2 className="text-xl font-semibold text-white">
                        {selected.name}
                      </h2>
                      <p className="mt-1 text-sm text-muted">{selected.id}</p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        <Tag active>{taskLabel(selected.task)}</Tag>
                        <Tag>{selected.params}</Tag>
                        <Tag>{selected.license}</Tag>
                      </div>
                    </div>
                    <Button
                      variant="primary"
                      disabled={selected.installed || downloading === selected.id}
                      onClick={() => download(selected)}
                    >
                      <Download className="h-4 w-4" />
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

                  <div className="mt-6 flex flex-wrap gap-2">
                    <Pill>{selected.size_mb} MB</Pill>
                    <Pill>{selected.license}</Pill>
                    {selected.installed ? (
                      <Pill className="border-accent/30 text-accent">
                        Đã cài trên máy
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