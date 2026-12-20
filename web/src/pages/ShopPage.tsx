import {
  ArrowDownToLine,
  CheckCircle2,
  HardDrive,
  Scale,
  Search,
  Shield,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { CatalogModel, Task } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { SizeBadge } from "../components/SizeBadge";
import { ICON } from "../components/icons";
import {
  FAMILY_LABELS,
  FAMILY_ORDER,
  type ModelFamily,
} from "../lib/catalogMeta";
import {
  resolveFamily,
  resolveSizeTier,
  SIZE_FILTER_OPTIONS,
  type SizeTier,
} from "../lib/modelDisplay";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Select,
  Tag,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import { previewCatalog } from "../lib/previewData";

type TaskFilter = "all" | Task;
type Sort = "recommended" | "newest" | "lightest";

const taskFilters: { id: TaskFilter; label: string }[] = [
  { id: "all", label: "Tất cả" },
  { id: "detect", label: "Detect" },
  { id: "classify", label: "Classify" },
];

function taskLabel(task: Task) {
  return task === "detect" ? "Detect" : "Classify";
}

export function ShopPage() {
  const { engineUp } = useEngineMode();
  const [searchParams] = useSearchParams();
  const { data, error, loading, reload } = useAsync(
    () => api.catalog(),
    [],
    engineUp,
  );
  const isPreview = !engineUp;
  const [query, setQuery] = useState("");
  const [taskFilter, setTaskFilter] = useState<TaskFilter>("all");
  const [familyFilter, setFamilyFilter] = useState<ModelFamily | "all">(
    "all",
  );
  const [sizeFilter, setSizeFilter] = useState<SizeTier | "all">("all");
  const [sort, setSort] = useState<Sort>("recommended");
  const [selectedId, setSelectedId] = useState<string | null>("yolov8n");
  const [downloading, setDownloading] = useState<string | null>(null);
  const [dlError, setDlError] = useState<string | null>(null);
  const [localModels, setLocalModels] = useState<CatalogModel[] | null>(null);

  useEffect(() => {
    const sf = searchParams.get("size");
    if (
      sf === "small" ||
      sf === "medium" ||
      sf === "large" ||
      sf === "xlarge"
    ) {
      setSizeFilter(sf);
      setTaskFilter("detect");
    }
    const ff = searchParams.get("family");
    if (ff && ff !== "all") {
      setFamilyFilter(ff as ModelFamily);
    }
    const mid = searchParams.get("model");
    if (mid) setSelectedId(mid);
  }, [searchParams]);

  const models = localModels ?? (isPreview ? previewCatalog : data?.models ?? []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    let list = models.filter((m) => {
      if (taskFilter !== "all" && m.task !== taskFilter) return false;
      if (familyFilter !== "all" && resolveFamily(m) !== familyFilter)
        return false;
      if (sizeFilter !== "all") {
        const tier = resolveSizeTier(m);
        if (tier !== sizeFilter) return false;
      }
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
    } else {
      list = [...list].sort((a, b) => a.id.localeCompare(b.id));
    }
    return list;
  }, [models, query, taskFilter, familyFilter, sizeFilter, sort]);

  const listGroups = useMemo(() => {
    if (familyFilter !== "all") {
      return [{ family: familyFilter, items: filtered }];
    }
    const map = new Map<ModelFamily, CatalogModel[]>();
    for (const m of filtered) {
      const f = resolveFamily(m);
      if (!map.has(f)) map.set(f, []);
      map.get(f)!.push(m);
    }
    return FAMILY_ORDER.filter((f) => map.has(f)).map((f) => ({
      family: f,
      items: map.get(f)!,
    }));
  }, [filtered, familyFilter]);

  const selected =
    filtered.find((m) => m.id === selectedId) ?? filtered[0] ?? null;

  useEffect(() => {
    if (selected && selectedId !== selected.id) setSelectedId(selected.id);
  }, [selected, selectedId]);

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
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <div className="relative min-w-[180px] flex-1 max-w-sm">
              <Search
                className={`absolute left-3 top-1/2 ${ICON.sm} -translate-y-1/2 text-muted`}
                strokeWidth={ICON.stroke}
              />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Tìm mô hình…"
                className="w-full rounded-md border border-border bg-page py-2 pl-10 pr-4 text-sm outline-none focus:border-accent/70"
              />
            </div>
            <FilterPills
              items={taskFilters}
              value={taskFilter}
              onChange={(v) => setTaskFilter(v as TaskFilter)}
            />
            <FilterPills
              items={SIZE_FILTER_OPTIONS}
              value={sizeFilter}
              onChange={(v) => setSizeFilter(v as SizeTier | "all")}
            />
            <Select
              value={sort}
              onChange={(v) => setSort(v as Sort)}
              className="!w-auto min-w-[120px]"
              options={[
                { value: "recommended", label: "Gợi ý" },
                { value: "newest", label: "Mới" },
                { value: "lightest", label: "Nhẹ nhất" },
              ]}
            />
          </div>
          <div className="mb-3 flex gap-1.5 overflow-x-auto pb-1 [-ms-overflow-style:none] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
            {FAMILY_LABELS.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => {
                  setFamilyFilter(f.id);
                  if (f.id !== "all") {
                    setTaskFilter("all");
                    setSizeFilter("all");
                  }
                }}
                className={`shrink-0 rounded-sm px-2 py-1 text-[11px] transition-colors ${
                  familyFilter === f.id
                    ? "bg-accent text-ink font-medium"
                    : "bg-card text-muted hover:bg-card-hover hover:text-white"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="flex min-h-0 flex-1 gap-4">
            <Card className="flex w-[380px] shrink-0 flex-col overflow-hidden">
              <div className="border-b border-border px-4 py-3 text-xs font-medium text-muted">
                Mô hình ({filtered.length})
              </div>
              <ul className="flex-1 overflow-y-auto">
                {listGroups.map((g) => (
                  <li key={g.family}>
                    <div className="sticky top-0 z-10 bg-card px-4 py-2 text-[10px] font-semibold uppercase tracking-wide text-[#666]">
                      {g.family}
                    </div>
                    {g.items.map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setSelectedId(m.id)}
                        className={`w-full border-b border-white/4 px-4 py-2.5 text-left transition-colors hover:bg-white/4 ${
                          selected?.id === m.id
                            ? "bg-accent/8 shadow-[inset_2px_0_0_var(--color-accent)]"
                            : ""
                        }`}
                      >
                        <div className="flex items-center gap-2">
                          <span className="min-w-0 flex-1 truncate text-sm text-white">
                            {m.name}
                          </span>
                          <SizeBadge model={m} />
                          {m.installed ? (
                            <CheckCircle2
                              className={`${ICON.sm} shrink-0 text-accent`}
                              strokeWidth={ICON.stroke}
                            />
                          ) : null}
                        </div>
                        <p className="spec mt-0.5 truncate text-muted">
                          {m.params} · {m.size_mb} MB
                        </p>
                      </button>
                    ))}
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
                      <p className="spec mt-1 truncate text-muted">
                        {selected.id}
                      </p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        <Tag active>{taskLabel(selected.task)}</Tag>
                        <Tag>{resolveFamily(selected)}</Tag>
                        <SizeBadge model={selected} />
                        <Tag>{selected.params}</Tag>
                        {selected.trainable != null && (
                          <Tag>{selected.trainable ? "Hỗ trợ train" : "Chỉ suy luận"}</Tag>
                        )}
                        <Tag>{selected.license}</Tag>
                      </div>
                    </div>
                    <Button
                      variant="primary"
                      disabled={
                        selected.installed || downloading !== null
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
                          : resolveFamily(selected) === "MCU" ? "Khởi tạo" : "Tải về"}
                    </Button>
                  </div>

                  <p className="mt-6 text-sm leading-relaxed text-[#c4c4c4]">
                    {selected.summary}
                  </p>
                  {resolveFamily(selected) === "MCU" && (
                    <p className="mt-3 text-sm text-muted">
                      Khởi tạo trên máy với trọng số ngẫu nhiên. Hãy train trước khi suy luận hoặc xuất lên mạch.
                    </p>
                  )}
                  {selected.installed && !isPreview && (
                    <div className="mt-5 flex gap-4 text-sm font-medium text-accent">
                      {selected.trainable && <Link to={`/train?model=${selected.id}`}>Train mô hình →</Link>}
                      {resolveFamily(selected) !== "MCU" && <Link to={`/?model=${selected.id}`}>Thử ngay →</Link>}
                    </div>
                  )}

                  <dl className="mt-6 grid gap-3 sm:grid-cols-2">
                    <Detail
                      icon={Scale}
                      label="Task"
                      value={taskLabel(selected.task)}
                    />
                    <Detail
                      icon={HardDrive}
                      label="Dung lượng"
                      value={`${selected.size_mb} MB`}
                    />
                    <Detail
                      icon={Shield}
                      label="Giấy phép"
                      value={selected.license}
                    />
                    <Detail
                      icon={CheckCircle2}
                      label="Trạng thái"
                      value={selected.installed ? "Đã cài" : "Chưa tải"}
                    />
                  </dl>
                </div>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

function FilterPills<T extends string>({
  items,
  value,
  onChange,
}: {
  items: { id: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex gap-0.5 rounded-md border border-border bg-page p-0.5">
      {items.map((f) => (
        <button
          key={f.id}
          type="button"
          onClick={() => onChange(f.id)}
          className={`whitespace-nowrap rounded-sm px-2 py-1.5 text-[11px] transition-colors ${
            value === f.id
              ? "bg-accent/15 text-white"
              : "text-muted hover:text-white"
          }`}
        >
          {f.label}
        </button>
      ))}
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
      <Icon
        className={`${ICON.sm} mt-0.5 text-muted`}
        strokeWidth={ICON.stroke}
      />
      <div className="min-w-0">
        <p className="text-xs text-muted">{label}</p>
        <p className="truncate text-sm text-white">{value}</p>
      </div>
    </div>
  );
}